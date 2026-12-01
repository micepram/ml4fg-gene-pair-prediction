"""Time and fit the locked condition-mean grid. Test scoring is a separate command."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import signal
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from gpu.common import atomic_json, atomic_save, load_checkpoint, sha256
from gpu.model import make_batch
from gpu.train import restore_rng, rng_state
from .data import AGGREGATORS, CACHE, PRIORS, PROJECT, SEEDS, SPLITS
from .model import build_model

DEFAULT_RUN = PROJECT / "runs" / "condition_means"
BATCH = 4
PATIENCE = 5
THREADS = 4
STAGES = ((("native", "sum"), ("depmap", "attention")),
          (("native", "attention"), ("depmap", "sum")),
          (("genept", "sum"), ("genept", "attention")))
STOP = False


def stop_requested(_signum, _frame):
    global STOP
    STOP = True


class Dataset:
    def __init__(self, cache):
        self.cache = cache
        self.manifest = json.loads((cache / "manifest.json").read_text())
        self.sha = sha256(cache / "prepared.npz")
        if self.sha != self.manifest["prepared_sha256"]:
            raise ValueError("Prepared data hash does not match its manifest")
        self.splits = {s["seed"]: s for s in json.loads((cache / "splits.json").read_text())}
        with np.load(cache / "prepared.npz", allow_pickle=False) as data:
            self.conditions = data["conditions"].tolist()
            self.genes, self.targets = data["genes"], data["targets"].tolist()
            self.means = data["means"]
            self.top = data["top1000"]
            self.priors = {key: torch.from_numpy(data[key]) for key in ("depmap", "genept")}
            for name in ("ce", "cw", "ge", "gw"):
                setattr(self, name, torch.from_numpy(data[name]))
        self.split_hash = sha256(cache / "splits.json")
        self.index = {c: i for i, c in enumerate(self.conditions)}
        target_idx = {name: i for i, name in enumerate(self.targets)}
        self.perts = {c: [-1] if c == "ctrl" else [target_idx[g] for g in c.split("+")]
                      for c in self.conditions}
        self.control = self.means[self.index["ctrl"]]

    def batch(self, names):
        inputs = np.repeat(self.control[None, :], len(names), axis=0)
        return make_batch(inputs, [self.perts[c] for c in names], "cpu")

    def truth(self, names):
        return self.means[[self.index[c] for c in names]]


def chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


@torch.no_grad()
def predict(model, data, names):
    model.eval()
    return np.concatenate([model(data.batch(group)).numpy() for group in chunks(names, BATCH)])


def core_fingerprint(model):
    """Fingerprint the actual starting weights shared by the six variants."""
    h = hashlib.sha256()
    for key, val in model.core.state_dict().items():
        h.update(key.encode())
        h.update(val.detach().numpy().tobytes())
    return h.hexdigest()


def fit(data, config, folder=None):
    split, seed = config["split"], config["seed"]
    torch.manual_seed(seed)
    model = build_model(data, config["prior"], config["aggregation"])
    initial_hash = core_fingerprint(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0005)
    train_names = data.splits[split]["train"]
    validation = data.splits[split]["validation"]
    val_truth = data.truth(validation)[:, data.top].astype("float64")
    best, best_epoch, history, start_epoch = float("inf"), 0, [], 0

    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        last, best_file = folder / "last.pt", folder / "best.pt"
        if last.exists():
            state = load_checkpoint(last)
            if state["config"] != config:
                raise ValueError(f"Configuration mismatch in {folder}")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            restore_rng(state["rng"])
            history, best_epoch, best = state["history"], state["best_epoch"], state["best"]
            start_epoch = len(history)
    optimizer_seconds, io_seconds = [], []
    for epoch in range(start_epoch + 1, config["epochs"] + 1):
        tick = time.perf_counter()
        if STOP:
            return False, []
        if epoch - best_epoch > PATIENCE and best_epoch:
            break
        order = np.random.default_rng([seed, epoch]).permutation(train_names).tolist()
        model.train()
        train_sq = 0.0
        for names in chunks(order, BATCH):
            if STOP:
                return False, []
            targets = torch.from_numpy(data.truth(names))
            optimizer.zero_grad(set_to_none=True)
            predictions = model(data.batch(names))
            loss = (predictions - targets).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss: {config}, epoch {epoch}")
            (loss * len(names) / BATCH).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            train_sq += float(loss.detach()) * len(names)
        val_pred = predict(model, data, validation)
        val_mse = float(np.mean((val_pred[:, data.top].astype("float64") - val_truth) ** 2))
        if not np.isfinite(val_mse):
            raise FloatingPointError(f"Nonfinite validation error: {config}, epoch {epoch}")
        seconds = time.perf_counter() - tick
        optimizer_seconds.append(seconds)
        history.append({"epoch": epoch, "training_mse": train_sq / len(train_names),
                        "validation_mse": val_mse, "seconds": seconds})
        improved = val_mse < best
        if improved:
            best, best_epoch = val_mse, epoch
        if folder:
            tick = time.perf_counter()
            # Keep the best model with the epoch checkpoint so an interrupted
            # write cannot separate selection metadata from the chosen weights.
            if improved:
                best_model = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif epoch == start_epoch + 1:
                best_model = state["best_model"]
            state = {"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "rng": rng_state(), "history": history, "best": best, "best_epoch": best_epoch,
                     "best_model": best_model}
            atomic_save(state, last)
            io_seconds.append(time.perf_counter() - tick)
        print(f"  epoch {epoch:02d}: validation MSE {val_mse:.6f}, {seconds:.1f}s", flush=True)

    if folder:
        state = load_checkpoint(last)
        atomic_save(state["best_model"], best_file)
        atomic_json({"config": config, "state": "complete", "history": history,
                     "epochs_completed": len(history), "best_epoch": best_epoch,
                     "best_validation_mse": best, "backbone_initial_sha256": initial_hash,
                     "parameters": sum(p.numel() for p in model.parameters()),
                     "checkpoint_sha256": sha256(best_file),
                     "training_and_validation_seconds": sum(row["seconds"] for row in history)},
                    folder / "fit.json")
        last.unlink()
    return True, [a + b for a, b in zip(optimizer_seconds, io_seconds)] if folder else optimizer_seconds


def key(job):
    return f'{job["prior"]}_{job["aggregation"]}_s{job["split"]}_r{job["seed"]}'


def jobs() -> Iterable[dict]:
    for seed in SEEDS:
        for stage in STAGES:
            for split in SPLITS:
                for prior, aggregation in stage:
                    yield dict(split=split, seed=seed, prior=prior, aggregation=aggregation)


def protocol(data, run):
    path = run / "protocol.json"
    if path.exists():
        stored = json.loads(path.read_text())
        expected = (data.sha, data.split_hash, stored["source_sha256"])
        if (stored["data_sha256"], stored["splits_sha256"], source_hashes()) != expected:
            raise ValueError("The locked data or fitting code has changed")
        return stored

    smoke = [(p, a) for p, a in STAGES[0]]
    samples = {}
    for prior, aggregation in smoke:
        job = dict(split=202, seed=17, prior=prior, aggregation=aggregation, epochs=2)
        print(f"Benchmarking {key(job)} using training and validation only.", flush=True)
        finished, times = fit(data, job)
        if not finished:
            raise InterruptedError("Stopped before locking the training schedule")
        samples[key(job)] = times
    slower = max(max(times) for times in samples.values())
    estimate = slower * 60 * 20 * 1.10
    epochs = 20 if estimate <= 6 * 3600 else 12
    stored = {
        "data_sha256": data.sha, "splits_sha256": data.split_hash,
        "source_sha256": source_hashes(),
        "upstream_sha256": sha256(PROJECT.parent / "interim/vendor/GEARS/gears/model.py"),
        "environment": {k: importlib.metadata.version(k) for k in ("torch", "torch-geometric", "numpy")},
        "splits": list(SPLITS), "seeds": list(SEEDS),
        "priors": list(PRIORS), "aggregations": list(AGGREGATORS),
        "primary": "DepMap attention vs. measured additivity; top 1000 control genes",
        "secondary": ["all-gene MSE", "top-20 DE MSE (scoring only)", "control-relative Pearson",
                      "interaction residual correlation", "validation-only correction shrinkage",
                      "training-pair mean residual"],
        "timing_seconds": samples, "estimated_seconds_at_20_epochs": estimate,
        "epochs": epochs, "patience": PATIENCE, "batch_size": BATCH,
        "jobs": [dict(job, epochs=epochs) for job in jobs()],
    }
    atomic_json(stored, path)
    print(f"Locked {epochs} epochs maximum across 60 fits.", flush=True)
    return stored


def source_hashes():
    files = ("data.py", "model.py", "train.py")
    return {name: sha256(PROJECT / name) for name in files} | {
        "gpu_model.py": sha256(PROJECT.parent / "gpu/model.py"),
        "upstream_gears.py": sha256(PROJECT.parent / "interim/vendor/GEARS/gears/model.py"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    import fcntl
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(THREADS)
        signal.signal(signal.SIGTERM, stop_requested)
        signal.signal(signal.SIGINT, stop_requested)
        data = Dataset(args.cache)
        settings = protocol(data, args.run)
        if args.timing_only:
            return
        for n, job in enumerate(settings["jobs"], 1):
            name = key(job)
            output = args.run / name
            if (output / "fit.json").exists():
                continue
            print(f"Fit {n:02d}/60: {name}", flush=True)
            finished, _ = fit(data, job, output)
            if not finished:
                print(f"Stopped. Resume with the same run folder; last complete epoch retained.", flush=True)
                return
        print("All 60 fits completed. Checkpoints were selected using validation pairs.", flush=True)


if __name__ == "__main__":
    main()
