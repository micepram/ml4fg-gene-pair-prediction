"""Recover locked predictions, verify them with NumPy, and compute paired summaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CACHE, PROJECT

DEFAULT_RUN = PROJECT / "runs" / "condition_means"
CORE_PRIMARY = "depmap_attention"
ADDITIVE = "additive"


def sha256(path):
    import hashlib
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fit_key(job):
    return f'{job["prior"]}_{job["aggregation"]}_s{job["split"]}_r{job["seed"]}'


def verify_grid(run, cache, require_checkpoints=True):
    plan = json.loads((run / "protocol.json").read_text())
    if sha256(cache / "prepared.npz") != plan["data_sha256"]:
        raise ValueError("Processed data hash differs from the locked protocol")
    if sha256(cache / "splits.json") != plan["splits_sha256"]:
        raise ValueError("Split lists differ from the locked protocol")
    configs = plan["jobs"]
    assert len(configs) == 60 and len({fit_key(j) for j in configs}) == 60
    hashes = {}
    for job in configs:
        key = fit_key(job)
        folder = run / key
        fit = json.loads((folder / "fit.json").read_text())
        assert fit["state"] == "complete" and fit["config"] == job
        history = fit["history"]
        assert len(history) == fit["epochs_completed"] and history
        assert [row["epoch"] for row in history] == list(range(1, len(history) + 1))
        assert all(np.isfinite(row["validation_mse"]) for row in history)
        best = min(history, key=lambda row: row["validation_mse"])
        assert best["epoch"] == fit["best_epoch"]
        assert best["validation_mse"] == fit["best_validation_mse"]
        assert len(history) <= job["epochs"]
        shared = (job["split"], job["seed"])
        old_hash = hashes.setdefault(shared, fit["backbone_initial_sha256"])
        assert old_hash == fit["backbone_initial_sha256"], key
        if require_checkpoints:
            assert fit["checkpoint_sha256"] == sha256(folder / "best.pt")
    return plan


def infer(run, cache, plan):
    import os
    import torch
    from gpu.common import load_checkpoint
    from .model import build_model
    from .train import Dataset, predict

    torch.set_num_threads(4)
    data = Dataset(cache)
    for n, job in enumerate(plan["jobs"], 1):
        key = fit_key(job)
        folder = run / key
        val_path, test_path = folder / "validation.npz", folder / "test.npz"
        print(f"Scoring fit {n:02d}/60: {key}", flush=True)
        if val_path.exists() and test_path.exists():
            continue
        model = build_model(data, job["prior"], job["aggregation"])
        model.load_state_dict(load_checkpoint(folder / "best.pt"))
        for split_role, path in (("validation", val_path), ("test", test_path)):
            pairs = data.splits[job["split"]][split_role]
            pred = predict(model, data, pairs)
            assert np.isfinite(pred).all()
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, pairs=np.asarray(pairs), predictions=pred,
                                genes=data.genes, checkpoint_sha256=sha256(folder / "best.pt"))
            os.replace(tmp, path)


def corr(x, y):
    xc, yc = x - np.mean(x), y - np.mean(y)
    denominator = np.linalg.norm(xc) * np.linalg.norm(yc)
    return float(xc @ yc / denominator) if denominator > 1e-12 else float("nan")


def shrink_weight(reference, predicted, truth):
    correction = np.subtract(predicted, reference, dtype="float64")
    residual = np.subtract(truth, reference, dtype="float64")
    denom = np.sum(correction ** 2)
    return float(np.clip(np.sum(correction * residual) / denom, 0, 1)) if denom > 0 else 0.0


def score(pred, truth, base, control):
    """All inputs here are float64. Pair-level aggregation happens later."""
    residual, correction = truth - base, pred - base
    mse = float(np.mean((pred - truth) ** 2))
    base_mse = float(np.mean(residual ** 2))
    aligned = float(2 * np.mean(residual * correction))
    penalty = float(np.mean(correction ** 2))
    np.testing.assert_allclose(base_mse - mse, aligned - penalty, atol=1e-12)
    return {"mse": mse, "additive_mse": base_mse, "delta": base_mse - mse,
            "pearson_delta": corr(pred - control, truth - control),
            "residual_correlation": corr(correction, residual),
            "residual_alignment": aligned, "correction_penalty": penalty}


class Benchmark:
    def __init__(self, cache):
        self.splits = {s["seed"]: s for s in json.loads((cache / "splits.json").read_text())}
        with np.load(cache / "prepared.npz", allow_pickle=False) as arr:
            self.means = arr["means"].astype("float64")
            self.halves = arr["half_means"].astype("float64")
            self.genes, self.names = arr["genes"], arr["conditions"]
            self.top, self.de = arr["top1000"], arr["top20"]
        self.index = {p: i for i, p in enumerate(self.names)}
        self.control = self.means[self.index["ctrl"]]

    def truth(self, pairs):
        return self.means[[self.index[p] for p in pairs]]

    def additive(self, pairs, means=None):
        y = self.means if means is None else means
        a, b = zip(*(p.split("+") for p in pairs))
        return y[[self.index[g] for g in a]] + y[[self.index[g] for g in b]] - y[self.index["ctrl"]]

    def read_predictions(self, run, job, role):
        pairs = self.splits[job["split"]][role]
        folder = run / fit_key(job)
        with np.load(folder / f"{role}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["pairs"], pairs)
            np.testing.assert_array_equal(data["genes"], self.genes)
            fit = json.loads((folder / "fit.json").read_text())
            assert data["checkpoint_sha256"].item() == fit["checkpoint_sha256"]
            pred = data["predictions"].astype("float64")
        assert pred.shape == (31, len(self.genes)) and np.isfinite(pred).all()
        return pred

    def rows(self, name, split, seed, pred):
        pairs = self.splits[split]["test"]
        truth, base = self.truth(pairs), self.additive(pairs)
        full = np.arange(len(self.genes))
        for i, pair in enumerate(pairs):
            sets = (("top1000", self.top), ("all", full), ("top20_de", self.de[self.index[pair]]))
            for subset, cols in sets:
                yield dict(method=name, split=split, seed=seed, pair=pair, subset=subset,
                           **score(pred[i, cols], truth[i, cols], base[i, cols], self.control[cols]))

    def baseline(self, split):
        test = self.splits[split]["test"]
        train = self.splits[split]["train"]
        training_pairs = [p for p in train if "+" in p]
        residual_mean = np.mean(self.truth(training_pairs) - self.additive(training_pairs), axis=0)
        additive = self.additive(test)
        train_mean = self.truth([p for p in train if p != "ctrl"]).mean(axis=0)
        return {"additive": additive,
                "no_change": np.broadcast_to(self.control, additive.shape),
                "training_mean": np.broadcast_to(train_mean, additive.shape),
                "training_pair_residual": additive + residual_mean}

    def repeatability(self):
        pairs = sorted(p for p in self.index if "+" in p)
        residuals = [half[[self.index[p] for p in pairs]] - self.additive(pairs, means=half)
                     for half in self.halves]
        r0, r1 = (r[:, self.top] for r in residuals)
        residual = (self.truth(pairs) - self.additive(pairs))[:, self.top]
        return pd.DataFrame({"pair": pairs, "half_residual_correlation": [corr(a, b) for a, b in zip(r0, r1)],
                             "residual_rms": np.sqrt(np.mean(residual ** 2, axis=1)),
                             "half_difference_rms": np.sqrt(np.mean((r0 - r1) ** 2, axis=1))})


def paired_interval(values, seed=104729):
    values = np.asarray(values, dtype="float64")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(10_000, len(values)))].mean(axis=1)
    return np.quantile(means, [.025, .975])


def tables(rows, out):
    keys = ["method", "subset"]
    metrics = ["mse", "additive_mse", "delta", "pearson_delta", "residual_correlation",
               "residual_alignment", "correction_penalty"]
    by_split_pair = rows.groupby(keys + ["split", "pair"], as_index=False)[metrics].mean()
    by_pair = by_split_pair.groupby(keys + ["pair"], as_index=False)[metrics].mean()
    split_summary = by_split_pair.groupby(keys + ["split"], as_index=False)[metrics].mean()
    seed_summary = rows.groupby(keys + ["split", "seed"], as_index=False)[metrics].mean()
    summaries = []
    for (method, subset), pairs in by_pair.groupby(keys):
        omission = by_split_pair[(by_split_pair.method == method) &
                                 (by_split_pair.subset == subset) & (by_split_pair.split != 101)]
        without_101 = omission.groupby("pair").delta.mean()
        ci_l, ci_h = paired_interval(pairs.delta)
        m = pairs.mse.mean()
        b = pairs.additive_mse.mean()
        split_values = split_summary[(split_summary.method == method) & (split_summary.subset == subset)]
        summaries.append(dict(method=method, subset=subset, pairs=len(pairs), mse=m, additive_mse=b,
                              delta=pairs.delta.mean(), relative_improvement_pct=100 * (b-m)/b,
                              ci_low=ci_l, ci_high=ci_h, fraction_improved=(pairs.delta > 0).mean(),
                              splits_favoring=int((split_values.delta > 0).sum()),
                              delta_without_101=without_101.mean(), pairs_without_101=len(without_101),
                              pearson_delta=pairs.pearson_delta.mean(),
                              residual_correlation=pairs.residual_correlation.mean(),
                              n_valid_residual_corr=pairs.residual_correlation.notna().sum(),
                              residual_alignment=pairs.residual_alignment.mean(),
                              correction_penalty=pairs.correction_penalty.mean()))
    effects = []
    contrasts = [(f"{p}_sum", f"{p}_attention", f"attention within {p}")
                 for p in ("native", "genept", "depmap")]
    contrasts += [(f"native_{a}", f"{p}_{a}", f"{p} versus native with {a}")
                  for a in ("sum", "attention") for p in ("genept", "depmap")]
    top_scores = rows[rows.subset == "top1000"]
    piv = top_scores.pivot(index=["split", "seed", "pair"], columns="method", values="mse")
    for ref, variant, name in contrasts:
        d = (piv[ref] - piv[variant]).dropna()
        pair = d.groupby(["split", "pair"]).mean().groupby("pair").mean()
        low, high = paired_interval(pair)
        effects.append(dict(contrast=name, n=len(pair), delta=pair.mean(), low=low, high=high))
    for name, frame in (("pair_metrics", rows), ("unique_pairs", by_pair), ("split_summary", split_summary),
                        ("seed_summary", seed_summary), ("summary", pd.DataFrame(summaries)),
                        ("factor_contrasts", pd.DataFrame(effects))):
        frame.to_csv(out / f"{name}.csv", index=False)
    return pd.DataFrame(summaries)


def evaluate(run, cache, plan, out):
    bench = Benchmark(cache)
    out.mkdir(parents=True, exist_ok=True)
    rows, calibration = [], []
    for split in bench.splits:
        for method, prediction in bench.baseline(split).items():
            rows.extend(bench.rows(method, split, 0, prediction))
    for job in plan["jobs"]:
        split, seed = job["split"], job["seed"]
        method = f'{job["prior"]}_{job["aggregation"]}'
        pred = bench.read_predictions(run, job, "test")
        rows.extend(bench.rows(method, split, seed, pred))
        if method != CORE_PRIMARY:
            continue
        val = bench.splits[split]["validation"]
        train_genes = bench.top
        val_add = bench.additive(val)[:, train_genes]
        val_pred = bench.read_predictions(run, job, "validation")[:, train_genes]
        val_true = bench.truth(val)[:, train_genes]
        best = json.loads((run / fit_key(job) / "fit.json").read_text())["best_validation_mse"]
        np.testing.assert_allclose(np.mean((val_pred - val_true) ** 2), best, rtol=2e-5)
        weight = shrink_weight(val_add, val_pred, val_true)
        test_add = bench.additive(bench.splits[split]["test"])
        rows.extend(bench.rows("depmap_attention_shrunk", split, seed,
                               test_add + weight * (pred - test_add)))
        calibration.append(dict(split=split, seed=seed, weight=weight, raw_validation_mse=best,
                                shrunk_validation_mse=np.mean((val_add + weight * (val_pred-val_add)-val_true)**2)))
    metrics = pd.DataFrame.from_records(rows)
    assert not metrics.duplicated(["method", "split", "seed", "pair", "subset"]).any()
    assert (metrics.query('method == "additive"').delta == 0).all()
    assert metrics.query('method == "additive"').residual_correlation.isna().all()
    assert len(metrics) == (4*5 + 60 + 10) * 31 * 3
    complete = metrics[metrics.subset == "top1000"].groupby("method").pair.nunique()
    assert (complete == 98).all()
    summary = tables(metrics, out)
    pd.DataFrame(calibration).to_csv(out / "calibration.csv", index=False)
    bench.repeatability().to_csv(out / "repeatability.csv", index=False)
    print(summary[summary.subset == "top1000"][["method", "mse", "delta", "ci_low", "ci_high"]].to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--out", type=Path, default=PROJECT / "results")
    p.add_argument("--from-predictions", action="store_true")
    args = p.parse_args()
    plan = verify_grid(args.run, args.cache, require_checkpoints=not args.from_predictions)
    if not args.from_predictions:
        infer(args.run, args.cache, plan)
    evaluate(args.run, args.cache, plan, args.out)


if __name__ == "__main__":
    main()
