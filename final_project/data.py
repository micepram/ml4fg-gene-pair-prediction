"""Assemble a compact, versioned condition-mean benchmark from pinned inputs."""

import argparse
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from gpu.common import INTERIM, ROOT, atomic_json, sha256
from gpu.prepare import EXTRA_SOURCES, PRIMARY_SHA256, download, exclude_k562, prior_matrix

PROJECT = ROOT / "final_project"
CACHE = PROJECT / "cache"
PROCESSED = INTERIM / "data" / "processed"
RAW = INTERIM / "data" / "raw"
SPLITS = (101, 202, 303, 404, 505)
SEEDS = (17, 29)
PRIORS = ("native", "genept", "depmap")
AGGREGATORS = ("sum", "attention")


def coexpression(profiles, k=20, threshold=0.4):
    """Absolute Pearson correlation on single/control means, in bounded chunks."""
    centered = profiles - profiles.mean(axis=0)
    unit = centered / np.maximum(np.linalg.norm(centered, axis=0), 1e-8)
    sources, targets, weights = [], [], []
    for start in range(0, unit.shape[1], 256):
        corr = np.abs(unit[:, start:start + 256].T @ unit)
        row = np.arange(len(corr))[:, None]
        corr[row[:, 0], start + row[:, 0]] = -1.0
        col = np.argsort(-corr, axis=1, kind="stable")[:, :k]
        val = corr[row, col]
        keep = val > threshold
        sources.append(np.broadcast_to(row + start, col.shape)[keep])
        targets.append(col[keep])
        weights.append(val[keep])
    return np.stack([np.concatenate(sources), np.concatenate(targets)]), np.concatenate(weights)


def target_go(genes, annotations):
    edges, weights = [], []
    terms = [set(annotations[g]) for g in genes]
    for i, a in enumerate(terms):
        scores = []
        for j, b in enumerate(terms):
            union = len(a | b)
            if i != j and union:
                score = len(a & b) / union
                if score > 0.1:
                    scores.append((score, j))
        for score, j in sorted(scores, key=lambda x: (-x[0], x[1]))[:20]:
            edges.append((i, j))
            weights.append(score)
    return np.array(edges, dtype=np.int64).T, np.array(weights, dtype=np.float32)


def read_priors(targets):
    target_set = set(targets)
    genept_archive = RAW / "GenePT_embeddings_v2.zip"
    assert sha256(genept_archive) == PRIMARY_SHA256[genept_archive.name]
    with zipfile.ZipFile(genept_archive) as archive:
        with archive.open("GenePT_emebdding_v2/GenePT_gene_embedding_ada_text.pickle") as source:
            genept = pickle.load(source)
    genept_matrix, genept_present = prior_matrix(genept, targets)
    del genept

    depmap_sources = {
        name: download(RAW / name, url, checksum)
        for name, (url, checksum) in EXTRA_SOURCES.items() if name.startswith("DepMap")
    }
    effect = RAW / "DepMap22Q4_CRISPRGeneEffect.csv"
    model_ids = RAW / "DepMap22Q4_Model.csv"
    columns = pd.read_csv(effect, nrows=0).columns
    selected = [columns[0], *(c for c in columns[1:] if c.rsplit(" (", 1)[0] in target_set)]
    profiles = pd.read_csv(effect, usecols=selected, index_col=0)
    profiles, excluded = exclude_k562(profiles, pd.read_csv(model_ids))
    assert set(excluded) == {"ACH-000551", "ACH-002061"}
    profiles.columns = profiles.columns.str.replace(r" \(\d+\)$", "", regex=True)
    values = profiles.T.groupby(level=0, sort=False).mean().T.to_dict("list")
    depmap_matrix, depmap_present = prior_matrix(values, targets)
    assert genept_present.sum() == 100 and depmap_present.sum() == 96
    return {
        "genept": genept_matrix, "depmap": depmap_matrix,
    }, {
        "genept": {"covered": 100, "release": "Zenodo 10833191, ada-002 NCBI descriptions",
                   "input_sha256": PRIMARY_SHA256[genept_archive.name], "missing": []},
        "depmap": {"covered": 96, "release": "DepMap 22Q4 Public Chronos",
                   "excluded": excluded, "model_ids": profiles.index.tolist(),
                   "sources": depmap_sources,
                   "missing": [g for g, ok in zip(targets, depmap_present) if not ok]},
    }


def verify_conditions(data, splits):
    conditions, genes = data["conditions"].tolist(), data["genes"].tolist()
    pairs = {c for c in conditions if "+" in c}
    singles_and_control = set(conditions) - pairs
    assert data["means"].shape == (225, 19264)
    assert len(set(conditions)) == 225 and len(set(genes)) == 19264
    assert data["counts"].sum() == 84143 and len(singles_and_control) == 101
    assert len(pairs) == 124 and all(c.split("+") == sorted(c.split("+")) for c in pairs)
    targets = sorted({g for c in pairs for g in c.split("+")} | (singles_and_control - {"ctrl"}))
    assert len(targets) == 100 and set(targets).issubset(singles_and_control)
    np.testing.assert_array_equal(
        data["top1000"], np.argsort(-data["means"][conditions.index("ctrl")], kind="stable")[:1000]
    )
    assert tuple(s["seed"] for s in splits) == SPLITS
    for s in splits:
        tr, va, te = (set(s[k]) for k in ("train", "validation", "test"))
        assert (len(tr), len(va), len(te)) == (163, 31, 31)
        assert not (tr & va or tr & te or va & te)
        assert (tr | va | te) == set(conditions) and singles_and_control <= tr
    assert len(set().union(*(s["test"] for s in splits))) == 98
    return conditions, targets


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    profiles_file = PROCESSED / "condition_profiles.npz"
    splits_file = PROCESSED / "splits.json"
    de_file = PROCESSED / "top20_de_scoring_only.npy"
    arrays = ["conditions", "genes", "means", "counts", "half_means", "half_counts", "top1000"]
    with np.load(profiles_file, allow_pickle=False) as archive:
        data = {key: archive[key] for key in arrays}
    splits = json.loads(splits_file.read_text())
    conditions, targets = verify_conditions(data, splits)
    with np.load(ROOT / "gpu/results/bounded_3h/evaluation_context.npz", allow_pickle=False) as interim:
        for key in ("means", "genes", "conditions", "counts", "top1000"):
            np.testing.assert_array_equal(data[key], interim[key], err_msg=key)
    assert np.isfinite(data["means"]).all() and np.isfinite(data["half_means"]).all()
    np.testing.assert_array_equal(data["half_counts"].sum(axis=0), data["counts"])
    np.testing.assert_allclose(
        (data["half_means"] * data["half_counts"][:, :, None]).sum(axis=0) / data["counts"][:, None],
        data["means"], atol=2e-6, rtol=1e-6
    )
    de = np.load(de_file, allow_pickle=False)
    assert de.shape == (225, 20) and np.all((de >= 0) & (de < len(data["genes"])))
    single_rows = [i for i, c in enumerate(conditions) if "+" not in c]
    print("Building the shared graph using 100 single-perturbation profiles and control.", flush=True)
    with threadpool_limits(limits=4):
        ce, cw = coexpression(data["means"][single_rows])
    go_file = RAW / "gene2go_all.pkl"
    assert sha256(go_file) == PRIMARY_SHA256[go_file.name]
    with go_file.open("rb") as stream:
        ge, gw = target_go(targets, pickle.load(stream))
    priors, info = read_priors(targets)
    tmp = output / "prepared.tmp.npz"
    np.savez_compressed(tmp, **data, top20=de, targets=np.array(targets),
                        ce=ce, cw=cw, ge=ge, gw=gw, **priors)
    artifact = output / "prepared.npz"
    tmp.replace(artifact)
    atomic_json(splits, output / "splits.json")
    atomic_json({
        "prepared_sha256": sha256(artifact),
        "source_files": {p.name: sha256(p) for p in (profiles_file, splits_file, de_file, go_file)},
        "upstream_sources": json.loads((INTERIM / "results/source_manifest.json").read_text()),
        "graph": {"coexpression_edges": len(cw), "go_edges": len(gw), "used_conditions":
                  [conditions[i] for i in single_rows], "GO": "top20 Jaccard > 0.1, 100 target genes",
                  "coexpression": "top20 absolute Pearson > 0.4 on single and control means"},
        "priors": info,
    }, output / "manifest.json")
    print(f"Verified and prepared the data at {artifact}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE)
    prepare(parser.parse_args().output)


if __name__ == "__main__":
    main()
