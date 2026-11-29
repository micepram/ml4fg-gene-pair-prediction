"""Verify completed five-epoch fits and summarize matched held-out pairs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import atomic_json
from .run_final import EPOCHS, find_fit, jobs, read


def verify_fit(folder, expected, means, index, top):
    result = read(folder / 'result.json')
    history = pd.read_csv(folder / 'history.csv')
    best = history.loc[history.validation_mse.idxmin()]
    if (history.epoch.tolist() != list(range(1, EPOCHS + 1)) or history.partial_epoch.any()
            or not np.isfinite(history.validation_mse).all() or best.epoch != result['best_epoch']):
        raise ValueError(f'Invalid validation checkpoint selection: {folder.name}')
    np.testing.assert_allclose(best.validation_mse, result['validation_mse'], rtol=1e-9)
    with np.load(folder / 'predictions.npz', allow_pickle=False) as saved:
        names, predictions = saved['conditions'].tolist(), saved['predictions']
    if (names != expected or predictions.shape != (len(expected), means.shape[1])
            or not np.isfinite(predictions).all()):
        raise ValueError(f'Invalid test predictions: {folder.name}')
    stored = pd.read_csv(folder / 'pair_metrics.csv')
    primary = stored.loc[stored.subset.eq('top1000')].set_index('condition', verify_integrity=True)
    if set(primary.index) != set(expected):
        raise ValueError(f'Unexpected test pair coverage: {folder.name}')
    first, second = zip(*(pair.split('+') for pair in names))
    additive = means[[index[a] for a in first]] + means[[index[b] for b in second]] - means[index['ctrl']]
    truth = means[[index[pair] for pair in names]][:, top].astype('float64')
    mse = np.mean((predictions[:, top] - truth) ** 2, axis=1)
    baseline = np.mean((additive[:, top] - truth) ** 2, axis=1)
    primary = primary.loc[names, ['mse', 'additive_mse', 'paired_improvement']]
    np.testing.assert_allclose(primary.to_numpy(), np.column_stack((mse, baseline, baseline - mse)),
                               rtol=2e-6, atol=2e-9)
    np.testing.assert_allclose(mse.mean(), result['test_mse'], rtol=2e-6)
    return primary.reset_index()


def summarize(output, cache, seed17_only=False):
    manifest = read(output / 'protocol.json')
    scope = output / 'execution_scope.json'
    seed17_only = seed17_only or (scope.is_file() and read(scope)['seed17_only'])
    planned = jobs(seed17_only)
    splits = {s['seed']: s['test'] for s in read(cache / 'splits.json')}
    with np.load(cache / 'profiles.npz', allow_pickle=False) as profiles:
        means, top = profiles['means'], profiles['top1000']
        index = {name: i for i, name in enumerate(profiles['conditions'].tolist())}
    fits, metrics = [], []
    for job in planned:
        split, seed, prior, aggregation = job
        folder = find_fit(output, manifest, job)
        if folder is None:
            continue
        frame = verify_fit(folder, splits[split], means, index, top)
        method = f'{prior}_{aggregation}'
        fits.append(dict(split=split, seed=seed, method=method, folder=folder.name,
                         source='interim' if folder.name.startswith('bounded_') else 'colab_final'))
        metrics.append(frame.assign(split=split, seed=seed, method=method))
    counts = pd.DataFrame(fits).groupby(['split', 'seed']).size() if fits else pd.Series(dtype=int)
    matched = set(counts[counts.eq(2)].index)
    atomic_json(dict(completed=len(fits), planned=len(planned),
                     matched=[list(pair) for pair in sorted(matched)], fits=fits), output / 'final_coverage.json')
    if not matched:
        print('No completed matched blocks yet.', flush=True)
        return
    rows = pd.concat(metrics, ignore_index=True)
    rows = rows[rows.set_index(['split', 'seed']).index.isin(matched)]
    rows.to_csv(output / 'final_pair_metrics.csv', index=False)
    scores = ['mse', 'additive_mse', 'paired_improvement']
    summary = []
    rng = np.random.default_rng(104729)
    for label, subset in [('all_matched', rows), ('without_split_101', rows[rows.split.ne(101)])]:
        seed_means = subset.groupby(['method', 'split', 'condition'], as_index=False)[scores].mean()
        if label == 'all_matched':
            seed_means.groupby(['method', 'split'], as_index=False)[scores].mean().to_csv(
                output / 'final_split_summary.csv', index=False)
        pairs = seed_means.groupby(['method', 'condition'], as_index=False)[scores].mean()
        for method, group in pairs.groupby('method'):
            differences = group.paired_improvement.to_numpy()
            boot = differences[rng.integers(len(differences), size=(10000, len(differences)))].mean(axis=1)
            low, high = np.quantile(boot, [.025, .975])
            summary.append(dict(cohort=label, method=method, pairs=len(group), mse=group.mse.mean(),
                                additive_mse=group.additive_mse.mean(), improvement=differences.mean(),
                                ci_low=low, ci_high=high, fraction_better=np.mean(differences > 0)))
    summary = pd.DataFrame(summary)
    summary.to_csv(output / 'final_summary.csv', index=False)
    print(f'{len(fits)}/{len(planned)} fits verified, {len(matched)} matched split/seed blocks:', flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--seed17-only', action='store_true')
    args = parser.parse_args()
    summarize(args.output, args.cache, args.seed17_only)
