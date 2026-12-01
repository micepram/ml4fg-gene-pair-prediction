"""Read and verify the exported cell-level results used in the report."""

import json

import numpy as np
import pandas as pd


def load_cell_level(folder):
    coverage = json.loads((folder / 'final_coverage.json').read_text())
    pairs = pd.read_csv(folder / 'final_pair_metrics.csv')
    splits = pd.read_csv(folder / 'final_split_summary.csv')
    summary = pd.read_csv(folder / 'final_summary.csv')
    methods = {'native_sum', 'depmap_attention'}
    keys = ['method', 'split', 'seed', 'condition']
    scores = ['mse', 'additive_mse', 'paired_improvement']
    expected_splits = {101, 202, 303, 404, 505}
    fit_keys = {(fit['method'], fit['split'], fit['seed']) for fit in coverage['fits']}
    expected_fits = {(method, split, 17) for method in methods for split in expected_splits}
    if (coverage['completed'] != 10 or coverage['planned'] != 10 or len(coverage['fits']) != 10
            or fit_keys != expected_fits or set(map(tuple, coverage['matched'])) != {(s, 17) for s in expected_splits}):
        raise ValueError('The cell-level release requires ten completed fits across five matched splits.')
    if (pairs.duplicated(keys).any() or set(pairs.groupby(keys[:3]).groups) != expected_fits
            or not pairs.groupby(keys[:3]).size().eq(31).all()):
        raise ValueError('Each completed fit must cover the same 31 test pairs in its split.')
    matched = pairs.pivot(index=['split', 'condition'], columns='method', values='additive_mse')
    if len(matched) != 155 or matched.isna().any().any():
        raise ValueError('Both models must score each of the 155 held-out pair appearances.')
    np.testing.assert_allclose(matched['native_sum'], matched['depmap_attention'])
    np.testing.assert_allclose(pairs.paired_improvement, pairs.additive_mse - pairs.mse, atol=1e-12)

    split_expected = pairs.groupby(['method', 'split'])[scores].mean().sort_index()
    split_saved = splits.set_index(['method', 'split'])[scores].sort_index()
    pd.testing.assert_frame_equal(split_saved, split_expected, atol=1e-12)
    for label, rows in [('all_matched', pairs), ('without_split_101', pairs[pairs.split.ne(101)])]:
        unique = rows.groupby(['method', 'condition'])[scores].mean()
        stored = summary[summary.cohort.eq(label)].set_index('method').rename(
            columns={'improvement': 'paired_improvement'})
        grouped = unique.groupby('method')
        pd.testing.assert_frame_equal(stored[scores], grouped[scores].mean(), atol=1e-12,
                                      check_index_type=False, check_like=True)
        np.testing.assert_array_equal(stored.pairs, grouped.size().reindex(stored.index))
        win_fraction = unique.paired_improvement.gt(0).groupby('method').mean()
        np.testing.assert_allclose(stored.fraction_better, win_fraction.reindex(stored.index))
    return coverage, summary, splits
