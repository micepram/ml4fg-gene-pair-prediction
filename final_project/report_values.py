"""Generate LaTeX values from the verified condition-mean and cell-level tables."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .cell_level_results import load_cell_level
from .figures import METHODS, PROJECT


def interval(row):
    return fr'\mbox{{[{row.ci_low:.3g}, {row.ci_high:.3g}]}}'


def write_values(results, protocol, out, cell_level=PROJECT / 'cell_level'):
    scores = pd.read_csv(results / 'summary.csv').set_index(['subset', 'method'])
    primary = scores.loc['top1000']
    raw = primary.loc['depmap_attention']
    scaled = primary.loc['depmap_attention_shrunk']
    unadjusted = primary.loc[list(METHODS)[:6]]
    simple = primary.loc['training_pair_residual']
    weights = pd.read_csv(results / 'calibration.csv').weight
    repeats = pd.read_csv(results / 'repeatability.csv')
    contrasts = pd.read_csv(results / 'factor_contrasts.csv').set_index('contrast')
    genept = contrasts.loc['genept versus native with sum']
    coverage, cell_summary, _ = load_cell_level(cell_level)
    cell = cell_summary.set_index(['cohort', 'method'])
    native = cell.loc['all_matched', 'native_sum']
    depmap = cell.loc['all_matched', 'depmap_attention']
    without = cell.loc['without_split_101', 'native_sum']
    perturbed = scores.loc['top20_de']
    values = {
        'EpochCap': json.loads(protocol.read_text())['epochs'],
        'AdditiveError': f'{raw.additive_mse:.3g}',
        'MeanRawRange': f'{unadjusted.mse.min():.3g}--{unadjusted.mse.max():.3g}',
        'MeanRawDelta': f'{raw.delta:.3g}',
        'MeanRawInterval': interval(raw),
        'MeanRawWithout': f'{raw.delta_without_101:.3g}',
        'RawPairWins': f'{raw.fraction_improved:.0%}',
        'GenePTSumGain': f'{genept.delta:.3g}',
        'GenePTSumInterval': f'[{genept.low:.3g}, {genept.high:.3g}]',
        'CellFits': coverage['completed'],
        'CellNativeError': f'{native.mse:.3g}',
        'CellDepMapError': f'{depmap.mse:.3g}',
        'CellNativeDelta': f'{native.improvement:.3g}',
        'CellDepMapDelta': f'{depmap.improvement:.3g}',
        'CellNativeInterval': interval(native),
        'CellDepMapInterval': interval(depmap),
        'CellNativeWins': round(native.pairs * native.fraction_better),
        'CellDepMapWins': round(depmap.pairs * depmap.fraction_better),
        'CellPairsWithout': int(without.pairs),
        'ScaledError': f'{scaled.mse:.3g}',
        'ScaledGainPct': f'{scaled.relative_improvement_pct:.0f}%',
        'ScaledDelta': f'{scaled.delta:.3g}',
        'ScaledInterval': interval(scaled),
        'ScaledWithout': f'{scaled.delta_without_101:.3g}',
        'ScaledAllGainPct': f'{scores.loc[("all", "depmap_attention_shrunk"), "relative_improvement_pct"]:.1f}%',
        'TopAdditiveError': f'{perturbed.loc["additive", "mse"]:.3g}',
        'TopScaledError': f'{perturbed.loc["depmap_attention_shrunk", "mse"]:.3g}',
        'TopScaledInterval': interval(perturbed.loc['depmap_attention_shrunk']),
        'SimpleGainPct': f'{simple.relative_improvement_pct:.1f}%',
        'MedianWeight': f'{weights.median():.3g}',
        'WeightRange': f'{weights.min():.3g}--{weights.max():.3g}',
        'RawAlignment': f'{raw.residual_alignment:.3g}',
        'RawPenalty': f'{raw.correction_penalty:.3g}',
        'Repeatability': f'{repeats.half_residual_correlation.median():.3g}',
    }
    lines = []
    for key, value in values.items():
        content = str(value).replace('%', r'\%')
        lines.append(fr'\newcommand{{\{key}}}{{{content}}}')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=PROJECT / 'results')
    parser.add_argument('--protocol', type=Path, default=PROJECT / 'runs/condition_means/protocol.json')
    parser.add_argument('--cell-level', type=Path, default=PROJECT / 'cell_level')
    parser.add_argument('--out', type=Path, default=PROJECT / 'report/results.tex')
    args = parser.parse_args()
    write_values(args.results, args.protocol, args.out, args.cell_level)


if __name__ == '__main__':
    main()
