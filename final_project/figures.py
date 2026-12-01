"""Generate the original diagram and the result figures for the final report."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from .cell_level_results import load_cell_level

PROJECT = Path(__file__).resolve().parent
METHODS = {
    "native_sum": "Native · sum",
    "native_attention": "Native · attention",
    "genept_sum": "GenePT · sum",
    "genept_attention": "GenePT · attention",
    "depmap_sum": "DepMap · sum",
    "depmap_attention": "DepMap · attention",
    "depmap_attention_shrunk": "DepMap · shrunk",
    "training_pair_residual": "Mean pair residual",
}
COLOR = "#126b70"
VIOLET = "#593987"
GRAY = "#637386"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.labelcolor": "#172434", "text.color": "#172434"})


def workflow(out):
    fig, ax = plt.subplots(figsize=(8.2, 2.5))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    boxes = [
        (.02, .695, .23, .23, "Singles and control", "A alone, B alone", "#eaf3f4", COLOR),
        (.02, .125, .23, .23, "Training pairs", "Assigned by condition", "#eeecf5", VIOLET),
        (.34, .695, .29, .23, "Add the measured effects", "Additive prediction", "#eaf3f4", COLOR),
        (.34, .125, .29, .26, "Train graph models", "Condition means or single cells", "#eeecf5", VIOLET),
        (.74, .405, .24, .23, "Held-out pair AB", "Score the same genes", "#f2f4f7", GRAY),
    ]
    for x, y, w, h, title, caption, fill, outline in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.014,rounding_size=0.018",
                                    linewidth=1.15, facecolor=fill, edgecolor=outline))
        ax.text(x+w/2, y+h*.67, title, ha="center", va="center", weight="bold", fontsize=9.7)
        ax.text(x+w/2, y+h*.28, caption, ha="center", va="center", fontsize=9)
    for x0, y0, x1, y1 in [(.267,.81,.324,.81), (.267,.24,.324,.24), (.647,.81,.724,.59),
                           (.647,.24,.724,.45), (.16,.68,.34,.37)]:
        ax.annotate("", xy=(x1,y1), xytext=(x0,y0),
                    arrowprops={"arrowstyle":"->", "color":GRAY, "lw":1.35})
    ax.text(.52, .52, "Five held-out pair splits", ha="center", va="center", fontsize=10)
    fig.savefig(out / "01_design.pdf", bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


def performance(results, out, cell_level):
    subset = pd.read_csv(results / "summary.csv").query('subset == "top1000"').set_index("method")
    splits = pd.read_csv(results / "split_summary.csv").query('subset == "top1000"')
    _, cell_summary, cell_splits = load_cell_level(cell_level)
    cell_summary = (cell_summary.query('cohort == "all_matched"').set_index('method')
                    .rename(columns={'improvement': 'delta'}))
    cell_splits = cell_splits.rename(columns={'paired_improvement': 'delta'})
    panels = [(subset, splits, list(METHODS)[:6], 'A  Condition-mean training'),
              (cell_summary, cell_splits, ['native_sum', 'depmap_attention'], 'B  Cell-level training')]
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.65), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [2.4, 1]})
    for ax, (results_frame, split_frame, methods, title) in zip(axes, panels):
        for i, method in enumerate(methods):
            row = results_frame.loc[method]
            color = VIOLET if method == 'depmap_attention' else COLOR
            split_values = split_frame[split_frame.method == method].sort_values('split').delta.to_numpy()
            ax.hlines(i, row.ci_low * 1000, row.ci_high * 1000, color=color, linewidth=2.2)
            ax.scatter(split_values * 1000, i + np.linspace(-.16, .16, len(split_values)),
                       color=GRAY, alpha=.72, s=17)
            ax.scatter(row.delta * 1000, i, color=color, s=34, marker='D', zorder=4)
        ax.axvline(0, color='#252930', linestyle='--', linewidth=1)
        ax.set(yticks=range(len(methods)), yticklabels=[METHODS[m] for m in methods],
               ylim=(len(methods) - .55, -.55))
        ax.set_title(title, loc='left', weight='bold', fontsize=11)
        ax.grid(axis='y', alpha=.12)
        ax.set_axisbelow(True)
    axes[-1].set(xlabel='Additive MSE − model MSE (×10³)', xlim=(-27, 3), xticks=[-25, -20, -15, -10, -5, 0])
    fig.savefig(out / "02_performance.pdf")
    plt.close(fig)


def diagnostics(results, out):
    s = pd.read_csv(results / "summary.csv").query('subset == "top1000"').set_index("method")
    splits = pd.read_csv(results / "split_summary.csv").query('subset == "top1000"')
    pairs = pd.read_csv(results / "unique_pairs.csv").query('subset == "top1000"')
    reps = pd.read_csv(results / "repeatability.csv")
    fig, axs = plt.subplots(1, 3, figsize=(8.2, 2.95), layout="constrained")
    variants = ["depmap_attention_shrunk", "training_pair_residual"]
    tags = ["Scaled model\ncorrection", "Mean training\nresidual"]
    for i, (method, label) in enumerate(zip(variants, tags)):
        r = s.loc[method]
        xs = splits[splits.method == method].sort_values('split').delta.to_numpy() * 1000
        axs[0].hlines(i, r.ci_low * 1000, r.ci_high * 1000, color=COLOR, linewidth=2)
        axs[0].scatter(xs, i + np.linspace(-.13, .13, len(xs)), color=GRAY, alpha=.72, s=13)
        axs[0].scatter(r.delta * 1000, i, color=COLOR, marker='D', zorder=4)
    axs[0].axvline(0, color="#222222", linestyle="--", linewidth=1)
    axs[0].set(yticks=range(len(tags)), yticklabels=tags, ylim=(-.55, len(tags) - .55),
               xlabel="Paired improvement (×10³)",
               title="A   Calibrating corrections")
    axs[0].invert_yaxis()
    r = pairs[pairs.method == "depmap_attention"]
    axs[1].scatter(r.correction_penalty * 1000, r.residual_alignment * 1000, s=12,
                   color=VIOLET, alpha=.62, edgecolors="none")
    span = max(axs[1].get_xlim()[1], axs[1].get_ylim()[1])
    axs[1].plot([0, span], [0, span], "--", lw=1, color=GRAY)
    axs[1].set(xlim=(0, span), ylim=(min(0, axs[1].get_ylim()[0]), span),
               xlabel="Correction penalty (×10³)", ylabel="Alignment term (×10³)",
               title="B   Error decomposition")
    axs[2].scatter(reps.residual_rms, reps.half_residual_correlation, s=12, color=COLOR,
                   alpha=.65, edgecolors="none")
    axs[2].axhline(reps.half_residual_correlation.median(), color=GRAY, linestyle="--", lw=1)
    axs[2].set(xlabel="Observed residual magnitude", ylabel="Cell-half correlation",
               title="C   Signal repeatability")
    fig.savefig(out / "03_diagnostics.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=PROJECT / "results")
    p.add_argument("--cell-level", type=Path, default=PROJECT / "cell_level")
    p.add_argument("--out", type=Path, default=PROJECT / "figures")
    p.add_argument("--workflow-only", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    workflow(args.out)
    if not args.workflow_only:
        performance(args.results, args.out, args.cell_level)
        diagnostics(args.results, args.out)


if __name__ == "__main__":
    main()
