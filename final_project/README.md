# Final project

This directory contains the final condition-mean experiment and the verified scores from the cell-level follow-up. The cell-level protocol completed two models at seed 17 across five pair splits. It reused the two matched interim fits for split 101.

## Run the final grid

Use Python 3.11, PyTorch 2.2.2, NumPy 1.26.4, PyTorch Geometric 2.5.3, pandas, SciPy, anndata, threadpoolctl, and Matplotlib. The repository's local `interim/requirements-lock.txt` records versions for the Mac used here. Check that the Python environment imports PyTorch Geometric before launching.

Extract the processed release so `prepared.npz`, `splits.json`, and `manifest.json` are in `final_project/cache/`. Alternatively, run the interim input download, preprocessing and verification with the pinned releases, then use `python -m final_project.data` in an existing verified checkout with the archived GPU evaluation context.

```bash
python -m final_project.test_protocol
python -u -m final_project.train
python -u -m final_project.evaluate
python -m final_project.figures
python -m final_project.report_values
```

The trainer benchmarks the two prespecified configurations on training and validation pairs. It locks one schedule and checks source and input hashes whenever work resumes. Each fit saves an atomic epoch checkpoint. Rerun the same training command to recover a stopped job. A short-lived lock prevents a second trainer in the same run folder. Validation selects each checkpoint, and the evaluator waits for the complete grid before producing scores. Timing and test scoring are separate stages.

To inspect exactly what was run, read `protocol.json` under `final_project/runs/condition_means/` and the `fit.json` files alongside each model. Every fit saves its validation history, selected epoch, parameter count, checkpoint hash, and initial backbone hash.

## Recompute the report from the release

Extract `Norman_Processed_Inputs.zip` and all three `Norman_Final_Predictions_Part_*.zip` files into the repository root using the paths in each ZIP. Then run:

```bash
python -m final_project.evaluate --from-predictions
python -m final_project.figures
python -m final_project.report_values
cd final_project/report
tectonic -X compile Final_Report.tex
```

The first command recomputes condition-mean scores and calibration from predictions. The figure and LaTeX value commands validate the exported cell-level pair scores against the saved split and overall summaries. `cell_level/final_coverage.json` records the ten fits and their source. `cell_level/final_pair_metrics.csv` contains the primary 1,000-gene scores. The matched split comparison and sensitivity summary are in the same folder. The original cell-level training launcher and checkpoint rules are documented in [the GPU README](../gpu/README.md). Run the LaTeX compile step with the manuscript sources.

The [Drive data folder](https://drive.google.com/drive/folders/1zR__enKVUJd7L-3XbTk-2WYcP8rQDJct) contains the processed inputs and condition-mean predictions. The input archive includes `RELEASE_MANIFEST.json`. The three prediction archives each include a numbered manifest with the file list and SHA-256 checksums.

## Processed data

The main array archive contains the following aligned data:

| Name | Meaning |
|---|---|
| `conditions`, `genes`, `targets` | Stable ordered condition names, expression genes and perturbed targets |
| `means`, `counts` | Mean supplied expression and cell count for each condition |
| `half_means`, `half_counts` | Separate cell-half means and counts for within-screen repeatability |
| `top1000` | Gene indices ranked by mean control expression |
| `top20` | Condition-specific differential-expression indices, reserved for scoring |
| `ce`, `cw`, `ge`, `gw` | Coexpression and Gene Ontology graph endpoints and weights |
| `genept`, `depmap` | Frozen target features in target order with a final presence column |

The condition profiles derive from the [scFoundation processed Norman release](https://doi.org/10.6084/m9.figshare.24049200), listed as GPL 3.0+. Source preprocessing is in `interim/src/prepare_data.py` and final preparation in `final_project/data.py`. The [GenePT v2 release](https://doi.org/10.5281/zenodo.10833191) and [DepMap 22Q4 release](https://doi.org/10.6084/m9.figshare.21637199) are listed under CC BY 4.0. The manifest records feature transformations, source hashes and the excluded DepMap models. The processed release excludes raw cell-level data. The prediction release contains condition means from fitted models plus the metadata needed for verification.
