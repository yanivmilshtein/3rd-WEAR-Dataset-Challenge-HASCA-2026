# Reading the results

The saved Kaggle exports contain results from separate training runs. The table preserves their provenance so a change in calibration is compared within the same run. Dates are UTC execution dates recorded in the exports.

| Source | Before calibration | After calibration | How to interpret it |
| --- | ---: | ---: | --- |
| [05 · Model selection](../notebooks/05-advanced-modeling-experiments.ipynb), Sep 25, 2026 | 0.661426 | 0.666885 | Pooled OOF predictions, with the multiplier selected on the other four folds for each held-out fold |
| [06 · Final retraining](../notebooks/06-final-training-and-submission.ipynb), Sep 27, 2026 | 0.652634 | 0.661445 | New predictions, fixed multiplier 0.55 throughout |
| Earlier reference in 06 and course report | 0.660531 | 0.665323 | Historical reference in the notebook introduction, rounded in the report. The corresponding arrays were unavailable |

OOF means out-of-fold. Compute the F1 score for each class from all held-out predictions and average the 19 values. Pooling counts before computing F1 generally gives a different result from averaging five fold scores.

The selection run chose multipliers 0.50, 0.55, 0.65, 0.55 and 0.60. Its final configuration recorded 0.55 for inference. The final run applies 0.55 to the background column and renormalizes each row. These experiments reused the same participants for model development. The leave-one-fold-out procedure isolates multiplier selection within 05, while architecture and blend selection still use the development folds.

### Which numbers appear on the front page?

- The [score file](../results/scores.json) contains the printed fold tables and pooled scores from original zero-based cells 45, 48, 54 and 55 of 06. Source cell IDs use the same indices, such as `source-055`. The original closing markdown listed 0.652963 and 0.662050. The saved execution output takes precedence.
- The course report includes a Kaggle screenshot showing **0.65011**. It also shows other users, so the screenshot stays out of Git. No final placement, private score or exact match between a particular CSV and this run is asserted.
- The setup-only export of 04 references earlier experiments. The available 03 output gives **0.5820** on fold 0 alone. Neither is a five-fold baseline for the table above.

### Rebuild the figure

Run `python scripts/plot_results.py` from the project root. This redraws the [validation figure](../results/figures/validation.png) from the recorded aggregate values. It does not recompute scores. To evaluate a new run from its saved probabilities, follow the [execution guide](workflow.md).
