# Execution guide

## Choose a route

For the final classifier, use `python -m wear.preprocess` followed by notebook 06. The command extracts the data-building path from notebook 03 and skips its exploratory baseline fits. Notebook 05 records how the model choices were made. Its outputs are unnecessary for 06, which contains the selected hyperparameters.

| Notebook | Role | Inputs and outputs |
| --- | --- | --- |
| [01 · Data exploration](../notebooks/01-data-exploration.ipynb) | Study transitions and background segments | Raw data → exploratory plots |
| [02 · EDA summary](../notebooks/02-eda-summary.ipynb) | Compare activities, sensor locations and sessions | Raw data → summary charts |
| [03 · Preprocessing and baseline](../notebooks/03-preprocessing-and-baseline.ipynb) | Inspect alignment and NaN failures, fit a baseline, export arrays | Raw data → `wear_preprocessed/` |
| [04 · Modeling setup](../notebooks/04-modeling-experiments.ipynb) | Plan, imports and input listing only | No model or downstream artifacts |
| [05 · Advanced experiments](../notebooks/05-advanced-modeling-experiments.ipynb) | Compare model variants, inspect errors and select ensemble settings | Prepared arrays and competition data → `notebook5_*/` |
| [06 · Training and submission](../notebooks/06-final-training-and-submission.ipynb) | Train E5, E6, E10 and E15, predict, calibrate and encode | Prepared arrays and competition data → `wear_final/` |

Use a fresh kernel per notebook. The first two are independent. In 03 the initial unfiltered fit can produce NaN losses. The later cells diagnose this and remove the affected sensor windows before the second fit. The two export cells write the same four filenames. The command-line version refuses to replace an existing export.

## Local paths and memory

Start JupyterLab at the repository root. The first code cell resolves paths when the kernel starts in the root or in `notebooks/`. For other layouts, set absolute paths before launch. Here is a PowerShell example with a separate directory for a new run.

```powershell
$env:WEAR_DATA_DIR = (Resolve-Path ./data/raw).Path
$env:WEAR_OUTPUT_DIR = Join-Path $PWD "artifacts/run-01"
$env:WEAR_TRAIN_DIR = Join-Path $env:WEAR_OUTPUT_DIR "wear_preprocessed"
python -m wear.preprocess
python -m jupyter lab
```

| Variable | Local default | Meaning |
| --- | --- | --- |
| `WEAR_DATA_DIR` | `data/raw` | Extracted competition root |
| `WEAR_OUTPUT_DIR` | `artifacts` | Writable parent of run directories |
| `WEAR_TRAIN_DIR` | `<output>/wear_preprocessed` | Prepared arrays for 05, 06 and scoring. The CLI also exports here |

Notebook 03 always writes to `<output>/wear_preprocessed`. Use the same setting when reading its files. The preprocessing code builds arrays in memory. The final float32 video array alone is about 3.2 GB in decimal units. Peak RAM is higher during stacking and conversion. Notebook 06 memory-maps the large input arrays and pools the video features.

## Kaggle

Attach the [competition data](../data/README.md) as an input. Kaggle kernels default to the competition mount and `/kaggle/working` for output. Run the repository copy of 03 and save its output privately. Attach that output to the kernel running 05 or 06. The setup cell looks for a single attached `wear_preprocessed/train_meta_clean.parquet`. Set `WEAR_TRAIN_DIR` explicitly if multiple exports are mounted.

The exports record Python 3.12.13. Notebook 06 printed TensorFlow 2.20.0, NumPy 2.0.2 and pandas 2.3.3 and detected two GPUs. Other direct dependency pins are local compatibility choices. The Kaggle image can differ from the Windows CPU environment. Select a suitable accelerator before a full training run. Seeds do not guarantee bitwise repeatability across devices.

## Check the handoff

| Prepared file | Expected content |
| --- | --- |
| `train_imu_clean.npy` | 276,276 × 50 × 3, float32 |
| `train_video.npy` | 69,326 × 768 × 15, float32 |
| `train_meta_clean.parquet` | 276,276 rows, including subject, sensor, label and video index |
| `class_names.npy` | 19 alphabetically ordered label names stored as Unicode |

The repository copies store class names without pickle. Regenerate older object-array exports using the current preprocessing command. Notebook 06 checks the exact dimensions, label mapping, sensor IDs, validation participants and separation from test subjects. Stop on a mismatch and check the release and preprocessing order.

Each validation row gets one prediction from a model that excluded its subject. After 06 finishes, run `python -m wear.evaluate` from the same shell. It checks each saved fold index, reconstructs the blend from the four component arrays and compares it with the two saved ensemble matrices. Only then does it report the pooled scores. Use `--train` and `--final` for downloaded artifact directories.

The intermediate `submission_labels.csv` contains names. The final `submission.csv` contains 12,234 rows with columns `id` and `target_feature`. Internal class 9 (`null`) maps to official ID 0. Preserve the IDs and their order. No step submits anything to Kaggle.

## Source preservation

The six source copies retain the original cell order after two introductory cells. Outputs, execution counters, platform metadata and embedded previews were removed to avoid distributing sample rows and predictions. Paths, string serialization, stale references and the intermediate CSV name were adjusted. Notebook 06's summary follows the saved run. Original files remain outside Git.

The [tests](../tests/test_pipeline.py) compare the syntax trees of extracted functions against their notebook definitions. This keeps the notebooks usable as standalone Kaggle experiments while exposing the same model and signal-processing functions for local use.
