# Multimodal activity recognition with WEAR

**Yaniv Milshtein · Afeka College of Engineering · 3rd WEAR Dataset Challenge at HASCA 2026**

Can one second of movement distinguish a push-up from a transition between exercises? The answer depends partly on where the sensor sits. A wrist and a lower leg can record very different signals during the same movement. This project combines acceleration, sensor location and visual context from a first-person camera to classify activity in people the model has never seen.

The [2026 challenge](https://mariusbock.github.io/wear/challenge.html) supplies a single sensor window and precomputed VideoMAEv2 features for each test example. The classifier chooses among **18 exercises and a background class** called `null`. Background accounts for 39.74% of cleaned training rows. The competition metric, macro-F1, gives each class equal weight.

## Results

| Evidence | Macro-F1 | Interpretation |
| --- | ---: | --- |
| Final training run, before calibration | 0.65263 | Predictions pooled across five held-out groups |
| Final training run, after calibration | **0.66144** | Same predictions with a fixed background multiplier of 0.55 |
| Kaggle submission | **0.65011** | Leaderboard snapshot preserved in the project report |

These are historical scores. The first two come from saved [notebook 06](notebooks/06-final-training-and-submission.ipynb) outputs. The Kaggle screenshot records a submission score at the time of the project. It does not establish final private ranking or workshop placement. The [results ledger](docs/results.md) separates model selection, final training and the report's earlier numbers.

![Pooled macro-F1 by model and individual fold scores for E7, E10 and E15](results/figures/validation.png)

The combined classifier improved on E7, the strongest component in the final run. Scaling the background probability then added **0.00881** macro-F1 and reduced the share of predictions assigned to background from 48.33% to 41.34%. Performance varied by participant group. For example, E7 ranged from 0.5964 to 0.6864 across folds.

## From recordings to predictions

Training covers 24 sessions from 22 participants. The test set contains 12,234 examples from four different participants. The project uses only the supplied visual features, so no video encoder training is required.

1. **Align the signals.** Split each recording into non-overlapping 50-sample windows at 50 Hz. Use the label at offset 25, mapping a missing label to `null`. Of the 30 video positions in that second, retain positions 8 through 22. Their 16-frame context stays inside the window.
2. **Expand by sensor.** Create one example per arm or leg and keep a shared index into the corresponding video window. Drop 1,028 sensor windows containing NaNs. This leaves 276,276 examples referencing 69,326 video windows.
3. **Hold out people.** Rebuild five `GroupKFold` splits by subject after filtering. Fit feature normalization and class weights only on each fold's training rows. The original pre-filter split differs on 91,500 rows.
4. **Fuse the inputs.** Encode motion, video and location separately. The extended model adds 47 signal features. Concatenate the representations and predict a 19-class softmax.

```mermaid
flowchart LR
    A["Acceleration · 50 × 3"] --> B["Parallel Conv1D · 3, 5, 9"]
    B --> C["Residual blocks · 96, 128"]
    C --> D["Pooling + dense · 64"]
    V["VideoMAEv2 · 768 × 15"] --> W["Temporal mean + dense · 64"]
    S["Sensor location"] --> T["Embedding · 4"]
    A -. E10 and E15 .-> F["47 signal features → 32"]
    D --> M["Concatenate"]
    W --> M
    T --> M
    F --> M
    M --> H["Dense + dropout"]
    H --> P["19 probabilities"]
```

### Model families

| ID | Design | Pooled macro-F1 in notebook 06 |
| --- | --- | ---: |
| E5 | Multi-scale residual CNN with video and sensor branches | 0.61657 |
| E6 | E5 with balanced class weights | 0.60690 |
| E7 | Equal probability average of E5 and E6 | 0.64459 |
| E10 | E5 with an engineered-feature branch | 0.62270 |
| E15 | E10 with training-only augmentation of raw acceleration | 0.63489 |

The [47 features](wear/features.py) describe axis statistics, acceleration magnitude, energy, first differences, axis correlations and frequency content. E15 independently applies amplitude scaling, Gaussian noise and shifts of up to two samples with replicated edges, each with probability 0.5. The engineered features always come from the original window.

The [Keras networks](wear/models.py) use Adam with an initial learning rate of 0.001, sparse categorical cross-entropy, batches of 256 and at most 20 epochs. Validation loss controls learning-rate reduction and early stopping. The initial seed is 42. At inference, average predictions across folds within each family, then compute

```text
P = 0.56 × E7 + 0.24 × E10 + 0.20 × E15
P[null] = 0.55 × P[null]
P = P / sum(P)
```

The predicted label is the largest entry. The last conversion maps internal class names to Kaggle's numeric IDs, which use a different order.

## Run locally

Use Python 3.12 and start in the repository root. These commands target Windows PowerShell.

```powershell
python -m venv .venv-wear
.\.venv-wear\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/plot_results.py
```

On Linux or macOS, activate with `source .venv-wear/bin/activate`. The tests use synthetic windows and CPU forward passes. The plot reads [aggregate scores](results/scores.json). Neither command downloads data or fits models.

### Reproduce the pipeline

1. Follow the [data guide](data/README.md) to obtain the challenge release and set paths.
2. Run `python -m wear.preprocess` to generate the four training artifacts without training the baseline. This step loads large arrays into memory. Use a new destination for each export.
3. Start `python -m jupyter lab`. Open **06** and run its cells in order for full training, validation and inference. This trains four networks per fold and is computationally expensive. Use a fresh output directory because some cells reuse predictions from previous runs.
4. Run `python -m wear.evaluate` to independently rebuild the blend from saved out-of-fold probabilities, check row alignment and print pooled macro-F1. The numeric prediction file is `artifacts/wear_final/submission.csv`.

The [execution guide](docs/workflow.md) covers Kaggle, custom paths, notebook order and the distinction between historical experiments and the final run.

## Repository map

| Path | Purpose |
| --- | --- |
| [notebooks/](notebooks/) | Six experimental notebooks with portable paths and cleared outputs |
| [wear/](wear/) | Alignment, preprocessing, feature extraction, model builders and evaluation |
| [tests/](tests/) | Synthetic pipeline, inference and source-parity checks |
| [scripts/](scripts/) | Rebuild the validation figure |
| [results/](results/) | Aggregate run metrics and chart |
| [docs/](docs/) | Run order and evidence for the reported scores |
| [data/](data/) | Acquisition instructions. Raw data and generated artifacts stay local |

## Limitations

Many windows come from the same people. Five validation groups give a limited view of transfer to new subjects. Model and ensemble choices also used these folds, so the pooled score is a development estimate. Temporal mean pooling discards the order of the visual features. Training on different hardware or with different library builds can change the result. The original prediction arrays and checkpoints are unavailable here, so the historical scores cannot be recomputed from this checkout alone.

## Credits and references

Yaniv Milshtein developed the experiments as a deep-learning course project at Afeka College of Engineering. Course instructor Michael Sidorov provided academic guidance. The organizers supplied the task, recordings and visual features.

- Marius Bock, Hilde Kuehne, Kristof Van Laerhoven and Michael Moeller. [WEAR — An Outdoor Sports Dataset for Wearable and Egocentric Activity Recognition](https://mariusbock.github.io/wear/), IMWUT 2024, DOI `10.1145/3699776`.
- Marius Bock. [3rd WEAR Dataset Challenge at HASCA 2026](https://www.kaggle.com/competitions/3rd-wear-dataset-challenge-hasca-2026/overview). See the [competition rules](https://www.kaggle.com/competitions/3rd-wear-dataset-challenge-hasca-2026/rules) before sharing competition materials.
