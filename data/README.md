# Get the competition data

1. Sign in to [Kaggle](https://www.kaggle.com/competitions/3rd-wear-dataset-challenge-hasca-2026/overview). Read the [competition rules](https://www.kaggle.com/competitions/3rd-wear-dataset-challenge-hasca-2026/rules) and complete any required access steps yourself.
2. Download the 2026 competition files from the [Data tab](https://www.kaggle.com/competitions/3rd-wear-dataset-challenge-hasca-2026/data). Use the corrected test video features mentioned in the overview. The general WEAR archive has a different layout.
3. Extract the archive under `data/raw/` or point `WEAR_DATA_DIR` to the directory containing `train`, `test` and `sample_submission.csv`. Do not add an extra directory level.

```text
data/raw/
├── train/
│   ├── inertial_feat/       # 24 session CSVs
│   └── videomae_feat/       # 24 matching NPY files
├── test/
│   ├── test_inertial_data.npy
│   ├── test_videomae_data.npy
│   └── test_meta_data.csv
└── sample_submission.csv
```

Each training CSV needs a VideoMAE array with the same filename stem. Preserve the test row order. A session can be one of several for the same person. Use `sbj_id` as the grouping key.

## Usage and attribution

Marius Bock, Hilde Kuehne, Kristof Van Laerhoven and Michael Moeller provide [WEAR](https://mariusbock.github.io/wear/) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The challenge rules name the same data license. It requires attribution, a license link, an indication of changes, noncommercial use and share-alike terms for distributed adaptations.

The competition's code-sharing rules are separate. They address sharing via competition-associated Kaggle notebooks or discussions and OSI-approved terms for shared code. The dataset license does not establish a software license for this repository.

Keep downloads, prepared arrays, model weights, submissions and API credentials outside version control. Clear notebook outputs before staging edited notebooks. Tracked notebooks can retain data in their outputs even when the underlying files are ignored.
