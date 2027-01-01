"""Build notebook 03 artifacts without loading TensorFlow or fitting a baseline."""

import argparse
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder

from .windows import SENSOR_LOCATIONS, build_full_training_dataset


def subject_folds(meta):
    """Return validation membership in original row order."""
    folds = np.full(len(meta), -1, dtype=np.int8)
    groups = meta["sbj_id"].to_numpy()
    for fold, (_, held_out) in enumerate(GroupKFold(5).split(meta, groups=groups)):
        folds[held_out] = fold
    return folds


def prepare(data):
    imu_files = sorted((data / "train" / "inertial_feat").glob("*.csv"))
    if not imu_files:
        raise FileNotFoundError(f"No training CSVs under {data}. See data/README.md.")
    imu, video, meta = build_full_training_dataset(
        imu_files, data / "train" / "videomae_feat"
    )
    meta["label_id"] = LabelEncoder().fit_transform(meta["label"])
    sensor_ids = {name: idx for idx, name in enumerate(SENSOR_LOCATIONS)}
    meta["sensor_id"] = meta["sensor_location"].map(sensor_ids).astype(np.int8)

    # Notebook 03 stored this split before filtering. Notebook 06 reconstructs
    # the actual evaluation split from clean rows and verifies subject IDs.
    meta["fold"] = subject_folds(meta)
    valid = ~np.isnan(imu).any(axis=(1, 2))
    clean = meta.loc[valid].reset_index(drop=True)
    classes = np.sort(clean["label"].unique()).astype(str)
    if not np.array_equal(classes[clean["label_id"]], clean["label"]):
        raise ValueError("Filtering changed the class mapping")
    return imu[valid], video, clean, classes


def export(data, destination):
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory. Already exists: {destination}")
    imu, video, meta, classes = prepare(data)
    if len(classes) != 19 or not np.isfinite(video).all() or not np.isfinite(imu).all():
        raise ValueError("Expected 19 classes and finite training arrays")
    destination.mkdir(parents=True)
    np.save(destination / "train_imu_clean.npy", imu.astype(np.float32, copy=False))
    np.save(destination / "train_video.npy", video.astype(np.float32, copy=False))
    np.save(destination / "class_names.npy", classes, allow_pickle=False)
    meta.to_parquet(destination / "train_meta_clean.parquet", index=False)
    print(f"Saved {len(meta):,} sensor rows and {len(video):,} video windows to {destination}")
    print(f"Rows reassigned after cleaning: {(subject_folds(meta) != meta.fold).sum():,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=os.getenv("WEAR_DATA_DIR", "data/raw"))
    parser.add_argument("--output", type=Path, default=os.getenv(
        "WEAR_TRAIN_DIR", Path(os.getenv("WEAR_OUTPUT_DIR", "artifacts")) / "wear_preprocessed"
    ))
    args = parser.parse_args()
    export(args.data, args.output)
