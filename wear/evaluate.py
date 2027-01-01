"""Replay notebook 06 scoring from the saved out-of-fold arrays."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .preprocess import subject_folds


def combine(e5, e6, e10, e15, null_id, alpha=0.55):
    """Blend probabilities, then scale the null column and renormalize."""
    if e5.ndim != 2 or not 0 <= null_id < e5.shape[1] or not 0 < alpha <= 1:
        raise ValueError("Invalid probability dimensions, null column or calibration factor")
    for probabilities in (e5, e6, e10, e15):
        if probabilities.shape != e5.shape or not np.isfinite(probabilities).all():
            raise ValueError("Expected finite matrices of identical shape")
        if (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
            raise ValueError("Each row must be a probability distribution")
    e7 = 0.5 * e5 + 0.5 * e6
    raw = 0.56 * e7 + 0.24 * e10 + 0.20 * e15
    calibrated = raw.copy()
    calibrated[:, null_id] *= alpha
    calibrated /= calibrated.sum(axis=1, keepdims=True)
    return raw, calibrated


def evaluate(train, final):
    meta = pd.read_parquet(train / "train_meta_clean.parquet")
    classes = np.load(train / "class_names.npy", allow_pickle=False)
    labels = meta["label_id"].to_numpy()
    if len(classes) != 19 or not np.array_equal(classes[labels], meta["label"]):
        raise ValueError("Class order differs from the training metadata")
    null_id, = np.flatnonzero(classes == "null")
    folds = subject_folds(meta)
    for fold in range(5):
        indices = np.load(final / f"fold{fold}_val_idx.npy")
        np.testing.assert_array_equal(indices, np.flatnonzero(folds == fold))

    arrays = [np.load(final / f"{name}_oof.npy", mmap_mode="r")
              for name in ("e5", "e6", "e10", "e15")]
    if arrays[0].shape != (len(meta), len(classes)):
        raise ValueError("OOF array shape differs from training metadata")
    raw, calibrated = combine(*arrays, null_id)
    for name, probabilities in (("precal", raw), ("calibrated", calibrated)):
        saved = np.load(final / f"champion_oof_{name}.npy", mmap_mode="r")
        np.testing.assert_allclose(probabilities, saved, atol=1e-6)
        score = f1_score(labels, probabilities.argmax(axis=1), average="macro")
        print(f"{name:>10} pooled OOF macro-F1 = {score:.6f}")


if __name__ == "__main__":
    root = Path(os.getenv("WEAR_OUTPUT_DIR", "artifacts"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=os.getenv("WEAR_TRAIN_DIR", root / "wear_preprocessed"))
    parser.add_argument("--final", type=Path, default=root / "wear_final")
    args = parser.parse_args()
    evaluate(args.train, args.final)
