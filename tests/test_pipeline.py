"""Synthetic checks only. No competition files or model fitting required."""

import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from wear import features, models, windows
from wear.evaluate import combine, evaluate
from wear.preprocess import export, subject_folds


class PipelineTests(unittest.TestCase):
    def test_video_context_and_tail(self):
        video = np.repeat(np.arange(60)[:, None], 768, axis=1)
        aligned = windows.extract_video_window(video, 50)
        self.assertEqual(aligned.shape, (768, 15))
        np.testing.assert_array_equal(aligned[0], np.arange(38, 53))
        self.assertIsNone(windows.extract_video_window(video[:52], 50))

    def test_preprocessing_and_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            imu_dir = data / "train" / "inertial_feat"
            video_dir = data / "train" / "videomae_feat"
            imu_dir.mkdir(parents=True)
            video_dir.mkdir()
            for subject in range(19):
                frame = pd.DataFrame({
                    name: np.ones(50) for cols in windows.SENSOR_COLUMNS.values() for name in cols
                })
                frame["sbj_id"] = subject
                frame["label"] = "off_center"
                frame.loc[25, "label"] = None if subject == 0 else f"class_{subject}"
                if subject == 0:
                    frame.loc[3, "right_arm_acc_x"] = np.nan
                frame.to_csv(imu_dir / f"s{subject}.csv", index=False)
                np.save(video_dir / f"s{subject}.npy", np.zeros((30, 768), np.float32))

            train = data / "prepared"
            export(data, train)
            with self.assertRaises(FileExistsError):
                export(data, train)
            meta = pd.read_parquet(train / "train_meta_clean.parquet")
            self.assertEqual(len(meta), 75)
            self.assertEqual((meta.label == "null").sum(), 3)
            self.assertEqual(meta.video_idx.nunique(), 19)
            self.assertNotIn("off_center", set(meta.label))
            folds = subject_folds(meta)
            for k in range(5):
                held = set(meta.sbj_id[folds == k])
                self.assertTrue(held.isdisjoint(meta.sbj_id[folds != k]))
                np.save(data / f"fold{k}_val_idx.npy", np.flatnonzero(folds == k))

            rng = np.random.default_rng(4)
            arrays = []
            for model in ("e5", "e6", "e10", "e15"):
                p = rng.dirichlet(np.ones(19), size=len(meta)).astype(np.float32)
                np.save(data / f"{model}_oof.npy", p)
                arrays.append(p)
            raw, cal = combine(*arrays, null_id=18)
            np.save(data / "champion_oof_precal.npy", raw)
            np.save(data / "champion_oof_calibrated.npy", cal)
            evaluate(train, data)
            np.save(data / "fold0_val_idx.npy", np.array([-1]))
            with self.assertRaises(AssertionError):
                evaluate(train, data)

    def test_features_and_augmentation(self):
        x = np.random.default_rng(7).normal(size=(8, 50, 3)).astype(np.float32)
        x[0] = 0
        original = x.copy()
        values = features.extract_imu_features(x)
        self.assertEqual(values.shape, (8, 47))
        self.assertTrue(np.isfinite(values).all())
        result = features.augment_imu_batch(x, np.random.default_rng(8))
        self.assertEqual(result.shape, x.shape)
        np.testing.assert_array_equal(x, original)

    def test_blend_and_null_column(self):
        a, b = np.array([[1., 0.]]), np.array([[0., 1.]])
        raw, adjusted = combine(a, b, b, a, null_id=1)
        np.testing.assert_allclose(raw, [[0.48, 0.52]])
        np.testing.assert_allclose(adjusted.sum(1), [1])
        self.assertEqual(adjusted.argmax(), 0)
        with self.assertRaises(ValueError):
            combine(a, b, a, b * 2, null_id=1)

    def test_forward_pass(self):
        for build in (models.build_e5_multiscale_model, models.build_e10_engineered_model):
            model = build()
            self.assertEqual(model.count_params(), 292515 if len(model.inputs) == 3 else 302019)
            inputs = [np.zeros((2, *x.shape[1:]), dtype=x.dtype) for x in model.inputs]
            result = model(inputs, training=False).numpy()
            self.assertEqual(result.shape, (2, 19))
            np.testing.assert_allclose(result.sum(1), 1, atol=1e-6)

    def test_extracted_functions_match_notebooks(self):
        root = Path(__file__).resolve().parents[1] / "notebooks"

        def definitions(text):
            return {node.name: ast.dump(node) for node in ast.parse(text).body
                    if isinstance(node, ast.FunctionDef)}

        for module, prefix in ((windows, "03"), (models, "06"), (features, "06")):
            notebook = json.loads(next(root.glob(prefix + "-*.ipynb")).read_bytes())
            expected = {}
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    expected.update(definitions("".join(cell["source"])))
            actual = definitions(Path(module.__file__).read_text(encoding="utf8"))
            self.assertTrue(actual)
            for name, body in actual.items():
                self.assertEqual(body, expected[name], name)
