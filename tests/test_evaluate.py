import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate.evaluate import (
    calculate_mae,
    calculate_mae_time,
    frequency_band_similarity,
    matrix_cosine_similarity,
)


class EvaluationTests(unittest.TestCase):
    def test_logits_are_linear_and_symmetric(self):
        a, b = np.array([[4.0, 0.0]]), np.array([[3.0, 0.0]])
        self.assertAlmostEqual(matrix_cosine_similarity(a, b), 1.0)
        self.assertAlmostEqual(matrix_cosine_similarity(b, a), 1.0)
        self.assertAlmostEqual(matrix_cosine_similarity(a, -b), -1.0)
        self.assertAlmostEqual(matrix_cosine_similarity(a * 1e-200, b * 1e200), 1.0)

    def test_phase_mode(self):
        a = np.array([[np.pi - 0.01]])
        b = np.array([[-np.pi + 0.01]])
        self.assertAlmostEqual(matrix_cosine_similarity(a, b, phase=True), np.cos(0.02))
        self.assertAlmostEqual(matrix_cosine_similarity(a, a + 2 * np.pi, phase=True), 1.0)

    def test_cosine_rejects_invalid_inputs(self):
        valid = np.ones((1, 2))
        for invalid in (np.zeros((1, 2)), np.ones((2, 2)), np.ones(2),
                        np.array([[np.nan, 1.0]]), np.empty((0, 2)), np.array([["a", "b"]])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                matrix_cosine_similarity(valid, invalid)

    def test_mae_normalization_and_alignment(self):
        a, b = np.zeros((2, 3)), np.full((2, 3), 2.0)
        self.assertEqual(calculate_mae(a, b), 2.0)
        self.assertEqual(calculate_mae_time(a, b), 2.0)
        self.assertEqual(calculate_mae_time(a, b, "legacy"), 1.0)
        with self.assertRaises(ValueError):
            calculate_mae(a, b[:1])
        with self.assertRaises(ValueError):
            calculate_mae(a, b[:, :1], allow_truncation=True)
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(calculate_mae(a, b[:1], allow_truncation=True), 2.0)
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(calculate_mae_time(a, b[:1], "legacy"), 2.0)

    def test_frequency_bands(self):
        a = np.ones((2, 257))
        self.assertAlmostEqual(frequency_band_similarity(a, a), 1.0)
        self.assertAlmostEqual(frequency_band_similarity(a, -a), -1.0)
        with self.assertRaises(ValueError):
            frequency_band_similarity(a, a[:, :128])

    def test_sparse_and_silent_frequency_bands(self):
        a = np.zeros((2, 257))
        a[:, 1] = 1
        silent = np.zeros_like(a)
        self.assertAlmostEqual(frequency_band_similarity(a, a), 1.0)
        self.assertAlmostEqual(frequency_band_similarity(a, -a), -1.0)
        self.assertEqual(frequency_band_similarity(a, silent), 0.0)
        self.assertEqual(frequency_band_similarity(silent, a), 0.0)
        with self.assertRaises(ValueError):
            frequency_band_similarity(silent, silent)

    def test_evaluation_cli(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            gt, pred = Path(tmp) / "gt", Path(tmp) / "pred"
            gt.mkdir()
            pred.mkdir()
            for path, number in ((gt, 4.0), (pred, 3.0)):
                np.save(path / "sample_feature.npy", np.full((2, 2, 3), number))
                for suffix in ("dis", "azi"):
                    np.save(path / f"sample_{suffix}.npy", np.array([[number, 0.0]]))
            command = [
                sys.executable, str(root / "evaluate/evaluate.py"),
                "--gt-dir", str(gt), "--pred-dir", str(pred),
            ]
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertIn("IPD mae(x100): 100.0", result.stdout)
            self.assertIn("ILD mae(x100): 100.0", result.stdout)
            self.assertIn("dis Cosine Similarity: 1.0000", result.stdout)
            self.assertIn("azi Cosine Similarity: 1.0000", result.stdout)
            np.save(pred / "sample_feature.npy", np.full((2, 1, 3), 4.0))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("MAE frame counts differ", result.stderr)
            result = subprocess.run(command + ["--allow-truncation"], check=True, capture_output=True, text=True)
            self.assertIn("IPD mae(x100): 0.0", result.stdout)
            self.assertIn("MAE uses 1 aligned frames out of 2 reference", result.stderr)


if __name__ == "__main__":
    unittest.main()
