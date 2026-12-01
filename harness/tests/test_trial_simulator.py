"""Tests for the real-data local trial simulator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import simulate_trial


class _DataModule:
    calls = []

    @classmethod
    def read_dataset(cls, path, task, classes, expected_paths):
        cls.calls.append((Path(path), task, classes, expected_paths))
        import numpy as np

        return {
            "x": np.asarray([[0.0], [1.0]], dtype=np.float64),
            "y": np.asarray([4.0, 5.0], dtype=np.float64),
            "paths": ["feature"],
            "sha256": "sha256:test",
        }


class _Model:
    meta = {"task": "regression", "paths": ["feature"], "classes": []}

    def predict(self, values):
        import numpy as np

        return np.asarray([3.0, 5.0], dtype=np.float64)


class RealMetricEvaluationTests(unittest.TestCase):
    def test_a_macro_f1_always_uses_all_checkpoint_classes(self):
        import numpy as np

        expected = np.asarray([0, 1], dtype=np.int64)
        prediction = np.asarray(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
        )
        result = simulate_trial._classification_metrics(
            ["class-a", "class-b", "class-c"], expected, prediction
        )
        self.assertEqual(result["macro_f1_denominator"], 3)
        self.assertAlmostEqual(result["per_class_f1"]["class-c"], 0.0)
        self.assertAlmostEqual(result["macro_f1"], 2.0 / 3.0)

    def test_classification_metrics_reject_unknown_class_ids(self):
        import numpy as np

        with self.assertRaises(simulate_trial.SimulationError):
            simulate_trial._classification_metrics(
                ["only-class"],
                np.asarray([1], dtype=np.int64),
                np.asarray([[1.0]], dtype=np.float64),
            )

    def test_evaluation_uses_checkpoint_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.npz"
            checkpoint.write_bytes(b"checkpoint")
            validation = root / "validation.jsonl"
            validation.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "a", "inputs": {"f": 0}, "answer": 4.0}),
                        json.dumps({"id": "b", "inputs": {"f": 1}, "answer": 5.0}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            _DataModule.calls = []
            runtime = (
                object(),
                _DataModule,
                _Model(),
                None,
                None,
            )
            with mock.patch.object(
                simulate_trial.cs, "_cached_model_runtime", return_value=runtime
            ):
                result = simulate_trial.evaluate_checkpoint(
                    "B", checkpoint, root, validation
                )

        self.assertEqual(result["rows"], 2)
        self.assertAlmostEqual(result["mae"], 0.5)
        self.assertAlmostEqual(result["rmse"], 0.5**0.5)
        self.assertEqual(result["validation_sha256"], "sha256:test")
        self.assertEqual(set(result["stage_proxy"]), {"all_public_rows"})
        self.assertEqual(_DataModule.calls[0][0], validation)
        self.assertEqual(_DataModule.calls[0][1], "regression")

    def test_stage_proxy_comparison_flags_a_regressing_source_group(self):
        baseline = {
            "Bearing1_4": {"rows": 10, "rmse": 100.0},
            "Bearing2_4": {"rows": 10, "rmse": 100.0},
        }
        selected = {
            "Bearing1_4": {"rows": 10, "rmse": 90.0},
            "Bearing2_4": {"rows": 10, "rmse": 110.0},
        }
        comparison = simulate_trial._compare_stage_proxies(
            "B", baseline, selected
        )
        self.assertEqual(comparison["negative_stage_count"], 1)
        self.assertEqual(comparison["worst_stage"], "Bearing2_4")
        self.assertAlmostEqual(
            comparison["mean_relative_improvement_proxy"], 0.0
        )
        self.assertFalse(comparison["official_gain_available"])


if __name__ == "__main__":
    unittest.main()
