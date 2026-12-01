import tempfile
import unittest
from pathlib import Path

import numpy as np

from baselines.a_drift_router import (
    MAX_ABS_BIAS,
    apply_router,
    fit_router,
    fit_router_bias,
    route_weights,
    validate_router,
)
from baselines.model import Model


CLASSES = ["Ethanol", "Ethylene", "Acetone"]


def training_router():
    rows = np.arange(96, dtype=np.float64)
    x = np.column_stack(
        (
            np.linspace(-3.0, 3.0, len(rows)),
            np.sin(rows / 7.0),
            np.cos(rows / 11.0),
            np.linspace(2.0, -1.0, len(rows)),
        )
    )
    return fit_router(x, rows.astype(np.int64), CLASSES), x


class DriftRouterTests(unittest.TestCase):
    def test_soft_route_weights_are_normalized(self):
        router, x = training_router()
        weights, confidence = route_weights(router, x)
        self.assertEqual(weights.shape, (len(x), 3))
        np.testing.assert_allclose(weights.sum(axis=1), 1.0)
        self.assertTrue(np.all(confidence >= 0.0))
        self.assertTrue(np.all(confidence <= 1.0))

    def test_low_confidence_rows_fall_back_to_inherited_probabilities(self):
        router, _ = training_router()
        router["enabled"] = True
        router["bias"] = [[0.5, -0.5, 0.0], [0.5, 0.0, -0.5], [-0.5, 0.5, 0.0]]
        validate_router(router, 4, CLASSES)
        far = np.full((1, 4), 1.0e9, dtype=np.float64)
        _, confidence = route_weights(router, far)
        self.assertEqual(float(confidence[0]), 0.0)
        inherited = np.asarray([[0.2, 0.3, 0.5]], dtype=np.float64)
        adjusted = apply_router(router, far, inherited)
        np.testing.assert_allclose(adjusted, inherited)

    def test_router_survives_checkpoint_round_trip(self):
        x = np.arange(16, dtype=np.float64).reshape(4, 4) / 10.0
        model = Model(
            "classification",
            [f"f{index}" for index in range(4)],
            CLASSES,
            x,
            np.asarray([0, 1, 2, 0], dtype=np.int64),
            hidden=8,
        )
        router, _ = training_router()
        router["enabled"] = True
        router["bias"] = [[0.1, -0.1, 0.0], [0.0, 0.1, -0.1], [-0.1, 0.0, 0.1]]
        model.meta["a_drift_router"] = router
        model.validate()
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoint.npz"
            model.save(checkpoint)
            loaded = Model.load(checkpoint)
            self.assertEqual(loaded.meta["a_drift_router"], router)
            probe = np.arange(8, dtype=np.float64).reshape(2, 4) / 7.0
            np.testing.assert_allclose(loaded.predict(probe), model.predict(probe))

    def test_illegal_route_bias_is_rejected(self):
        router, _ = training_router()
        router["enabled"] = True
        router["bias"][0][0] = MAX_ABS_BIAS + 0.01
        with self.assertRaisesRegex(ValueError, "bias is invalid"):
            validate_router(router, 4, CLASSES)

    def test_bias_selection_reports_held_out_folds(self):
        router, x = training_router()
        expected = np.arange(len(x), dtype=np.int64) % len(CLASSES)
        base = np.full((len(x), len(CLASSES)), 0.05, dtype=np.float64)
        base[np.arange(len(x)), expected] = 0.9
        base /= base.sum(axis=1, keepdims=True)
        folds = np.arange(len(x), dtype=np.int64) % 4
        fitted = fit_router_bias(
            router, x, base, expected, CLASSES, folds
        )
        self.assertEqual(
            fitted["selection_data"], "training-domain cross-fitted OOF only"
        )
        self.assertFalse(fitted["public_validation_used_for_fit_or_threshold"])
        records = fitted["crossfit_fold_records"]
        self.assertEqual([record["fold"] for record in records], [0, 1, 2, 3])
        self.assertTrue(all(record["fit_rows"] < len(x) for record in records))
        self.assertIn("crossfit_gain", fitted)


if __name__ == "__main__":
    unittest.main()
