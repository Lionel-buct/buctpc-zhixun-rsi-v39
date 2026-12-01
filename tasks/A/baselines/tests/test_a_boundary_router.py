import tempfile
import unittest
from pathlib import Path

import numpy as np

from baselines.a_boundary_router import (
    apply_boundary_router,
    fit_boundary_router,
    validate_boundary_router,
)
from baselines.model import Model


CLASSES = [
    "Ethanol",
    "Ethylene",
    "Ammonia",
    "Acetaldehyde",
    "Acetone",
    "Toluene",
]


def training_rows():
    rng = np.random.default_rng(7)
    labels = np.tile(np.asarray([0, 1, 3], dtype=np.int64), 40)
    x = rng.normal(0.0, 0.05, size=(len(labels), 128))
    for label in (0, 1, 3):
        x[labels == label, :16] += (label - 1) * 2.0
    source = rng.permutation(len(labels)).astype(np.int64)
    return x, labels, source


class BoundaryRouterTests(unittest.TestCase):
    def test_router_is_fitted_from_training_chronology_only(self):
        x, labels, source = training_rows()
        router = fit_boundary_router(x, labels, source, CLASSES)
        validate_boundary_router(router, x.shape[1], CLASSES)
        self.assertFalse(router["enabled"])
        self.assertFalse(router["public_validation_used_for_fit_or_threshold"])
        self.assertEqual(
            [
                (rule["source_class_index"], rule["target_class_index"])
                for rule in router["rules"]
            ],
            [(0, 1), (0, 3)],
        )
        self.assertTrue(all(rule["oof_auc"] > 0.9 for rule in router["rules"]))

    def test_disabled_router_returns_inherited_probabilities(self):
        x, labels, source = training_rows()
        router = fit_boundary_router(x, labels, source, CLASSES)
        inherited = np.full((len(x), len(CLASSES)), 0.01, dtype=np.float64)
        inherited[:, 0] = 0.95
        inherited /= inherited.sum(axis=1, keepdims=True)
        adjusted = apply_boundary_router(router, x, inherited)
        np.testing.assert_allclose(adjusted, inherited)

    def test_enabled_router_moves_only_source_boundary_mass(self):
        x, labels, source = training_rows()
        router = fit_boundary_router(x, labels, source, CLASSES)
        router["enabled"] = True
        for rule in router["rules"]:
            rule["threshold"] = 0.0
        inherited = np.zeros((1, len(CLASSES)), dtype=np.float64)
        inherited[0, 0] = 0.8
        inherited[0, 2] = 0.1
        inherited[0, 4] = 0.1
        adjusted = apply_boundary_router(router, x[labels == 1][:1], inherited)
        self.assertAlmostEqual(float(adjusted[0, 2]), 0.1, places=12)
        self.assertAlmostEqual(float(adjusted[0, 4]), 0.1, places=12)
        self.assertAlmostEqual(float(adjusted.sum()), 1.0, places=12)

    def test_router_survives_checkpoint_round_trip(self):
        x, labels, source = training_rows()
        router = fit_boundary_router(x, labels, source, CLASSES)
        router["enabled"] = True
        model = Model(
            "classification",
            [f"f{index}" for index in range(x.shape[1])],
            CLASSES,
            x,
            labels,
            hidden=8,
        )
        model.meta["a_boundary_router"] = router
        model.validate()
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoint.npz"
            model.save(checkpoint)
            loaded = Model.load(checkpoint)
            self.assertEqual(loaded.meta["a_boundary_router"], router)
            np.testing.assert_allclose(
                loaded.predict(x[:8]), model.predict(x[:8])
            )


if __name__ == "__main__":
    unittest.main()
