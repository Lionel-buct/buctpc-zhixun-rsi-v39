"""Unit tests for the selective task-C output calibration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from baselines.tail_correction import apply_correction, load_correction


BASELINE_DIR = Path(__file__).resolve().parents[1]
CORRECTION = BASELINE_DIR / "correction.json"
LEGACY_CORRECTION = BASELINE_DIR / "q5_correction.json"


class TailCorrectionTest(unittest.TestCase):
    def test_selective_correction_is_bounded_and_banded(self) -> None:
        correction = load_correction(CORRECTION)

        self.assertAlmostEqual(
            apply_correction(15.0, {}, correction),
            19.961109139655595,
        )
        self.assertAlmostEqual(
            apply_correction(45.0, {}, correction),
            34.64746585141748,
        )
        self.assertAlmostEqual(
            apply_correction(75.0, {}, correction),
            61.96796752421084,
        )
        self.assertEqual(apply_correction(90.0, {}, correction), 90.0)
        self.assertEqual(apply_correction(300.0, {}, correction), 300.0)
        self.assertGreaterEqual(apply_correction(0.0, {}, correction), 0.0)
        with self.assertRaises(ValueError):
            apply_correction(float("nan"), {}, correction)

    def test_legacy_conditional_format_remains_loadable(self) -> None:
        correction = load_correction(LEGACY_CORRECTION)

        self.assertEqual(
            apply_correction(
                180.0,
                {"settings": [0.0, 0.0, 100.0]},
                correction,
            ),
            180.0,
        )
        self.assertAlmostEqual(
            apply_correction(
                180.0,
                {"settings": [0.0, 0.0, 99.8]},
                correction,
            ),
            191.25,
        )

    def test_invalid_selective_configuration_is_rejected(self) -> None:
        valid = json.loads(CORRECTION.read_text(encoding="utf-8"))
        cases = (
            {"corrections": [0.0] * 10},
            {"corrections": [15.0] + [0.0] * 10},
            {"cap": True},
            {"cap": 0.0},
            {"selected_checkpoint_sha256": "sha256:bad"},
            {"bin_edges": [0.0, 0.0, 1.0]},
        )
        for change in cases:
            with self.subTest(change=change):
                value = {**valid, **change}
                with tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary) / "correction.json"
                    path.write_text(json.dumps(value), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_correction(path)


if __name__ == "__main__":
    unittest.main()
