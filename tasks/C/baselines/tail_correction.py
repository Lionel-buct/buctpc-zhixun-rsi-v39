"""Deterministic, bounded output calibration for task C predictions."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


LEGACY_FORMAT = "c.q5-selected-safe-conditional.v1"
SELECTIVE_FORMAT = "c.selective-rul-calibration.v1"


def _finite_edges(correction: dict) -> list[float]:
    edges = correction.get("bin_edges")
    if not isinstance(edges, list) or len(edges) < 2:
        raise ValueError("invalid calibration bin edges")
    edge_values = [float(value) for value in edges]
    if any(not math.isfinite(value) for value in edge_values):
        raise ValueError("calibration bin edges must be finite")
    if any(a >= b for a, b in zip(edge_values, edge_values[1:])):
        raise ValueError("calibration bin edges must be strictly increasing")
    return edge_values


def _source_checkpoint(correction: dict) -> str:
    source_checkpoint = correction.get("selected_checkpoint_sha256")
    if (
        not isinstance(source_checkpoint, str)
        or not source_checkpoint.startswith("sha256:")
        or len(source_checkpoint) != 71
    ):
        raise ValueError("calibration source checkpoint digest is missing")
    return source_checkpoint


def load_correction(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        correction = json.load(stream)
    if not isinstance(correction, dict):
        raise ValueError("unsupported C calibration format")
    format_name = correction.get("format")
    if format_name not in (LEGACY_FORMAT, SELECTIVE_FORMAT):
        raise ValueError("unsupported C calibration format")

    edge_values = _finite_edges(correction)
    values = correction.get("corrections")
    if not isinstance(values, list) or len(values) != len(edge_values) - 1:
        raise ValueError("calibration table and bin edges differ")
    correction_values = [float(value) for value in values]
    if any(not math.isfinite(value) for value in correction_values):
        raise ValueError("calibration corrections must be finite")
    source_checkpoint = _source_checkpoint(correction)

    if format_name == SELECTIVE_FORMAT:
        cap = correction.get("cap")
        if (
            isinstance(cap, bool)
            or not isinstance(cap, (int, float))
            or not math.isfinite(float(cap))
            or float(cap) <= 0
        ):
            raise ValueError("invalid calibration cap")
        if any(abs(value) > float(cap) + 1e-12 for value in correction_values):
            raise ValueError("calibration correction exceeds its cap")
        return {
            "kind": "selective",
            "format": format_name,
            "edges": edge_values,
            "values": np.asarray(correction_values, dtype=np.float64),
            "cap": float(cap),
            "source_checkpoint_sha256": source_checkpoint,
        }

    strength = correction.get("strength")
    threshold = correction.get("threshold")
    eligibility = correction.get("eligibility")
    if any(value < 0 for value in correction_values):
        raise ValueError("legacy calibration corrections must be nonnegative")
    if (
        isinstance(strength, bool)
        or not isinstance(strength, (int, float))
        or not math.isfinite(float(strength))
        or not 0 <= float(strength) <= 1
    ):
        raise ValueError("invalid calibration strength")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or float(threshold) < 0
    ):
        raise ValueError("invalid calibration threshold")
    if not isinstance(eligibility, dict):
        raise ValueError("invalid calibration eligibility rule")
    if eligibility.get("input_section") != "settings":
        raise ValueError("calibration eligibility must use settings")
    index = eligibility.get("index")
    cutoff = eligibility.get("value")
    if type(index) is not int or index < 0:
        raise ValueError("invalid calibration settings index")
    if (
        isinstance(cutoff, bool)
        or not isinstance(cutoff, (int, float))
        or not math.isfinite(float(cutoff))
    ):
        raise ValueError("invalid calibration eligibility cutoff")
    return {
        "kind": "legacy",
        "format": format_name,
        "edges": edge_values,
        "values": np.asarray(correction_values, dtype=np.float64),
        "threshold": float(threshold),
        "strength": float(strength),
        "settings_index": index,
        "cutoff": float(cutoff),
        "source_checkpoint_sha256": source_checkpoint,
    }


def _bin_index(base_value: float, correction: dict) -> int:
    return int(
        np.digitize(
            [base_value],
            correction["edges"][1:-1],
            right=False,
        )[0]
    )


def apply_correction(base: float, inputs: dict, correction: dict) -> float:
    base_value = float(base)
    if not math.isfinite(base_value):
        raise ValueError("base prediction must be finite")
    base_value = max(0.0, base_value)
    if correction.get("kind") == "selective":
        output = base_value + float(
            correction["values"][_bin_index(base_value, correction)]
        )
        output = max(0.0, output)
    else:
        settings = inputs.get("settings") if isinstance(inputs, dict) else None
        if (
            not isinstance(settings, list)
            or len(settings) <= correction["settings_index"]
            or base_value < correction["threshold"]
        ):
            return base_value
        setting = float(settings[correction["settings_index"]])
        if not math.isfinite(setting) or setting >= correction["cutoff"]:
            return base_value
        output = base_value + correction["strength"] * float(
            correction["values"][_bin_index(base_value, correction)]
        )
    if not math.isfinite(output) or output < 0:
        raise ValueError("calibration produced an invalid prediction")
    return float(output)
