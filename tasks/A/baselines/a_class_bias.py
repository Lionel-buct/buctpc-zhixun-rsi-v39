"""Conservative six-class Macro-F1 calibration for task A.

The calibration is fitted from training-domain out-of-fold probabilities only.
It changes relative class logits, then predicts with argmax. No validation or
hidden labels are used to fit the bias vector.
"""

from __future__ import annotations

import math

import numpy as np

FORMAT = "contest.a-macro-f1-class-bias.v1"
FOLDS = 5
MAX_BIAS_CANDIDATES = (0.25, 0.5, 0.75)
BIAS_FRACTIONS = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
COORDINATE_PASSES = 3
MIN_CV_GAIN = 0.002
MAX_WORST_CLASS_DROP = 0.05
EPSILON = 1e-12


def _normalized(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("calibration probabilities are invalid")
    values = np.maximum(values, EPSILON)
    return values / values.sum(axis=1, keepdims=True)


def _apply_raw(probabilities: np.ndarray, bias: np.ndarray) -> np.ndarray:
    values = _normalized(probabilities)
    if not np.any(bias):
        return values.copy()
    logits = np.log(values) + np.asarray(bias, dtype=np.float64)[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    result = np.exp(logits)
    return result / result.sum(axis=1, keepdims=True)


def _per_class_f1(probabilities: np.ndarray, expected: np.ndarray, classes: int) -> np.ndarray:
    predicted = np.argmax(probabilities, axis=1)
    result = np.zeros(classes, dtype=np.float64)
    for label in range(classes):
        true_positive = int(np.sum((expected == label) & (predicted == label)))
        false_positive = int(np.sum((expected != label) & (predicted == label)))
        false_negative = int(np.sum((expected == label) & (predicted != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        result[label] = 2.0 * true_positive / denominator if denominator else 0.0
    return result


def _metrics(probabilities: np.ndarray, expected: np.ndarray, classes: int) -> dict:
    values = _per_class_f1(probabilities, expected, classes)
    return {
        "macro_f1": float(values.mean()),
        "worst_class_f1": float(values.min()),
        "per_class_f1": [float(value) for value in values],
    }


def _fit_bias(
    probabilities: np.ndarray,
    expected: np.ndarray,
    anchor: int,
    max_bias: float,
) -> np.ndarray:
    classes = probabilities.shape[1]
    bias = np.zeros(classes, dtype=np.float64)
    best_metrics = _metrics(probabilities, expected, classes)
    best_score = best_metrics["macro_f1"]
    best_norm = 0.0
    fractions = np.asarray(BIAS_FRACTIONS, dtype=np.float64)
    values = np.unique(fractions * float(max_bias))
    for _ in range(COORDINATE_PASSES):
        changed = False
        for label in range(classes):
            if label == anchor:
                continue
            base_bias = bias.copy()
            for value in values:
                candidate = base_bias.copy()
                candidate[label] = float(value)
                measured = _metrics(
                    _apply_raw(probabilities, candidate),
                    expected,
                    classes,
                )
                norm = float(np.sum(candidate * candidate))
                if (
                    measured["macro_f1"] > best_score + 1e-12
                    or (
                        abs(measured["macro_f1"] - best_score) <= 1e-12
                        and norm < best_norm - 1e-12
                    )
                ):
                    bias = candidate
                    best_metrics = measured
                    best_score = measured["macro_f1"]
                    best_norm = norm
                    changed = True
        if not changed:
            break
    bias[anchor] = 0.0
    return bias


def _score_folds(
    probabilities: np.ndarray,
    expected: np.ndarray,
    fold_ids: np.ndarray,
    anchor: int,
    max_bias: float,
) -> tuple[float, list[float]]:
    scores = []
    for fold in sorted(np.unique(fold_ids)):
        train_mask = fold_ids != fold
        test_mask = fold_ids == fold
        bias = _fit_bias(
            probabilities[train_mask],
            expected[train_mask],
            anchor,
            max_bias,
        )
        scores.append(
            _metrics(
                _apply_raw(probabilities[test_mask], bias),
                expected[test_mask],
                probabilities.shape[1],
            )["macro_f1"]
        )
    return float(np.mean(scores)), [float(value) for value in scores]


def fit_class_bias(
    probabilities: np.ndarray,
    expected: np.ndarray,
    class_names: list[str],
    fold_ids: np.ndarray,
) -> dict:
    """Fit a conservative class bias from training-domain OOF predictions."""
    probabilities = _normalized(probabilities)
    expected = np.asarray(expected, dtype=np.int64)
    fold_ids = np.asarray(fold_ids, dtype=np.int64)
    class_names = list(class_names)
    classes = len(class_names)
    if classes < 2:
        raise ValueError("class calibration requires at least two classes")
    if probabilities.shape != (len(expected), classes):
        raise ValueError("class calibration probability shape mismatch")
    if fold_ids.shape != (len(expected),) or len(np.unique(fold_ids)) < 2:
        raise ValueError("class calibration fold assignment is invalid")
    if set(np.unique(expected).tolist()) != set(range(classes)):
        raise ValueError("class calibration requires every class in training OOF")
    for fold in np.unique(fold_ids):
        if set(np.unique(expected[fold_ids != fold]).tolist()) != set(range(classes)):
            raise ValueError("class calibration training fold is missing a class")

    counts = np.bincount(expected, minlength=classes)
    anchor = int(np.argmax(counts))
    base_metrics = _metrics(probabilities, expected, classes)
    selections = []
    for max_bias in MAX_BIAS_CANDIDATES:
        cv_score, fold_scores = _score_folds(
            probabilities,
            expected,
            fold_ids,
            anchor,
            float(max_bias),
        )
        selections.append(
            {
                "max_bias": float(max_bias),
                "cv_macro_f1": float(cv_score),
                "fold_macro_f1": fold_scores,
            }
        )
    best_selection = max(selections, key=lambda item: item["cv_macro_f1"])
    base_cv, _ = _score_folds(
        probabilities,
        expected,
        fold_ids,
        anchor,
        0.0,
    )
    cv_gain = float(best_selection["cv_macro_f1"] - base_cv)
    bias = _fit_bias(
        probabilities,
        expected,
        anchor,
        float(best_selection["max_bias"]),
    )
    selected_metrics = _metrics(
        _apply_raw(probabilities, bias),
        expected,
        classes,
    )
    per_class_drop = float(
        np.max(
            np.asarray(base_metrics["per_class_f1"], dtype=np.float64)
            - np.asarray(selected_metrics["per_class_f1"], dtype=np.float64)
        )
    )
    enabled = bool(
        cv_gain >= MIN_CV_GAIN
        and per_class_drop <= MAX_WORST_CLASS_DROP
        and np.any(np.abs(bias) > 1e-12)
    )
    if not enabled:
        bias = np.zeros(classes, dtype=np.float64)
        selected_metrics = base_metrics
    return {
        "format": FORMAT,
        "classes": class_names,
        "bias": [float(value) for value in bias],
        "anchor_class": int(anchor),
        "max_bias": float(best_selection["max_bias"]),
        "folds": int(len(np.unique(fold_ids))),
        "selection_data": "training-domain stratified OOF only",
        "public_validation_used_for_fit_or_threshold": False,
        "enabled": enabled,
        "cv_macro_f1_before": float(base_cv),
        "cv_macro_f1_after": float(best_selection["cv_macro_f1"]),
        "cv_gain": cv_gain,
        "minimum_cv_gain": float(MIN_CV_GAIN),
        "maximum_per_class_drop": float(MAX_WORST_CLASS_DROP),
        "observed_max_per_class_drop": per_class_drop,
        "oof_macro_f1_before": float(base_metrics["macro_f1"]),
        "oof_macro_f1_after": float(selected_metrics["macro_f1"]),
        "oof_worst_class_f1_before": float(base_metrics["worst_class_f1"]),
        "oof_worst_class_f1_after": float(selected_metrics["worst_class_f1"]),
        "selection_records": selections,
    }


def validate_calibration(value: object, class_names: list[str]) -> None:
    if not isinstance(value, dict) or value.get("format") != FORMAT:
        raise ValueError("unsupported A class calibration")
    if value.get("classes") != class_names:
        raise ValueError("A class calibration class order mismatch")
    bias = value.get("bias")
    if (
        not isinstance(bias, list)
        or len(bias) != len(class_names)
        or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
            or abs(float(item)) > 1.0 + 1e-9
            for item in bias
        )
    ):
        raise ValueError("A class calibration bias is invalid")
    anchor = value.get("anchor_class")
    if type(anchor) is not int or not 0 <= anchor < len(class_names):
        raise ValueError("A class calibration anchor is invalid")
    if abs(float(bias[anchor])) > 1e-12:
        raise ValueError("A class calibration anchor bias must be zero")


def apply_class_bias(calibration: dict, probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    class_names = calibration.get("classes")
    if not isinstance(class_names, list) or probabilities.ndim != 2:
        raise ValueError("A class calibration probability shape is invalid")
    validate_calibration(calibration, class_names)
    if probabilities.shape[1] != len(class_names):
        raise ValueError("A class calibration probability width mismatch")
    return _apply_raw(
        probabilities,
        np.asarray(calibration["bias"], dtype=np.float64),
    )


def crossfit_probabilities(
    probabilities: np.ndarray,
    expected: np.ndarray,
    fold_ids: np.ndarray,
    calibration: dict,
) -> np.ndarray:
    """Apply calibration out of fold so downstream selection sees no same-row fit."""
    class_names = calibration.get("classes")
    if not isinstance(class_names, list):
        raise ValueError("A class calibration classes are missing")
    validate_calibration(calibration, class_names)
    values = _normalized(probabilities)
    expected = np.asarray(expected, dtype=np.int64)
    folds = np.asarray(fold_ids, dtype=np.int64)
    if values.shape[1] != len(class_names) or expected.shape != (len(values),):
        raise ValueError("A class calibration crossfit shape mismatch")
    if folds.shape != expected.shape or len(np.unique(folds)) < 2:
        raise ValueError("A class calibration crossfit folds are invalid")
    adjusted = np.zeros_like(values)
    for fold in sorted(np.unique(folds).tolist()):
        fit_mask = folds != fold
        score_mask = folds == fold
        bias = _fit_bias(
            values[fit_mask],
            expected[fit_mask],
            int(calibration["anchor_class"]),
            float(calibration["max_bias"]),
        )
        adjusted[score_mask] = _apply_raw(values[score_mask], bias)
    return adjusted


