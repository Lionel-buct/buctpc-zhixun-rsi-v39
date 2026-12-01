"""Train-only multi-boundary router for task A."""

from __future__ import annotations

import math

import numpy as np

try:
    from .a_pair_guard import (
        _best_threshold,
        _fit_lda,
        _roc_auc,
        _score,
        augment,
        cross_sensor_shape,
    )
except ImportError:
    from a_pair_guard import (
        _best_threshold,
        _fit_lda,
        _roc_auc,
        _score,
        augment,
        cross_sensor_shape,
    )

FORMAT = "contest.a-multi-boundary-router.v1"
BOUNDARIES = (
    (0, 1),  # Ethanol -> Ethylene
    (0, 3),  # Ethanol -> Acetaldehyde
)
FOLDS = 5
EPSILON = 1e-12


def _fit_rule(
    train_x: np.ndarray,
    train_y: np.ndarray,
    source_index: np.ndarray,
    source: int,
    target: int,
) -> dict:
    mask = np.isin(train_y, (source, target))
    pair_x = train_x[mask]
    pair_y = (train_y[mask] == target).astype(np.int64)
    if set(np.unique(pair_y).tolist()) != {0, 1}:
        raise ValueError("A boundary router requires both classes")
    source_indices = np.asarray(source_index, dtype=np.int64)[mask]
    if len(source_indices) != len(pair_y) or len(pair_y) < FOLDS * 2:
        raise ValueError("A boundary router source index is invalid")
    view = augment(cross_sensor_shape(pair_x))
    chronological = np.argsort(
        np.argsort(source_indices, kind="stable"), kind="stable"
    )
    fold_ids = np.minimum((chronological * FOLDS) // len(pair_y), FOLDS - 1)
    oof = np.full(len(pair_y), np.nan, dtype=np.float64)
    for fold in range(FOLDS):
        fit_mask = fold_ids != fold
        score_mask = fold_ids == fold
        model = _fit_lda(view[fit_mask], pair_y[fit_mask])
        oof[score_mask] = _score(model, view[score_mask])
    if not np.all(np.isfinite(oof)):
        raise RuntimeError("A boundary router OOF is incomplete")
    threshold, measured = _best_threshold(pair_y, oof)
    direction, midpoint, mean, scale = _fit_lda(view, pair_y)
    return {
        "source_class_index": int(source),
        "target_class_index": int(target),
        "threshold": float(threshold),
        "direction": [float(value) for value in direction],
        "midpoint": [float(value) for value in midpoint],
        "mean": [float(value) for value in mean],
        "scale": [float(value) for value in scale],
        "training_rows": int(len(pair_y)),
        "target_rows": int(pair_y.sum()),
        "oof_folds": FOLDS,
        "oof_auc": float(_roc_auc(pair_y, oof)),
        "oof_accuracy": float(measured["accuracy"]),
        "oof_balanced_accuracy": float(measured["balanced_accuracy"]),
        "oof_target_precision": float(measured["acetaldehyde_precision"]),
        "oof_target_recall": float(measured["acetaldehyde_recall"]),
        "oof_target_f1": float(measured["acetaldehyde_f1"]),
    }


def fit_boundary_router(
    train_x: np.ndarray,
    train_y: np.ndarray,
    source_index: np.ndarray,
    class_names: list[str],
) -> dict:
    """Fit declared neighbor boundaries from public training rows only."""
    values = np.asarray(train_x, dtype=np.float64)
    expected = np.asarray(train_y, dtype=np.int64)
    source = np.asarray(source_index, dtype=np.int64)
    classes = list(class_names)
    if values.ndim != 2 or expected.shape != (len(values),) or source.shape != expected.shape:
        raise ValueError("A boundary router input shape is invalid")
    if classes[:4] != ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde"]:
        raise ValueError("A boundary router requires the official A class order")
    rules = [
        _fit_rule(values, expected, source, from_class, to_class)
        for from_class, to_class in BOUNDARIES
    ]
    return {
        "format": FORMAT,
        "classes": classes,
        "input_features": int(values.shape[1]),
        "transformed_features": int(augment(cross_sensor_shape(values[:1])).shape[1]),
        "rules": rules,
        "resolver": "max_boundary_score",
        "selection_data": "training-domain chronological OOF only",
        "public_validation_used_for_fit_or_threshold": False,
        "public_validation_used_for_rollback": True,
        "enabled": False,
    }


def validate_boundary_router(
    value: object,
    input_features: int,
    class_names: list[str] | None,
) -> None:
    if not isinstance(value, dict) or value.get("format") != FORMAT:
        raise ValueError("unsupported A boundary router")
    if value.get("input_features") != input_features:
        raise ValueError("A boundary router input width mismatch")
    transformed = augment(np.zeros((1, input_features), dtype=np.float64)).shape[1]
    if value.get("transformed_features") != transformed:
        raise ValueError("A boundary router transformed width mismatch")
    classes = value.get("classes")
    if not isinstance(classes, list) or len(classes) < 4:
        raise ValueError("A boundary router classes are invalid")
    if class_names is not None and classes != list(class_names):
        raise ValueError("A boundary router class order mismatch")
    if value.get("resolver") != "max_boundary_score":
        raise ValueError("A boundary router resolver is invalid")
    if type(value.get("enabled")) is not bool:
        raise ValueError("A boundary router enabled flag is invalid")
    rules = value.get("rules")
    if not isinstance(rules, list) or not rules:
        raise ValueError("A boundary router rules are missing")
    seen = set()
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError("A boundary router rule is invalid")
        source = rule.get("source_class_index")
        target = rule.get("target_class_index")
        if (
            type(source) is not int
            or type(target) is not int
            or not 0 <= source < len(classes)
            or not 0 <= target < len(classes)
            or source == target
            or (source, target) in seen
        ):
            raise ValueError("A boundary router class pair is invalid")
        seen.add((source, target))
        threshold = rule.get("threshold")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError("A boundary router threshold is invalid")
        for name in ("direction", "midpoint", "mean", "scale"):
            values = rule.get(name)
            if (
                not isinstance(values, list)
                or len(values) != transformed
                or any(
                    isinstance(item, bool)
                    or not isinstance(item, (int, float))
                    or not math.isfinite(item)
                    for item in values
                )
            ):
                raise ValueError(f"A boundary router {name} is invalid")
        if any(float(item) <= 0 for item in rule["scale"]):
            raise ValueError("A boundary router scale must be positive")


def _rule_score(rule: dict, x: np.ndarray) -> np.ndarray:
    model = (
        np.asarray(rule["direction"], dtype=np.float64),
        np.asarray(rule["midpoint"], dtype=np.float64),
        np.asarray(rule["mean"], dtype=np.float64),
        np.asarray(rule["scale"], dtype=np.float64),
    )
    return _score(model, augment(cross_sensor_shape(x)))


def apply_boundary_router(
    router: dict,
    x: np.ndarray,
    probabilities: np.ndarray,
) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("A boundary router probability shape is invalid")
    classes = router.get("classes")
    if not isinstance(classes, list):
        raise ValueError("A boundary router classes are missing")
    validate_boundary_router(router, router.get("input_features"), classes)
    if values.shape[1] != len(classes) or len(x) != len(values):
        raise ValueError("A boundary router probability width mismatch")
    if not router["enabled"]:
        return values.copy()
    scored = []
    for rule in router["rules"]:
        scored.append(
            (
                int(rule["source_class_index"]),
                int(rule["target_class_index"]),
                float(rule["threshold"]),
                _rule_score(rule, np.asarray(x, dtype=np.float64)),
            )
        )
    result = values.copy()
    predicted = result.argmax(axis=1)
    chosen_target = np.full(len(result), -1, dtype=np.int64)
    chosen_score = np.zeros(len(result), dtype=np.float64)
    chosen_source = predicted.copy()
    for source, target, threshold, score in scored:
        eligible = (
            (predicted == source)
            & (score >= threshold)
            & (score > chosen_score + EPSILON)
        )
        chosen_target[eligible] = target
        chosen_score[eligible] = score[eligible]
    selected = chosen_target >= 0
    if np.any(selected):
        rows = np.flatnonzero(selected)
        sources = chosen_source[rows]
        targets = chosen_target[rows]
        scores = chosen_score[rows]
        pair_mass = result[rows, sources] + result[rows, targets]
        result[rows, targets] = pair_mass * scores
        result[rows, sources] = pair_mass * (1.0 - scores)
        result[rows] /= result[rows].sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(result)):
        raise ValueError("A boundary router produced nonfinite probabilities")
    return result
