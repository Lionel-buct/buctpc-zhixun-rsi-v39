"""Train-only Ethanol/Acetaldehyde boundary guard for task A.

The guard is deliberately narrow: it can only move probability mass between
Ethanol and Acetaldehyde after the parent model predicts Ethanol.  Its
representation normalizes each of the eight response values across the sixteen
sensor blocks, which removes much of the batch-level gain shift in UCI Gas
Sensor Array Drift.
"""

from __future__ import annotations

import math

import numpy as np

FORMAT = "contest.a-cross-sensor-pair-guard.v1"
PAIR_LABELS = (0, 3)
SENSORS = 16
SHRINKAGE = 0.4
FOLDS = 5
EPSILON = 1e-8


def signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def cross_sensor_shape(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] % SENSORS:
        raise ValueError("cross-sensor guard expects 16 sensor blocks")
    blocks = signed_log(x).reshape(len(x), SENSORS, x.shape[1] // SENSORS)
    center = np.median(blocks, axis=1, keepdims=True)
    scale = np.median(np.abs(blocks - center), axis=1, keepdims=True) * 1.4826
    result = np.clip(
        (blocks - center) / np.where(scale < EPSILON, 1.0, scale),
        -6.0,
        6.0,
    )
    return result.reshape(x.shape)


def augment(x: np.ndarray) -> np.ndarray:
    if x.ndim != 2 or x.shape[1] < 64:
        raise ValueError("guard augmentation requires at least 64 features")
    root = np.sign(x) * np.sqrt(np.abs(x))
    interactions = x[:, :32] * x[:, 32:64]
    return np.concatenate((x, root[:, :64], interactions), axis=1)


def _fit_standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    return mean, scale


def _fit_lda(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean, scale = _fit_standardizer(x)
    z = np.clip((x - mean) / scale, -10.0, 10.0)
    class_means = np.stack((z[y == 0].mean(axis=0), z[y == 1].mean(axis=0)))
    centered = np.concatenate((z[y == 0] - class_means[0], z[y == 1] - class_means[1]))
    covariance = centered.T @ centered / max(len(centered) - 2, 1)
    covariance = (1.0 - SHRINKAGE) * covariance + SHRINKAGE * np.diag(
        np.diag(covariance)
    )
    covariance += np.eye(len(covariance)) * 1e-5
    direction = np.linalg.pinv(covariance) @ (class_means[1] - class_means[0])
    midpoint = 0.5 * (class_means[0] + class_means[1])
    return direction, midpoint, mean, scale


def _score(model: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], x: np.ndarray) -> np.ndarray:
    direction, midpoint, mean, scale = model
    z = np.clip((x - mean) / scale, -10.0, 10.0)
    logits = z @ direction - float(direction @ midpoint)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def _pair_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    predicted = score >= threshold
    actual = y == 1
    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    tn = int(np.sum(~actual & ~predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": 0.5
        * (recall + (tn / (tn + fp) if tn + fp else 0.0)),
        "acetaldehyde_precision": precision,
        "acetaldehyde_recall": recall,
        "acetaldehyde_f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _best_threshold(y: np.ndarray, score: np.ndarray) -> tuple[float, dict]:
    candidates = np.unique(np.concatenate(([0.0, 0.5], score)))
    best_threshold = 0.5
    best = None
    for threshold in candidates:
        value = _pair_metrics(y, score, float(threshold))
        if best is None or (
            value["balanced_accuracy"],
            value["acetaldehyde_f1"],
            -abs(float(threshold)),
        ) > (
            best["balanced_accuracy"],
            best["acetaldehyde_f1"],
            -abs(best_threshold),
        ):
            best_threshold = float(threshold)
            best = value
    assert best is not None
    return best_threshold, best


def _roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    positive = y == 1
    positives = int(positive.sum())
    negatives = len(y) - positives
    if not positives or not negatives:
        return 0.5
    return float(
        (ranks[positive].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def fit_guard(
    train_x: np.ndarray,
    train_y: np.ndarray,
    source_index: np.ndarray | None = None,
) -> dict:
    """Fit the guard and choose its threshold using training-domain OOF only."""
    train_x = np.asarray(train_x, dtype=np.float64)
    train_y = np.asarray(train_y, dtype=np.int64)
    mask = np.isin(train_y, PAIR_LABELS)
    pair_x = train_x[mask]
    pair_y = (train_y[mask] == PAIR_LABELS[1]).astype(np.int64)
    if len(np.unique(pair_y)) != 2:
        raise ValueError("pair guard requires both Ethanol and Acetaldehyde")
    if source_index is None:
        source = np.arange(len(pair_y), dtype=np.int64)
    else:
        source = np.asarray(source_index, dtype=np.int64)[mask]
        if len(source) != len(pair_y):
            raise ValueError("pair guard source index mismatch")
    view = augment(cross_sensor_shape(pair_x))
    chronological = np.argsort(np.argsort(source, kind="stable"), kind="stable")
    fold_id = np.minimum((chronological * FOLDS) // len(pair_y), FOLDS - 1)
    oof = np.full(len(pair_y), np.nan, dtype=np.float64)
    for fold in range(FOLDS):
        train_mask = fold_id != fold
        test_mask = ~train_mask
        model = _fit_lda(view[train_mask], pair_y[train_mask])
        oof[test_mask] = _score(model, view[test_mask])
    if not np.all(np.isfinite(oof)):
        raise RuntimeError("pair guard OOF is incomplete")
    threshold, metrics = _best_threshold(pair_y, oof)
    direction, midpoint, mean, scale = _fit_lda(view, pair_y)
    return {
        "format": FORMAT,
        "input_features": int(train_x.shape[1]),
        "transformed_features": int(view.shape[1]),
        "from_class_index": PAIR_LABELS[0],
        "to_class_index": PAIR_LABELS[1],
        "threshold": float(threshold),
        "direction": [float(value) for value in direction],
        "midpoint": [float(value) for value in midpoint],
        "mean": [float(value) for value in mean],
        "scale": [float(value) for value in scale],
        "training_rows": int(len(pair_y)),
        "positive_rows": int(pair_y.sum()),
        "negative_rows": int(len(pair_y) - pair_y.sum()),
        "oof_folds": FOLDS,
        "oof_auc": _roc_auc(pair_y, oof),
        "oof_threshold": threshold,
        "oof_metrics": metrics,
        "selection_data": "training-domain chronological OOF only",
        "public_validation_used_for_fit_or_threshold": False,
    }


def validate_guard(guard: object, input_features: int) -> None:
    if not isinstance(guard, dict) or guard.get("format") != FORMAT:
        raise ValueError("unsupported A pair guard")
    transformed = augment(np.zeros((1, input_features), dtype=np.float64)).shape[1]
    if guard.get("input_features") != input_features:
        raise ValueError("pair guard input width mismatch")
    if guard.get("transformed_features") != transformed:
        raise ValueError("pair guard transformed width mismatch")
    if guard.get("from_class_index") != PAIR_LABELS[0] or guard.get("to_class_index") != PAIR_LABELS[1]:
        raise ValueError("pair guard class pair mismatch")
    threshold = guard.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
        raise ValueError("pair guard threshold is invalid")
    for name in ("direction", "midpoint", "mean", "scale"):
        values = guard.get(name)
        if (
            not isinstance(values, list)
            or len(values) != transformed
            or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values)
        ):
            raise ValueError(f"pair guard {name} is invalid")
    if any(value <= 0 for value in guard["scale"]):
        raise ValueError("pair guard scale must be positive")


def apply_guard(
    guard: dict,
    x: np.ndarray,
    probabilities: np.ndarray,
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] < 4:
        raise ValueError("pair guard probability shape is invalid")
    validate_guard(guard, x.shape[1])
    if len(x) != len(probabilities):
        raise ValueError("pair guard row count mismatch")
    model = (
        np.asarray(guard["direction"], dtype=np.float64),
        np.asarray(guard["midpoint"], dtype=np.float64),
        np.asarray(guard["mean"], dtype=np.float64),
        np.asarray(guard["scale"], dtype=np.float64),
    )
    score = _score(model, augment(cross_sensor_shape(x)))
    result = probabilities.copy()
    source = int(guard["from_class_index"])
    target = int(guard["to_class_index"])
    pair_mass = result[:, source] + result[:, target]
    use_guard = (result.argmax(axis=1) == source) & (
        score >= float(guard["threshold"])
    )
    result[use_guard, target] = pair_mass[use_guard] * score[use_guard]
    result[use_guard, source] = pair_mass[use_guard] * (
        1.0 - score[use_guard]
    )
    result /= result.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(result)):
        raise ValueError("pair guard produced nonfinite probabilities")
    return result
