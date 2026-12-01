"""Training-only soft drift router and conservative route-conditioned bias for A."""

from __future__ import annotations

import math

import numpy as np

FORMAT = "contest.a-soft-drift-router.v1"
ROUTES = 3
MAX_ABS_BIAS = 0.5
BIAS_GRID = (-0.5, -0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375, 0.5)
COORDINATE_PASSES = 2
MIN_OOF_GAIN = 0.001
MAX_CLASS_DROP = 0.03
L2_PENALTY = 0.01
ROUTER_STRENGTH = 0.5
CONFIDENCE_FLOOR = 0.25
EPSILON = 1e-12


def _matrix(values: np.ndarray, width: int, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if (
        result.ndim != 2
        or result.shape[1] != width
        or len(result) == 0
        or not np.all(np.isfinite(result))
    ):
        raise ValueError(f"{name} matrix is invalid")
    return result


def _normalized_probabilities(probabilities: np.ndarray, width: int) -> np.ndarray:
    result = _matrix(probabilities, width, "probability")
    result = np.maximum(result, EPSILON)
    return result / result.sum(axis=1, keepdims=True)


def _macro_metrics(
    probabilities: np.ndarray, expected: np.ndarray, classes: int
) -> dict[str, object]:
    predicted = np.argmax(probabilities, axis=1)
    per_class = np.zeros(classes, dtype=np.float64)
    for label in range(classes):
        true_positive = int(np.sum((expected == label) & (predicted == label)))
        denominator = int(np.sum(expected == label) + np.sum(predicted == label))
        per_class[label] = 2.0 * true_positive / denominator if denominator else 0.0
    return {
        "macro_f1": float(per_class.mean()),
        "worst_class_f1": float(per_class.min()),
        "per_class_f1": [float(value) for value in per_class],
        "accuracy": float(np.mean(predicted == expected)),
    }


def _scaled_features(router: dict, x: np.ndarray) -> np.ndarray:
    center = np.asarray(router["center"], dtype=np.float64)
    scale = np.asarray(router["scale"], dtype=np.float64)
    values = _matrix(x, len(center), "router feature")
    return np.clip((values - center) / scale, -10.0, 10.0)


def route_weights(router: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return soft route weights and an out-of-support confidence factor."""
    validate_router(router, len(router.get("center", [])), router.get("classes"))
    values = _scaled_features(router, x)
    anchors = np.asarray(router["anchors"], dtype=np.float64)
    radii = np.asarray(router["radii"], dtype=np.float64)
    distances = np.sum((values[:, None, :] - anchors[None, :, :]) ** 2, axis=2)
    scaled = distances / np.maximum(radii[None, :], EPSILON)
    logits = -0.5 * scaled
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    nearest = scaled.min(axis=1)
    confidence = np.clip(2.0 - nearest, 0.0, 1.0)
    return weights, confidence


def fit_router(
    x: np.ndarray,
    source_index: np.ndarray,
    class_names: list[str],
) -> dict:
    """Fit chronological anchors from public training features only."""
    classes = list(class_names)
    values = _matrix(
        x,
        np.asarray(x).shape[1] if np.asarray(x).ndim == 2 else 0,
        "training",
    )
    chronology = np.asarray(source_index, dtype=np.int64)
    if chronology.shape != (len(values),):
        raise ValueError("router chronology shape mismatch")
    if len(classes) < 2 or len(values) < ROUTES:
        raise ValueError("router requires classes and training rows")
    order = np.lexsort((np.arange(len(values)), chronology))
    groups = [group for group in np.array_split(order, ROUTES) if len(group)]
    if len(groups) != ROUTES:
        raise ValueError("router requires three nonempty chronological groups")

    center = np.median(values, axis=0)
    mad = np.median(np.abs(values - center), axis=0) * 1.4826
    std = values.std(axis=0)
    scale = np.where(mad > 1e-8, mad, np.where(std > 1e-8, std, 1.0))
    standardized = np.clip((values - center) / scale, -10.0, 10.0)
    anchors = np.stack([standardized[group].mean(axis=0) for group in groups])
    radii = []
    for route, group in enumerate(groups):
        distances = np.sum((standardized[group] - anchors[route]) ** 2, axis=1)
        radius = float(np.quantile(distances, 0.90))
        radii.append(max(radius, 1e-8))
    return {
        "format": FORMAT,
        "classes": classes,
        "routes": ROUTES,
        "input_features": int(values.shape[1]),
        "center": [float(value) for value in center],
        "scale": [float(value) for value in scale],
        "anchors": [[float(value) for value in row] for row in anchors],
        "radii": [float(value) for value in radii],
        "training_rows": int(len(values)),
        "route_rows": [int(len(group)) for group in groups],
        "source_ranges": [
            [int(chronology[group].min()), int(chronology[group].max())]
            for group in groups
        ],
        "selection_data": "public training chronology only",
        "public_validation_used_for_fit_or_threshold": False,
        "enabled": False,
        "bias": [[0.0] * len(classes) for _ in range(ROUTES)],
        "router_strength": float(ROUTER_STRENGTH),
        "confidence_floor": float(CONFIDENCE_FLOOR),
    }


def _apply_bias(
    base: np.ndarray,
    weights: np.ndarray,
    confidence: np.ndarray,
    bias: np.ndarray,
    strength: float,
) -> np.ndarray:
    logits = np.log(np.maximum(base, EPSILON))
    # Rows outside every route remain exactly at the inherited model's output.
    effective = np.clip(
        (np.asarray(confidence, dtype=np.float64) - CONFIDENCE_FLOOR)
        / (1.0 - CONFIDENCE_FLOOR),
        0.0,
        1.0,
    )
    correction = (weights @ bias) * (strength * effective)[:, None]
    logits += correction
    logits -= logits.max(axis=1, keepdims=True)
    result = np.exp(logits)
    return result / result.sum(axis=1, keepdims=True)


def _fit_coordinate_bias(
    base: np.ndarray,
    weights: np.ndarray,
    confidence: np.ndarray,
    expected: np.ndarray,
    classes: int,
    strength: float,
) -> np.ndarray:
    """Fit only on caller-provided rows; the caller scores held-out rows."""
    bias = np.zeros((ROUTES, classes), dtype=np.float64)
    for _ in range(COORDINATE_PASSES):
        changed = False
        for route in range(ROUTES):
            for label in range(classes):
                original = float(bias[route, label])
                best_value = original
                best_score = -math.inf
                best_norm = math.inf
                for value in BIAS_GRID:
                    candidate = bias.copy()
                    candidate[route, label] = value
                    adjusted = _apply_bias(
                        base, weights, confidence, candidate, strength
                    )
                    measured = _macro_metrics(adjusted, expected, classes)
                    penalty = L2_PENALTY * float(np.mean(candidate * candidate))
                    score = float(measured["macro_f1"]) - penalty
                    norm = float(np.sum(candidate * candidate))
                    if (
                        score > best_score + 1e-12
                        or (
                            abs(score - best_score) <= 1e-12
                            and norm < best_norm - 1e-12
                        )
                    ):
                        best_value = float(value)
                        best_score = score
                        best_norm = norm
                if best_value != original:
                    bias[route, label] = best_value
                    changed = True
        if not changed:
            break
    # A shared per-route offset leaves every softmax unchanged.
    bias -= bias.mean(axis=1, keepdims=True)
    return np.clip(bias, -MAX_ABS_BIAS, MAX_ABS_BIAS)


def fit_router_bias(
    router: dict,
    x: np.ndarray,
    oof_probabilities: np.ndarray,
    expected: np.ndarray,
    class_names: list[str],
    fold_ids: np.ndarray,
) -> dict:
    """Select route bias by cross-fitting and refit it on all training OOF rows."""
    classes = list(class_names)
    expected = np.asarray(expected, dtype=np.int64)
    base = _normalized_probabilities(oof_probabilities, len(classes))
    folds = np.asarray(fold_ids, dtype=np.int64)
    if expected.shape != (len(base),):
        raise ValueError("router OOF target shape mismatch")
    if folds.shape != expected.shape or len(np.unique(folds)) < 2:
        raise ValueError("router OOF fold assignment is invalid")
    if set(np.unique(expected).tolist()) != set(range(len(classes))):
        raise ValueError("router OOF requires every configured class")
    unique_folds = sorted(np.unique(folds).tolist())
    for fold in unique_folds:
        if set(np.unique(expected[folds != fold]).tolist()) != set(range(len(classes))):
            raise ValueError("router OOF training fold is missing a class")

    weights, confidence = route_weights(router, x)
    strength = float(router.get("router_strength", ROUTER_STRENGTH))
    crossfit = np.zeros_like(base)
    fold_records = []
    for fold in unique_folds:
        fit_mask = folds != fold
        score_mask = folds == fold
        fold_bias = _fit_coordinate_bias(
            base[fit_mask],
            weights[fit_mask],
            confidence[fit_mask],
            expected[fit_mask],
            len(classes),
            strength,
        )
        crossfit[score_mask] = _apply_bias(
            base[score_mask],
            weights[score_mask],
            confidence[score_mask],
            fold_bias,
            strength,
        )
        fold_records.append(
            {
                "fold": int(fold),
                "fit_rows": int(np.sum(fit_mask)),
                "score_rows": int(np.sum(score_mask)),
                "bias": [[float(value) for value in row] for row in fold_bias],
            }
        )

    base_metrics = _macro_metrics(base, expected, len(classes))
    crossfit_metrics = _macro_metrics(crossfit, expected, len(classes))
    crossfit_gain = float(
        crossfit_metrics["macro_f1"] - base_metrics["macro_f1"]
    )
    crossfit_class_drop = float(
        np.max(
            np.asarray(base_metrics["per_class_f1"])
            - np.asarray(crossfit_metrics["per_class_f1"])
        )
    )

    bias = _fit_coordinate_bias(
        base, weights, confidence, expected, len(classes), strength
    )
    adjusted = _apply_bias(base, weights, confidence, bias, strength)
    selected_metrics = _macro_metrics(adjusted, expected, len(classes))
    full_gain = float(selected_metrics["macro_f1"] - base_metrics["macro_f1"])
    full_class_drop = float(
        np.max(
            np.asarray(base_metrics["per_class_f1"])
            - np.asarray(selected_metrics["per_class_f1"])
        )
    )
    enabled = bool(
        crossfit_gain >= MIN_OOF_GAIN
        and crossfit_class_drop <= MAX_CLASS_DROP
        and full_gain >= 0.0
        and np.any(np.abs(bias) > 1e-12)
    )
    if not enabled:
        bias = np.zeros_like(bias)
        selected_metrics = base_metrics
        full_gain = 0.0
        full_class_drop = 0.0
    result = dict(router)
    result.update(
        {
            "enabled": enabled,
            "bias": [[float(value) for value in row] for row in bias],
            "selection_data": "training-domain cross-fitted OOF only",
            "public_validation_used_for_fit_or_threshold": False,
            "oof_macro_f1_before": float(base_metrics["macro_f1"]),
            "oof_macro_f1_after": float(selected_metrics["macro_f1"]),
            "oof_gain": float(full_gain),
            "crossfit_macro_f1_after": float(crossfit_metrics["macro_f1"]),
            "crossfit_gain": float(crossfit_gain),
            "minimum_crossfit_gain": float(MIN_OOF_GAIN),
            "crossfit_observed_max_per_class_drop": crossfit_class_drop,
            "observed_max_per_class_drop": full_class_drop,
            "maximum_per_class_drop": float(MAX_CLASS_DROP),
            "oof_accuracy_before": float(base_metrics["accuracy"]),
            "oof_accuracy_after": float(selected_metrics["accuracy"]),
            "crossfit_fold_records": fold_records,
            "confidence_floor": float(CONFIDENCE_FLOOR),
        }
    )
    validate_router(result, result["input_features"], classes)
    return result


def validate_router(value: object, input_features: int, class_names: list[str] | None) -> None:
    if not isinstance(value, dict) or value.get("format") != FORMAT:
        raise ValueError("unsupported A drift router")
    if type(input_features) is not int or input_features <= 0:
        raise ValueError("A drift router feature count is invalid")
    if value.get("input_features") != input_features:
        raise ValueError("A drift router feature count mismatch")
    if value.get("routes") != ROUTES:
        raise ValueError("A drift router route count mismatch")
    if class_names is not None:
        classes = list(class_names)
        if value.get("classes") != classes:
            raise ValueError("A drift router class order mismatch")
    else:
        classes = value.get("classes")
        if (
            not isinstance(classes, list)
            or len(classes) < 2
            or any(not isinstance(name, str) or not name for name in classes)
        ):
            raise ValueError("A drift router classes are invalid")
    for name in ("center", "scale"):
        values = value.get(name)
        if (
            not isinstance(values, list)
            or len(values) != input_features
            or any(
                isinstance(item, bool)
                or not isinstance(item, (int, float))
                or not math.isfinite(item)
                for item in values
            )
        ):
            raise ValueError(f"A drift router {name} is invalid")
    if any(float(item) <= 0 for item in value["scale"]):
        raise ValueError("A drift router scale must be positive")
    anchors = value.get("anchors")
    if (
        not isinstance(anchors, list)
        or len(anchors) != ROUTES
        or any(
            not isinstance(row, list)
            or len(row) != input_features
            or any(
                isinstance(item, bool)
                or not isinstance(item, (int, float))
                or not math.isfinite(item)
                for item in row
            )
            for row in anchors
        )
    ):
        raise ValueError("A drift router anchors are invalid")
    radii = value.get("radii")
    if (
        not isinstance(radii, list)
        or len(radii) != ROUTES
        or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
            or item <= 0
            for item in radii
        )
    ):
        raise ValueError("A drift router radii are invalid")
    if type(value.get("enabled")) is not bool:
        raise ValueError("A drift router enabled flag is invalid")
    strength = value.get("router_strength")
    if (
        isinstance(strength, bool)
        or not isinstance(strength, (int, float))
        or not math.isfinite(strength)
        or not 0 < strength <= 1
    ):
        raise ValueError("A drift router strength is invalid")
    bias = value.get("bias")
    if (
        not isinstance(bias, list)
        or len(bias) != ROUTES
        or any(
            not isinstance(row, list)
            or len(row) != len(classes)
            or any(
                isinstance(item, bool)
                or not isinstance(item, (int, float))
                or not math.isfinite(item)
                or abs(float(item)) > MAX_ABS_BIAS + 1e-9
                for item in row
            )
            for row in bias
        )
    ):
        raise ValueError("A drift router bias is invalid")


def apply_router(router: dict, x: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    classes = router.get("classes")
    if not isinstance(classes, list):
        raise ValueError("A drift router classes are missing")
    validate_router(router, router.get("input_features"), classes)
    base = _normalized_probabilities(probabilities, len(classes))
    if not router["enabled"]:
        return base
    weights, confidence = route_weights(router, x)
    return _apply_bias(
        base,
        weights,
        confidence,
        np.asarray(router["bias"], dtype=np.float64),
        float(router["router_strength"]),
    )


def router_diagnostics(router: dict, x: np.ndarray) -> dict:
    weights, confidence = route_weights(router, x)
    return {
        "mean_confidence": float(confidence.mean()),
        "confident_rows": int(np.sum(confidence >= 0.5)),
        "mean_max_weight": float(weights.max(axis=1).mean()),
        "route_occupancy": [int(value) for value in np.bincount(
            np.argmax(weights, axis=1), minlength=ROUTES
        )],
    }
