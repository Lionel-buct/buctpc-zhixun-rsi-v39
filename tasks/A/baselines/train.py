"""Train or continue a CPU baseline from public train/validation JSONL only."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
from pathlib import Path
import tempfile
import time

try:
    from .model import Model, checkpoint_digest, _THREADS
    from .data import read_dataset, sha256
except ImportError:
    from model import Model, checkpoint_digest, _THREADS
    from data import read_dataset, sha256
import numpy as np

ROOT = Path(__file__).resolve().parent

A_PAIR_NAMES = ("Ethanol", "Acetaldehyde")
A_PAIR_INDICES = (0, 3)


def a_pair_guard_supported(profile, classes):
    """Return whether this profile is the official six-class A task."""
    if profile != "A" or not all(name in classes for name in A_PAIR_NAMES):
        return False
    observed = tuple(classes.index(name) for name in A_PAIR_NAMES)
    if observed != A_PAIR_INDICES:
        raise ValueError(
            "A pair guard requires Ethanol and Acetaldehyde at class indices 0 and 3"
        )
    return True


def a_source_index_with_kind(metadata):
    """Return training chronology without assuming optional platform metadata."""
    explicit = []
    for item in metadata:
        value = item.get("source_index") if isinstance(item, dict) else None
        if type(value) is not int:
            explicit = []
            break
        explicit.append(value)
    if explicit and len(explicit) == len(metadata):
        return np.asarray(explicit, dtype=np.int64), "meta.source_index"
    # Platform projections may omit meta entirely. JSONL files are ordered by
    # the official producer, so file order is the portable deterministic fallback.
    return np.arange(len(metadata), dtype=np.int64), "jsonl_row_order"


def fit_and_attach_a_guard(model, train, validation):
    """Fit or cache the narrow A guard from public training data."""
    try:
        from . import a_pair_guard as guard_module
    except ImportError:
        import a_pair_guard as guard_module

    source_index, chronology_source = a_source_index_with_kind(train["meta"])
    digest = hashlib.sha256()
    digest.update(b"contest.a-pair-guard-cache.v1\0")
    digest.update(Path(guard_module.__file__).read_bytes())
    for values in (
        np.asarray(train["x"], dtype="<f8"),
        np.asarray(train["y"], dtype="<i8"),
        np.asarray(source_index, dtype="<i8"),
    ):
        contiguous = np.ascontiguousarray(values)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.tobytes())
    cache_path = None
    raw_cache_dir = os.environ.get("CONTEST_DATA_CACHE_DIR")
    if raw_cache_dir:
        cache_path = Path(raw_cache_dir) / f"a-pair-guard-{digest.hexdigest()}.json"
    guard = None
    cache_hit = False
    if cache_path is not None and cache_path.is_file() and not cache_path.is_symlink():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            guard_module.validate_guard(cached, train["x"].shape[1])
            guard = cached
            cache_hit = True
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            guard = None
    guard_fit_started = time.monotonic()
    if guard is None:
        guard = guard_module.fit_guard(train["x"], train["y"], source_index)
        guard_module.validate_guard(guard, train["x"].shape[1])
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=cache_path.parent,
                prefix=".a-pair-guard-",
                suffix=".tmp",
                delete=False,
            ) as stream:
                json.dump(guard, stream, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
                temporary = Path(stream.name)
            os.replace(temporary, cache_path)
    guard_fit_seconds = time.monotonic() - guard_fit_started
    guard = dict(guard)
    guard["chronology_source"] = chronology_source
    model.meta["a_pair_guard"] = guard
    model.validate()
    measured = metrics(model, validation)
    summary = {
        "enabled": True,
        "format": guard["format"],
        "training_rows": guard["training_rows"],
        "positive_rows": guard["positive_rows"],
        "oof_folds": guard["oof_folds"],
        "oof_auc": guard["oof_auc"],
        "threshold": guard["threshold"],
        "selection_data": guard["selection_data"],
        "public_validation_used_for_fit_or_threshold": guard[
            "public_validation_used_for_fit_or_threshold"
        ],
        "cache_hit": cache_hit,
        "chronology_source": chronology_source,
        "fit_or_lookup_seconds": guard_fit_seconds,
    }
    return measured, summary


def fit_and_attach_a_class_bias(model, parent, train, config, validation):
    """Fit task A Macro-F1 class bias from train-only stratified OOF."""
    try:
        from . import a_class_bias as calibration_module
        from . import a_pair_guard as guard_module
        from . import a_drift_router as router_module
    except ImportError:
        import a_class_bias as calibration_module
        import a_pair_guard as guard_module
        import a_drift_router as router_module

    classes = list(model.meta["classes"])
    expected = np.asarray(train["y"], dtype=np.int64)
    features = np.asarray(train["x"], dtype=np.float64)
    source_index, chronology_source = a_source_index_with_kind(train["meta"])
    if set(np.unique(expected).tolist()) != set(range(len(classes))):
        raise ValueError("A class calibration requires every configured class")

    folds = calibration_module.FOLDS
    fold_ids = np.empty(len(expected), dtype=np.int64)
    for label in range(len(classes)):
        indices = np.flatnonzero(expected == label)
        ordered = indices[np.argsort(source_index[indices], kind="stable")]
        fold_ids[ordered] = np.minimum(
            np.arange(len(ordered), dtype=np.int64) * folds // len(ordered),
            folds - 1,
        )

    oof = np.zeros((len(expected), len(classes)), dtype=np.float64)
    started = time.monotonic()
    for fold in range(folds):
        fold_train = fold_ids != fold
        fold_test = fold_ids == fold
        if set(np.unique(expected[fold_train]).tolist()) != set(range(len(classes))):
            raise ValueError("A class calibration training fold is missing a class")
        working = deepcopy(parent)
        working.meta.pop("a_pair_guard", None)
        working.meta.pop("a_class_bias", None)
        working.meta.pop("a_drift_router", None)
        working.meta.pop("a_boundary_router", None)
        subset = {**train, "x": features[fold_train], "y": expected[fold_train]}
        weights = sample_weights_from_config(config, subset)
        working.fit(
            subset["x"],
            subset["y"],
            1,
            sample_weight=weights,
        )
        fold_guard = guard_module.fit_guard(
            subset["x"],
            subset["y"],
            source_index[fold_train],
        )
        guard_module.validate_guard(fold_guard, features.shape[1])
        working.meta["a_pair_guard"] = fold_guard
        working.validate()
        oof[fold_test] = working.predict(features[fold_test])

    if not np.all(np.isfinite(oof)):
        raise RuntimeError("A class calibration OOF is incomplete")
    calibration = calibration_module.fit_class_bias(
        oof,
        expected,
        classes,
        fold_ids,
    )
    calibration_module.validate_calibration(calibration, classes)
    baseline_metrics = metrics(model, validation)
    model.meta["a_class_bias"] = calibration
    model.validate()
    measured = metrics(model, validation)
    calibration["public_validation_used_for_rollback"] = True
    calibration["validation_before"] = baseline_metrics
    calibration["validation_after_calibration"] = measured
    checks = {
        "macro_f1": measured["macro_f1"] >= baseline_metrics["macro_f1"] - 0.0005,
        "accuracy": measured["accuracy"] >= baseline_metrics["accuracy"] - 0.01,
        "worst_class_f1": min(measured["per_class_f1"].values())
        >= min(baseline_metrics["per_class_f1"].values()) - 0.03,
    }
    calibration["validation_checks"] = checks
    if calibration["enabled"] and not all(checks.values()):
        calibration["enabled"] = False
        calibration["bias"] = [0.0] * len(classes)
        calibration["rollback_reason"] = "public validation safety gate failed"
        model.meta["a_class_bias"] = calibration
        model.validate()
        measured = baseline_metrics
    summary = dict(calibration)
    summary["chronology_source"] = chronology_source
    summary["fit_seconds"] = time.monotonic() - started
    router_report = {
        "enabled": False,
        "reason": "disabled by profile",
    }
    if config.get("drift_router", False):
        router_started = time.monotonic()
        router = router_module.fit_router(
            features, source_index, classes
        )
        router_oof = oof.copy()
        if calibration.get("enabled", False):
            router_oof = calibration_module.crossfit_probabilities(
                router_oof, expected, fold_ids, calibration
            )
        router = router_module.fit_router_bias(
            router, features, router_oof, expected, classes, fold_ids
        )
        router_module.validate_router(router, features.shape[1], classes)
        router_baseline_metrics = measured
        router_baseline_stage = stage_metrics(model, validation)
        model.meta["a_drift_router"] = router
        model.validate()
        router_metrics = metrics(model, validation)
        router_stage = stage_metrics(model, validation)
        stage_checks = {}
        for name, before_stage in router_baseline_stage.items():
            after_stage = router_stage.get(name, {})
            before_present = before_stage.get("present_class_macro_f1")
            after_present = after_stage.get("present_class_macro_f1")
            if before_present is not None and after_present is not None:
                stage_checks[name] = bool(after_present >= before_present - 0.02)
        checks = {
            "validation_macro_f1_gain": bool(
                router_metrics["macro_f1"] >= router_baseline_metrics["macro_f1"] + 0.0001
            ),
            "validation_accuracy": bool(
                router_metrics["accuracy"] >= router_baseline_metrics["accuracy"] - 0.01
            ),
            "validation_worst_class_f1": bool(
                min(router_metrics["per_class_f1"].values())
                >= min(router_baseline_metrics["per_class_f1"].values()) - 0.03
            ),
            "validation_present_stage_f1": bool(
                all(stage_checks.values())
            ),
        }
        router["public_validation_used_for_rollback"] = True
        router["validation_before"] = router_baseline_metrics
        router["validation_after_router"] = router_metrics
        router["validation_stage_before"] = router_baseline_stage
        router["validation_stage_after"] = router_stage
        router["validation_checks"] = checks
        router["present_stage_checks"] = stage_checks
        router["validation_diagnostics"] = router_module.router_diagnostics(
            router, validation["x"]
        )
        if router["enabled"] and not all(checks.values()):
            router["enabled"] = False
            router["bias"] = [[0.0] * len(classes) for _ in range(router_module.ROUTES)]
            router["rollback_reason"] = "public validation safety gate failed"
            model.meta["a_drift_router"] = router
            model.validate()
            measured = router_baseline_metrics
        router_report = dict(router)
        router_report["fit_seconds"] = time.monotonic() - router_started
    return measured, summary, router_report


def fit_and_attach_a_boundary_router(model, train, config, validation):
    """Attach train-only neighbor boundaries with a public-validation gate."""
    report = {"enabled": False, "reason": "disabled by profile"}
    if not config.get("boundary_router", False):
        return metrics(model, validation), report
    try:
        from . import a_boundary_router as boundary_module
    except ImportError:
        import a_boundary_router as boundary_module
    started = time.monotonic()
    expected = np.asarray(train["y"], dtype=np.int64)
    source_index, _ = a_source_index_with_kind(train["meta"])
    router = boundary_module.fit_boundary_router(
        train["x"], expected, source_index, model.meta["classes"]
    )
    router["enabled"] = True
    boundary_module.validate_boundary_router(
        router, len(model.meta["paths"]), model.meta["classes"]
    )
    before = metrics(model, validation)
    before_stage = stage_metrics(model, validation)
    model.meta["a_boundary_router"] = router
    model.validate()
    after = metrics(model, validation)
    after_stage = stage_metrics(model, validation)
    stage_checks = {}
    for name, stage in before_stage.items():
        candidate = after_stage.get(name, {})
        previous = stage.get("present_class_macro_f1")
        current = candidate.get("present_class_macro_f1")
        if previous is not None and current is not None:
            stage_checks[name] = bool(current >= previous - 0.02)
    checks = {
        "validation_macro_f1_gain": bool(
            after["macro_f1"] >= before["macro_f1"] + 0.0001
        ),
        "validation_accuracy": bool(
            after["accuracy"] >= before["accuracy"] - 0.01
        ),
        "validation_worst_class_f1": bool(
            min(after["per_class_f1"].values())
            >= min(before["per_class_f1"].values()) - 0.03
        ),
        "validation_present_stage_f1": bool(all(stage_checks.values())),
    }
    router["validation_before"] = before
    router["validation_after"] = after
    router["validation_stage_before"] = before_stage
    router["validation_stage_after"] = after_stage
    router["validation_checks"] = checks
    router["present_stage_checks"] = stage_checks
    if not all(checks.values()):
        router["enabled"] = False
        router["rollback_reason"] = "public validation safety gate failed"
        model.meta["a_boundary_router"] = router
        model.validate()
        measured = before
    else:
        measured = after
    report = dict(router)
    report["fit_seconds"] = time.monotonic() - started
    return measured, report


def metrics(model, data):
    predicted = model.predict(data["x"])
    expected = data["y"]
    if model.meta["task"] == "classification":
        labels = predicted.argmax(axis=1)
        observed = range(len(model.meta["classes"]))
        f1 = [2 * np.sum((labels == label) & (expected == label)) /
              max(np.sum(labels == label) + np.sum(expected == label), 1) for label in observed]
        result = {"accuracy": float(np.mean(labels == expected)), "macro_f1": float(np.mean(f1)),
                  "macro_f1_denominator": len(model.meta["classes"])}
        result["per_class_f1"] = {
            model.meta["classes"][label]: float(2 * np.sum((labels == label) & (expected == label)) /
                max(np.sum(labels == label) + np.sum(expected == label), 1))
            for label in range(len(model.meta["classes"]))
        }
        if "SevereFault" in model.meta["classes"]:
            severe = model.meta["classes"].index("SevereFault")
            count = int(np.sum(expected == severe))
            result["severe_miss_rate"] = float(np.sum((expected == severe) & (labels != severe)) / count) if count else None
        return result
    error = predicted - expected
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}


def sample_weights_from_config(config, data):
    kind = config.get("class_weighting")
    if not kind:
        return np.ones(len(data["y"]), dtype=np.float64)
    if kind not in ("inverse", "sqrt_inverse"):
        raise ValueError("unsupported class weighting")
    classes = config.get("classes", [])
    counts = np.bincount(data["y"].astype(np.int64), minlength=len(classes)).astype(np.float64)
    if len(counts) != len(classes) or np.any(counts <= 0):
        raise ValueError("every configured class must occur in training data")
    power = 1.0 if kind == "inverse" else 0.5
    weights = (len(data["y"]) / (len(classes) * counts)) ** power
    cap = float(config.get("max_class_weight", 3.0))
    if not np.isfinite(cap) or cap < 1.0:
        raise ValueError("max_class_weight must be finite and at least 1")
    weights = np.minimum(weights, cap)
    return weights[data["y"].astype(np.int64)] / weights[data["y"].astype(np.int64)].mean()


def metric_value(metrics, name):
    value = metrics.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"selection metric {name!r} is unavailable")
    return float(value)




def _stage_labels(profile, metadata):
    """Build deterministic public-provenance stages without using hidden data."""
    groups = []
    for item in metadata:
        item = item if isinstance(item, dict) else {}
        if profile == "A":
            value = item.get("source_batch")
            group = f"batch_{value:02d}" if type(value) is int else "all_public_rows"
        else:
            value = item.get("bearing") or item.get("source")
            group = str(value).strip() if value is not None else "all_public_rows"
        groups.append(group or "all_public_rows")
    totals = {name: groups.count(name) for name in set(groups)}
    seen = {}
    result = []
    for group in groups:
        ordinal = seen.get(group, 0)
        seen[group] = ordinal + 1
        if profile in ("A", "B") and group != "all_public_rows":
            band = min(2, int(ordinal * 3 / totals[group])) + 1
            result.append(f"{group}_phase_{band}")
        else:
            result.append(group)
    return result


def stage_metrics(model, data):
    """Measure public stage proxies with one fixed metric definition per task."""
    labels = _stage_labels(model.meta.get("profile"), data.get("meta", []))
    if len(labels) != len(data["y"]):
        raise ValueError("stage proxy labels do not match validation rows")
    predicted = model.predict(data["x"])
    expected = data["y"]
    result = {}
    for name in sorted(set(labels)):
        indices = np.asarray([index for index, label in enumerate(labels) if label == name], dtype=np.int64)
        stage_expected = expected[indices]
        stage_predicted = predicted[indices]
        if model.meta["task"] == "classification":
            predicted_labels = stage_predicted.argmax(axis=1)
            scores = []
            per_class = {}
            for label, class_name in enumerate(model.meta["classes"]):
                true_positive = np.sum((predicted_labels == label) & (stage_expected == label))
                denominator = np.sum(predicted_labels == label) + np.sum(stage_expected == label)
                score = float(2 * true_positive / max(denominator, 1))
                scores.append(score)
                per_class[class_name] = score
            present_labels = np.unique(stage_expected)
            present_scores = [scores[int(label)] for label in present_labels]
            result[name] = {
                "rows": int(len(stage_expected)),
                "macro_f1": float(np.mean(scores)),
                "present_class_macro_f1": float(np.mean(present_scores)),
                "present_classes": [
                    model.meta["classes"][int(label)] for label in present_labels
                ],
                "accuracy": float(np.mean(predicted_labels == stage_expected)),
                "per_class_f1": per_class,
                "macro_f1_denominator": len(model.meta["classes"]),
            }
        else:
            error = stage_predicted - stage_expected
            result[name] = {
                "rows": int(len(stage_expected)),
                "rmse": float(np.sqrt(np.mean(error ** 2))),
                "mae": float(np.mean(np.abs(error))),
            }
    return result


    value = metrics.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"selection metric {name!r} is unavailable")
    return float(value)


def train_run(profile, train_path, validation_path, output, *, resume=None, epochs=None,
              learning_rate=None, batch_size=None, seed=None, shuffle_seed=None,
              stage_id="baseline", label_provenance=None, allow_input_migration=False):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a new directory; previous rounds are never overwritten")
    config_path = Path(profile) if str(profile).endswith(".json") else ROOT / "configs" / (str(profile) + ".json")
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    if config.get("profile") not in ("A", "B", "C") or config.get("task") not in ("classification", "regression"):
        raise ValueError("unsupported baseline profile")
    if not isinstance(stage_id, str) or not stage_id.strip() or len(stage_id) > 128:
        raise ValueError("stage ID must be nonempty and bounded")
    provenance = None
    if config["profile"] == "B":
        if label_provenance is None:
            raise ValueError("B requires explicit label provenance; do not silently derive official health labels from RUL")
        raw = Path(label_provenance).read_bytes()
        declared = json.loads(raw)
        if not isinstance(declared, dict) or declared.get("status") not in ("draft", "approved") or not isinstance(declared.get("method"), str) or not declared["method"].strip():
            raise ValueError("label provenance requires status=draft|approved and a nonempty method")
        provenance = {"sha256": sha256(raw), "declared_status": declared["status"], "method": declared["method"]}
    classes = config.get("classes", [])
    train = read_dataset(train_path, config["task"], classes)
    validation = read_dataset(validation_path, config["task"], classes, train["paths"])
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    parent = checkpoint_digest(resume) if resume else None
    model = Model.load(resume) if resume else Model(config["task"], train["paths"], classes,
        train["x"], train["y"], hidden=config["hidden"], seed=config["seed"] if seed is None else seed,
        learning_rate=config["learning_rate"], batch_size=config["batch_size"])
    if (model.meta["task"] != config["task"] or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes
            or (resume and model.meta.get("profile") != config["profile"])):
        raise ValueError("checkpoint task, profile, feature schema or classes do not match")
    if resume and seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if resume and config["hidden"] != model.meta["hidden"]:
        raise ValueError("resume hidden width must match checkpoint; changing the profile does not migrate weights")
    if resume and config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    model.meta["profile"] = config["profile"]
    requested_shuffle_seed = shuffle_seed if shuffle_seed is not None else config.get("shuffle_seed")
    if requested_shuffle_seed is None:
        model.meta.setdefault("shuffle_seed", model.meta["seed"])
    else:
        if type(requested_shuffle_seed) is not int or not 0 <= requested_shuffle_seed < 2**32:
            raise ValueError("shuffle seed must fit an unsigned 32-bit integer")
        model.meta["shuffle_seed"] = requested_shuffle_seed
    transform = config.get("input_transform")
    if resume:
        checkpoint_transform = model.meta.get("input_transform")
        requested_blocks = config.get("input_transform_blocks", 16)
        checkpoint_blocks = model.meta.get("input_transform_blocks", 16)
        if transform is not None and (
            transform != checkpoint_transform or requested_blocks != checkpoint_blocks
        ):
            if allow_input_migration and checkpoint_transform is None:
                # One declared representation migration: weights and Adam state are
                # preserved 1:1; only the stored normalisation is refit, and only from
                # the public training split. Recorded so the receipt is auditable.
                model.configure_input_transform(
                    transform,
                    blocks=requested_blocks,
                    training_x=train["x"],
                )
                model.meta["representation_migration"] = True
            else:
                raise ValueError(
                    "resume must preserve the checkpoint input transform and scaling state"
                )
    elif transform is not None:
        model.configure_input_transform(
            transform,
            blocks=config.get("input_transform_blocks", 16),
            training_x=train["x"],
        )
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    model.meta.pop("a_boundary_router", None)
    model.validate()
    count = config["epochs"] if epochs is None else epochs
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("epochs must be in 1..10000")
    initial_steps, initial_epochs = model.meta["steps"], model.meta["epochs"]
    validation_before = metrics(model, validation)
    validation_stage_before = stage_metrics(model, validation)
    if config["task"] == "classification":
        selection_metric = config.get("selection_metric", "macro_f1")
        if selection_metric not in ("macro_f1", "accuracy"):
            raise ValueError("unsupported classification selection metric")
        larger_is_better = True
    else:
        selection_metric = "rmse"
        larger_is_better = False
    sample_weights = sample_weights_from_config(config, train)
    best_model, best_metrics, best_epoch = deepcopy(model), validation_before, initial_epochs
    calibration_parent = deepcopy(model)
    started = time.monotonic()
    records = []
    for _ in range(count):
        loss = model.fit(train["x"], train["y"], 1, sample_weight=sample_weights)[0]
        measured = metrics(model, validation)
        records.append({"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss,
                        "validation": measured})
        current_value = metric_value(measured, selection_metric)
        best_value = metric_value(best_metrics, selection_metric)
        improved = current_value > best_value if larger_is_better else current_value < best_value
        if improved:
            best_model, best_metrics, best_epoch = deepcopy(model), measured, model.meta["epochs"]
    duration = time.monotonic() - started
    if not records:
        raise ValueError("at least one training epoch is required")
    guard_report = {"enabled": False, "reason": "not an official six-class A profile"}
    calibration_report = {"enabled": False, "reason": "not an official six-class A profile"}
    router_report = {"enabled": False, "reason": "not an official six-class A profile"}
    boundary_report = {"enabled": False, "reason": "not an official six-class A profile"}
    best_model.meta.pop("a_class_bias", None)
    best_model.meta.pop("a_drift_router", None)
    best_model.meta.pop("a_boundary_router", None)
    if a_pair_guard_supported(config["profile"], model.meta["classes"]):
        best_metrics, guard_report = fit_and_attach_a_guard(
            best_model, train, validation
        )
        best_metrics, calibration_report, router_report = fit_and_attach_a_class_bias(
            best_model, calibration_parent, train, config, validation
        )
        best_metrics, boundary_report = fit_and_attach_a_boundary_router(
            best_model, train, config, validation
        )
        best_model.meta["best_epoch"] = best_epoch
        best_model.validate()
    validation_stage_after = stage_metrics(best_model, validation)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected_steps = best_model.meta["steps"]
    # Keep selected weights, but make the checkpoint prove the requested continuation.
    best_model.meta["steps"] = model.meta["steps"]
    best_model.meta["epochs"] = model.meta["epochs"]
    best_model.meta["best_epoch"] = best_epoch
    best_model.validate()
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir(mode=0o700)
        checkpoint = staging / "checkpoint.npz"
        best_model.save(checkpoint)
        report = {"format": "contest.cpu-baseline-report.v1", "profile": config["profile"], "task": config["task"],
                  "purpose": "development_reference", "official_scoring_ready": False, "device": "cpu", "cpu_threads_requested": _THREADS,
                  "numpy_version": np.__version__, "python_version": platform.python_version(), "machine": platform.machine(), "stage_id": stage_id,
                  "seed": model.meta["seed"], "shuffle_seed": model.meta["shuffle_seed"],
                  "parameter_count": model.meta["parameter_count"], "input_features": len(model.meta["paths"]),
                  "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "profile_sha256": sha256(config_raw), "parent_checkpoint_sha256": parent,
                  "checkpoint_sha256": checkpoint_digest(checkpoint), "initial_steps": initial_steps,
                  "initial_epochs": initial_epochs, "final_steps": model.meta["steps"], "final_epochs": model.meta["epochs"],
                  "best_epoch": best_epoch, "best_steps": selected_steps, "selection_metric": selection_metric,
                  "training_seconds": duration, "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                  "validation_before": validation_before, "validation_after": best_metrics,
                  "validation_details_before": {"stage_proxy": validation_stage_before},
                  "validation_details_after": {"stage_proxy": validation_stage_after},
                  "validation_best": best_metrics, "validation_final": records[-1]["validation"],
                  "configuration": {"hidden": model.meta["hidden"], "activation": "tanh", "optimizer": "Adam",
                      "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                      "feature_clip": [-10.0, 10.0], "normalization": "initial_training_mean_std",
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "requested_epochs": count, "shuffle_seed": model.meta["shuffle_seed"],
                      "classes": model.meta["classes"],
                      "input_transform": model.meta.get("input_transform"),
                      "input_transform_blocks": model.meta.get("input_transform_blocks"),
                      "class_weighting": config.get("class_weighting"),
                      "max_class_weight": config.get("max_class_weight"),
                      "drift_router": bool(config.get("drift_router", False)),
                      "boundary_router": bool(config.get("boundary_router", False)),
                      "selection_metric": selection_metric},
                  "a_pair_guard": guard_report,
                  "a_class_bias": calibration_report,
                  "a_drift_router": router_report,
                  "a_boundary_router": boundary_report,
                  "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in (
                      "model.py", "data.py", "train.py", "predict.py", "a_pair_guard.py",
                      "a_class_bias.py", "a_drift_router.py", "a_boundary_router.py"
                  )},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        (staging / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        with (staging / "history.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps({"stage_id": stage_id, "seed": model.meta["seed"],
                    "shuffle_seed": model.meta["shuffle_seed"], **record}, allow_nan=False) + "\n")
        os.replace(staging, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="A, B, C or explicit profile JSON")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", help="Previous round checkpoint; preserve weights, Adam, normalization and epoch")
    continuation.add_argument("--from-baseline", help="Official/reference starting checkpoint; identical continuation semantics")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--shuffle-seed", type=int, help="Resume-safe batch-order seed; initialization seed is unchanged")
    parser.add_argument("--stage-id", default="baseline")
    parser.add_argument("--label-provenance", help="Required for B: JSON with status and method; declared approval is not verified here")
    parser.add_argument(
        "--allow-input-migration",
        action="store_true",
        help="Allow ONE declared input-representation migration when resuming a checkpoint "
        "that declares no transform (weights and Adam state preserved; normalisation refit "
        "from the public training split only).",
    )
    args = parser.parse_args()
    if args.epochs is not None and not 1 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        shuffle_seed=args.shuffle_seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance,
        allow_input_migration=args.allow_input_migration)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
