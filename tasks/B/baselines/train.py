"""Train or continue a CPU baseline from public train/validation JSONL only."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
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


def metrics(model, data):
    predicted = model.predict(data["x"])
    expected = data["y"]
    if model.meta["task"] == "classification":
        labels = predicted.argmax(axis=1)
        observed = sorted(set(expected.tolist()) | set(labels.tolist()))
        f1 = [2 * np.sum((labels == label) & (expected == label)) /
              (np.sum(labels == label) + np.sum(expected == label)) for label in observed]
        result = {"accuracy": float(np.mean(labels == expected)), "macro_f1": float(np.mean(f1))}
        if "SevereFault" in model.meta["classes"]:
            severe = model.meta["classes"].index("SevereFault")
            count = int(np.sum(expected == severe))
            result["severe_miss_rate"] = float(np.sum((expected == severe) & (labels != severe)) / count) if count else None
        return result
    error = predicted - expected
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}


def regression_details(model, data):
    predicted = model.predict(data["x"])
    expected = data["y"]
    error = predicted - expected
    centered_prediction = predicted - predicted.mean()
    centered_expected = expected - expected.mean()
    denominator = float(np.sum(centered_expected ** 2))
    correlation_denominator = math.sqrt(
        float(np.dot(centered_prediction, centered_prediction))
        * float(np.dot(centered_expected, centered_expected))
    )
    result = {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(1 - np.sum(error ** 2) / denominator) if denominator else None,
        "correlation": float(np.dot(centered_prediction, centered_expected) / correlation_denominator)
        if correlation_denominator else 0.0,
        "bias": float(np.mean(error)),
    }
    bearings = [item.get("bearing") for item in data.get("meta", [])] if data.get("meta") else []
    if bearings and all(isinstance(value, str) and value for value in bearings):
        per_bearing = {}
        for bearing in sorted(set(bearings)):
            indices = np.asarray([index for index, value in enumerate(bearings) if value == bearing])
            current_error = error[indices]
            current_prediction = predicted[indices]
            current_expected = expected[indices]
            current_centered_prediction = current_prediction - current_prediction.mean()
            current_centered_expected = current_expected - current_expected.mean()
            current_denominator = math.sqrt(
                float(np.dot(current_centered_prediction, current_centered_prediction))
                * float(np.dot(current_centered_expected, current_centered_expected))
            )
            per_bearing[bearing] = {
                "rows": int(len(indices)),
                "rmse": float(np.sqrt(np.mean(current_error ** 2))),
                "mae": float(np.mean(np.abs(current_error))),
                "correlation": float(np.dot(current_centered_prediction, current_centered_expected) / current_denominator)
                if current_denominator else 0.0,
            }
        result["per_bearing"] = per_bearing
        result["worst_bearing_rmse"] = max(item["rmse"] for item in per_bearing.values())
    return result


def sample_weights_from_config(config, data):
    kinds = config.get("sample_weighting", [])
    if isinstance(kinds, str):
        kinds = [kinds]
    if not isinstance(kinds, list) or any(value not in ("bearing_balanced", "rul_bin") for value in kinds):
        raise ValueError("unsupported sample weighting")
    weights = np.ones(len(data["y"]), dtype=np.float64)
    if "bearing_balanced" in kinds:
        bearings = [item.get("bearing") for item in data.get("meta", [])] if data.get("meta") else []
        if len(bearings) != len(weights) or any(not isinstance(value, str) or not value for value in bearings):
            raise ValueError("bearing-balanced weighting requires bearing metadata")
        counts = Counter(bearings)
        power = float(config.get("bearing_weight_power", 0.5))
        if not np.isfinite(power) or power < 0:
            raise ValueError("bearing_weight_power must be finite and nonnegative")
        weights *= np.asarray([1.0 / counts[value] for value in bearings]) ** power
    if "rul_bin" in kinds:
        bins = config.get("rul_bins", 10)
        if type(bins) is not int or not 2 <= bins <= 100:
            raise ValueError("rul_bins must be in 2..100")
        quantiles = np.quantile(data["y"], np.linspace(0, 1, bins + 1))
        assignment = np.searchsorted(quantiles[1:-1], data["y"], side="right")
        counts = Counter(assignment.tolist())
        power = float(config.get("rul_weight_power", 0.5))
        if not np.isfinite(power) or power < 0:
            raise ValueError("rul_weight_power must be finite and nonnegative")
        weights *= np.asarray([1.0 / counts[value] for value in assignment]) ** power
    weights /= weights.mean()
    return weights


def regression_selection_ok(details, config):
    minimum = config.get("minimum_bearing_correlation")
    if minimum is None or "per_bearing" not in details:
        return True
    minimum = float(minimum)
    return all(item["correlation"] >= minimum for item in details["per_bearing"].values())


def regression_metric(measured, details, config):
    """Which scalar decides the kept epoch.

    `rmse` optimises the row-weighted average, which on this dataset is dominated by a
    single long-life bearing. `worst_bearing_rmse` instead protects the worst bearing,
    which is the closest local proxy for the platform's "worst stage" dimension.
    """
    name = config.get("selection_metric") or "rmse"
    if name in ("rmse", "mae"):
        value = measured.get(name)
    elif name == "worst_bearing_rmse":
        value = details.get("worst_bearing_rmse") if isinstance(details, dict) else None
        if value is None and isinstance(details, dict):
            per_bearing = details.get("per_bearing") or {}
            if per_bearing:
                value = max(item["rmse"] for item in per_bearing.values())
    else:
        raise ValueError(f"unsupported regression selection metric {name!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"validation metric {name!r} is unavailable")
    return float(value)


def train_run(profile, train_path, validation_path, output, *, resume=None, epochs=None,
              learning_rate=None, batch_size=None, seed=None, stage_id="baseline", label_provenance=None,
              allow_input_migration=False):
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
    bearing_rul = config["profile"] == "B" and config["task"] == "regression"
    if bearing_rul and config.get("target_unit") != "minutes":
        raise ValueError("B RUL requires target_unit=minutes")
    if config["profile"] == "B" and config["task"] == "classification":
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
    if bearing_rul and resume and model.meta.get("target_unit") != "minutes":
        raise ValueError("B RUL checkpoint must use minutes")
    if resume and seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if resume and config["hidden"] != model.meta["hidden"]:
        raise ValueError("resume hidden width must match checkpoint; changing the profile does not migrate weights")
    if resume and config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    model.meta["profile"] = config["profile"]
    if bearing_rul:
        model.meta["target_unit"] = "minutes"
    transform = config.get("input_transform")
    if transform is not None:
        checkpoint_transform = model.meta.get("input_transform") if resume else None
        if resume and checkpoint_transform != transform:
            if allow_input_migration and checkpoint_transform is None:
                # One declared representation migration: weights and Adam are preserved
                # 1:1, only the stored normalisation is refit, and only from the public
                # training split.
                model.configure_input_transform(
                    transform,
                    mask=config.get("feature_mask"),
                    training_x=train["x"],
                )
                model.meta["representation_migration"] = True
            elif checkpoint_transform != transform:
                raise ValueError(
                    "resume must preserve the checkpoint input transform and scaling state"
                )
        elif not resume:
            model.configure_input_transform(
                transform,
                mask=config.get("feature_mask"),
                training_x=train["x"],
            )
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    model.validate()
    count = config["epochs"] if epochs is None else epochs
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("epochs must be in 1..10000")
    initial_steps, initial_epochs = model.meta["steps"], model.meta["epochs"]
    validation_before = metrics(model, validation)
    details_before = regression_details(model, validation) if config["task"] == "regression" else None
    sample_weights = sample_weights_from_config(config, train)
    best_model = deepcopy(model)
    best_metrics = validation_before
    best_details = details_before
    best_epoch = initial_epochs
    started = time.monotonic()
    records = []
    for _ in range(count):
        loss = model.fit(
            train["x"], train["y"], 1, sample_weight=sample_weights,
            trainable=config.get("trainable_parameters"),
        )[0]
        measured = metrics(model, validation)
        details = regression_details(model, validation) if config["task"] == "regression" else None
        records.append({"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss,
                        "validation": measured, "details": details})
        criterion = (regression_selection_ok(details, config) and regression_metric(measured, details, config) < regression_metric(best_metrics, best_details, config)
                     if config["task"] == "regression" else measured["macro_f1"] > best_metrics["macro_f1"])
        if criterion:
            best_model, best_metrics, best_details, best_epoch = deepcopy(model), measured, details, model.meta["epochs"]
    duration = time.monotonic() - started
    if not records:
        raise ValueError("at least one training epoch is required")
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
                  "numpy_version": np.__version__, "python_version": platform.python_version(), "machine": platform.machine(), "stage_id": stage_id, "seed": model.meta["seed"],
                  "parameter_count": model.meta["parameter_count"], "input_features": len(model.meta["paths"]),
                  "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "profile_sha256": sha256(config_raw), "parent_checkpoint_sha256": parent,
                  "checkpoint_sha256": checkpoint_digest(checkpoint), "initial_steps": initial_steps,
                  "initial_epochs": initial_epochs, "final_steps": model.meta["steps"], "final_epochs": model.meta["epochs"],
                  "best_epoch": best_epoch, "best_steps": selected_steps, "selection_metric": "rmse",
                  "training_seconds": duration, "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                  "validation_before": validation_before, "validation_after": best_metrics,
                  "validation_details_before": details_before, "validation_details_after": best_details,
                  "validation_final": records[-1]["validation"], "validation_details_final": records[-1]["details"],
                  "configuration": {"hidden": model.meta["hidden"], "activation": "tanh", "optimizer": "Adam",
                      "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                      "feature_clip": [-10.0, 10.0], "normalization": "initial_training_mean_std",
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "requested_epochs": count, "classes": model.meta["classes"],
                      "input_transform": model.meta.get("input_transform"),
                      "feature_mask": model.meta.get("feature_mask"),
                      "sample_weighting": config.get("sample_weighting", []),
                      "bearing_weight_power": config.get("bearing_weight_power"),
                      "trainable_parameters": config.get("trainable_parameters"),
                      "rul_bins": config.get("rul_bins"),
                      "rul_weight_power": config.get("rul_weight_power"),
                      "minimum_bearing_correlation": config.get("minimum_bearing_correlation")},
                  "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in ("model.py", "data.py", "train.py", "predict.py")},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        if bearing_rul:
            report.update(target_unit="minutes", target_origin="remaining_time_from_lifecycle",
                target_definition="(last_snapshot - current_snapshot) * 1 minute; last observed snapshot has RUL 0")
        (staging / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        with (staging / "history.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps({"stage_id": stage_id, "seed": model.meta["seed"], **record}, allow_nan=False) + "\n")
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
    parser.add_argument("--stage-id", default="baseline")
    parser.add_argument("--label-provenance", help="Required only for historical B classification profiles: JSON with status and method")
    parser.add_argument(
        "--allow-input-migration",
        action="store_true",
        help="Allow ONE declared input-representation migration when resuming a checkpoint "
        "that declares no transform (weights and Adam preserved; normalisation refit from "
        "the public training split only).",
    )
    args = parser.parse_args()
    if args.epochs is not None and not 1 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance,
        allow_input_migration=args.allow_input_migration)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
