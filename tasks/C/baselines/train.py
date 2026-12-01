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


def metrics(model, data, predicted=None):
    if predicted is None:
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


def regression_details(model, data, predicted=None):
    if predicted is None:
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
    nasa_penalty = np.where(error > 0, np.exp(error / 10.0) - 1, np.exp(-error / 13.0) - 1)
    result = {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(1 - np.sum(error ** 2) / denominator) if denominator else None,
        "correlation": float(np.dot(centered_prediction, centered_expected) / correlation_denominator)
        if correlation_denominator else 0.0,
        "nasa_mean_penalty": float(np.mean(nasa_penalty)),
        "overprediction_rate": float(np.mean(error > 0)),
        "bias": float(np.mean(error)),
    }
    subsets = [item.get("source_subset") for item in data.get("meta", [])] if data.get("meta") else []
    if subsets and all(isinstance(value, str) and value for value in subsets):
        per_subset = {}
        for subset in sorted(set(subsets)):
            indices = np.asarray([index for index, value in enumerate(subsets) if value == subset])
            current_error = error[indices]
            current_penalty = np.where(current_error > 0, np.exp(current_error / 10.0) - 1,
                                    np.exp(-current_error / 13.0) - 1)
            per_subset[subset] = {
                "rows": int(len(indices)),
                "rmse": float(np.sqrt(np.mean(current_error ** 2))),
                "mae": float(np.mean(np.abs(current_error))),
                "nasa_mean_penalty": float(np.mean(current_penalty)),
                "overprediction_rate": float(np.mean(current_error > 0)),
            }
        result["per_subset"] = per_subset
        result["worst_subset_rmse"] = float(max(item["rmse"] for item in per_subset.values()))
    return result


def regression_metric(measured, details, config):
    """Which scalar decides the kept epoch.

    `rmse` is the row-weighted average, which on the merged FD001-FD004 stream is
    dominated by the largest and easiest subset. `worst_subset_rmse` protects the worst
    operating subset, the closest local proxy for the platform's "worst stage".
    """
    name = config.get("selection_metric") or "rmse"
    if name in ("rmse", "mae"):
        value = measured.get(name)
    elif name == "worst_subset_rmse":
        value = details.get("worst_subset_rmse") if isinstance(details, dict) else None
        if value is None and isinstance(details, dict):
            per_subset = details.get("per_subset") or {}
            if per_subset:
                value = max(item["rmse"] for item in per_subset.values())
    else:
        raise ValueError(f"unsupported regression selection metric {name!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"validation metric {name!r} is unavailable")
    return float(value)


def sample_weights_from_config(config, data):
    kinds = config.get("sample_weighting", [])
    if isinstance(kinds, str):
        kinds = [kinds]
    if not isinstance(kinds, list) or any(value not in ("subset_balanced", "rul_bin") for value in kinds):
        raise ValueError("unsupported sample weighting")
    weights = np.ones(len(data["y"]), dtype=np.float64)
    if "subset_balanced" in kinds:
        subsets = [item.get("source_subset") for item in data.get("meta", [])] if data.get("meta") else []
        if len(subsets) != len(weights) or any(not isinstance(value, str) or not value for value in subsets):
            raise ValueError("subset-balanced weighting requires source_subset metadata")
        counts = Counter(subsets)
        power = float(config.get("subset_weight_power", 0.5))
        if not np.isfinite(power) or power < 0:
            raise ValueError("subset_weight_power must be finite and nonnegative")
        weights *= np.asarray([1.0 / counts[value] for value in subsets]) ** power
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


def train_run(profile, train_path, validation_path, output, *, resume=None, epochs=None,
              learning_rate=None, batch_size=None, seed=None, stage_id="baseline", label_provenance=None):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a new directory; previous rounds are never overwritten")
    run_started = time.monotonic()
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
    raw_cache_dir = os.environ.get("CONTEST_DATA_CACHE_DIR")
    cache_dir = raw_cache_dir if config["profile"] == "C" and raw_cache_dir else None
    train_load_started = time.monotonic()
    train = read_dataset(
        train_path, config["task"], classes, cache_dir=cache_dir
    )
    train_load_seconds = time.monotonic() - train_load_started
    validation_load_started = time.monotonic()
    validation = read_dataset(
        validation_path,
        config["task"],
        classes,
        train["paths"],
        cache_dir=cache_dir,
    )
    validation_load_seconds = time.monotonic() - validation_load_started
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
    transform = config.get("input_transform")
    if transform is not None:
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
    validation_predicted = model.predict(validation["x"])
    validation_before = metrics(model, validation, predicted=validation_predicted)
    details_before = (
        regression_details(model, validation, predicted=validation_predicted)
        if config["task"] == "regression" else None
    )
    sample_weights = sample_weights_from_config(config, train)
    asymmetric_weight = config.get("asymmetric_weight", 1.0)
    best_model = deepcopy(model)
    best_metrics = validation_before
    best_details = details_before
    best_epoch = initial_epochs
    started = time.monotonic()
    records = []
    for _ in range(count):
        loss = model.fit(
            train["x"], train["y"], 1,
            sample_weight=sample_weights, asymmetric_weight=asymmetric_weight,
        )[0]
        validation_predicted = model.predict(validation["x"])
        measured = metrics(model, validation, predicted=validation_predicted)
        details = (
            regression_details(model, validation, predicted=validation_predicted)
            if config["task"] == "regression" else None
        )
        records.append({"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss,
                        "validation": measured, "details": details})
        criterion = (regression_metric(measured, details, config) < regression_metric(best_metrics, best_details, config)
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
                  "timings": {
                      "train_data_load_seconds": train_load_seconds,
                      "validation_data_load_seconds": validation_load_seconds,
                      "training_seconds": duration,
                      "train_cache_hit": bool(train.get("cache_hit", False)),
                      "validation_cache_hit": bool(
                          validation.get("cache_hit", False)
                      ),
                      "cache_enabled": cache_dir is not None,
                      "total_seconds_before_save": time.monotonic() - run_started,
                  },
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
                      "subset_weight_power": config.get("subset_weight_power"),
                      "rul_bins": config.get("rul_bins"),
                      "rul_weight_power": config.get("rul_weight_power"),
                      "asymmetric_weight": asymmetric_weight},
                  "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in ("model.py", "data.py", "train.py", "predict.py")},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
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
    parser.add_argument("--label-provenance", help="Required for B: JSON with status and method; declared approval is not verified here")
    args = parser.parse_args()
    if args.epochs is not None and not 1 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
