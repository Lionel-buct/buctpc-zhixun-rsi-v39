"""Platform-like local trial simulation using real checkpoints and public data.

The simulator drives the same continuation, packaging, prediction probe, and metric
gate as ``contest_submission``. It evaluates every candidate on the public validation
split and keeps the parent when the gate rejects the candidate. It cannot reproduce
hidden-test scores, but it can catch continuation, runtime, timeout, rollback, and
regression failures before another official submission is built.

Example:
    python simulate_trial.py --task B --parent /path/to/checkpoint.npz --rounds 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

APP = Path("/app") if Path("/app/harness.py").is_file() else Path(__file__).resolve().parent
sys.path.insert(0, str(APP))

import contest_submission as cs  # noqa: E402


class SimulationError(RuntimeError):
    """Raised when the simulator cannot construct a trustworthy local trial."""


class _Receipt:
    def __init__(self, call_id: str, message: dict[str, Any]):
        self.call_id = call_id
        self.response = {"choices": [{"message": message}]}


class Artifact:
    def __init__(
        self,
        artifact_id: str,
        directory: Path,
        code_paths: list[str],
        checkpoint_sha: str,
        *,
        checkpoint_name: str = "checkpoint.npz",
    ):
        self.artifact_id = artifact_id
        self.directory = Path(directory)
        self.code_paths = list(code_paths)
        self.checkpoint_sha = checkpoint_sha
        self.checkpoint_name = checkpoint_name

    @property
    def checkpoint_sha256(self) -> str:
        return self.checkpoint_sha

    @property
    def checkpoint_path(self) -> Path:
        return self.directory / self.checkpoint_name

    @property
    def descriptor(self) -> dict[str, Any]:
        return {
            "checkpoint_paths": [self.checkpoint_name],
            "code_paths": list(self.code_paths),
        }

    def path(self, relative: str) -> str:
        return str(self.directory / str(relative).replace("\\", "/"))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SimulationError(f"{name} is not numeric")
    number = float(value)
    if not math.isfinite(number):
        raise SimulationError(f"{name} is not finite")
    return number


def _runtime_base(task: str, runtime_dir: Path) -> tuple[Path, bool, Path | None]:
    runtime_dir = Path(runtime_dir)
    fallback = APP / "tasks" / task / "baselines"
    if task == "C":
        correction = runtime_dir / "correction.json"
        if correction.is_file() and not correction.is_symlink():
            missing = [
                name
                for name in cs.C_RUNTIME_FILES
                if not (runtime_dir / name).is_file()
            ]
            if missing:
                raise SimulationError(
                    "C candidate runtime is incomplete: " + ", ".join(missing)
                )
            return runtime_dir, True, correction
    required = ("model.py", "data.py")
    if all((runtime_dir / name).is_file() for name in required):
        return runtime_dir, False, None
    return fallback, False, None


def _read_inputs(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        inputs = row.get("inputs") if isinstance(row, dict) else None
        if not isinstance(inputs, dict):
            raise SimulationError(f"{path}:{number}: inputs must be an object")
        rows.append(inputs)
    return rows


def _classification_metrics(
    classes: list[str], expected: Any, prediction: Any
) -> dict[str, Any]:
    import numpy as np

    labels = np.asarray(prediction).argmax(axis=1)
    expected = np.asarray(expected, dtype=np.int64)
    evaluated_labels = list(range(len(classes)))
    if np.any(expected < 0) or np.any(expected >= len(classes)):
        raise SimulationError("classification target is outside checkpoint classes")
    if np.any(labels < 0) or np.any(labels >= len(classes)):
        raise SimulationError("classification prediction is outside checkpoint classes")
    f1_values: list[float] = []
    per_class: dict[str, float] = {}
    for label in evaluated_labels:
        true_positive = np.sum((labels == label) & (expected == label))
        denominator = np.sum(labels == label) + np.sum(expected == label)
        score = float(2 * true_positive / denominator) if denominator else 0.0
        f1_values.append(score)
        per_class[classes[label]] = score
    return {
        "rows": int(len(expected)),
        "accuracy": float(np.mean(labels == expected)),
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "per_class_f1": per_class,
        "macro_f1_denominator": len(evaluated_labels),
    }


def _regression_metrics(expected: Any, prediction: Any) -> dict[str, Any]:
    import numpy as np

    expected = np.asarray(expected, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if prediction.shape != expected.shape:
        raise SimulationError("regression prediction shape does not match targets")
    if not np.all(np.isfinite(prediction)) or np.any(prediction < 0):
        raise SimulationError("regression predictions must be finite and nonnegative")
    error = prediction - expected
    nasa_penalty = np.where(
        error > 0,
        np.exp(np.minimum(error / 10.0, 700.0)) - 1,
        np.exp(np.minimum(-error / 13.0, 700.0)) - 1,
    )
    nasa_mean = float(np.mean(nasa_penalty))
    return {
        "rows": int(len(expected)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "overprediction_rate": float(np.mean(error > 0)),
        "nasa_mean_penalty": nasa_mean if math.isfinite(nasa_mean) else None,
    }


def _validation_stage_labels(task: str, validation_path: Path) -> list[str]:
    """Build deterministic local proxy stages from public row provenance."""
    groups: list[str] = []
    for number, line in enumerate(
        Path(validation_path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise SimulationError(
                f"{validation_path}:{number}: validation row must be an object"
            )
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        if task == "A":
            value = meta.get("source_batch")
            if type(value) is int:
                label = f"batch_{value:02d}"
            elif value is not None and str(value).strip():
                label = f"batch_{str(value).strip()}"
            else:
                label = "all_public_rows"
        elif task == "B":
            value = meta.get("bearing") or meta.get("source")
            label = str(value).strip() if value is not None else "all_public_rows"
        else:
            value = meta.get("source_subset")
            if value is None:
                identifier = str(row.get("id") or "")
                match = re.match(r"(fd00[1-4])", identifier, re.I)
                value = match.group(1).upper() if match else None
            label = str(value).strip() if value is not None else "all_public_rows"
        groups.append(label or "all_public_rows")
    if not groups:
        raise SimulationError("public validation has no rows")
    totals = {name: groups.count(name) for name in set(groups)}
    seen: dict[str, int] = {}
    labels: list[str] = []
    for group in groups:
        ordinal = seen.get(group, 0)
        seen[group] = ordinal + 1
        if task in {"A", "B"} and group != "all_public_rows":
            band = min(2, int(ordinal * 3 / totals[group])) + 1
            labels.append(f"{group}_phase_{band}")
        else:
            labels.append(group)
    return labels


def _stage_metric_map(
    task: str,
    classes: list[str],
    expected: Any,
    prediction: Any,
    labels: list[str],
) -> dict[str, dict[str, Any]]:
    import numpy as np

    if len(labels) != len(expected):
        raise SimulationError("stage proxy labels do not match validation rows")
    output: dict[str, dict[str, Any]] = {}
    for name in sorted(set(labels)):
        indices = np.asarray(
            [index for index, label in enumerate(labels) if label == name],
            dtype=np.int64,
        )
        stage_prediction = np.asarray(prediction)[indices]
        stage_expected = np.asarray(expected)[indices]
        if task == "A":
            output[name] = _classification_metrics(
                classes, stage_expected, stage_prediction
            )
        else:
            output[name] = _regression_metrics(stage_expected, stage_prediction)
    return output


def _stage_primary(task: str) -> str:
    return "macro_f1" if task == "A" else "rmse"


def _compare_stage_proxies(
    task: str,
    baseline: dict[str, Any] | None,
    selected: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare public stage proxies without inventing official reference values."""
    primary = _stage_primary(task)
    baseline = baseline or {}
    selected = selected or {}
    stages: dict[str, dict[str, Any]] = {}
    for name in sorted(set(baseline) & set(selected)):
        before = baseline[name].get(primary)
        after = selected[name].get(primary)
        if not isinstance(before, (int, float)) or isinstance(before, bool):
            continue
        if not isinstance(after, (int, float)) or isinstance(after, bool):
            continue
        before = float(before)
        after = float(after)
        if before == 0.0:
            relative = 0.0 if after == 0.0 else math.copysign(float("inf"), after - before)
        elif task == "A":
            relative = (after - before) / abs(before)
        else:
            relative = (before - after) / abs(before)
        stages[name] = {
            "rows": int(selected[name].get("rows") or baseline[name].get("rows") or 0),
            "baseline": before,
            "selected": after,
            "relative_improvement_proxy": relative,
            "negative_gain_proxy": relative < -1e-12,
        }
    values = [
        float(stage["relative_improvement_proxy"])
        for stage in stages.values()
        if math.isfinite(float(stage["relative_improvement_proxy"]))
    ]
    worst_name = None
    if stages:
        worst_name = min(
            stages,
            key=lambda name: float(stages[name]["relative_improvement_proxy"]),
        )
    mean_value = sum(values) / len(values) if values else None
    return {
        "method": "local public-data stage proxy; source group is used because official per-stage baseline/reference values are not available",
        "official_gain_available": False,
        "primary_metric": primary,
        "stages": stages,
        "negative_stage_count": sum(
            int(bool(stage["negative_gain_proxy"])) for stage in stages.values()
        ),
        "worst_stage": worst_name,
        "worst_relative_improvement_proxy": (
            float(stages[worst_name]["relative_improvement_proxy"])
            if worst_name is not None
            else None
        ),
        "mean_relative_improvement_proxy": mean_value,
        "clipped_mean_relative_improvement_proxy": (
            min(1.0, max(0.0, mean_value)) if mean_value is not None else None
        ),
    }


def evaluate_checkpoint(
    task: str,
    checkpoint: Path,
    runtime_dir: Path,
    validation_path: Path,
) -> dict[str, Any]:
    """Evaluate a real checkpoint through its submitted prediction runtime."""
    import numpy as np

    task = task.upper()
    if task not in cs.AGENT_TASKS:
        raise SimulationError(f"unsupported task: {task}")
    checkpoint = Path(checkpoint)
    runtime_dir = Path(runtime_dir)
    validation_path = Path(validation_path)
    if checkpoint.is_symlink() or not checkpoint.is_file():
        raise SimulationError(f"checkpoint is not a regular file: {checkpoint}")
    if validation_path.is_symlink() or not validation_path.is_file():
        raise SimulationError(f"public validation data is missing: {validation_path}")

    base_dir, with_correction, correction_path = _runtime_base(task, runtime_dir)
    model_module, data_module, model, correction_module, correction = (
        cs._cached_model_runtime(
            base_dir,
            checkpoint,
            with_correction=with_correction,
            correction_path=correction_path,
        )
    )
    metadata = cs._checkpoint_metadata(model)
    if metadata.get("task") not in cs.TASKS:
        raise SimulationError("checkpoint task metadata is invalid")
    if (metadata["task"] == "classification") != (task == "A"):
        raise SimulationError("checkpoint task does not match the requested task")

    classes = metadata.get("classes") or []
    if metadata["task"] == "classification" and (
        not isinstance(classes, list)
        or not classes
        or any(not isinstance(item, str) or not item for item in classes)
    ):
        raise SimulationError("classification checkpoint classes are invalid")
    dataset = data_module.read_dataset(
        validation_path,
        metadata["task"],
        classes,
        metadata.get("paths"),
    )
    if dataset.get("paths") != metadata.get("paths"):
        raise SimulationError("validation feature schema does not match the checkpoint")
    prediction = np.asarray(model.predict(dataset["x"]))
    if with_correction:
        if correction_module is None or correction is None:
            raise SimulationError("C correction runtime did not load")
        inputs = _read_inputs(validation_path)
        if len(inputs) != len(prediction):
            raise SimulationError("C correction input rows differ from predictions")
        prediction = np.asarray(
            [
                correction_module.apply_correction(float(value), row, correction)
                for value, row in zip(prediction, inputs, strict=True)
            ],
            dtype=np.float64,
        )

    if metadata["task"] == "classification":
        metrics = _classification_metrics(classes, dataset["y"], prediction)
    else:
        metrics = _regression_metrics(dataset["y"], prediction)
    stage_labels = _validation_stage_labels(task, validation_path)
    metrics["stage_proxy"] = _stage_metric_map(
        task,
        classes,
        dataset["y"],
        prediction,
        stage_labels,
    )
    metrics["validation_sha256"] = dataset.get("sha256")
    metrics["runtime_dir"] = str(base_dir)
    metrics["correction_applied"] = bool(with_correction)
    for name, value in list(metrics.items()):
        if name in {
            "per_class_f1",
            "stage_proxy",
            "validation_sha256",
            "runtime_dir",
            "correction_applied",
        }:
            continue
        if isinstance(value, float):
            metrics[name] = _finite(value, name)
    return metrics


def _metric_summary(value: dict[str, Any]) -> dict[str, float]:
    return {
        name: float(value[name])
        for name in ("macro_f1", "accuracy", "rmse", "mae")
        if isinstance(value.get(name), (int, float))
        and not isinstance(value.get(name), bool)
    }


class Host:
    """Bounded host adapter with real public-validation metric measurement."""

    def __init__(self, task: str, parent: Path):
        self._task = task
        parent = Path(parent)
        self.parent_dir = parent.parent if parent.is_file() else parent
        self.parent_checkpoint = parent if parent.is_file() else parent / "checkpoint.npz"
        if self.parent_checkpoint.is_symlink() or not self.parent_checkpoint.is_file():
            raise SimulationError(
                f"parent checkpoint is missing: {self.parent_checkpoint}"
            )
        parent_sha = cs._file_sha256(self.parent_checkpoint)
        self.current = Artifact(
            f"{task}-parent",
            self.parent_dir,
            [],
            parent_sha,
            checkpoint_name=self.parent_checkpoint.name,
        )
        self.artifacts: dict[str, Artifact] = {
            self.current.artifact_id: self.current
        }
        self.validation_path = APP / "tasks" / task / "public" / "validation.jsonl"
        self.metric = evaluate_checkpoint(
            task,
            self.parent_checkpoint,
            self.parent_dir,
            self.validation_path,
        )
        self.log: list[dict[str, Any]] = []
        self.round_index = 0
        self.call_ids: list[str] = []
        self.history_ids: list[str] = []
        self.finished: dict[str, Any] | None = None
        self._calls = 0
        self._candidate_id: str | None = None
        self._candidate_changed = False
        self.frame: dict[str, Any] = {}

    @property
    def dataset_key(self) -> str:
        return self._task

    @property
    def max_output_tokens(self) -> int:
        return 4096

    @property
    def wall_seconds(self) -> int:
        return 3600

    @property
    def task(self) -> dict[str, Any]:
        return self.task_contract

    @property
    def parent(self) -> Artifact:
        return self.current

    def new_round(self, index: int) -> None:
        self.round_index = index
        self.call_ids = []
        self.history_ids = []
        self.finished = None
        self._calls = 0
        self._candidate_id = None
        self._candidate_changed = False
        self.frame = {"current_validation": _metric_summary(self.metric)}
        self.task_contract = {
            "task": "classification" if self._task == "A" else "regression",
            "public_projection": {
                "train_path": str(
                    APP / "tasks" / self._task / "public" / "train.jsonl"
                ),
                "validation_path": str(self.validation_path),
            },
        }

    def history(self) -> list[dict[str, Any]]:
        self.history_ids = [record["id"] for record in self.log]
        return list(self.log)

    def model(self, messages: list[dict[str, Any]], **kwargs: Any) -> _Receipt:
        self._calls += 1
        call_id = f"{self._task}-round-{self.round_index:02d}-model-{self._calls}"
        self.call_ids.append(call_id)
        proposal = {
            "diagnosis": f"local trial simulation round {self.round_index}",
            "hypothesis": "one conservative continuation epoch",
            "change_summary": "train the current inherited code unchanged",
            "configuration": {
                "epochs": int(os.environ.get("SIMULATE_EPOCHS", "1")),
                "learning_rate": float(
                    os.environ.get("SIMULATE_LEARNING_RATE", "0.001")
                ),
            },
            "edits": [],
        }
        return _Receipt(call_id, {"content": json.dumps(proposal)})

    def submit_candidate(self, directory: Path, **kwargs: Any) -> dict[str, Any]:
        started = time.monotonic()
        directory = Path(directory)
        artifact_id = f"{self._task}-round-{self.round_index:02d}-candidate"
        checkpoint = directory / "checkpoint.npz"
        checkpoint_sha = cs._file_sha256(checkpoint)
        code_paths = list(kwargs.get("code_paths") or [])
        artifact = Artifact(
            artifact_id,
            directory,
            code_paths,
            checkpoint_sha,
        )
        self.artifacts[artifact_id] = artifact
        self._candidate_changed = checkpoint_sha != self.current.checkpoint_sha
        metrics = evaluate_checkpoint(
            self._task,
            checkpoint,
            directory,
            self.validation_path,
        )
        self.metric = metrics
        self._candidate_id = artifact_id
        self._measurement_seconds = time.monotonic() - started
        return {
            "artifact_id": artifact_id,
            "summary": _metric_summary(metrics),
        }

    def state_workspace(self, path: Path) -> Path:
        Path(path).mkdir(parents=True, exist_ok=True)
        return Path(path)

    def save_state(self, state: Any) -> None:
        return None

    def finish(self, **kwargs: Any) -> None:
        self.finished = kwargs

    def advance(self) -> None:
        selected = (self.finished or {}).get(
            "selected_artifact_id", self.current.artifact_id
        )
        if selected not in self.artifacts:
            raise SimulationError(f"selected artifact is unknown: {selected}")
        parent_id = self.current.artifact_id
        self.current = self.artifacts[selected]
        meta = self._meta(self.current)
        configuration = (self.finished or {}).get("configuration") or {}
        reason = str((self.finished or {}).get("reason") or "")
        failure = str(configuration.get("failure_type") or "")
        accepted = selected != parent_id
        candidate_metrics = self.metric
        selected_metrics = candidate_metrics
        self.log.append(
            {
                "id": f"{self._task}-round-{self.round_index:02d}",
                "round": self.round_index,
                "parent_artifact_id": parent_id,
                "candidate_artifact_id": self._candidate_id,
                "selected_artifact_id": selected,
                "accepted": accepted,
                "safe_parent_retained": not accepted,
                "failure_type": failure or None,
                "reason": reason,
                "checkpoint_name": self.current.checkpoint_name,
                "checkpoint_sha256": self.current.checkpoint_sha256,
                "steps": meta.get("steps") if meta else None,
                "epochs": meta.get("epochs") if meta else None,
                "model_calls": list(self.call_ids),
                "checkpoint_changed": bool(self._candidate_changed),
                "training_seconds": configuration.get("training_seconds"),
                "measurement_seconds": getattr(self, "_measurement_seconds", None),
                "candidate_metrics": candidate_metrics,
                "metrics_after": selected_metrics,
                "configuration": configuration,
            }
        )
        if not accepted:
            self.metric = evaluate_checkpoint(
                self._task,
                self.current.checkpoint_path,
                self.current.directory,
                self.validation_path,
            )
            self.log[-1]["metrics_after"] = self.metric

    @staticmethod
    def _meta(artifact: Artifact) -> dict[str, Any] | None:
        try:
            import numpy as np

            if not artifact.checkpoint_path.is_file():
                return None
            with np.load(artifact.checkpoint_path, allow_pickle=False) as data:
                return json.loads(str(data["metadata"]))
        except Exception:  # noqa: BLE001 - progress metadata is diagnostic only
            return None


def simulate(task: str, parent: Path, rounds: int, output: Path) -> dict[str, Any]:
    task = task.upper()
    if task not in cs.AGENT_TASKS:
        raise SimulationError(f"task must be one of A, B, C: {task}")
    if not 1 <= rounds <= 10:
        raise SimulationError("rounds must be in 1..10")
    output = Path(output).resolve()
    if output.exists():
        raise SimulationError(f"output directory already exists: {output}")
    output.mkdir(parents=True)
    work = output / "work"
    work.mkdir()
    os.environ["CONTEST_WORK"] = str(work)
    os.environ.setdefault("CONTEST_DATA_CACHE_DIR", str(output / "data-cache"))
    os.environ.setdefault("CONTEST_AGENT_MODE", "repo")
    os.environ.setdefault("CONTEST_AGENT_TOOLS", "0")
    os.environ.setdefault("CONTEST_AGENT_MAX_STEPS", "2")

    host = Host(task, parent)
    report: dict[str, Any] = {
        "format": "contest.local-trial-simulation.v1",
        "created_at": _utc_now(),
        "task": task,
        "rounds_requested": rounds,
        "parent_checkpoint": str(Path(parent)),
        "parent_checkpoint_sha256": host.current.checkpoint_sha256,
        "initial_metrics": host.metric,
        "limitations": [
            "Uses public validation data, not hidden trial or final-test data.",
            "Simulation metrics estimate behavior but do not predict leaderboard scores.",
            "Stage proxies use source groups because official per-stage baseline and reference values are unavailable locally.",
            "Relative stage improvement is normalized by the local parent value, not by the official baseline-to-reference range.",
            "The official platform remains the source of truth for valid submissions.",
        ],
        "rounds": [],
    }
    for index in range(1, rounds + 1):
        host.new_round(index)
        before_full = host.metric
        before = _metric_summary(host.metric)
        cs.train(host)
        host.advance()
        entry = host.log[-1]
        entry["metrics_before"] = before
        entry["stage_proxy_comparison"] = _compare_stage_proxies(
            task,
            before_full.get("stage_proxy"),
            entry["metrics_after"].get("stage_proxy"),
        )
        report["rounds"].append(entry)
        accepted_text = "accepted" if entry["accepted"] else "rolled back"
        print(
            f"[round {index:02d}] {accepted_text} "
            f"before={before} after={entry['metrics_after']} "
            f"stage_negative={entry['stage_proxy_comparison']['negative_stage_count']} "
            f"worst_stage={entry['stage_proxy_comparison']['worst_stage']} "
            f"steps={entry['steps']}",
            flush=True,
        )
    report["completed_at"] = _utc_now()
    report["final_checkpoint_sha256"] = host.current.checkpoint_sha256
    report["final_metrics"] = _metric_summary(host.metric)
    report["accepted_rounds"] = sum(
        int(bool(entry.get("accepted"))) for entry in report["rounds"]
    )
    report["safe_parent_retentions"] = sum(
        int(bool(entry.get("safe_parent_retained"))) for entry in report["rounds"]
    )
    report["stage_proxy_final"] = _compare_stage_proxies(
        task,
        report["initial_metrics"].get("stage_proxy"),
        host.metric.get("stage_proxy"),
    )
    accepted_negative = sum(
        int(entry["stage_proxy_comparison"]["negative_stage_count"])
        for entry in report["rounds"]
        if entry.get("accepted")
    )
    report["accepted_stage_negative_observations"] = accepted_negative
    report["selection_checks"] = {
        "completed_requested_rounds": len(report["rounds"]) == rounds,
        "no_final_stage_regression_proxy": (
            report["stage_proxy_final"]["negative_stage_count"] == 0
        ),
        "no_accepted_stage_regression_proxy": accepted_negative == 0,
        "official_stage_gain_score_available": False,
    }
    _write_json(output / "trial_simulation.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("A", "B", "C"), required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=1)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    parser.add_argument(
        "--output",
        type=Path,
        default=APP / "simulation_runs" / f"trial-{timestamp}",
    )
    args = parser.parse_args(argv)
    try:
        report = simulate(args.task, args.parent, args.rounds, args.output)
    except Exception as exc:  # noqa: BLE001 - CLI must retain a concise failure
        print(f"[simulate] FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        f"[simulate] PASS final={report['final_metrics']} "
        f"accepted={report['accepted_rounds']} "
        f"report={args.output / 'trial_simulation.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
