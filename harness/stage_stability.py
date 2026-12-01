"""Auditable stage-stability policy for the contest Harness.

The policy consumes only the real platform history supplied to the round and the
public train/validation metrics already produced by the continuation trainer. It
does not discover, infer, or invent history identifiers, and it never reads hidden
labels or external data.

The skill has two jobs:

1. Apply a conservative training guard. B round 1 uses the verified one-epoch,
   128-batch, 0.001-learning-rate recipe; B round 3 onward freezes the input and
   hidden layers, training only w2/b2 at 0.0003. Other tasks keep the planner
   choice unless explicit prior history shows repeated rejections.
2. Produce a compact experiment record containing the cited history IDs, plan,
   public metric deltas, optional B per-bearing proxy, resource cost, and final
   accept/rollback decision.

B per-bearing values are a local selection proxy, not the platform's hidden stage
score. Official stage gains are unavailable inside the participant Harness.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


POLICY_VERSION = "stage-stability-v2"
RECORD_FORMAT = "contest.stage-stability-record.v1"
PRIMARY_METRIC = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
SECONDARY_METRIC = {"A": "accuracy", "B": "mae", "C": "mae"}
METRIC_KEYS = ("macro_f1", "accuracy", "rmse", "mae")


class StageSkillError(RuntimeError):
    """Raised when the stage policy cannot cite trustworthy visible history."""


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _metric_snapshot(value: Any) -> dict[str, float]:
    result: dict[str, float] = {}

    def visit(item: Any, depth: int) -> None:
        if depth > 3 or not isinstance(item, dict):
            return
        for name in METRIC_KEYS:
            if name not in result:
                number = _finite(item.get(name))
                if number is not None:
                    result[name] = number
        for child in item.values():
            if isinstance(child, dict):
                visit(child, depth + 1)

    visit(value, 0)
    return result


def _record_metrics(record: dict[str, Any]) -> dict[str, float]:
    for key in ("metrics_after", "validation_after", "metrics", "measurement"):
        metrics = _metric_snapshot(record.get(key))
        if metrics:
            return metrics
    return {}


def _record_round(record: dict[str, Any]) -> int | None:
    for key in ("round_index", "round"):
        value = record.get(key)
        if type(value) is int and value >= 1:
            return value
    configuration = record.get("configuration")
    if isinstance(configuration, dict):
        value = configuration.get("round_index")
        if type(value) is int and value >= 1:
            return value
    return None


def _record_configuration(record: dict[str, Any]) -> dict[str, Any]:
    raw = record.get("configuration")
    if not isinstance(raw, dict):
        return {}
    keep = (
        "dataset_key",
        "round_index",
        "strategy",
        "agent_version",
        "planner_epochs",
        "planner_learning_rate",
        "planner_batch_size",
        "planner_trainable_parameters",
        "representation_migration",
        "training_seconds",
    )
    return {name: raw[name] for name in keep if name in raw}


def read_history(
    history: list[dict[str, Any]],
    history_ids: list[str],
    *,
    current_validation: Any = None,
) -> dict[str, Any]:
    """Validate and summarize the exact history records supplied by the platform."""
    if not isinstance(history, list):
        raise StageSkillError("history must be a list")
    if not isinstance(history_ids, list):
        raise StageSkillError("history_ids must be a list")

    records: list[dict[str, Any]] = []
    actual_ids: list[str] = []
    for item in history:
        if not isinstance(item, dict):
            raise StageSkillError("history contains a non-object record")
        identifier = item.get("id")
        if not isinstance(identifier, str) or not identifier:
            raise StageSkillError("history record has no real id")
        actual_ids.append(identifier)
        accepted = item.get("accepted")
        if not isinstance(accepted, bool):
            accepted = None
        records.append(
            {
                "id": identifier,
                "round_index": _record_round(item),
                "selected_artifact_id": item.get("selected_artifact_id"),
                "accepted": accepted,
                "metrics": _record_metrics(item),
                "configuration": _record_configuration(item),
            }
        )

    if actual_ids != history_ids:
        raise StageSkillError("history_ids do not exactly match the visible history")
    if len(actual_ids) != len(set(actual_ids)):
        raise StageSkillError("history ids must be unique")

    reject_streak = 0
    for record in reversed(records):
        if record["accepted"] is False:
            reject_streak += 1
        else:
            break
    known_decisions = [record["accepted"] for record in records if record["accepted"] is not None]
    return {
        "read_count": len(records),
        "read_ids": list(actual_ids),
        "records": records,
        "known_decision_count": len(known_decisions),
        "known_accepted_count": sum(known_decisions),
        "known_rejected_count": len(known_decisions) - sum(known_decisions),
        "consecutive_explicit_rejections": reject_streak,
        "current_validation": _metric_snapshot(current_validation),
    }


def skill_enabled() -> bool:
    value = os.environ.get("CONTEST_STAGE_SKILL", "1").strip().lower()
    return value not in {"0", "false", "off", "no"}


def guard_plan(
    task: str,
    round_index: int,
    plan: dict[str, Any],
    history_audit: dict[str, Any],
) -> dict[str, Any]:
    """Return a bounded plan plus an explicit record of any policy override."""
    if task not in PRIMARY_METRIC:
        raise StageSkillError(f"unknown task: {task}")
    if type(round_index) is not int or round_index < 1:
        raise StageSkillError("round_index must be positive")
    if not isinstance(plan, dict):
        raise StageSkillError("plan must be an object")

    guarded = dict(plan)
    before = {
        "epochs": guarded.get("epochs"),
        "learning_rate": guarded.get("learning_rate"),
        "batch_size": guarded.get("batch_size"),
    }
    before["trainable_parameters"] = guarded.get("trainable_parameters")
    mode = "planner_guarded"
    reason = "No history-based override was required."

    if task == "A" and round_index == 1:
        guarded["epochs"] = 1
        guarded["learning_rate"] = 0.002
        guarded["batch_size"] = 128
        mode = "a_stage_stable_round1"
        reason = (
            "Use the verified public-data A continuation: one epoch, learning rate "
            "0.002, batch 128, and train-only sqrt-inverse class weighting."
        )
    elif task == "B" and round_index == 1:
        guarded["epochs"] = 1
        guarded["learning_rate"] = 0.001
        guarded["batch_size"] = 128
        mode = "b_stage_stable_round1"
        reason = (
            "Use the verified public-data stage-stable B continuation: one epoch, "
            "batch 128, learning rate 0.001, bearing-balanced loss from the profile."
        )
    elif task == "B" and round_index >= 3:
        guarded["epochs"] = 1
        guarded["learning_rate"] = 0.0003
        guarded["batch_size"] = 128
        guarded["trainable_parameters"] = ["w2", "b2"]
        mode = "b_output_layer_light_round"
        reason = (
            "After two B rounds, train only w2/b2 for one epoch at learning rate "
            "0.0003 to preserve the already-validated representation and hidden layer."
        )
    elif history_audit.get("consecutive_explicit_rejections", 0) >= 2:
        guarded["epochs"] = 1
        learning_rate = _finite(guarded.get("learning_rate"))
        if learning_rate is None:
            learning_rate = 0.001
        guarded["learning_rate"] = max(0.0001, learning_rate * 0.5)
        mode = "two_rejections_conservative_recovery"
        reason = (
            "Two consecutive explicit rejections were visible, so the next round uses "
            "one epoch and halves the current learning rate."
        )

    guarded["stage_skill"] = {
        "policy_version": POLICY_VERSION,
        "mode": mode,
        "reason": reason,
        "before": before,
        "after": {
            "epochs": guarded.get("epochs"),
            "learning_rate": guarded.get("learning_rate"),
            "batch_size": guarded.get("batch_size"),
            "trainable_parameters": guarded.get("trainable_parameters"),
        },
        "history_ids": list(history_audit.get("read_ids", [])),
    }
    return guarded


def _stage_proxy(task: str, report: dict[str, Any]) -> dict[str, Any] | None:
    before = report.get("validation_details_before")
    after = report.get("validation_details_after")
    before_map = before.get("stage_proxy") if isinstance(before, dict) else None
    after_map = after.get("stage_proxy") if isinstance(after, dict) else None
    if not isinstance(before_map, dict) or not isinstance(after_map, dict):
        before_map = before.get("per_bearing") if isinstance(before, dict) else None
        after_map = after.get("per_bearing") if isinstance(after, dict) else None
    if not isinstance(before_map, dict) or not isinstance(after_map, dict):
        return None
    metric_name = "macro_f1" if task == "A" else "rmse"

    stages: dict[str, dict[str, Any]] = {}
    for name in sorted(set(before_map) & set(after_map)):
        base_item = before_map.get(name)
        selected_item = after_map.get(name)
        if not isinstance(base_item, dict) or not isinstance(selected_item, dict):
            continue
        baseline_value = _finite(base_item.get(metric_name))
        selected_value = _finite(selected_item.get(metric_name))
        if baseline_value is None or selected_value is None:
            continue
        denominator = max(abs(baseline_value), 1e-12)
        improvement = (
            (selected_value - baseline_value)
            if task == "A"
            else (baseline_value - selected_value)
        ) / denominator
        stages[name] = {
            f"baseline_{metric_name}": baseline_value,
            f"selected_{metric_name}": selected_value,
            "relative_improvement_proxy": improvement,
            "negative_gain_proxy": improvement < 0,
        }
    if not stages:
        return None

    gains = [item["relative_improvement_proxy"] for item in stages.values()]
    worst_name = min(stages, key=lambda name: stages[name]["relative_improvement_proxy"])
    return {
        "kind": "public_stage_proxy_not_official_stage",
        "stages": stages,
        "negative_stage_count": sum(item["negative_gain_proxy"] for item in stages.values()),
        "worst_stage": worst_name,
        "worst_relative_improvement_proxy": stages[worst_name]["relative_improvement_proxy"],
        "mean_relative_improvement_proxy": sum(gains) / len(gains),
    }


def build_record(
    *,
    task: str,
    round_index: int,
    history_audit: dict[str, Any],
    proposal: Any,
    plan: dict[str, Any],
    report: dict[str, Any],
    before: dict[str, Any],
    after: dict[str, Any],
    accepted: bool,
    gate_reason: str,
    selected_artifact_id: str,
    candidate_artifact_id: str,
    model_call_ids: list[str],
) -> dict[str, Any]:
    """Build the final record after the platform-style safety gate."""
    if task not in PRIMARY_METRIC:
        raise StageSkillError(f"unknown task: {task}")
    if not isinstance(accepted, bool):
        raise StageSkillError("accepted must be an explicit boolean")
    if not isinstance(selected_artifact_id, str) or not selected_artifact_id:
        raise StageSkillError("selected artifact ID is required")
    if not isinstance(candidate_artifact_id, str) or not candidate_artifact_id:
        raise StageSkillError("candidate artifact ID is required")

    primary = PRIMARY_METRIC[task]
    secondary = SECONDARY_METRIC[task]
    before_primary = _finite(before.get(primary))
    after_primary = _finite(after.get(primary))
    before_secondary = _finite(before.get(secondary))
    after_secondary = _finite(after.get(secondary))
    if task == "A":
        primary_delta = (
            after_primary - before_primary
            if before_primary is not None and after_primary is not None
            else None
        )
        secondary_delta = (
            after_secondary - before_secondary
            if before_secondary is not None and after_secondary is not None
            else None
        )
    else:
        primary_delta = (
            before_primary - after_primary
            if before_primary is not None and after_primary is not None
            else None
        )
        secondary_delta = (
            before_secondary - after_secondary
            if before_secondary is not None and after_secondary is not None
            else None
        )

    proxy = _stage_proxy(task, report) if task in {"A", "B"} else None
    skill_plan = plan.get("stage_skill") if isinstance(plan.get("stage_skill"), dict) else {}
    configuration = report.get("configuration") if isinstance(report.get("configuration"), dict) else {}
    return {
        "format": RECORD_FORMAT,
        "policy_version": POLICY_VERSION,
        "task": task,
        "round_index": round_index,
        "history_read": {
            "ids": list(history_audit.get("read_ids", [])),
            "count": history_audit.get("read_count", 0),
            "records": list(history_audit.get("records", [])),
        },
        "hypothesis": getattr(proposal, "hypothesis", None),
        "change_summary": getattr(proposal, "change_summary", None),
        "plan": {
            "planner_epochs": plan.get("epochs"),
            "planner_learning_rate": plan.get("learning_rate"),
            "planner_batch_size": plan.get("batch_size"),
            "skill_mode": skill_plan.get("mode"),
            "skill_reason": skill_plan.get("reason"),
            "skill_before": skill_plan.get("before"),
            "skill_after": skill_plan.get("after"),
        },
        "training": {
            "requested_epochs": configuration.get("requested_epochs"),
            "learning_rate": configuration.get("learning_rate"),
            "batch_size": configuration.get("batch_size"),
            "initial_epochs": report.get("initial_epochs"),
            "final_epochs": report.get("final_epochs"),
            "initial_steps": report.get("initial_steps"),
            "final_steps": report.get("final_steps"),
            "checkpoint_sha256": report.get("checkpoint_sha256"),
        },
        "public_metrics": {
            "primary": primary,
            "primary_before": before_primary,
            "primary_after": after_primary,
            "primary_improvement": primary_delta,
            "secondary": secondary,
            "secondary_before": before_secondary,
            "secondary_after": after_secondary,
            "secondary_improvement": secondary_delta,
        },
        "stage_proxy": proxy,
        "recovery": {
            "consecutive_explicit_rejections_before_round": history_audit.get(
                "consecutive_explicit_rejections", 0
            ),
            "known_decisions": history_audit.get("known_decision_count", 0),
            "known_accepted": history_audit.get("known_accepted_count", 0),
            "known_rejected": history_audit.get("known_rejected_count", 0),
        },
        "resources": {
            "training_seconds": _finite(report.get("training_seconds")),
            "parameter_count": report.get("parameter_count"),
            "train_rows": report.get("train_rows"),
            "validation_rows": report.get("validation_rows"),
            "cpu_threads_requested": report.get("cpu_threads_requested"),
            "model_call_count": len(model_call_ids),
        },
        "decision": {
            "accepted": accepted,
            "gate_reason": gate_reason,
            "candidate_artifact_id": candidate_artifact_id,
            "selected_artifact_id": selected_artifact_id,
            "rollback": not accepted,
        },
        "compliance": {
            "history_ids_are_platform_supplied": True,
            "hidden_labels_read": False,
            "external_data_added": False,
            "synthetic_training_rows_added": False,
            "validation_labels_used_for_gradient_training": False,
            "official_stage_gain_available": False,
        },
    }


def write_record(work: Path, record: dict[str, Any]) -> Path:
    """Atomically persist the latest skill record on the task workspace."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    target = work / "stage_skill_record.json"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=work,
        prefix=".stage-skill-",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(
            json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    os.replace(temporary, target)
    return target
