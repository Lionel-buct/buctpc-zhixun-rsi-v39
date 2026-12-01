"""Recovery and experiment-history replay for the local Harness."""

from pathlib import Path


def initialize_selection(task, task_config):
    """Rebuild the selected checkpoint and backfill decisions for existing rounds."""
    from harness import runner

    task_dir = runner.TASKS_ROOT / task
    task_runs = runner.RUNS_ROOT / task
    selected_dir = task_runs / "selected"
    selected_checkpoint = selected_dir / "checkpoint.npz"
    selected_report = selected_dir / "selected.json"

    baseline_report = runner.load_json(task_dir / "training.json")
    current_report = {
        "validation_after": baseline_report["validation_after"],
        "source_round": "official-baseline",
        "checkpoint_sha256": baseline_report["checkpoint_sha256"],
    }
    selected_source = task_dir / "checkpoint.npz"
    logged_rounds = _recorded_rounds(runner, task)

    for report_path in sorted(task_runs.glob("round-*/training.json")):
        round_index = _round_number(report_path)
        if round_index is None:
            continue

        candidate = runner.load_json(report_path)
        ok, reason = runner.acceptable(task_config, current_report, candidate)
        if round_index not in logged_rounds:
            configuration = candidate.get("configuration", {})
            runner.append_jsonl(
                task_runs / "experiment_log.jsonl",
                {
                    "created_at": runner.utc_now(),
                    "task": task,
                    "round": round_index,
                    "planner": "RecoveredFromTrainingReport",
                    "proposal": {
                        "epochs": int(configuration.get("requested_epochs", 0)),
                        "learning_rate": float(configuration.get("learning_rate", 0.0)),
                        "reason": "Recovered from an existing training report.",
                    },
                    "metrics_before": current_report["validation_after"],
                    "metrics_after": candidate["validation_after"],
                    "accepted": ok,
                    "decision_reason": reason,
                    "candidate_directory": str(
                        report_path.parent.relative_to(runner.PROJECT_ROOT)
                    ),
                },
            )
            logged_rounds.add(round_index)

        if ok:
            current_report = {
                "validation_after": candidate["validation_after"],
                "source_round": report_path.parent.name,
                "checkpoint_sha256": candidate["checkpoint_sha256"],
            }
            selected_source = report_path.parent / "checkpoint.npz"

    runner.copy_checkpoint_atomically(selected_source, selected_checkpoint)
    runner.write_json(selected_report, current_report)
    return current_report, selected_checkpoint


def _round_number(path):
    try:
        return int(Path(path).parent.name.split("-", 1)[1])
    except (IndexError, ValueError):
        return None


def _recorded_rounds(runner, task):
    return {
        int(record["round"])
        for record in runner.recent_history(task)
        if record.get("task") == task and "round" in record
    }


_BACKFILLED_INITIALIZE_SELECTION = initialize_selection


def initialize_selection(task, task_config):
    current, checkpoint = _BACKFILLED_INITIALIZE_SELECTION(task, task_config)
    from harness import runner

    history_path = runner.RUNS_ROOT / task / "experiment_log.jsonl"
    if history_path.is_file():
        import json

        records = [
            json.loads(line)
            for line in history_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        records.sort(key=lambda item: int(item.get("round", 0)))
        history_path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )
    return current, checkpoint
