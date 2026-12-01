"""Human-readable inspection report for selected models and experiments."""

import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASKS_ROOT = PROJECT_ROOT / "tasks"
RUNS_ROOT = PROJECT_ROOT / "runs"
CONFIG_PATH = PROJECT_ROOT / "configs" / "tasks.json"

TASK_NAMES = {
    "A": "Gas classification",
    "B": "Bearing RUL (minutes)",
    "C": "Engine RUL (cycles)",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_history(task):
    path = RUNS_ROOT / task / "experiment_log.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def report_path(task, source_round):
    if source_round == "official-baseline":
        return TASKS_ROOT / task / "training.json"
    return RUNS_ROOT / task / source_round / "training.json"


def metric_text(report, config):
    metrics = report["validation_after"]
    parts = [f"{config['primary_metric']}={metrics[config['primary_metric']]}"]
    secondary = config.get("secondary_metric")
    if secondary:
        parts.append(f"{secondary}={metrics[secondary]}")
    return ", ".join(parts)


def task_summary(task, config):
    selected = load_json(RUNS_ROOT / task / "selected" / "selected.json")
    current_report = load_json(report_path(task, selected["source_round"]))
    baseline_report = load_json(TASKS_ROOT / task / "training.json")
    configuration = current_report.get("configuration", {})
    history = sorted(load_history(task), key=lambda item: int(item.get("round", 0)))

    print(f"=== {task}: {TASK_NAMES[task]} ===")
    print(f"selected round : {selected['source_round']}")
    print(f"model          : hidden={configuration.get('hidden')}, "
          f"parameters={current_report.get('parameter_count')}, "
          f"task={current_report.get('task')}")
    print(f"baseline       : {metric_text(baseline_report, config)}")
    print(f"selected       : {metric_text(current_report, config)}")
    print(f"experiments    : {len(history)}")

    for decision in history:
        status = "ACCEPT" if decision["accepted"] else "ROLLBACK"
        before = decision["metrics_before"]
        after = decision["metrics_after"]
        planner = decision.get("planner", "unknown")
        print(
            f"  round {int(decision['round']):02d}: {status} [{planner}] "
            f"{before} -> {after}; {decision.get('decision_reason', '')}"
        )
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        default="A,B,C",
        help="Comma-separated task list (default: A,B,C)",
    )
    args = parser.parse_args(argv)
    configs = load_json(CONFIG_PATH)
    tasks = [item.strip().upper() for item in args.tasks.split(",") if item.strip()]
    unknown = sorted(set(tasks) - set(configs))
    if unknown:
        parser.error(f"unknown tasks: {', '.join(unknown)}")

    for task in tasks:
        task_summary(task, configs[task])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
