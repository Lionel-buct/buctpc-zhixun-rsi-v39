"""Task-aware JSONL prediction entry point for the team container."""

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASKS_ROOT = PROJECT_ROOT / "tasks"
RUNS_ROOT = PROJECT_ROOT / "runs"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("A", "B", "C"))
    parser.add_argument(
        "--checkpoint",
        help="Checkpoint path; defaults to the selected round, then the official baseline",
    )
    return parser.parse_args(argv)


def resolve_checkpoint(task, value):
    if value:
        checkpoint = Path(value)
    else:
        selected = RUNS_ROOT / task / "selected" / "checkpoint.npz"
        checkpoint = selected if selected.is_file() else TASKS_ROOT / task / "checkpoint.npz"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    return checkpoint.resolve()


def main(argv=None):
    args = parse_args(argv)
    task_dir = TASKS_ROOT / args.task
    checkpoint = resolve_checkpoint(args.task, args.checkpoint)
    command = [
        sys.executable,
        "-m",
        "baselines.predict",
        "--checkpoint",
        str(checkpoint),
    ]
    completed = subprocess.run(command, cwd=task_dir, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
