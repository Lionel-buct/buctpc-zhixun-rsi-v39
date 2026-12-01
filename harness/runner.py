import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASKS_ROOT = PROJECT_ROOT / "tasks"
RUNS_ROOT = PROJECT_ROOT / "runs"
CONFIG_PATH = PROJECT_ROOT / "configs" / "tasks.json"
TASK_CONFIGS = {}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as stream:
        stream.write(text)
        temporary = Path(stream.name)
    os.replace(temporary, path)


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def metric(report, name, when):
    return float(report[f"validation_{when}"][name])


def acceptable(task_config, current, candidate):
    primary = task_config["primary_metric"]
    direction = task_config["primary_direction"]
    minimum_gain = float(task_config["minimum_primary_gain"])
    current_primary = metric(current, primary, "after")
    candidate_primary = metric(candidate, primary, "after")

    if direction == "maximize":
        if candidate_primary < current_primary + minimum_gain:
            return False, f"primary {primary} did not improve"
    elif direction == "minimize":
        if candidate_primary > current_primary - minimum_gain:
            return False, f"primary {primary} did not improve"
    else:
        raise ValueError(f"unknown primary direction: {direction}")

    secondary = task_config.get("secondary_metric")
    if secondary:
        max_regression = float(task_config["max_secondary_regression"])
        current_secondary = metric(current, secondary, "after")
        candidate_secondary = metric(candidate, secondary, "after")
        allowed = current_secondary + max_regression * max(abs(current_secondary), 1.0)
        if candidate_secondary > allowed:
            return False, f"secondary {secondary} regressed beyond tolerance"

    return True, "primary improvement passed the safety gate"


def copy_checkpoint_atomically(source, destination):
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)






def next_round_index(task):
    indices = []
    for path in (RUNS_ROOT / task).glob("round-*"):
        try:
            indices.append(int(path.name.split("-", 1)[1]))
        except (IndexError, ValueError):
            continue
    return max(indices, default=0) + 1


def recent_history(task):
    path = RUNS_ROOT / task / "experiment_log.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_candidate(task, plan, round_index):
    task_dir = TASKS_ROOT / task
    output_dir = RUNS_ROOT / task / f"round-{round_index:02d}"
    if output_dir.exists():
        raise ValueError(f"refusing to overwrite existing round: {output_dir}")

    _, selected_checkpoint = initialize_selection(task, TASK_CONFIGS[task])
    command = [
        sys.executable,
        "-m",
        "baselines.train",
        "--profile",
        task,
        "--train",
        "public/train.jsonl",
        "--validation",
        "public/validation.jsonl",
        "--resume",
        str(selected_checkpoint),
        "--epochs",
        str(plan.epochs),
        "--learning-rate",
        str(plan.learning_rate),
        "--output",
        str(output_dir),
        "--stage-id",
        f"round-{round_index:02d}",
    ]

    env = os.environ.copy()
    env["BASELINE_CPU_THREADS"] = env.get("BASELINE_CPU_THREADS", "1")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        command,
        cwd=task_dir,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"training failed for task {task} round {round_index}:\n{completed.stdout}"
        )
    return output_dir, load_json(output_dir / "training.json")


def execute_task(task, task_config, planner, rounds, verbose=True):
    current, _ = initialize_selection(task, task_config)
    for _ in range(rounds):
        round_index = next_round_index(task)
        history = recent_history(task)
        plan = planner.propose(task, round_index, task_config, current, history)
        candidate_dir, candidate = run_candidate(task, plan, round_index)
        ok, reason = acceptable(task_config, current, candidate)
        decision = {
            "created_at": utc_now(),
            "task": task,
            "round": round_index,
            "planner": planner.__class__.__name__,
            "proposal": {
                "epochs": plan.epochs,
                "learning_rate": plan.learning_rate,
                "reason": plan.reason,
            },
            "metrics_before": current["validation_after"],
            "metrics_after": candidate["validation_after"],
            "accepted": ok,
            "decision_reason": reason,
            "candidate_directory": str(candidate_dir.relative_to(PROJECT_ROOT)),
        }
        if ok:
            selected_dir = RUNS_ROOT / task / "selected"
            copy_checkpoint_atomically(candidate_dir / "checkpoint.npz", selected_dir / "checkpoint.npz")
            write_json(
                selected_dir / "selected.json",
                {
                    "validation_after": candidate["validation_after"],
                    "source_round": candidate_dir.name,
                    "checkpoint_sha256": candidate["checkpoint_sha256"],
                },
            )
            current = load_json(selected_dir / "selected.json")
        append_jsonl(RUNS_ROOT / task / "experiment_log.jsonl", decision)
        if verbose:
            status = "ACCEPT" if ok else "ROLLBACK"
            print(
                f"{task} round {round_index:02d}: {status}; "
                f"{json.dumps(decision['metrics_after'], ensure_ascii=False)}"
            )
    return current


# Use the recovery-aware implementation for initialization and decision replay.
from harness.recovery import initialize_selection  # noqa: E402,F401
