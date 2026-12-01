from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from harness import agent_experiment as agent


def _checkpoint(path: Path, *, steps: int, epochs: int) -> None:
    np.savez(
        path,
        metadata=np.asarray(json.dumps({"steps": steps, "epochs": epochs})),
    )


class PlatformAuditTests(unittest.TestCase):
    def test_label_provenance_mirrors_official_status(self) -> None:
        expected = {"A": "draft", "B": "approved", "C": "draft"}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for task, status in expected.items():
                payload = json.loads(agent._label_provenance(root, task).read_text())
                self.assertEqual(payload["status"], status)
                self.assertEqual(payload["source"], f"tasks/{task}/baseline-info.json")
                self.assertNotEqual(payload["declared_by"], "self-declared")

    def test_training_uses_resume_and_proves_continuation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            workspace = root / "workspace"
            workspace.mkdir()
            parent = root / "parent.npz"
            candidate = root / "candidate.npz"
            _checkpoint(parent, steps=5, epochs=2)
            _checkpoint(candidate, steps=7, epochs=3)
            output = root / "output"
            report = {
                "parent_checkpoint_sha256": agent._sha256(parent),
                "checkpoint_sha256": agent._sha256(candidate),
                "initial_steps": 5,
                "initial_epochs": 2,
                "final_steps": 7,
                "final_epochs": 3,
            }
            seen: dict[str, object] = {}

            def fake_run(command, **kwargs):
                seen["command"] = list(command)
                Path(command[command.index("--output") + 1]).mkdir(parents=True)
                shutil.copyfile(candidate, output / "checkpoint.npz")
                (output / "training.json").write_text(json.dumps(report), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(agent.subprocess, "run", side_effect=fake_run):
                returned = agent.run_training(
                    task="A",
                    workspace_root=workspace,
                    parent=parent,
                    train_path=root / "train.jsonl",
                    validation_path=root / "validation.jsonl",
                    output=output,
                    epochs=1,
                    learning_rate=None,
                    stage_id="audit-round-01",
                )

            command = seen["command"]
            self.assertIn("--resume", command)
            self.assertNotIn("--from-baseline", command)
            self.assertEqual(command[command.index("--resume") + 1], str(parent))
            self.assertEqual(returned, report)

    def test_continuation_audit_rejects_an_unchanged_candidate_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parent = root / "parent.npz"
            candidate = root / "candidate.npz"
            _checkpoint(parent, steps=5, epochs=2)
            _checkpoint(candidate, steps=5, epochs=2)
            output = root / "output"
            output.mkdir()
            report = {
                "parent_checkpoint_sha256": agent._sha256(parent),
                "checkpoint_sha256": agent._sha256(candidate),
                "initial_steps": 5,
                "initial_epochs": 2,
                "final_steps": 7,
                "final_epochs": 3,
            }
            with self.assertRaises(agent.AgentExperimentError):
                agent._verify_continuation_report(parent, output, report, 1)

    def test_continuation_audit_rejects_a_different_start(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parent = root / "parent.npz"
            candidate = root / "candidate.npz"
            _checkpoint(parent, steps=5, epochs=2)
            _checkpoint(candidate, steps=7, epochs=3)
            report = {
                "parent_checkpoint_sha256": agent._sha256(parent),
                "checkpoint_sha256": agent._sha256(candidate),
                "initial_steps": 4,
                "initial_epochs": 2,
                "final_steps": 7,
                "final_epochs": 3,
            }
            with self.assertRaises(agent.AgentExperimentError):
                agent._verify_continuation_report(parent, root, report, 1)


if __name__ == "__main__":
    unittest.main()
