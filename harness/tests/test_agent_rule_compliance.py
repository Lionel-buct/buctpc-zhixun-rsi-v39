"""Rule-bound tests for the code-aware v18 Agent harness."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import contest_submission
from harness import agent_experiment


class AgentProposalTests(unittest.TestCase):
    def _proposal(self, edits):
        return {
            "diagnosis": "The inherited model is stable.",
            "hypothesis": "A bounded experiment is safe.",
            "change_summary": "Test the current code path.",
            "configuration": {"epochs": 1, "learning_rate": 0.001},
            "edits": edits,
        }

    def test_empty_edits_mean_train_current_code(self):
        proposal = agent_experiment._parse_proposal(self._proposal([]))
        self.assertEqual(proposal.edits, ())

    def test_unsafe_edit_is_rejected(self):
        with self.assertRaises(agent_experiment.AgentExperimentError):
            agent_experiment._parse_proposal(
                self._proposal(
                    [{"path": "data/train.jsonl", "content": "not allowed"}]
                )
            )

    def test_workspace_apply_empty_is_noop(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = agent_experiment.WorkspaceRepo.create(
                Path(temporary) / "workspace",
                agent_experiment.PROJECT_ROOT / "tasks" / "A" / "baselines",
            )
            workspace.apply(())
            self.assertEqual(workspace.changed_paths, [])
            self.assertEqual(workspace.diff(), "")


class AgentRoundDispatchTests(unittest.TestCase):
    def test_train_dispatches_to_agent_mode(self):
        rnd = SimpleNamespace(dataset_key="A", round_index=1)
        rnd.history = lambda: []
        with tempfile.TemporaryDirectory() as temporary:
            environment = {
                "CONTEST_AGENT_MODE": "repo",
                "CONTEST_WORK": temporary,
            }
            with mock.patch.dict(os.environ, environment):
                with mock.patch.object(
                    contest_submission, "_run_agent_round"
                ) as run_agent:
                    contest_submission.train(rnd)
        run_agent.assert_called_once()

    def test_agent_mode_failure_falls_back_to_parent(self):
        rnd = SimpleNamespace(dataset_key="B", round_index=1)
        rnd.history = lambda: []
        with tempfile.TemporaryDirectory() as temporary:
            environment = {
                "CONTEST_AGENT_MODE": "repo",
                "CONTEST_WORK": temporary,
            }
            with mock.patch.dict(os.environ, environment):
                with mock.patch.object(
                    contest_submission,
                    "_run_agent_round",
                    side_effect=RuntimeError("bounded experiment failed"),
                ):
                    with mock.patch.object(
                        contest_submission,
                        "_finish_parent_after_agent_error",
                    ) as fallback:
                        contest_submission.train(rnd)
        fallback.assert_called_once()


class AgentRuntimePackagingTests(unittest.TestCase):
    def test_c_agent_runtime_preserves_edited_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary)
            edited = "# edited by the Agent\n"
            (candidate / "model.py").write_text(edited, encoding="utf-8")
            (candidate / "data.py").write_text("# edited data\n", encoding="utf-8")
            (candidate / "predict.py").write_text("# edited predict\n", encoding="utf-8")
            contest_submission._prepare_c_agent_runtime(candidate)
            self.assertEqual(
                (candidate / "model.py").read_text(encoding="utf-8"),
                edited,
            )
            for name in contest_submission.C_CODE_PATHS:
                self.assertTrue((candidate / name).is_file(), name)
            provenance = json.loads(
                (candidate / "calibration_provenance.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertIn("correction_sha256", provenance)


if __name__ == "__main__":
    unittest.main()
