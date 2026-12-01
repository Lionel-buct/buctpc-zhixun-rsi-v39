"""Contract tests for the v19 (a-prime) changes.

Covers: per-task epoch ceilings, the worst-class veto, tolerant JSON extraction
and the agent retry/feedback loop.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import contest_submission
from harness import agent_experiment


def _classes(toluene: float, ethanol: float = 0.90) -> dict[str, float]:
    return {
        "Ethanol": ethanol,
        "Ethylene": 0.98,
        "Ammonia": 0.97,
        "Acetaldehyde": 0.95,
        "Acetone": 0.99,
        "Toluene": toluene,
    }


class EpochCeilingTests(unittest.TestCase):
    def test_ceiling_is_per_task(self):
        self.assertEqual(contest_submission._agent_epoch_ceiling("A"), 1)
        self.assertEqual(contest_submission._agent_epoch_ceiling("B"), 1)
        self.assertEqual(contest_submission._agent_epoch_ceiling("C"), 1)

    def _plan(self, task, epochs):
        proposal = SimpleNamespace(
            configuration={"epochs": epochs, "learning_rate": 0.001},
            diagnosis="test",
        )
        return contest_submission._agent_training_plan(task, proposal)

    def test_agent_cannot_exceed_the_ceiling(self):
        self.assertEqual(self._plan("A", 9)["epochs"], 1)
        self.assertEqual(self._plan("C", 9)["epochs"], 1)
        self.assertEqual(self._plan("C", 40)["epochs"], 1)
        self.assertEqual(self._plan("A", 1)["epochs"], 1)
        self.assertEqual(self._plan("B", 3)["epochs"], 1)

    def test_only_c_uses_a_large_batch(self):
        self.assertIsNone(self._plan("A", 1)["batch_size"])
        self.assertIsNone(self._plan("B", 1)["batch_size"])
        self.assertEqual(self._plan("C", 1)["batch_size"], 4096)

    def test_invalid_epochs_fall_back_to_one(self):
        self.assertEqual(self._plan("A", 0)["epochs"], 1)
        self.assertEqual(self._plan("A", True)["epochs"], 1)
        self.assertEqual(self._plan("A", "4")["epochs"], 1)


class BMigrationSelectionTests(unittest.TestCase):
    def test_b_migration_defaults_on_for_round_one_only(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CONTEST_B_MIGRATION", None)
            self.assertTrue(
                contest_submission._b_migration_enabled(
                    SimpleNamespace(round_index=1), "B"
                )
            )
            self.assertFalse(
                contest_submission._b_migration_enabled(
                    SimpleNamespace(round_index=2), "B"
                )
            )
            self.assertFalse(
                contest_submission._b_migration_enabled(
                    SimpleNamespace(round_index=1), "C"
                )
            )

    def test_b_migration_can_be_disabled_explicitly(self):
        with mock.patch.dict(os.environ, {"CONTEST_B_MIGRATION": "0"}):
            self.assertFalse(
                contest_submission._b_migration_enabled(
                    SimpleNamespace(round_index=1), "B"
                )
            )


class BLogBlendFinalizationTests(unittest.TestCase):
    def test_finalizer_embeds_parent_and_rebases_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidate_dir = root / 'candidate'
            candidate_dir.mkdir()
            for name in ('model.py', 'data.py'):
                shutil.copyfile(
                    contest_submission.PROJECT_ROOT / 'tasks' / 'B' / 'baselines' / name,
                    candidate_dir / name,
                )
            module = contest_submission._load_module(
                'b_finalizer_test_model', candidate_dir / 'model.py'
            )
            data_module = contest_submission._load_module(
                'b_finalizer_test_data', candidate_dir / 'data.py'
            )
            paths, _ = data_module.flatten({'x': 0.0, 'y': 0.0})
            x = np.asarray(
                [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
                dtype=np.float64,
            )
            y = np.asarray([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
            parent = module.Model('regression', paths, [], x, y, hidden=4)
            parent.fit(x, y, 1)
            parent_path = root / 'parent.npz'
            parent.save(parent_path)
            child = module.Model(
                'regression', paths, [], x, y, hidden=4, seed=43
            )
            child.fit(x, y, 2)
            child_path = candidate_dir / 'checkpoint.npz'
            child.save(child_path)
            raw_sha256 = contest_submission._file_sha256(child_path)
            validation_path = root / 'validation.jsonl'
            validation_path.write_text(
                '\n'.join(
                    json.dumps(
                        {'id': f'v{i}', 'inputs': {'x': float(v), 'y': float(v)}, 'answer': float(v)}
                    )
                    for i, v in enumerate((0.5, 1.5, 2.5))
                )
                + '\n',
                encoding='utf-8',
            )
            report = {'checkpoint_sha256': raw_sha256, 'validation_after': {}}
            returned = contest_submission._finalize_b_agent_candidate(
                candidate_dir,
                parent_path,
                validation_path,
                report,
                source_sha256=contest_submission._file_sha256(parent_path),
            )
            loaded = module.Model.load(child_path)
            self.assertIsNotNone(loaded.parent)
            self.assertEqual(loaded.meta['parent_blend_space'], 'log1p')
            self.assertIn(loaded.meta['parent_blend_weight'], {0.03, 0.05})
            self.assertEqual(
                returned['parent_blend']['anchor_mode'], 'root'
            )
            self.assertEqual(
                len(returned['parent_blend']['candidates']), 2
            )
            self.assertIsInstance(
                returned['parent_blend']['stage_gate']['passed'], bool
            )
            np.testing.assert_allclose(
                loaded.root_parent_view().predict(x), parent.predict(x)
            )
            self.assertEqual(
                returned['checkpoint_sha256'],
                contest_submission._file_sha256(child_path),
            )
            self.assertNotEqual(
                returned['raw_candidate_checkpoint_sha256'],
                returned['checkpoint_sha256'],
            )
            self.assertIn('rmse', returned['validation_after'])


class BStageProxyGuardTests(unittest.TestCase):
    def test_stage_proxy_guard_honours_all_three_bounds(self):
        safe = {
            'mean_relative_improvement_proxy': 0.01,
            'worst_relative_improvement_proxy': -0.03,
            'negative_stage_count': 1,
        }
        self.assertTrue(contest_submission._b_stage_proxy_safe(safe))
        self.assertFalse(
            contest_submission._b_stage_proxy_safe(
                {**safe, 'mean_relative_improvement_proxy': 0.0}
            )
        )
        self.assertFalse(
            contest_submission._b_stage_proxy_safe(
                {**safe, 'worst_relative_improvement_proxy': -0.031}
            )
        )
        self.assertFalse(
            contest_submission._b_stage_proxy_safe(
                {**safe, 'negative_stage_count': 2}
            )
        )
        self.assertFalse(contest_submission._b_stage_proxy_safe(None))


class WorstClassVetoTests(unittest.TestCase):


    def _gate(self, before, after):
        current = {"macro_f1": 0.80, "accuracy": 0.93, "per_class_f1": before}
        summary = {"macro_f1": 0.84, "accuracy": 0.94, "per_class_f1": after}
        return contest_submission._gate_decision("A", current, summary, {})

    def test_veto_blocks_macro_gain_that_destroys_a_class(self):
        accepted, reason, _, _ = self._gate(_classes(0.571), _classes(0.0))
        self.assertFalse(accepted)
        self.assertIn("worst-class veto", reason)

    def test_veto_allows_improvement_that_keeps_classes(self):
        accepted, reason, _, _ = self._gate(_classes(0.571), _classes(0.62))
        self.assertTrue(accepted, reason)

    def test_veto_ignores_classes_that_were_already_dead(self):
        accepted, reason, _, _ = self._gate(_classes(0.10), _classes(0.0))
        self.assertTrue(accepted, reason)

    def test_veto_only_applies_to_task_a(self):
        current = {"rmse": 200.0, "mae": 150.0}
        summary = {"rmse": 190.0, "mae": 148.0}
        accepted, reason, _, _ = contest_submission._gate_decision("B", current, summary, {})
        self.assertTrue(accepted, reason)

    def test_b_stage_gate_vetoes_a_global_rmse_improvement(self):
        current = {"rmse": 200.0, "mae": 150.0}
        summary = {"rmse": 190.0, "mae": 148.0}
        report = {
            "parent_blend": {
                "enabled": True,
                "stage_gate": {"passed": False},
                "stage_proxy": {
                    "mean_relative_improvement_proxy": 0.02,
                    "worst_relative_improvement_proxy": -0.20,
                    "negative_stage_count": 3,
                },
            }
        }
        accepted, reason, _, _ = contest_submission._gate_decision(
            "B", current, summary, report
        )
        self.assertFalse(accepted)
        self.assertIn("B public stage proxy veto", reason)

    def test_a_gate_uses_best_accepted_public_history(self):
        current = {
            "macro_f1": 0.930,
            "accuracy": 0.95,
            "per_class_f1": _classes(0.75),
        }
        summary = {
            "macro_f1": 0.936916,
            "accuracy": 0.956,
            "per_class_f1": _classes(0.76),
        }
        history = [
            {
                "id": "round-9",
                "accepted": True,
                "metrics_after": {"macro_f1": 0.940041, "accuracy": 0.955},
            }
        ]
        accepted, reason, _, _ = contest_submission._gate_decision(
            "A", current, summary, {}, history=history
        )
        self.assertFalse(accepted)
        self.assertIn("best accepted public history", reason)

    def test_b_and_c_reject_any_secondary_metric_regression(self):
        for task in ("B", "C"):
            with self.subTest(task=task):
                current = {"rmse": 200.0, "mae": 150.0}
                summary = {"rmse": 190.0, "mae": 151.0}
                accepted, reason, _, _ = contest_submission._gate_decision(
                    task, current, summary, {}
                )
                self.assertFalse(accepted)
                self.assertIn("mae regressed", reason)


class JsonExtractionTests(unittest.TestCase):
    def test_plain_json_object(self):
        self.assertEqual(agent_experiment._extract_json_object('{"a": 1}'), {"a": 1})

    def test_fenced_json(self):
        text = 'Here you go:\n```json\n{"a": 2}\n```\nThanks'
        self.assertEqual(agent_experiment._extract_json_object(text), {"a": 2})

    def test_prose_wrapped_json(self):
        text = 'I will train unchanged. {"edits": []} done.'
        self.assertEqual(agent_experiment._extract_json_object(text), {"edits": []})

    def test_non_json_returns_none(self):
        self.assertIsNone(agent_experiment._extract_json_object("no json here"))
        self.assertIsNone(agent_experiment._extract_json_object(None))


class _Receipt:
    def __init__(self, call_id, message):
        self.call_id = call_id
        self.response = {"choices": [{"message": message}]}


class _FakeRound:
    """Scripted model: returns each queued message in order and records the calls."""

    def __init__(self, messages, max_output_tokens=4096):
        self._messages = list(messages)
        self.max_output_tokens = max_output_tokens
        self.calls = 0
        self.seen = []
        self.options = []

    def model(self, messages, **kwargs):
        self.seen.append(messages)
        self.options.append(dict(kwargs))
        index = min(self.calls, len(self._messages) - 1)
        self.calls += 1
        payload = self._messages[index]
        return _Receipt(f"call-{self.calls}", dict(payload, role="assistant"))


class AgentFeedbackLoopTests(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {"CONTEST_AGENT_TOOLS": "1"})
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def test_garbage_text_is_fed_back_and_retried(self):
        valid = {
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {
                        "name": "submit_experiment",
                        "arguments": json.dumps(
                            {
                                "diagnosis": "ok",
                                "hypothesis": "safe",
                                "change_summary": "none",
                                "configuration": {"epochs": 2, "learning_rate": 0.001},
                                "edits": [],
                            }
                        ),
                    },
                }
            ]
        }
        rnd = _FakeRound([{"content": "sorry, I cannot answer"}, valid])
        with tempfile.TemporaryDirectory() as temporary:
            workspace = agent_experiment.WorkspaceRepo.create(
                Path(temporary) / "workspace",
                agent_experiment.PROJECT_ROOT / "tasks" / "A" / "baselines",
            )
            proposal, call_ids = agent_experiment.propose_experiment(
                rnd,
                workspace,
                dataset_key="A",
                round_index=1,
                current_validation={},
                history=[],
                max_steps=4,
                epoch_ceiling=5,
            )
        self.assertEqual(rnd.calls, 2)
        self.assertEqual(call_ids, ["call-1", "call-2"])
        self.assertEqual(proposal.configuration["epochs"], 2)

    def test_rejected_proposal_is_fed_back_and_retried(self):
        bad = {
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {
                        "name": "submit_experiment",
                        "arguments": json.dumps(
                            {
                                "diagnosis": "ok",
                                "hypothesis": "safe",
                                "change_summary": "bad path",
                                "configuration": {"epochs": 1},
                                "edits": [{"path": "data/train.jsonl", "content": "x"}],
                            }
                        ),
                    },
                }
            ]
        }
        good = {
            "tool_calls": [
                {
                    "id": "t2",
                    "type": "function",
                    "function": {
                        "name": "submit_experiment",
                        "arguments": json.dumps(
                            {
                                "diagnosis": "ok",
                                "hypothesis": "safe",
                                "change_summary": "none",
                                "configuration": {"epochs": 1},
                                "edits": [],
                            }
                        ),
                    },
                }
            ]
        }
        rnd = _FakeRound([bad, good])
        with tempfile.TemporaryDirectory() as temporary:
            workspace = agent_experiment.WorkspaceRepo.create(
                Path(temporary) / "workspace",
                agent_experiment.PROJECT_ROOT / "tasks" / "A" / "baselines",
            )
            proposal, call_ids = agent_experiment.propose_experiment(
                rnd,
                workspace,
                dataset_key="A",
                round_index=1,
                current_validation={},
                history=[],
                max_steps=4,
                epoch_ceiling=5,
            )
        self.assertEqual(rnd.calls, 2)
        self.assertEqual(proposal.edits, ())

    def test_prompt_mentions_the_task_ceiling(self):
        rnd = _FakeRound(
            [
                {
                    "tool_calls": [
                        {
                            "id": "t1",
                            "type": "function",
                            "function": {
                                "name": "submit_experiment",
                                "arguments": json.dumps(
                                    {
                                        "diagnosis": "ok",
                                        "hypothesis": "safe",
                                        "change_summary": "none",
                                        "configuration": {"epochs": 1},
                                        "edits": [],
                                    }
                                ),
                            },
                        }
                    ]
                }
            ]
        )
        with tempfile.TemporaryDirectory() as temporary:
            workspace = agent_experiment.WorkspaceRepo.create(
                Path(temporary) / "workspace",
                agent_experiment.PROJECT_ROOT / "tasks" / "A" / "baselines",
            )
            agent_experiment.propose_experiment(
                rnd,
                workspace,
                dataset_key="C",
                round_index=1,
                current_validation={},
                history=[],
                max_steps=2,
                epoch_ceiling=2,
            )
        prompt = rnd.seen[0][0]["content"]
        self.assertIn("1 to 2 training epochs", prompt)


class CHydrationRegressionTests(unittest.TestCase):
    """A C candidate declares runtime files the Agent cannot edit.

    The next round must still inherit them from the parent; before this fix the
    hydration step raised before any model call, which kills the whole C line with
    MODEL_CALL_REQUIRED / round_failed.
    """

    def test_c_parent_code_paths_are_inheritable(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary) / "parent"
            (parent / "baselines" / "configs").mkdir(parents=True)
            payload = {
                "baselines/model.py": "# model\n",
                "baselines/data.py": "# data\n",
                "baselines/predict.py": "# predict\n",
                "baselines/train.py": "# train\n",
                "baselines/configs/C.json": "{}\n",
                "baselines/tail_correction.py": "# tail\n",
                "baselines/correction.json": "{}\n",
                "baselines/calibration_provenance.json": "{}\n",
            }
            for name, text in payload.items():
                path = parent / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")

            descriptor = {"code_paths": sorted(payload)}
            rnd = SimpleNamespace(
                parent=SimpleNamespace(
                    descriptor=descriptor,
                    path=lambda rel: str(parent / rel),
                )
            )
            workspace = agent_experiment.WorkspaceRepo.create(
                Path(temporary) / "workspace",
                agent_experiment.PROJECT_ROOT / "tasks" / "C" / "baselines",
            )
            inherited = contest_submission._hydrate_agent_workspace(rnd, workspace)
            self.assertIn("tail_correction.py", inherited)
            self.assertTrue((workspace.baselines / "tail_correction.py").is_file())

    def test_unknown_parent_code_path_is_still_rejected(self):
        with self.assertRaises(RuntimeError):
            contest_submission._agent_code_target("baselines/secret.py")


class ARuntimePackagingTests(unittest.TestCase):
    """A's model.py imports a_pair_guard; the candidate must ship it."""

    def test_candidate_exports_a_pair_guard(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = agent_experiment.WorkspaceRepo.create(
                Path(temporary) / "workspace",
                agent_experiment.PROJECT_ROOT / "tasks" / "A" / "baselines",
            )
            candidate = Path(temporary) / "candidate"
            exported = workspace.export_candidate_code(candidate, task="A")
            self.assertIn("a_pair_guard.py", exported)
            self.assertTrue((candidate / "a_pair_guard.py").is_file())
            self.assertIn("a_class_bias.py", exported)
            self.assertTrue((candidate / "a_class_bias.py").is_file())
            self.assertIn("a_drift_router.py", exported)
            self.assertTrue((candidate / "a_drift_router.py").is_file())
            self.assertIn("a_boundary_router.py", exported)
            self.assertTrue((candidate / "a_boundary_router.py").is_file())
            # the exported model must be importable next to its guard
            sys.path.insert(0, str(candidate))
            try:
                import importlib.util

                spec = importlib.util.spec_from_file_location(
                    "candidate_model_probe", candidate / "model.py"
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self.assertTrue(hasattr(module, "Model"))
            finally:
                sys.path.remove(str(candidate))


class PlainCompletionResilienceTests(unittest.TestCase):
    """A malformed plain reply must not leave a round with zero candidates."""

    def _propose(self, content, *, task="A", ceiling=5):
        rnd = _FakeRound([{"content": content}])
        with tempfile.TemporaryDirectory() as temporary:
            workspace = agent_experiment.WorkspaceRepo.create(
                Path(temporary) / "workspace",
                agent_experiment.PROJECT_ROOT / "tasks" / task / "baselines",
            )
            with mock.patch.dict(os.environ, {"CONTEST_AGENT_TOOLS": "0"}):
                proposal, call_ids = agent_experiment.propose_experiment(
                    rnd,
                    workspace,
                    dataset_key=task,
                    round_index=1,
                    current_validation={},
                    history=[],
                    max_steps=2,
                    epoch_ceiling=ceiling,
                )
        return rnd, proposal, call_ids

    def test_no_tool_prompt_does_not_reference_unavailable_tools(self):
        content = json.dumps(
            {
                "diagnosis": "stable",
                "hypothesis": "continue unchanged",
                "change_summary": "none",
                "configuration": {"epochs": 2, "learning_rate": 0.001},
                "edits": [],
            }
        )
        rnd, proposal, call_ids = self._propose(content)
        prompt = rnd.seen[0][0]["content"]
        self.assertNotIn("Inspect files with the provided tools", prompt)
        self.assertNotIn("call submit_experiment", prompt)
        self.assertNotIn("tools", rnd.options[0])
        self.assertEqual(proposal.edits, ())
        self.assertEqual(call_ids, ["call-1"])

    def test_plain_prose_uses_conservative_fallback(self):
        rnd, proposal, call_ids = self._propose(
            "I cannot inspect files without tools, so I will not submit a plan."
        )
        self.assertEqual(rnd.calls, 1)
        self.assertEqual(len(call_ids), 1)
        self.assertEqual(proposal.edits, ())
        self.assertTrue(proposal.configuration["response_fallback"])
        self.assertEqual(proposal.configuration["epochs"], 1)

    def test_truncated_json_uses_conservative_fallback(self):
        _, proposal, call_ids = self._propose(
            '{"diagnosis":"stable","configuration":{"epochs":2,'
        )
        self.assertEqual(len(call_ids), 1)
        self.assertEqual(proposal.edits, ())
        self.assertTrue(proposal.configuration["response_fallback"])

    def test_invalid_json_schema_uses_conservative_fallback(self):
        _, proposal, call_ids = self._propose('{"edits": []}')
        self.assertEqual(len(call_ids), 1)
        self.assertEqual(proposal.edits, ())
        self.assertTrue(proposal.configuration["response_fallback"])


class ToolCallingFallbackTests(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {"CONTEST_AGENT_TOOLS": "1"})
        self._env.start()

    def tearDown(self):
        self._env.stop()

    """If the gateway rejects tool calling, one plain completion must still decide."""

    def test_plain_completion_fallback(self):
        class _Round:
            def __init__(self):
                self.calls = 0
                self.max_output_tokens = 4096

            def model(self, messages, **kwargs):
                self.calls += 1
                if "tools" in kwargs:
                    raise RuntimeError("tools are not supported by this model")
                payload = {
                    "diagnosis": "tool calling unavailable",
                    "hypothesis": "train unchanged",
                    "change_summary": "none",
                    "configuration": {"epochs": 1, "learning_rate": 0.001},
                    "edits": [],
                }
                return SimpleNamespace(
                    call_id="plain-1",
                    response={
                        "choices": [
                            {"message": {"content": json.dumps(payload)}}
                        ]
                    },
                )

        rnd = _Round()
        with tempfile.TemporaryDirectory() as temporary:
            workspace = agent_experiment.WorkspaceRepo.create(
                Path(temporary) / "workspace",
                agent_experiment.PROJECT_ROOT / "tasks" / "A" / "baselines",
            )
            proposal, call_ids = agent_experiment.propose_experiment(
                rnd,
                workspace,
                dataset_key="A",
                round_index=1,
                current_validation={},
                history=[],
                max_steps=2,
                epoch_ceiling=5,
            )
        self.assertEqual(call_ids, ["plain-1"])
        self.assertEqual(proposal.edits, ())


if __name__ == "__main__":
    unittest.main()
