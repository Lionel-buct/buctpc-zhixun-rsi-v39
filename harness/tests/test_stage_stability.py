"""Rule-bound tests for the auditable stage-stability skill."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from harness import stage_stability as skill


class HistoryAuditTests(unittest.TestCase):
    def test_uses_only_platform_supplied_ids(self) -> None:
        history = [
            {
                "id": "platform-history-1",
                "round_index": 1,
                "accepted": True,
                "metrics_after": {"rmse": 500.0, "mae": 300.0},
            },
            {
                "id": "platform-history-2",
                "round_index": 2,
                "accepted": False,
                "metrics_after": {"rmse": 510.0, "mae": 310.0},
            },
        ]
        audit = skill.read_history(
            history,
            ["platform-history-1", "platform-history-2"],
            current_validation={"rmse": 500.0},
        )
        self.assertEqual(audit["read_ids"], ["platform-history-1", "platform-history-2"])
        self.assertEqual(audit["known_accepted_count"], 1)
        self.assertEqual(audit["known_rejected_count"], 1)
        self.assertEqual(audit["consecutive_explicit_rejections"], 1)
        self.assertEqual(audit["current_validation"], {"rmse": 500.0})

    def test_mismatched_history_ids_are_rejected(self) -> None:
        history = [{"id": "real-id", "metrics_after": {"rmse": 1.0}}]
        with self.assertRaises(skill.StageSkillError):
            skill.read_history(history, ["invented-id"])

    def test_unknown_decision_does_not_create_a_rejection_streak(self) -> None:
        history = [
            {"id": "h-1", "selected_artifact_id": "artifact-1"},
            {"id": "h-2", "selected_artifact_id": "artifact-2"},
        ]
        audit = skill.read_history(history, ["h-1", "h-2"])
        self.assertEqual(audit["known_decision_count"], 0)
        self.assertEqual(audit["consecutive_explicit_rejections"], 0)


class PlanGuardTests(unittest.TestCase):
    def test_a_round_one_uses_verified_stage_stable_recipe(self) -> None:
        audit = skill.read_history([], [])
        guarded = skill.guard_plan(
            "A",
            1,
            {"epochs": 1, "learning_rate": 0.001, "batch_size": 128},
            audit,
        )
        self.assertEqual(guarded["epochs"], 1)
        self.assertEqual(guarded["learning_rate"], 0.002)
        self.assertEqual(guarded["batch_size"], 128)
        self.assertEqual(guarded["stage_skill"]["mode"], "a_stage_stable_round1")

    def test_b_round_one_uses_verified_stage_stable_recipe(self) -> None:
        audit = skill.read_history([], [])
        guarded = skill.guard_plan(
            "B",
            1,
            {"epochs": 1, "learning_rate": 0.01, "batch_size": None},
            audit,
        )
        self.assertEqual(guarded["epochs"], 1)
        self.assertEqual(guarded["learning_rate"], 0.001)
        self.assertEqual(guarded["batch_size"], 128)
        self.assertEqual(guarded["stage_skill"]["mode"], "b_stage_stable_round1")

    def test_b_late_rounds_use_the_output_layer_light_recipe(self) -> None:
        audit = skill.read_history([], [])
        guarded = skill.guard_plan(
            "B",
            3,
            {"epochs": 1, "learning_rate": 0.01, "batch_size": None},
            audit,
        )
        self.assertEqual(guarded["epochs"], 1)
        self.assertEqual(guarded["learning_rate"], 0.0003)
        self.assertEqual(guarded["batch_size"], 128)
        self.assertEqual(
            guarded["stage_skill"]["mode"], "b_output_layer_light_round"
        )
        self.assertEqual(guarded["trainable_parameters"], ["w2", "b2"])
        self.assertEqual(
            guarded["stage_skill"]["after"]["trainable_parameters"],
            ["w2", "b2"],
        )

    def test_two_explicit_rejections_trigger_conservative_recovery(self) -> None:
        history = [
            {"id": "h-1", "accepted": False},
            {"id": "h-2", "accepted": False},
        ]
        audit = skill.read_history(history, ["h-1", "h-2"])
        guarded = skill.guard_plan(
            "C",
            3,
            {"epochs": 1, "learning_rate": 0.002, "batch_size": 4096},
            audit,
        )
        self.assertEqual(guarded["epochs"], 1)
        self.assertEqual(guarded["learning_rate"], 0.001)
        self.assertEqual(
            guarded["stage_skill"]["mode"],
            "two_rejections_conservative_recovery",
        )


class RecordTests(unittest.TestCase):
    def test_a_stage_proxy_uses_public_macro_f1_gain(self) -> None:
        report = {
            "validation_details_before": {
                "stage_proxy": {
                    "batch-1": {"macro_f1": 0.50},
                    "batch-2": {"macro_f1": 0.60},
                }
            },
            "validation_details_after": {
                "stage_proxy": {
                    "batch-1": {"macro_f1": 0.55},
                    "batch-2": {"macro_f1": 0.54},
                }
            },
        }
        proxy = skill._stage_proxy("A", report)
        self.assertEqual(proxy["negative_stage_count"], 1)
        self.assertEqual(proxy["worst_stage"], "batch-2")
        self.assertAlmostEqual(proxy["mean_relative_improvement_proxy"], 0.0)

    def test_record_contains_b_bearing_proxy_and_explicit_rollback(self) -> None:
        history = [{"id": "history-1", "accepted": True, "metrics_after": {"rmse": 700.0}}]
        audit = skill.read_history(history, ["history-1"])
        proposal = SimpleNamespace(
            hypothesis="Reduce the worst bearing error without new data.",
            change_summary="Use the public-data bearing-balanced continuation.",
        )
        report = {
            "configuration": {
                "requested_epochs": 1,
                "learning_rate": 0.001,
                "batch_size": 128,
            },
            "initial_epochs": 15,
            "final_epochs": 16,
            "initial_steps": 825,
            "final_steps": 880,
            "checkpoint_sha256": "sha256:abc",
            "training_seconds": 0.25,
            "parameter_count": 865,
            "train_rows": 100,
            "validation_rows": 20,
            "cpu_threads_requested": 2,
            "validation_details_before": {
                "per_bearing": {
                    "bearing-a": {"rmse": 100.0},
                    "bearing-b": {"rmse": 200.0},
                }
            },
            "validation_details_after": {
                "per_bearing": {
                    "bearing-a": {"rmse": 90.0},
                    "bearing-b": {"rmse": 210.0},
                }
            },
        }
        record = skill.build_record(
            task="B",
            round_index=2,
            history_audit=audit,
            proposal=proposal,
            plan={"epochs": 1, "learning_rate": 0.001, "batch_size": 128},
            report=report,
            before={"rmse": 700.0, "mae": 500.0},
            after={"rmse": 710.0, "mae": 510.0},
            accepted=False,
            gate_reason="rmse did not improve beyond the safety threshold",
            selected_artifact_id="parent-artifact",
            candidate_artifact_id="candidate-artifact",
            model_call_ids=["model-call-1"],
        )
        self.assertEqual(record["history_read"]["ids"], ["history-1"])
        self.assertEqual(record["public_metrics"]["primary"], "rmse")
        self.assertEqual(record["stage_proxy"]["negative_stage_count"], 1)
        self.assertEqual(record["stage_proxy"]["worst_stage"], "bearing-b")
        self.assertTrue(record["decision"]["rollback"])
        self.assertEqual(record["decision"]["selected_artifact_id"], "parent-artifact")
        self.assertFalse(record["compliance"]["hidden_labels_read"])

        with tempfile.TemporaryDirectory() as temporary:
            path = skill.write_record(Path(temporary), record)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), record)


class BMigrationProfileTests(unittest.TestCase):
    def test_a_stage_profile_is_train_only_and_bounded(self) -> None:
        import contest_submission

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = root / "baselines" / "configs" / "A.json"
            profile.parent.mkdir(parents=True)
            profile.write_text(
                json.dumps({"profile": "A", "classes": ["a", "b"]}),
                encoding="utf-8",
            )
            workspace = SimpleNamespace(baselines=root / "baselines")
            contest_submission._apply_a_stage_profile(workspace)
            result = json.loads(profile.read_text(encoding="utf-8"))
            self.assertEqual(result["class_weighting"], "sqrt_inverse")
            self.assertEqual(result["max_class_weight"], 1.5)
            self.assertNotIn("validation", result)

    def test_migration_rewrites_the_complete_measured_b_recipe(self) -> None:
        import contest_submission

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = root / "baselines" / "configs" / "B.json"
            profile.parent.mkdir(parents=True)
            profile.write_text(
                json.dumps(
                    {
                        "profile": "B",
                        "task": "regression",
                        "target_unit": "minutes",
                        "classes": [],
                        "hidden": 24,
                        "seed": 42,
                        "learning_rate": 0.003,
                        "batch_size": 128,
                        "epochs": 1,
                    }
                ),
                encoding="utf-8",
            )
            workspace = SimpleNamespace(baselines=root / "baselines")
            contest_submission._apply_b_migration_profile(workspace)
            result = json.loads(profile.read_text(encoding="utf-8"))
            self.assertEqual(result["input_transform"], "scale_invariant_energy_share_v1")
            self.assertEqual(result["sample_weighting"], ["bearing_balanced"])
            self.assertEqual(result["bearing_weight_power"], 3.5)

    def test_b_late_profile_only_trains_the_output_layer(self) -> None:
        import contest_submission

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = root / "baselines" / "configs" / "B.json"
            profile.parent.mkdir(parents=True)
            profile.write_text(
                json.dumps({"profile": "B", "epochs": 1}), encoding="utf-8"
            )
            workspace = SimpleNamespace(baselines=root / "baselines")
            contest_submission._apply_b_light_profile(workspace)
            result = json.loads(profile.read_text(encoding="utf-8"))
            self.assertEqual(result["trainable_parameters"], ["w2", "b2"])
            self.assertEqual(result["learning_rate"], 0.0003)
            self.assertEqual(result["batch_size"], 128)
            self.assertEqual(result["epochs"], 1)


if __name__ == "__main__":
    unittest.main()
