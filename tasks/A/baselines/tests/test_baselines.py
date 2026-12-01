import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from baselines.model import Model, checkpoint_digest
from baselines.a_class_bias import (
    apply_class_bias,
    fit_class_bias,
    validate_calibration,
)
from baselines.a_pair_guard import apply_guard, validate_guard
from baselines.model import RATIO_MEDIAN_BLEND
from baselines.data import flatten, read_dataset
from baselines.predict import predict
from baselines.train import metrics, train_run
import numpy as np


class CPUBaselineTests(unittest.TestCase):
    def test_a_class_bias_is_fitted_from_oof_and_survives_checkpoint(self):
        classes = [
            "Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"
        ]
        rows = []
        expected = []
        folds = []
        for label in range(6):
            for index in range(20):
                probabilities = [0.01] * 6
                if label == 3 and index % 2 == 0:
                    probabilities[0] = 0.50
                    probabilities[3] = 0.42
                else:
                    probabilities[label] = 0.90
                total = sum(probabilities)
                rows.append([value / total for value in probabilities])
                expected.append(label)
                folds.append(index // 4)
        calibration = fit_class_bias(
            np.asarray(rows),
            np.asarray(expected),
            classes,
            np.asarray(folds),
        )
        validate_calibration(calibration, classes)
        self.assertTrue(calibration["enabled"])
        self.assertFalse(calibration["public_validation_used_for_fit_or_threshold"])
        adjusted = apply_class_bias(calibration, np.asarray(rows))
        self.assertGreaterEqual(
            np.mean(np.argmax(adjusted, axis=1) == np.asarray(expected)),
            np.mean(np.argmax(np.asarray(rows), axis=1) == np.asarray(expected)),
        )

        x = np.zeros((1, 64), dtype=np.float64)
        model = Model(
            "classification",
            [f"f{index}" for index in range(64)],
            classes,
            x,
            np.asarray([0]),
            hidden=8,
        )
        model.meta["a_class_bias"] = calibration
        model.validate()
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoint.npz"
            model.save(checkpoint)
            loaded = Model.load(checkpoint)
            self.assertEqual(loaded.meta["a_class_bias"], calibration)

    def test_classification_macro_f1_denominator_is_fixed_by_checkpoint_classes(self):
        class FixedPredictionModel:
            meta = {"task": "classification", "classes": ["a", "b", "c"]}

            def predict(self, x):
                return np.asarray(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
                )

        result = metrics(
            FixedPredictionModel(),
            {"x": np.zeros((2, 1)), "y": np.asarray([0, 1], dtype=np.int64)},
        )
        self.assertEqual(result["macro_f1_denominator"], 3)
        self.assertAlmostEqual(result["per_class_f1"]["c"], 0.0)
        self.assertAlmostEqual(result["macro_f1"], 2.0 / 3.0)

    def arrays(self):
        x = np.asarray([[i / 10, (i % 3) / 3] for i in range(24)], dtype=np.float64)
        return x, x[:, 0] * 10 + 2

    def test_resume_preserves_adam_and_matches_continuous_training(self):
        x, y = self.arrays()
        config = dict(hidden=8, seed=42, learning_rate=.01, batch_size=7)
        continuous = Model("regression", ['x', 'y'], [], x, y, **config)
        continuous.fit(x, y, 4)
        resumed = Model("regression", ['x', 'y'], [], x, y, **config)
        resumed.fit(x, y, 2)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.npz'; resumed.save(path)
            first_digest = checkpoint_digest(path)
            loaded = Model.load(path)
            self.assertEqual(loaded.meta['steps'], 8)
            self.assertTrue(any(np.any(v != 0) for v in loaded.first.values()))
            np.testing.assert_array_equal(loaded.mean, resumed.mean)
            loaded.fit(x, y, 2)
            self.assertEqual(loaded.meta['steps'], continuous.meta['steps'])
            self.assertEqual(loaded.meta['epochs'], 4)
            for key in continuous.params:
                np.testing.assert_array_equal(continuous.params[key], loaded.params[key])
                np.testing.assert_array_equal(continuous.first[key], loaded.first[key])
                np.testing.assert_array_equal(continuous.second[key], loaded.second[key])
            loaded.save(Path(temp) / 'continued.npz')
            self.assertNotEqual(first_digest, checkpoint_digest(Path(temp) / 'continued.npz'))

    def test_checkpoint_bytes_are_reproducible_and_weights_are_cpu_arrays(self):
        x, y = self.arrays()
        with tempfile.TemporaryDirectory() as temp:
            hashes = []
            for i in range(2):
                model = Model('regression', ['x', 'y'], [], x, y, hidden=8)
                model.fit(x, y, 2)
                self.assertEqual(model.meta['device'], 'cpu')
                self.assertLess(model.meta['parameter_count'], 100000)
                self.assertTrue(all(isinstance(v, np.ndarray) for v in model.params.values()))
                path = Path(temp) / f'{i}.npz';model.save(path);hashes.append(checkpoint_digest(path))
            self.assertEqual(hashes[0], hashes[1])

    def test_weight_decay_is_opt_in_and_preserves_resume_determinism(self):
        x, y = self.arrays()
        config = dict(hidden=8, seed=42, learning_rate=.01, batch_size=7)
        default = Model('regression', ['x', 'y'], [], x, y, **config)
        explicit_zero = Model('regression', ['x', 'y'], [], x, y, **config)
        default.fit(x, y, 3)
        explicit_zero.fit(x, y, 3, weight_decay=0.0)
        self.assertNotIn('weight_decay', default.meta)
        for key in default.params:
            np.testing.assert_array_equal(default.params[key], explicit_zero.params[key])
        decayed = Model('regression', ['x', 'y'], [], x, y, **config)
        decayed.fit(x, y, 3, weight_decay=.01)
        self.assertEqual(decayed.meta['weight_decay'], .01)
        self.assertTrue(any(
            not np.array_equal(default.params[key], decayed.params[key])
            for key in default.params
        ))
        with self.assertRaises(ValueError):
            Model('regression', ['x', 'y'], [], x, y, **config).fit(
                x, y, 1, weight_decay=-.01,
            )

        continuous = Model('regression', ['x', 'y'], [], x, y, **config)
        continuous.fit(x, y, 4, weight_decay=.01)
        resumed = Model('regression', ['x', 'y'], [], x, y, **config)
        resumed.fit(x, y, 2, weight_decay=.01)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.npz'
            resumed.save(path)
            loaded = Model.load(path)
            loaded.fit(x, y, 2, weight_decay=.01)
            for key in continuous.params:
                np.testing.assert_array_equal(
                    continuous.params[key], loaded.params[key]
                )

    def test_object_checkpoint_payload_is_never_unpickled(self):
        class Unsafe:
            def __reduce__(self):
                return (eval, ("1 + 1",))
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / 'bad.npz'
            np.savez(file, payload=np.asarray([Unsafe()], dtype=object))
            with self.assertRaises(ValueError):Model.load(file)

    def test_prediction_checks_feature_schema_and_has_no_label_input(self):
        paths, _ = flatten({'x': 1, 'nested': [2]})
        x, y = self.arrays()
        model = Model('regression', paths, [], x, y, hidden=8)
        self.assertGreaterEqual(predict(model, {'x': 1, 'nested': [2]})['outputs']['value'], 0)
        with self.assertRaises(ValueError):predict(model, {'wrong': 1, 'nested': [2]})
        for key in ('RUL', 'true_rul', 'Normalized_RUL'):
            with self.assertRaises(ValueError):flatten({'nested': {key: 1}})

    def files(self, root, task='regression', labels=None):
        for split in ('train', 'validation'):
            rows = []
            for i in range(12):
                rows.append({'id': f'{split}-{i}', 'inputs': {'x': float(i), 'y': i % 3},
                             'answer': labels[i % len(labels)] if task == 'classification' else i * 2})
            (root / (split + '.jsonl')).write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
        return root / 'train.jsonl', root / 'validation.jsonl'

    def test_only_public_inputs_are_read_and_resume_receipt_binds_parent(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);train, val = self.files(root)
            hidden = root / 'hidden_test.jsonl';hidden.write_text('must not be read')
            original = Path.read_bytes
            def guarded(path):
                if path == hidden:raise AssertionError('hidden labels were read during baseline training')
                return original(path)
            with patch.object(Path, 'read_bytes', guarded):
                first = train_run('C', train, val, root / 'baseline', epochs=1)
                parent = root / 'baseline/checkpoint.npz'
                second = train_run('C', train, val, root / 'round1', resume=parent, epochs=1, stage_id='round1')
            self.assertEqual(second['parent_checkpoint_sha256'], first['checkpoint_sha256'])
            self.assertEqual(second['initial_steps'], first['final_steps'])
            self.assertGreater(second['final_steps'], second['initial_steps'])
            self.assertEqual(second['initial_epochs'], 1)
            self.assertEqual(second['final_epochs'], 2)
            self.assertFalse(second['official_scoring_ready'])
            self.assertEqual(len((root/'round1/history.jsonl').read_text().splitlines()), 1)
            with self.assertRaises(ValueError):train_run('C', train, val, root/'overwrite', resume=parent, epochs=1, seed=43)
            with self.assertRaises(ValueError):train_run('C', train, val, root/'baseline', epochs=1)

    def test_resume_can_change_only_shuffle_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train, val = self.files(root)
            initial = train_run("C", train, val, root / "initial", epochs=1)
            report = train_run(
                "C", train, val, root / "shuffled",
                resume=root / "initial/checkpoint.npz", epochs=1,
                shuffle_seed=123, stage_id="shuffled",
            )
            self.assertEqual(report["seed"], initial["seed"])
            self.assertEqual(report["shuffle_seed"], 123)
            loaded = Model.load(root / "shuffled/checkpoint.npz")
            self.assertEqual(loaded.meta["seed"], initial["seed"])
            self.assertEqual(loaded.meta["shuffle_seed"], 123)

    def test_validation_cannot_change_baseline_standardization(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);train,val=self.files(root)
            train_run('C',train,val,root/'initial',epochs=1)
            parent=Model.load(root/'initial/checkpoint.npz')
            rows=[json.loads(line) for line in val.read_text().splitlines()]
            for row in rows:row['inputs']['x'] += 1000000
            val.write_text('\n'.join(json.dumps(row) for row in rows))
            train_run('C',train,val,root/'continued',resume=root/'initial/checkpoint.npz',epochs=1)
            continued=Model.load(root/'continued/checkpoint.npz')
            np.testing.assert_array_equal(parent.mean,continued.mean)
            np.testing.assert_array_equal(parent.scale,continued.scale)

    def test_resume_rejects_claimed_architecture_or_seed_change_before_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);train,val=self.files(root)
            train_run('C',train,val,root/'initial',epochs=1)
            parent=root/'initial/checkpoint.npz';digest=checkpoint_digest(parent)
            original=json.loads((Path(__file__).resolve().parents[1]/'configs/C.json').read_text())
            for field,value in [('hidden',64),('seed',43)]:
                config={**original,field:value};profile=root/'changed.json';profile.write_text(json.dumps(config))
                with patch.object(Model,'fit',side_effect=AssertionError('incompatible resume must never train')):
                    with self.assertRaisesRegex(ValueError,'hidden width|random seed'):
                        train_run(profile,train,val,root/'invalid',resume=parent,epochs=1)
                self.assertFalse((root/'invalid').exists())
                self.assertEqual(checkpoint_digest(parent),digest)

    def test_classification_labels_and_b_provenance_are_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);train,val=self.files(root,'classification',['Normal','Degrading','SevereFault'])
            with self.assertRaises(ValueError):train_run('B',train,val,root/'missing',epochs=1)
            provenance=root/'labels.json';provenance.write_text(json.dumps({'status':'draft','method':'test fixture labels; not committee approval'}))
            report=train_run('B',train,val,root/'baseline',epochs=1,label_provenance=provenance)
            self.assertEqual(report['label_provenance']['declared_status'],'draft')
            model=Model.load(root/'baseline/checkpoint.npz')
            response=predict(model,{'x':1.0,'y':1})
            self.assertEqual({o['label'] for o in response['outputs']},{'Normal','Degrading','SevereFault'})
            self.assertAlmostEqual(sum(o['score'] for o in response['outputs']),1)
            with self.assertRaises(ValueError):read_dataset(train,'classification',['0','1','2'])

    def test_overlapping_sample_ids_are_not_allowed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);train,val=self.files(root);val.write_bytes(train.read_bytes())
            with self.assertRaises(ValueError):train_run('C',train,val,root/'bad',epochs=1)

    def test_block_ratio_transform_is_saved_in_checkpoint_metadata(self):
        raw = (np.arange(32, dtype=np.float64).reshape(1, 32) / 7) - 2
        transformed = Model.transform_input(raw, 'block_ratio_v1', blocks=4)
        self.assertTrue(np.all(np.isfinite(transformed)))
        model = Model('classification', [f'f{i}' for i in range(32)], ['a', 'b'], transformed, np.asarray([0]), hidden=8)
        model.meta['input_transform'] = 'block_ratio_v1'
        model.meta['input_transform_blocks'] = 4
        model.validate()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.npz';model.save(path)
            loaded = Model.load(path)
            self.assertEqual(loaded.meta['input_transform'], 'block_ratio_v1')
            np.testing.assert_allclose(loaded.predict(raw), model.predict(raw))

    def test_zero_safe_and_robust_block_transforms_are_finite(self):
        raw = np.arange(32, dtype=np.float64).reshape(1, 32) / 7 + 1
        raw[0, :8] = np.arange(8, dtype=np.float64)
        raw[0, 0] = 0.0
        v1 = Model.transform_input(raw, "block_ratio_v1", blocks=4)
        v2 = Model.transform_input(raw, "block_ratio_v2", blocks=4)
        v3 = Model.transform_input(raw, "block_ratio_v3", blocks=4)
        hybrid = Model.transform_input(
            raw, "block_ratio_cross_base_v1", blocks=4,
        )
        robust = Model.transform_input(raw, "block_robust_v1", blocks=4)
        cross_sensor = Model.transform_input(
            raw, "cross_sensor_abs_ratio_v1", blocks=4,
        )
        median_ratio = Model.transform_input(
            raw, "block_ratio_median_v1", blocks=4,
        )
        blends = {
            alpha: Model.transform_input(raw, transform, blocks=4)
            for transform, alpha in RATIO_MEDIAN_BLEND.items()
        }
        for blend in blends.values():
            self.assertTrue(np.all(np.isfinite(blend)))
            self.assertLessEqual(float(np.max(np.abs(blend))), 6.0)
        np.testing.assert_allclose(
            blends[0.05], 0.95 * v2 + 0.05 * median_ratio,
            rtol=0.0, atol=1e-12,
        )
        np.testing.assert_allclose(v2[0, :8], 0.0)
        np.testing.assert_allclose(v1[0, 8:], v2[0, 8:])
        np.testing.assert_allclose(v2[0, :8], v3[0, :8])
        self.assertTrue(np.all(np.isfinite(median_ratio)))
        self.assertLessEqual(float(np.max(np.abs(median_ratio))), 6.0)
        self.assertTrue(np.all(np.isfinite(hybrid)))
        np.testing.assert_allclose(v2[0, 1:8], hybrid[0, 1:8])
        self.assertAlmostEqual(hybrid[0, 0], 0.0)
        extreme = raw.copy()
        extreme[0, 8] = raw[0, 4] * 1_000_000
        self.assertTrue(np.all(np.isfinite(v2)))
        self.assertTrue(np.all(np.isfinite(v3)))
        extreme_v2 = Model.transform_input(extreme, "block_ratio_v2", blocks=4)
        extreme_v3 = Model.transform_input(extreme, "block_ratio_v3", blocks=4)
        self.assertLess(abs(extreme_v3[0, 8]), abs(extreme_v2[0, 8]))
        self.assertTrue(np.all(np.isfinite(robust)))
        self.assertTrue(np.all(np.isfinite(cross_sensor)))

        model = Model(
            "classification", [f"f{i}" for i in range(32)], ["a", "b"],
            raw, np.asarray([0]), hidden=8,
        )
        model.configure_input_transform(
            "block_ratio_v2", blocks=4, training_x=raw,
        )
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint.npz"
            model.save(checkpoint)
            loaded = Model.load(checkpoint)
            self.assertEqual(loaded.meta["input_transform"], "block_ratio_v2")
            np.testing.assert_allclose(loaded.predict(raw), model.predict(raw))

    def test_resume_preserves_checkpoint_transform_and_scaling_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            for index in range(24):
                features = [float((index + feature) % 11) for feature in range(32)]
                rows.append({
                    "id": f"sample-{index}",
                    "inputs": {"features": features},
                    "answer": "a" if index % 2 else "b",
                })
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            train.write_text("\n".join(json.dumps(row) for row in rows[:16]) + "\n")
            validation.write_text("\n".join(json.dumps(row) for row in rows[16:]) + "\n")
            profile = {
                "profile": "A", "task": "classification", "classes": ["a", "b"],
                "hidden": 8, "seed": 42, "learning_rate": 0.01,
                "batch_size": 4, "epochs": 1, "selection_metric": "macro_f1",
                "input_transform": "block_ratio_v2", "input_transform_blocks": 4,
            }
            profile_path = root / "profile.json"
            profile_path.write_text(json.dumps(profile))
            train_run(profile_path, train, validation, root / "initial", epochs=1)
            parent_path = root / "initial/checkpoint.npz"
            parent = Model.load(parent_path)
            digest = checkpoint_digest(parent_path)
            continued = train_run(
                profile_path, train, validation, root / "continued",
                resume=parent_path, epochs=1,
            )
            self.assertEqual(continued["configuration"]["input_transform"], "block_ratio_v2")
            loaded = Model.load(root / "continued/checkpoint.npz")
            np.testing.assert_array_equal(parent.mean, loaded.mean)
            np.testing.assert_array_equal(parent.scale, loaded.scale)
            changed = {**profile, "input_transform": "block_ratio_v1"}
            changed_path = root / "changed.json"
            changed_path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "preserve the checkpoint input transform"):
                train_run(
                    changed_path, train, validation, root / "invalid",
                    resume=parent_path, epochs=1,
                )
            self.assertFalse((root / "invalid").exists())
            self.assertEqual(checkpoint_digest(parent_path), digest)

    def test_pair_guard_is_narrow_and_survives_checkpoint_round_trip(self):
        features = 64
        augmented = features + 64 + 32
        guard = {
            "format": "contest.a-cross-sensor-pair-guard.v1",
            "input_features": features,
            "transformed_features": augmented,
            "from_class_index": 0,
            "to_class_index": 3,
            "threshold": -1.0,
            "direction": [0.0] * augmented,
            "midpoint": [0.0] * augmented,
            "mean": [0.0] * augmented,
            "scale": [1.0] * augmented,
        }
        x = np.arange(features, dtype=np.float64).reshape(1, features) / 10.0
        validate_guard(guard, features)
        probabilities = np.asarray([[0.6, 0.0, 0.4, 0.0, 0.0, 0.0], [0.0, 0.0, 0.9, 0.0, 0.1, 0.0]])
        adjusted = apply_guard(guard, np.repeat(x, 2, axis=0), probabilities)
        np.testing.assert_allclose(adjusted.sum(axis=1), 1.0)
        self.assertAlmostEqual(adjusted[0, 0], 0.3)
        self.assertAlmostEqual(adjusted[0, 3], 0.3)
        np.testing.assert_allclose(adjusted[0, [1, 2, 4, 5]], probabilities[0, [1, 2, 4, 5]])
        np.testing.assert_allclose(adjusted[1], probabilities[1])
        model = Model(
            "classification", [f"f{index}" for index in range(features)],
            ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"],
            x, np.asarray([0]), hidden=8,
        )
        model.meta["a_pair_guard"] = guard
        model.validate()
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint.npz"
            model.save(checkpoint)
            loaded = Model.load(checkpoint)
            self.assertEqual(loaded.meta["a_pair_guard"], guard)
            np.testing.assert_allclose(loaded.predict(x), model.predict(x))

    def test_train_run_fits_a_pair_guard_from_public_training_meta_only(self):
        classes = [
            "Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"
        ]

        def write_rows(path, prefix, start):
            rows = []
            for index in range(36):
                label = index % len(classes)
                features = [float((index + feature) % 17) for feature in range(128)]
                if label in (0, 3):
                    features[0] = 100.0 if label == 3 else 1.0
                rows.append({
                    "id": f"{prefix}-{index}",
                    "inputs": {"features": features},
                    "answer": classes[label],
                    "meta": {"source_index": start + index},
                })
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            write_rows(train, "train", 1)
            write_rows(validation, "validation", 1001)
            profile = {
                "profile": "A",
                "task": "classification",
                "classes": classes,
                "hidden": 8,
                "seed": 42,
                "learning_rate": 0.01,
                "batch_size": 12,
                "epochs": 1,
                "selection_metric": "macro_f1",
            }
            profile_path = root / "profile.json"
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            output = root / "candidate"
            report = train_run(
                profile_path, train, validation, output, epochs=1, stage_id="guard-test"
            )
            summary = report["a_pair_guard"]
            self.assertTrue(summary["enabled"])
            self.assertEqual(summary["training_rows"], 12)
            self.assertEqual(summary["positive_rows"], 6)
            self.assertFalse(summary["public_validation_used_for_fit_or_threshold"])
            self.assertEqual(summary["chronology_source"], "meta.source_index")
            self.assertEqual(summary["selection_data"], "training-domain chronological OOF only")
            loaded = Model.load(output / "checkpoint.npz")
            self.assertEqual(loaded.meta["a_pair_guard"]["training_rows"], 12)
            self.assertEqual(loaded.meta["a_pair_guard"]["format"], "contest.a-cross-sensor-pair-guard.v1")

    def test_a_pair_guard_uses_jsonl_row_order_when_meta_is_missing(self):
        classes = [
            "Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            for index in range(36):
                label = index % len(classes)
                rows.append({
                    "id": f"train-{index}",
                    "inputs": {"features": [float((index + j) % 17) for j in range(128)]},
                    "answer": classes[label],
                })
            train = root / "train.jsonl"
            train.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            validation = root / "validation.jsonl"
            validation.write_text("\n".join(json.dumps({
                "id": f"validation-{index}",
                "inputs": {"features": [float((index + j) % 17) for j in range(128)]},
                "answer": classes[index % len(classes)],
            }) for index in range(12)) + "\n", encoding="utf-8")
            profile = {
                "profile": "A",
                "task": "classification",
                "classes": classes,
                "hidden": 8,
                "seed": 42,
                "learning_rate": 0.01,
                "batch_size": 12,
                "epochs": 1,
            }
            profile_path = root / "profile.json"
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            output = root / "candidate"
            report = train_run(profile_path, train, validation, output, epochs=1)
            self.assertEqual(
                report["a_pair_guard"]["chronology_source"], "jsonl_row_order"
            )
            loaded = Model.load(output / "checkpoint.npz")
            self.assertEqual(
                loaded.meta["a_pair_guard"]["chronology_source"], "jsonl_row_order"
            )

if __name__ == '__main__':
    unittest.main()

