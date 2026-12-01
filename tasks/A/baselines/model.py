"""Small NumPy MLP + Adam. Checkpoints preserve every state needed to resume."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import zipfile

_THREADS = int(os.environ.get("BASELINE_CPU_THREADS", "1"))
if not 1 <= _THREADS <= 8:
    raise ValueError("BASELINE_CPU_THREADS must be between 1 and 8")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(_THREADS)
import numpy as np

try:
    from .a_class_bias import apply_class_bias, validate_calibration
    from .a_pair_guard import apply_guard, validate_guard
    from .a_drift_router import apply_router, validate_router
    from .a_boundary_router import apply_boundary_router, validate_boundary_router
except ImportError:
    from a_class_bias import apply_class_bias, validate_calibration
    from a_pair_guard import apply_guard, validate_guard
    from a_drift_router import apply_router, validate_router
    from a_boundary_router import apply_boundary_router, validate_boundary_router

PARAMETERS = ("w1", "b1", "w2", "b2")
FORMAT = "contest.cpu-mlp.v1"
BLOCK_RATIO_BLOCKS = 16
RATIO_MEDIAN_BLEND = {
    "block_ratio_mix05_v1": 0.05,
    "block_ratio_mix10_v1": 0.10,
    "block_ratio_mix20_v1": 0.20,
    "block_ratio_mix35_v1": 0.35,
}
SUPPORTED_INPUT_TRANSFORMS = (
    None, "block_ratio_v1", "block_ratio_v2", "block_ratio_v3",
    "block_ratio_cross_base_v1", "block_robust_v1",
    "cross_sensor_abs_ratio_v1", "block_ratio_median_v1",
    *RATIO_MEDIAN_BLEND,
)
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024


class Model:
    def __init__(self, task, paths, classes, x, y, *, hidden=32, seed=42, learning_rate=.003, batch_size=128):
        if task not in ("classification", "regression") or not 1 <= hidden <= 128:
            raise ValueError("invalid model configuration")
        if x.ndim != 2 or x.shape[1] != len(paths):
            raise ValueError("feature schema mismatch")
        output = len(classes) if task == "classification" else 1
        if task == "classification" and (len(classes) < 2 or len(set(classes)) != len(classes)):
            raise ValueError("classification needs distinct classes")
        count = x.shape[1] * hidden + hidden + hidden * output + output
        if count >= 100000:
            raise ValueError("reference baseline must have fewer than 100,000 parameters")
        rng = np.random.default_rng(seed)
        self.params = {"w1": rng.normal(0, math.sqrt(1 / x.shape[1]), (x.shape[1], hidden)),
                       "b1": np.zeros(hidden), "w2": rng.normal(0, math.sqrt(1 / hidden), (hidden, output)),
                       "b2": np.zeros(output)}
        self.first = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.second = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-12] = 1
        self.meta = {"format": FORMAT, "device": "cpu", "task": task, "paths": paths,
                     "classes": list(classes), "hidden": hidden, "seed": seed, "shuffle_seed": seed,
                     "epochs": 0, "steps": 0,
                     "learning_rate": learning_rate, "batch_size": batch_size, "parameter_count": count,
                     "target_mean": float(y.mean()) if task == "regression" else 0.0,
                     "target_scale": max(float(y.std()), 1.0) if task == "regression" else 1.0}
        self.validate()

    def validate(self):
        m = self.meta
        if m.get("format") != FORMAT or m.get("device") != "cpu" or m.get("task") not in ("classification", "regression"):
            raise ValueError("unsupported checkpoint")
        for name in ("seed", "epochs", "steps", "hidden", "batch_size", "parameter_count"):
            if type(m.get(name)) is not int or m[name] < 0:
                raise ValueError("invalid checkpoint integer")
        if not 1 <= m["hidden"] <= 128 or not 1 <= m["batch_size"] <= 65536 or not 0 < m["parameter_count"] < 100000:
            raise ValueError("invalid checkpoint architecture")
        if not 0 <= m["seed"] < 2**32:
            raise ValueError("seed must fit an unsigned 32-bit integer")
        shuffle_seed = m.get("shuffle_seed", m["seed"])
        if type(shuffle_seed) is not int or not 0 <= shuffle_seed < 2**32:
            raise ValueError("shuffle seed must fit an unsigned 32-bit integer")
        if not isinstance(m.get("paths"), list) or not 1 <= len(m["paths"]) <= 4096 or any(not isinstance(p, str) for p in m["paths"]) or len(set(m["paths"])) != len(m["paths"]):
            raise ValueError("invalid checkpoint feature schema")
        classes = m.get("classes")
        if not isinstance(classes, list) or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes):
            raise ValueError("invalid checkpoint classes")
        if (m["task"] == "classification" and len(classes) < 2) or (m["task"] == "regression" and classes):
            raise ValueError("invalid checkpoint classes")
        for name in ("learning_rate", "target_mean", "target_scale"):
            if isinstance(m.get(name), bool) or not isinstance(m.get(name), (float, int)) or not math.isfinite(m[name]):
                raise ValueError("invalid checkpoint numeric state")
        if not 0 < m["learning_rate"] <= 1 or m["target_scale"] <= 0:
            raise ValueError("invalid optimizer/scaler state")
        input_size, hidden = len(m["paths"]), m["hidden"]
        output = len(classes) if m["task"] == "classification" else 1
        shapes = {"w1": (input_size, hidden), "b1": (hidden,), "w2": (hidden, output), "b2": (output,)}
        for group in (self.params, self.first, self.second):
            if set(group) != set(PARAMETERS):
                raise ValueError("checkpoint tensors missing")
            for name, shape in shapes.items():
                if group[name].shape != shape or group[name].dtype != np.dtype("float64") or not np.all(np.isfinite(group[name])):
                    raise ValueError("checkpoint tensor shape or values invalid")
        if sum(value.size for value in self.params.values()) != m["parameter_count"]:
            raise ValueError("checkpoint parameter count mismatch")
        if self.mean.dtype != np.dtype("float64") or self.scale.dtype != np.dtype("float64") or self.mean.shape != (input_size,) or self.scale.shape != (input_size,) or not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ValueError("checkpoint normalization invalid")
        transform = m.get("input_transform")
        if transform not in SUPPORTED_INPUT_TRANSFORMS:
            raise ValueError("unsupported input transform")
        if transform is not None:
            blocks = m.get("input_transform_blocks", BLOCK_RATIO_BLOCKS)
            if type(blocks) is not int or not 1 <= blocks <= input_size or input_size % blocks:
                raise ValueError("invalid transform block count")
        if any(np.any(value < 0) for value in self.second.values()):
            raise ValueError("invalid Adam second moment")
        guard = m.get("a_pair_guard")
        if guard is not None:
            if m["task"] != "classification":
                raise ValueError("A pair guard requires classification")
            validate_guard(guard, input_size)
        calibration = m.get("a_class_bias")
        if calibration is not None:
            if m["task"] != "classification":
                raise ValueError("A class calibration requires classification")
            validate_calibration(calibration, classes)
        router = m.get("a_drift_router")
        if router is not None:
            if m["task"] != "classification":
                raise ValueError("A drift router requires classification")
            validate_router(router, input_size, classes)
        boundary_router = m.get("a_boundary_router")
        if boundary_router is not None:
            if m["task"] != "classification":
                raise ValueError("A boundary router requires classification")
            validate_boundary_router(boundary_router, input_size, classes)

    @staticmethod
    def transform_input(x, transform, *, blocks=BLOCK_RATIO_BLOCKS):
        """Apply a stateless checkpoint-declared input transform."""
        if transform is None:
            return x
        if transform not in SUPPORTED_INPUT_TRANSFORMS:
            raise ValueError("unsupported input transform")
        if x.ndim != 2 or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        if type(blocks) is not int or not 1 <= blocks <= x.shape[1]:
            raise ValueError("invalid transform block count")
        if x.shape[1] % blocks:
            raise ValueError("feature count is not divisible by transform blocks")
        signed = np.sign(x) * np.log1p(np.abs(x))
        block_view = signed.reshape(len(x), blocks, x.shape[1] // blocks)
        if transform == "block_robust_v1":
            center = np.median(block_view, axis=2, keepdims=True)
            mad = np.median(np.abs(block_view - center), axis=2, keepdims=True) * 1.4826
            scale = np.where(mad < 1e-8, 1.0, mad)
            transformed = np.clip((block_view - center) / scale, -10, 10)
        elif transform == "block_ratio_median_v1":
            magnitude = np.median(np.abs(block_view), axis=2, keepdims=True)
            invalid = magnitude < 1e-8
            transformed = block_view / np.where(invalid, 1.0, magnitude)
            transformed = np.where(invalid, 0.0, transformed)
            transformed = np.clip(
                np.sign(transformed) * np.log1p(np.abs(transformed)), -6, 6
            )
        elif transform in RATIO_MEDIAN_BLEND:
            base = block_view[:, :, :1]
            invalid = np.abs(base) < 1e-12
            ratio_first = block_view / np.where(invalid, 1.0, base)
            ratio_first = np.where(invalid, 0.0, ratio_first)
            magnitude = np.median(np.abs(block_view), axis=2, keepdims=True)
            magnitude_invalid = magnitude < 1e-8
            ratio_median = block_view / np.where(magnitude_invalid, 1.0, magnitude)
            ratio_median = np.where(magnitude_invalid, 0.0, ratio_median)
            ratio_median = np.clip(
                np.sign(ratio_median) * np.log1p(np.abs(ratio_median)), -6, 6
            )
            alpha = RATIO_MEDIAN_BLEND[transform]
            transformed = np.clip(
                (1.0 - alpha) * ratio_first + alpha * ratio_median, -6, 6
            )
        elif transform in (
            "block_ratio_v1", "block_ratio_v2", "block_ratio_v3",
            "block_ratio_cross_base_v1",
        ):
            base = block_view[:, :, :1].copy()
            if transform == "block_ratio_v1":
                base[np.abs(base) < 1e-12] = 1.0
                transformed = block_view / base
            else:
                invalid = np.abs(base) < 1e-12
                transformed = block_view / np.where(invalid, 1.0, base)
                transformed = np.where(invalid, 0.0, transformed)
                if transform == "block_ratio_cross_base_v1":
                    magnitude = np.median(np.abs(base), axis=1, keepdims=True)
                    magnitude = np.where(magnitude < 1e-8, 1.0, magnitude)
                    transformed[:, :, :1] = np.clip(
                        base / magnitude, -10, 10
                    )
                elif transform == "block_ratio_v3":
                    transformed = np.sign(transformed) * np.log1p(np.abs(transformed))
        else:
            scale = np.median(np.abs(block_view), axis=1, keepdims=True)
            scale = np.where(scale < 1e-8, 1.0, scale)
            transformed = np.clip(block_view / scale, -10, 10)
        if not np.all(np.isfinite(transformed)):
            raise ValueError("input transform produced nonfinite features")
        return transformed.reshape(x.shape)

    def normalized(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        x = self.transform_input(
            x,
            self.meta.get("input_transform"),
            blocks=self.meta.get("input_transform_blocks", BLOCK_RATIO_BLOCKS),
        )
        return np.clip((x - self.mean) / self.scale, -10, 10)

    def configure_input_transform(self, transform, *, blocks=BLOCK_RATIO_BLOCKS, training_x=None):
        """Declare a stateless transform and refit only its input scaling."""
        if transform is None:
            self.meta.pop("input_transform", None)
            self.meta.pop("input_transform_blocks", None)
        else:
            if transform not in SUPPORTED_INPUT_TRANSFORMS:
                raise ValueError("unsupported input transform")
            self.meta["input_transform"] = transform
            self.meta["input_transform_blocks"] = int(blocks)
        if training_x is not None:
            transformed = self.transform_input(
                np.asarray(training_x, dtype=np.float64), transform, blocks=blocks
            )
            if transformed.ndim != 2 or transformed.shape[1] != len(self.meta["paths"]):
                raise ValueError("transform training feature schema mismatch")
            self.mean = transformed.mean(axis=0)
            self.scale = transformed.std(axis=0)
            self.scale[self.scale < 1e-12] = 1
        self.validate()

    def forward(self, x):
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        return hidden, hidden @ self.params["w2"] + self.params["b2"]

    def fit(self, x, y, epochs, sample_weight=None, weight_decay=0.0):
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        if (
            isinstance(weight_decay, bool)
            or not isinstance(weight_decay, (int, float))
            or not math.isfinite(weight_decay)
            or not 0 <= weight_decay <= 1
        ):
            raise ValueError("weight_decay must be finite and between 0 and 1")
        if sample_weight is None:
            sample_weight = np.ones(len(x), dtype=np.float64)
        else:
            sample_weight = np.asarray(sample_weight, dtype=np.float64)
            if (sample_weight.shape != (len(x),) or not np.all(np.isfinite(sample_weight))
                    or np.any(sample_weight < 0) or not np.any(sample_weight > 0)):
                raise ValueError("invalid sample weights")
            sample_weight = sample_weight / sample_weight.mean()
        x = self.normalized(x)
        if y.shape != (len(x),) or not len(x):
            raise ValueError("target shape mismatch")
        if self.meta["task"] == "regression":
            target = (y - self.meta["target_mean"]) / self.meta["target_scale"]
        else:
            if np.any(y < 0) or np.any(y >= len(self.meta["classes"])):
                raise ValueError("unknown class")
            target = y
        epoch_losses = []
        for _ in range(epochs):
            # Epoch-indexed shuffling makes split/resumed execution reproduce a continuous run.
            shuffle_seed = self.meta.get("shuffle_seed", self.meta["seed"])
            rng = np.random.default_rng(np.random.SeedSequence([shuffle_seed, self.meta["epochs"]]))
            order = rng.permutation(len(x))
            loss_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                indices = order[start:start + self.meta["batch_size"]]
                batch, expected = x[indices], target[indices]
                batch_weights = sample_weight[indices]
                batch_weights = batch_weights / max(float(batch_weights.mean()), 1e-12)
                hidden, logits = self.forward(batch)
                if self.meta["task"] == "classification":
                    logits -= logits.max(axis=1, keepdims=True)
                    probabilities = np.exp(logits)
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    loss_sum -= float(np.log(np.maximum(probabilities[np.arange(len(indices)), expected], 1e-300)).sum())
                    delta = probabilities
                    delta[np.arange(len(indices)), expected] -= 1
                    delta *= batch_weights[:, None]
                    delta /= len(indices)
                else:
                    error = logits[:, 0] - expected
                    loss_sum += float(np.sum(error ** 2))
                    delta = (2 * error * batch_weights / len(indices))[:, None]
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                hidden_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
                gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                if weight_decay:
                    gradients["w1"] += weight_decay * self.params["w1"]
                    gradients["w2"] += weight_decay * self.params["w2"]
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
                if not math.isfinite(norm):
                    raise ValueError("nonfinite gradient")
                self.meta["steps"] += 1
                for name, gradient in gradients.items():
                    gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                    self.first[name] = .9 * self.first[name] + .1 * gradient
                    self.second[name] = .999 * self.second[name] + .001 * gradient ** 2
                    first = self.first[name] / (1 - .9 ** self.meta["steps"])
                    second = self.second[name] / (1 - .999 ** self.meta["steps"])
                    self.params[name] -= self.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
                if not all(np.all(np.isfinite(p)) for p in self.params.values()):
                    raise ValueError("nonfinite model state")
            self.meta["epochs"] += 1
            epoch_losses.append(loss_sum / len(x))
        if weight_decay:
            self.meta["weight_decay"] = float(weight_decay)
        else:
            self.meta.pop("weight_decay", None)
        self.validate()
        return epoch_losses

    def predict(self, x):
        _, logits = self.forward(self.normalized(x))
        if self.meta["task"] == "classification":
            logits -= logits.max(axis=1, keepdims=True)
            result = np.exp(logits)
            result = result / result.sum(axis=1, keepdims=True)
            guard = self.meta.get("a_pair_guard")
            if guard is not None:
                result = apply_guard(guard, np.asarray(x, dtype=np.float64), result)
            calibration = self.meta.get("a_class_bias")
            if calibration is not None:
                result = apply_class_bias(calibration, result)
            router = self.meta.get("a_drift_router")
            if router is not None:
                result = apply_router(router, np.asarray(x, dtype=np.float64), result)
            boundary_router = self.meta.get("a_boundary_router")
            if boundary_router is not None:
                result = apply_boundary_router(
                    boundary_router, np.asarray(x, dtype=np.float64), result
                )
            return result
        return np.maximum(0, logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"])

    def save(self, path):
        self.validate()
        arrays = {**self.params, **{"adam_first_" + k: v for k, v in self.first.items()},
                  **{"adam_second_" + k: v for k, v in self.second.items()}, "mean": self.mean, "scale": self.scale,
                  "metadata": np.array(json.dumps(self.meta, sort_keys=True, separators=(",", ":"), allow_nan=False))}
        # Fixed ZIP metadata avoids changing the identity solely because of wall-clock time.
        with Path(path).open("xb") as stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o600 << 16
                archive.writestr(info, buffer.getvalue())

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint must be a regular file no larger than 16 MiB")
        expected = {*PARAMETERS, *("adam_first_" + k for k in PARAMETERS), *("adam_second_" + k for k in PARAMETERS), "mean", "scale", "metadata"}
        with zipfile.ZipFile(path) as archive:
            names = [entry.filename for entry in archive.infolist()]
            if len(names) != len(expected) or set(names) != {name + ".npy" for name in expected} or sum(e.file_size for e in archive.infolist()) > MAX_CHECKPOINT_BYTES:
                raise ValueError("invalid checkpoint archive")
        with np.load(path, allow_pickle=False) as arrays:
            model = cls.__new__(cls)
            metadata = arrays["metadata"]
            if metadata.ndim != 0 or metadata.dtype.kind != "U":
                raise ValueError("invalid checkpoint metadata")
            model.meta = json.loads(str(metadata))
            model.params = {k: arrays[k].copy() for k in PARAMETERS}
            model.first = {k: arrays["adam_first_" + k].copy() for k in PARAMETERS}
            model.second = {k: arrays["adam_second_" + k].copy() for k in PARAMETERS}
            model.mean, model.scale = arrays["mean"].copy(), arrays["scale"].copy()
        model.validate()
        return model


def checkpoint_digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
