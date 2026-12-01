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

PARAMETERS = ("w1", "b1", "w2", "b2")
PARENT_ARRAYS = (
    *(f"parent_{name}" for name in PARAMETERS),
    "parent_mean",
    "parent_scale",
    "parent_target_mean",
    "parent_target_scale",
)
FORMAT = "contest.cpu-mlp.v1"
INPUT_TRANSFORMS = (
    None,
    "feature_mask_v1",
    "signed_log_feature_mask_v1",
    "signed_log_robust_feature_mask_v1",
    "scale_invariant_v1",
    "scale_invariant_robust_v1",
    "scale_invariant_energy_share_v1",
    "scale_invariant_level_v1",
    "scale_invariant_energy_share_level_v1",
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
        self.parent = None
        self.first = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.second = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-12] = 1
        self.meta = {"format": FORMAT, "device": "cpu", "task": task, "paths": paths,
                     "classes": list(classes), "hidden": hidden, "seed": seed, "epochs": 0, "steps": 0,
                     "learning_rate": learning_rate, "batch_size": batch_size, "parameter_count": count,
                     "target_mean": float(y.mean()) if task == "regression" else 0.0,
                     "target_scale": max(float(y.std()), 1.0) if task == "regression" else 1.0}
        self.validate()

    def attach_parent_blend(
        self,
        parent,
        blend_weight,
        max_prediction=None,
        source_sha256=None,
        space="linear",
    ):
        """Freeze one parent model into this checkpoint for gated inference blending."""
        if not isinstance(parent, Model):
            raise ValueError("parent must be a loaded Model")
        if self.meta["task"] != "regression" or parent.meta["task"] != "regression":
            raise ValueError("parent blending is only supported for regression")
        for name in ("paths", "classes"):
            if self.meta[name] != parent.meta[name]:
                raise ValueError("parent checkpoint schema does not match")
        if not 0 <= float(blend_weight) <= 1:
            raise ValueError("parent blend weight must be in [0, 1]")
        if space not in ("linear", "log1p"):
            raise ValueError("parent blend space must be linear or log1p")
        self.parent = {
            "params": {name: value.copy() for name, value in parent.params.items()},
            "mean": parent.mean.copy(),
            "scale": parent.scale.copy(),
            "target_mean": float(parent.meta["target_mean"]),
            "target_scale": float(parent.meta["target_scale"]),
        }
        self.meta["parent_blend_weight"] = float(blend_weight)
        self.meta["parent_blend_space"] = space
        self.meta["parent_blend_max_prediction"] = (
            None if max_prediction is None else float(max_prediction)
        )
        self.meta["parent_input_transform"] = parent.meta.get("input_transform")
        if "feature_mask" in parent.meta:
            self.meta["parent_feature_mask"] = list(parent.meta["feature_mask"])
        else:
            self.meta.pop("parent_feature_mask", None)
        if source_sha256 is not None:
            self.meta["parent_checkpoint_sha256"] = str(source_sha256)
        self.validate()

    def root_parent_view(self):
        """Return a detached view of the original parent already embedded here.

        Round-one candidates store the official parent arrays. Later candidates can
        therefore recover that same root anchor without reading hidden data or any
        external checkpoint.
        """
        if self.parent is None:
            return self
        view = Model.__new__(Model)
        view.params = {
            name: value.copy() for name, value in self.parent["params"].items()
        }
        view.first = {}
        view.second = {}
        view.mean = self.parent["mean"].copy()
        view.scale = self.parent["scale"].copy()
        view.parent = None
        view.meta = {
            "task": self.meta["task"],
            "paths": list(self.meta["paths"]),
            "classes": list(self.meta["classes"]),
            "target_mean": float(self.parent["target_mean"]),
            "target_scale": float(self.parent["target_scale"]),
            "input_transform": self.meta.get("parent_input_transform"),
        }
        if "parent_feature_mask" in self.meta:
            view.meta["feature_mask"] = list(self.meta["parent_feature_mask"])
        if "parent_checkpoint_sha256" in self.meta:
            view.meta["checkpoint_sha256"] = self.meta["parent_checkpoint_sha256"]
        return view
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
        if transform not in INPUT_TRANSFORMS:
            raise ValueError("unsupported input transform")
        mask = m.get("feature_mask")
        if transform is not None and transform not in (
                "scale_invariant_v1",
                "scale_invariant_robust_v1",
                "scale_invariant_energy_share_v1",
                "scale_invariant_level_v1",
                "scale_invariant_energy_share_level_v1",
        ) and (
                not isinstance(mask, list) or len(mask) != input_size
                or any(type(value) is not bool for value in mask)
                or not any(mask)):
            raise ValueError("feature mask invalid")
        if any(np.any(value < 0) for value in self.second.values()):
            raise ValueError("invalid Adam second moment")
        parent = getattr(self, "parent", None)
        if parent is not None:
            if m["task"] != "regression":
                raise ValueError("parent blending is only supported for regression")
            if set(parent["params"]) != set(PARAMETERS):
                raise ValueError("parent tensors missing")
            for name, shape in shapes.items():
                value = parent["params"][name]
                if value.shape != shape or value.dtype != np.dtype("float64") or not np.all(np.isfinite(value)):
                    raise ValueError("parent tensor shape or values invalid")
            for name in ("mean", "scale"):
                value = parent[name]
                if value.shape != (input_size,) or value.dtype != np.dtype("float64") or not np.all(np.isfinite(value)):
                    raise ValueError("parent normalization invalid")
            if np.any(parent["scale"] <= 0):
                raise ValueError("parent normalization invalid")
            for name in ("target_mean", "target_scale"):
                value = parent[name]
                if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                    raise ValueError("parent target scaler invalid")
            if parent["target_scale"] <= 0:
                raise ValueError("parent target scaler invalid")
            weight = m.get("parent_blend_weight")
            gate = m.get("parent_blend_max_prediction")
            space = m.get("parent_blend_space", "linear")
            if isinstance(weight, bool) or not isinstance(weight, (float, int)) or not math.isfinite(weight) or not 0 <= weight <= 1:
                raise ValueError("parent blend weight invalid")
            if gate is not None and (isinstance(gate, bool) or not isinstance(gate, (float, int)) or not math.isfinite(gate) or gate < 0):
                raise ValueError("parent blend gate invalid")
            if space not in ("linear", "log1p"):
                raise ValueError("parent blend space invalid")
            parent_transform = m.get("parent_input_transform")
            if parent_transform not in INPUT_TRANSFORMS:
                raise ValueError("unsupported parent input transform")
            parent_mask = m.get("parent_feature_mask")
            if parent_transform is not None and parent_transform not in (
                    "scale_invariant_v1",
                    "scale_invariant_robust_v1",
                    "scale_invariant_energy_share_v1",
                    "scale_invariant_level_v1",
                    "scale_invariant_energy_share_level_v1",
            ) and (
                    not isinstance(parent_mask, list) or len(parent_mask) != input_size
                    or any(type(value) is not bool for value in parent_mask)
                    or not any(parent_mask)):
                raise ValueError("parent feature mask invalid")

    def normalized(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        x = self.transform_input(
            x, self.meta.get("input_transform"), self.meta.get("feature_mask")
        )
        return np.clip((x - self.mean) / self.scale, -10, 10)

    def parent_normalized(self, x):
        if self.parent is None:
            raise ValueError("parent model is not attached")
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        transformed = self.transform_input(
            x,
            self.meta.get("parent_input_transform"),
            self.meta.get("parent_feature_mask"),
        )
        return np.clip(
            (transformed - self.parent["mean"]) / self.parent["scale"], -10, 10
        )

    @staticmethod
    def _scale_invariant(x):
        """Make the amplitude-dependent features dimensionless, row by row.

        Features are ordered per channel (17 each: horizontal then vertical) as
        band1/band2/band3 energy, crest, dominant_freq, impulse, kurtosis, margin,
        mean_abs, peak, peak_to_peak, rms, shape, skewness, spectral_centroid,
        spectral_kurtosis, spectral_rms. Only the eight amplitude-carrying columns are
        divided by that row's rms, so the representation stops depending on how loud the
        bearing is — which is exactly what changes between bearings and run conditions.
        """
        out = np.array(x, dtype=np.float64, copy=True)
        amplitude_columns = (0, 1, 2, 8, 9, 10, 11, 16)
        rms_column = 11
        for start in range(0, out.shape[1], 17):
            block = out[:, start:start + 17]
            if block.shape[1] != 17:
                break
            scale = np.abs(block[:, rms_column:rms_column + 1])
            scale = np.where(scale < 1e-8, 1.0, scale)
            for column in amplitude_columns:
                block[:, column] = block[:, column] / scale[:, 0]
        return out

    @staticmethod
    def _energy_share(x):
        """Represent each channel's three band energies as unit-sum shares."""
        out = np.array(x, dtype=np.float64, copy=True)
        for start in range(0, out.shape[1], 17):
            block = out[:, start:start + 17]
            if block.shape[1] != 17:
                break
            energy = np.maximum(block[:, :3], 0.0)
            total = energy.sum(axis=1, keepdims=True)
            total = np.where(total < 1e-12, 1.0, total)
            block[:, :3] = np.sqrt(energy / total)
        return out

    @staticmethod
    def _scale_invariant_level(x, energy_share=False):
        """Normalize shape features but retain log RMS as a life-scale cue."""
        out = np.array(x, dtype=np.float64, copy=True)
        shape_columns = (0, 1, 2, 8, 9, 10, 16)
        rms_column = 11
        for start in range(0, out.shape[1], 17):
            block = out[:, start:start + 17]
            if block.shape[1] != 17:
                break
            raw_rms = np.maximum(np.abs(block[:, rms_column]), 0.0)
            scale = np.where(raw_rms < 1e-8, 1.0, raw_rms)
            for column in shape_columns:
                block[:, column] = block[:, column] / scale
            block[:, rms_column] = np.log1p(raw_rms)
            if energy_share:
                energy = np.maximum(block[:, :3], 0.0)
                total = energy.sum(axis=1, keepdims=True)
                total = np.where(total < 1e-12, 1.0, total)
                block[:, :3] = np.sqrt(energy / total)
        return out
    @staticmethod
    def transform_input(x, transform, mask=None):
        """Apply a stateless checkpoint-declared input transform."""
        if transform is None:
            return x
        if transform not in INPUT_TRANSFORMS:
            raise ValueError("unsupported input transform")
        if x.ndim != 2 or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        if transform in (
                "scale_invariant_v1",
                "scale_invariant_robust_v1",
                "scale_invariant_energy_share_v1",
                "scale_invariant_level_v1",
                "scale_invariant_energy_share_level_v1",
        ):
            transformed = Model._scale_invariant(x)
            if transform == "scale_invariant_energy_share_v1":
                transformed = Model._energy_share(transformed)
            elif transform == "scale_invariant_level_v1":
                transformed = Model._scale_invariant_level(x)
            elif transform == "scale_invariant_energy_share_level_v1":
                transformed = Model._scale_invariant_level(x, energy_share=True)
            if not np.all(np.isfinite(transformed)):
                raise ValueError("input transform produced nonfinite features")
            return transformed
        selected = np.asarray(mask, dtype=np.bool_)
        if selected.shape != (x.shape[1],) or not np.any(selected):
            raise ValueError("invalid feature mask")
        transformed = x.copy()
        if transform in ("signed_log_feature_mask_v1", "signed_log_robust_feature_mask_v1"):
            transformed = np.sign(transformed) * np.log1p(np.abs(transformed))
        transformed[:, ~selected] = 0
        if not np.all(np.isfinite(transformed)):
            raise ValueError("input transform produced nonfinite features")
        return transformed

    def configure_input_transform(self, transform, mask=None, training_x=None):
        """Declare a transform and, when supplied, refit only its normalization."""
        if transform is None:
            self.meta.pop("input_transform", None)
            self.meta.pop("feature_mask", None)
        else:
            if transform not in INPUT_TRANSFORMS:
                raise ValueError("unsupported input transform")
            if transform not in (
                    "scale_invariant_v1",
                    "scale_invariant_robust_v1",
                    "scale_invariant_energy_share_v1",
                    "scale_invariant_level_v1",
                    "scale_invariant_energy_share_level_v1",
            ) and mask is None:
                raise ValueError("input transform and feature mask are required")
            self.meta["input_transform"] = transform
            if mask is not None:
                self.meta["feature_mask"] = [bool(value) for value in mask]
            else:
                self.meta.pop("feature_mask", None)
        if training_x is not None:
            transformed = self.transform_input(
                np.asarray(training_x, dtype=np.float64), transform, self.meta.get("feature_mask")
            )
            if transformed.ndim != 2 or transformed.shape[1] != len(self.meta["paths"]):
                raise ValueError("transform training feature schema mismatch")
            if transform in (
                    "signed_log_robust_feature_mask_v1",
                    "scale_invariant_robust_v1",
                    "scale_invariant_energy_share_v1",
                    "scale_invariant_level_v1",
                    "scale_invariant_energy_share_level_v1",
            ):
                self.mean = np.median(transformed, axis=0)
                self.scale = np.quantile(transformed, 0.75, axis=0) - np.quantile(transformed, 0.25, axis=0)
            else:
                self.mean = transformed.mean(axis=0)
                self.scale = transformed.std(axis=0)
            self.scale[self.scale < 1e-12] = 1
        self.validate()

    def forward(self, x):
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        return hidden, hidden @ self.params["w2"] + self.params["b2"]

    def fit(self, x, y, epochs, sample_weight=None, trainable=None):
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        if trainable is None:
            trainable = PARAMETERS
        else:
            requested = tuple(trainable) if not isinstance(trainable, str) else ()
            if not requested or any(name not in PARAMETERS for name in requested):
                raise ValueError("invalid trainable parameter set")
            trainable = tuple(name for name in PARAMETERS if name in requested)
        if sample_weight is None:
            sample_weight = np.ones(len(x), dtype=np.float64)
        else:
            sample_weight = np.asarray(sample_weight, dtype=np.float64)
            if sample_weight.shape != (len(x),) or not np.all(np.isfinite(sample_weight)) or np.any(sample_weight < 0) or not np.any(sample_weight > 0):
                raise ValueError("invalid sample weights")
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
            rng = np.random.default_rng(np.random.SeedSequence([self.meta["seed"], self.meta["epochs"]]))
            order = rng.permutation(len(x))
            loss_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                indices = order[start:start + self.meta["batch_size"]]
                batch, expected = x[indices], target[indices]
                weights = sample_weight[indices]
                if not np.any(weights > 0):
                    continue
                weights = weights / weights.mean()
                hidden, logits = self.forward(batch)
                if self.meta["task"] == "classification":
                    logits -= logits.max(axis=1, keepdims=True)
                    probabilities = np.exp(logits)
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    loss_sum -= float(np.sum(weights * np.log(np.maximum(probabilities[np.arange(len(indices)), expected], 1e-300))))
                    delta = probabilities
                    delta[np.arange(len(indices)), expected] -= 1
                    delta *= weights[:, None]
                    delta /= len(indices)
                else:
                    error = logits[:, 0] - expected
                    loss_sum += float(np.sum(weights * error ** 2))
                    delta = (2 * error * weights / len(indices))[:, None]
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                hidden_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
                gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
                if not math.isfinite(norm):
                    raise ValueError("nonfinite gradient")
                self.meta["steps"] += 1
                for name, gradient in gradients.items():
                    if name not in trainable:
                        continue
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
        self.validate()
        return epoch_losses

    def predict(self, x):
        _, logits = self.forward(self.normalized(x))
        if self.meta["task"] == "classification":
            logits -= logits.max(axis=1, keepdims=True)
            result = np.exp(logits)
            return result / result.sum(axis=1, keepdims=True)
        result = np.maximum(
            0, logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"]
        )
        if self.parent is None:
            return result
        parent = self.parent
        hidden = np.tanh(
            self.parent_normalized(x) @ parent["params"]["w1"]
            + parent["params"]["b1"]
        )
        parent_logits = hidden @ parent["params"]["w2"] + parent["params"]["b2"]
        parent_result = np.maximum(
            0,
            parent_logits[:, 0] * parent["target_scale"]
            + parent["target_mean"],
        )
        weights = np.full_like(
            parent_result, float(self.meta["parent_blend_weight"])
        )
        gate = self.meta.get("parent_blend_max_prediction")
        if gate is not None:
            weights[parent_result > float(gate)] = 0.0
        if self.meta.get("parent_blend_space", "linear") == "log1p":
            parent_log = np.log1p(parent_result)
            result_log = np.log1p(result)
            blended_log = parent_log + weights * (result_log - parent_log)
            return np.maximum(0, np.expm1(blended_log))
        return np.maximum(0, parent_result + weights * (result - parent_result))

    def save(self, path):
        self.validate()
        arrays = {**self.params, **{"adam_first_" + k: v for k, v in self.first.items()},
                  **{"adam_second_" + k: v for k, v in self.second.items()}, "mean": self.mean, "scale": self.scale,
                  "metadata": np.array(json.dumps(self.meta, sort_keys=True, separators=(",", ":"), allow_nan=False))}
        if self.parent is not None:
            arrays.update(
                {f"parent_{name}": value for name, value in self.parent["params"].items()}
            )
            arrays.update(
                parent_mean=self.parent["mean"],
                parent_scale=self.parent["scale"],
                parent_target_mean=np.asarray(self.parent["target_mean"]),
                parent_target_scale=np.asarray(self.parent["target_scale"]),
            )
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
        with zipfile.ZipFile(path) as archive:
            names = [entry.filename for entry in archive.infolist()]
            stored = set(names)
            base_expected = {*PARAMETERS, *("adam_first_" + k for k in PARAMETERS), *("adam_second_" + k for k in PARAMETERS), "mean", "scale", "metadata"}
            base_files = {name + ".npy" for name in base_expected}
            parent_files = {name + ".npy" for name in PARENT_ARRAYS}
            if (stored not in (base_files, base_files | parent_files)
                    or len(names) != len(stored)
                    or sum(entry.file_size for entry in archive.infolist()) > MAX_CHECKPOINT_BYTES):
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
            if "parent_w1" in arrays.files:
                model.parent = {
                    "params": {
                        name: arrays["parent_" + name].copy()
                        for name in PARAMETERS
                    },
                    "mean": arrays["parent_mean"].copy(),
                    "scale": arrays["parent_scale"].copy(),
                    "target_mean": float(arrays["parent_target_mean"]),
                    "target_scale": float(arrays["parent_target_scale"]),
                }
            else:
                model.parent = None
        model.validate()
        return model


def checkpoint_digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
