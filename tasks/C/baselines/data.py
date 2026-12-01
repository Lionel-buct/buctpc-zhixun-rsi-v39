"""Read only explicitly supplied public training/validation data."""
import hashlib
import json
import math
from pathlib import Path
import re
import os
import tempfile

import numpy as np

MAX_BYTES = 128 * 1024 * 1024
MAX_CACHE_BYTES = 256 * 1024 * 1024
CACHE_FORMAT = "contest.dataset-cache.v1"
FORBIDDEN_INPUTS = {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots"}


def sha256(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def json_value(raw):
    def reject(_):
        raise ValueError("nonfinite JSON number")
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject)


def flatten(inputs):
    paths, values = [], []
    def visit(value, path, depth):
        if depth > 16:
            raise ValueError("input nesting exceeds limit")
        if isinstance(value, dict):
            for key in sorted(value):
                if not isinstance(key, str) or re.sub(r"[^a-z0-9]", "", key.lower()) in FORBIDDEN_INPUTS:
                    raise ValueError("target-derived input field is not allowed")
                visit(value[key], path + [("key", key)], depth + 1)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + [("index", index)], depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
            values.append(float(value))
        else:
            raise ValueError("model inputs must contain finite numeric features only")
    visit(inputs, [], 0)
    if not values or len(values) > 4096:
        raise ValueError("expected 1..4096 numeric features")
    return paths, values


def _cache_path(cache_dir, task, file_sha256):
    digest = file_sha256.removeprefix("sha256:")
    if len(digest) != 64:
        raise ValueError("invalid cache digest")
    return Path(cache_dir) / f"{task.lower()}-{digest}.npz"


def _load_dataset_cache(
    cache_path, file_sha256, task, classes, expected_paths
):
    cache_path = Path(cache_path)
    if (
        cache_path.is_symlink()
        or not cache_path.is_file()
        or cache_path.stat().st_size > MAX_CACHE_BYTES
    ):
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as cached:
            required = {
                "format", "sha256", "task", "paths_json", "classes_json",
                "meta_json", "ids", "x", "y",
            }
            if set(cached.files) != required:
                return None
            if (
                str(cached["format"]) != CACHE_FORMAT
                or str(cached["sha256"]) != file_sha256
                or str(cached["task"]) != task
            ):
                return None
            paths = json.loads(str(cached["paths_json"]))
            cached_classes = json.loads(str(cached["classes_json"]))
            metadata = json.loads(str(cached["meta_json"]))
            ids = cached["ids"]
            x = cached["x"]
            y = cached["y"]
    except Exception:  # Cache corruption must never block public training.
        return None
    if cached_classes != (classes or []):
        return None
    if expected_paths is not None and paths != expected_paths:
        return None
    if (
        not isinstance(paths, list)
        or not paths
        or any(not isinstance(value, str) for value in paths)
        or not isinstance(metadata, list)
        or ids.ndim != 1
        or ids.dtype.kind != "U"
        or x.ndim != 2
        or x.dtype != np.dtype("float64")
        or x.shape != (len(ids), len(paths))
        or y.ndim != 1
        or len(y) != len(ids)
        or len(metadata) != len(ids)
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
    ):
        return None
    expected_dtype = np.dtype("int64" if task == "classification" else "float64")
    if y.dtype != expected_dtype:
        return None
    return {
        "ids": [str(value) for value in ids.tolist()],
        "x": x.copy(),
        "y": y.copy(),
        "paths": list(paths),
        "meta": metadata,
        "sha256": file_sha256,
        "cache_hit": True,
    }


def _write_dataset_cache(cache_path, dataset, task, classes):
    cache_path = Path(cache_path)
    temporary = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.NamedTemporaryFile(
            prefix=".cache-", suffix=".npz", dir=cache_path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            np.savez(
                stream,
                format=np.asarray(CACHE_FORMAT),
                sha256=np.asarray(dataset["sha256"]),
                task=np.asarray(task),
                paths_json=np.asarray(json.dumps(
                    dataset["paths"], ensure_ascii=False, separators=(",", ":")
                )),
                classes_json=np.asarray(json.dumps(
                    classes or [], ensure_ascii=False, separators=(",", ":")
                )),
                meta_json=np.asarray(json.dumps(
                    dataset["meta"], ensure_ascii=False, separators=(",", ":")
                )),
                ids=np.asarray(dataset["ids"], dtype=np.str_),
                x=np.asarray(dataset["x"], dtype=np.float64),
                y=np.asarray(dataset["y"]),
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, cache_path)
        temporary = None
    except Exception:  # Cache writes are best-effort and never replace the dataset.
        pass
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def read_dataset(path, task, classes=None, expected_paths=None, cache_dir=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("dataset must be a regular JSONL file no larger than 128 MiB")
    raw = path.read_bytes()
    file_sha256 = sha256(raw)
    cache_path = None
    if cache_dir is not None:
        try:
            cache_path = _cache_path(cache_dir, task, file_sha256)
            cached = _load_dataset_cache(
                cache_path, file_sha256, task, classes, expected_paths
            )
            if cached is not None:
                return cached
        except OSError:
            cache_path = None
    ids, features, targets = [], [], []
    metadata = []
    seen = set()
    paths = expected_paths
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json_value(line)
        if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= set(row):
            raise ValueError(f"line {number}: id, inputs and answer are required")
        identity = row["id"]
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError(f"line {number}: sample IDs must be nonempty and unique")
        current_paths, values = flatten(row["inputs"])
        if paths is None:
            paths = current_paths
        if current_paths != paths:
            raise ValueError(f"line {number}: feature schema changed")
        answer = row["answer"]
        if task == "classification":
            if not isinstance(answer, str) or not classes or answer not in classes:
                raise ValueError(f"line {number}: label is outside the configured class list")
            target = classes.index(answer)
        elif task == "regression":
            if isinstance(answer, bool) or not isinstance(answer, (float, int)) or not math.isfinite(answer) or answer < 0:
                raise ValueError(f"line {number}: RUL must be a finite nonnegative number")
            target = float(answer)
        else:
            raise ValueError("unsupported task")
        ids.append(identity); seen.add(identity); features.append(values); targets.append(target)
        meta = row.get("meta", {})
        if not isinstance(meta, dict):
            raise ValueError(f"line {number}: meta must be an object when provided")
        metadata.append(meta)
    if not ids:
        raise ValueError("dataset is empty")
    dataset = {
        "ids": ids,
        "x": np.asarray(features, dtype=np.float64),
        "y": np.asarray(
            targets, dtype=np.int64 if task == "classification" else np.float64
        ),
        "paths": paths,
        "meta": metadata,
        "sha256": file_sha256,
        "cache_hit": False,
    }
    if cache_path is not None:
        _write_dataset_cache(cache_path, dataset, task, classes)
    return dataset
