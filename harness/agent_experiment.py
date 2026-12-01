"""Local preview of a code-aware, rollback-safe industrial model experiment.

This module is intentionally separate from the submission adapter. It provides
the first controlled Agent loop without changing the v3 mirror or its existing
training behavior:

1. Copy one task's baseline into a writable workspace.
2. Let a model inspect the repository through bounded read/search tools.
3. Accept one proposal containing full-file edits under ``baselines/``.
4. Validate Python/JSON syntax.
5. Run a real continuation experiment from the official parent checkpoint.
6. Apply the existing metric gate and record the result.

The model never receives arbitrary shell access and cannot write outside the
workspace copy.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import math
import py_compile
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK_KEYS = ("A", "B", "C")
EDITABLE_PREFIX = "baselines"
EDITABLE_SUFFIXES = {".py", ".json"}
EDITABLE_PYTHON_NAMES = {"model.py", "data.py", "predict.py", "train.py"}
MAX_EDIT_BYTES = 128 * 1024
MAX_EDITS = 8
MAX_READ_LINES = 120
MAX_TOOL_RESULT_CHARS = 12_000
MAX_LIST_ENTRIES = 200
MAX_SEARCH_MATCHES = 50


class AgentExperimentError(RuntimeError):
    """Raised when a bounded Agent experiment is unsafe or malformed."""


@dataclass(frozen=True)
class Edit:
    path: str
    content: str


@dataclass(frozen=True)
class ExperimentProposal:
    diagnosis: str
    hypothesis: str
    change_summary: str
    configuration: dict[str, Any]
    edits: tuple[Edit, ...]


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List readable files under baselines/ in the copied repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "baselines"},
                    "max_entries": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_LIST_ENTRIES,
                        "default": 100,
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a bounded line range from one editable source or config file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1, "default": 1},
                    "end_line": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_READ_LINES,
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search editable Python and JSON files for a literal string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string", "default": "baselines"},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_experiment",
            "description": (
                "Submit one diagnosis, hypothesis, configuration, and 0-8 complete-file "
                "replacements. Zero edits means train the current copied code unchanged. "
                "All edited files must already exist under baselines/."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "diagnosis": {"type": "string"},
                    "hypothesis": {"type": "string"},
                    "change_summary": {"type": "string"},
                    "configuration": {"type": "object"},
                    "edits": {
                        "type": "array",
                        "minItems": 0,
                        "maxItems": MAX_EDITS,
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {"type": "string"},
                            },
                            "required": ["path", "content"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": [
                    "diagnosis",
                    "hypothesis",
                    "change_summary",
                    "configuration",
                    "edits",
                ],
                "additionalProperties": False,
            },
        },
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _checkpoint_progress(path: Path) -> tuple[int, int]:
    try:
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
    except Exception as exc:
        raise AgentExperimentError(f"cannot inspect checkpoint progress: {exc}") from exc
    steps = metadata.get("steps") if isinstance(metadata, dict) else None
    epochs = metadata.get("epochs") if isinstance(metadata, dict) else None
    if type(steps) is not int or steps < 0 or type(epochs) is not int or epochs < 0:
        raise AgentExperimentError("checkpoint progress metadata is invalid")
    return steps, epochs


def _verify_continuation_report(
    parent: Path, output: Path, report: dict[str, Any], requested_epochs: int | None
) -> None:
    """Reject a report that does not prove training continued from the platform parent."""
    parent = Path(parent)
    output = Path(output)
    if not parent.is_file() or parent.is_symlink():
        raise AgentExperimentError("parent checkpoint is not a regular file")
    parent_steps, parent_epochs = _checkpoint_progress(parent)
    parent_sha256 = _sha256(parent)
    if report.get("parent_checkpoint_sha256") != parent_sha256:
        raise AgentExperimentError("training report does not identify the supplied parent checkpoint")
    if report.get("initial_steps") != parent_steps or report.get("initial_epochs") != parent_epochs:
        raise AgentExperimentError("training report did not start from the parent checkpoint progress")
    final_steps = report.get("final_steps")
    final_epochs = report.get("final_epochs")
    if type(final_steps) is not int or type(final_epochs) is not int:
        raise AgentExperimentError("training report is missing final continuation progress")
    if final_steps <= parent_steps or final_epochs <= parent_epochs:
        raise AgentExperimentError("training report does not show continuation progress")
    required_epochs = 1 if requested_epochs is None else requested_epochs
    if type(required_epochs) is not int or required_epochs < 1:
        raise AgentExperimentError("requested epochs must be positive")
    if final_epochs - parent_epochs < required_epochs:
        raise AgentExperimentError("training report completed fewer epochs than requested")
    candidate = output / "checkpoint.npz"
    if not candidate.is_file() or candidate.is_symlink():
        raise AgentExperimentError("candidate checkpoint is not a regular file")
    if report.get("checkpoint_sha256") != _sha256(candidate):
        raise AgentExperimentError("training report checkpoint digest does not match the candidate")
    candidate_steps, candidate_epochs = _checkpoint_progress(candidate)
    if candidate_steps != final_steps or candidate_epochs != final_epochs:
        raise AgentExperimentError(
            "candidate checkpoint does not prove the reported continuation progress"
        )


def _safe_relative(raw: str, *, allow_root: bool = False) -> PurePosixPath:
    if not isinstance(raw, str) or not raw.strip():
        raise AgentExperimentError("path must be a nonempty string")
    path = PurePosixPath(raw.replace("\\", "/"))
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise AgentExperimentError(f"unsafe relative path: {raw!r}")
    if allow_root and str(path) == ".":
        return path
    if not path.parts or path.parts[0] != EDITABLE_PREFIX:
        raise AgentExperimentError("only paths under baselines/ are editable")
    return path


def _bounded_text(value: Any, field: str, *, limit: int = 4000) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AgentExperimentError(f"{field} must be a nonempty string")
    if len(value.encode("utf-8")) > limit:
        raise AgentExperimentError(f"{field} exceeds {limit} bytes")
    return value.strip()


class WorkspaceRepo:
    """A writable baseline copy with bounded read/search/write operations."""

    def __init__(self, root: Path, source_baselines: Path) -> None:
        self.root = Path(root)
        self.baselines = self.root / "baselines"
        self.source_baselines = Path(source_baselines)
        self.changed_paths: list[str] = []

    @classmethod
    def create(cls, root: Path, source_baselines: Path) -> "WorkspaceRepo":
        root = Path(root)
        if root.exists():
            raise AgentExperimentError(f"workspace already exists: {root}")
        root.mkdir(parents=True)
        shutil.copytree(
            source_baselines,
            root / "baselines",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
        )
        return cls(root, source_baselines)

    def _resolve(self, raw: str, *, must_exist: bool = True) -> Path:
        relative = _safe_relative(raw, allow_root=True)
        candidate = self.root.joinpath(*relative.parts)
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise AgentExperimentError(f"path escaped workspace: {raw!r}") from exc
        current = candidate
        while current != self.root:
            if current.is_symlink():
                raise AgentExperimentError(f"symlink is not allowed: {raw!r}")
            current = current.parent
        if must_exist and not candidate.exists():
            raise AgentExperimentError(f"path does not exist: {raw!r}")
        return candidate

    def list_files(self, path: str = EDITABLE_PREFIX, max_entries: int = 100) -> str:
        base = self._resolve(path)
        if not base.is_dir():
            raise AgentExperimentError("list_files requires a directory")
        entries: list[str] = []
        for item in sorted(base.rglob("*")):
            if item.is_dir() or item.is_symlink() or not item.is_file():
                continue
            if item.suffix not in EDITABLE_SUFFIXES:
                continue
            relative = item.relative_to(self.root).as_posix()
            entries.append(relative)
            if len(entries) >= max_entries:
                break
        return "\n".join(entries)

    def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        source = self._resolve(path)
        if not source.is_file() or source.suffix not in EDITABLE_SUFFIXES:
            raise AgentExperimentError("read_file only supports editable source files")
        if start_line < 1:
            raise AgentExperimentError("start_line must be positive")
        stop = min(end_line or start_line + MAX_READ_LINES - 1, start_line + MAX_READ_LINES - 1)
        if stop < start_line:
            raise AgentExperimentError("end_line must not precede start_line")
        lines = source.read_text(encoding="utf-8").splitlines()
        selected = lines[start_line - 1 : stop]
        numbered = [
            f"{number}: {line}"
            for number, line in enumerate(selected, start=start_line)
        ]
        text = "\n".join(numbered)
        if len(text) > MAX_TOOL_RESULT_CHARS:
            text = text[:MAX_TOOL_RESULT_CHARS] + "\n...[truncated]"
        return text

    def search_code(self, query: str, path: str = EDITABLE_PREFIX) -> str:
        if not isinstance(query, str) or not query.strip():
            raise AgentExperimentError("query must be nonempty")
        base = self._resolve(path)
        files = [base] if base.is_file() else sorted(base.rglob("*"))
        matches: list[str] = []
        needle = query.lower()
        for item in files:
            if item.is_symlink() or not item.is_file() or item.suffix not in EDITABLE_SUFFIXES:
                continue
            try:
                lines = item.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            relative = item.relative_to(self.root).as_posix()
            for number, line in enumerate(lines, start=1):
                if needle in line.lower():
                    matches.append(f"{relative}:{number}: {line.strip()[:240]}")
                    if len(matches) >= MAX_SEARCH_MATCHES:
                        return "\n".join(matches)
        return "\n".join(matches) if matches else "NO_MATCHES"

    def apply(self, edits: tuple[Edit, ...]) -> None:
        if not 0 <= len(edits) <= MAX_EDITS:
            raise AgentExperimentError(f"edits must contain 0..{MAX_EDITS} files")
        normalized: list[tuple[Path, str, bytes]] = []
        seen: set[Path] = set()
        for edit in edits:
            relative = _safe_relative(edit.path)
            target = self._resolve(str(relative))
            if target in seen:
                raise AgentExperimentError(f"duplicate edit path: {edit.path}")
            seen.add(target)
            if not target.is_file():
                raise AgentExperimentError("first version only edits existing files")
            if target.suffix not in EDITABLE_SUFFIXES:
                raise AgentExperimentError(f"unsupported edit suffix: {target.suffix}")
            if target.suffix == ".py" and target.name not in EDITABLE_PYTHON_NAMES:
                raise AgentExperimentError(
                    f"Python edits are limited to {sorted(EDITABLE_PYTHON_NAMES)}"
                )
            if target.suffix == ".json" and (
                len(relative.parts) != 3
                or relative.parts[1] != "configs"
            ):
                raise AgentExperimentError("JSON edits are limited to baselines/configs/*.json")
            encoded = edit.content.encode("utf-8")
            if len(encoded) > MAX_EDIT_BYTES:
                raise AgentExperimentError(f"edited file exceeds {MAX_EDIT_BYTES} bytes")
            normalized.append((target, edit.content, target.read_bytes()))

        try:
            for target, content, _ in normalized:
                target.write_text(content, encoding="utf-8", newline="\n")
            for target, _, _ in normalized:
                if target.suffix == ".py":
                    py_compile.compile(str(target), doraise=True)
                elif target.suffix == ".json":
                    json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            for target, _, original in normalized:
                target.write_bytes(original)
            raise

        self.changed_paths = [edit.path for edit in edits]

    def diff(self) -> str:
        chunks: list[str] = []
        for raw_path in self.changed_paths:
            relative = _safe_relative(raw_path)
            source = self.source_baselines / Path(*relative.parts[1:])
            target = self.root.joinpath(*relative.parts)
            before = source.read_text(encoding="utf-8").splitlines(keepends=True)
            after = target.read_text(encoding="utf-8").splitlines(keepends=True)
            chunks.extend(
                difflib.unified_diff(
                    before,
                    after,
                    fromfile=f"a/{relative.as_posix()}",
                    tofile=f"b/{relative.as_posix()}",
                )
            )
        return "".join(chunks)

    def export_runtime(self, candidate_dir: Path) -> list[str]:
        """Copy a complete prediction runtime when model-facing code changed."""
        runtime_names = ("model.py", "data.py", "predict.py")
        changed_names = {PurePosixPath(path).name for path in self.changed_paths}
        if not changed_names.intersection(runtime_names):
            return []
        candidate_dir = Path(candidate_dir)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        for name in runtime_names:
            source = self.baselines / name
            if not source.is_file():
                raise AgentExperimentError(f"runtime file is missing: {name}")
            shutil.copyfile(source, candidate_dir / name)
        return list(runtime_names)

    def export_candidate_code(
        self, candidate_dir: Path, *, task: str | None = None
    ) -> list[str]:
        """Export complete A/B runtime and source lineage under one artifact."""
        candidate_dir = Path(candidate_dir)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        exported = self.export_runtime_with_force(candidate_dir, force=True)
        runtime_names = {"model.py", "data.py", "predict.py"}
        for source in sorted(self.baselines.rglob("*")):
            if source.is_symlink() or not source.is_file():
                continue
            relative = source.relative_to(self.baselines)
            if relative.name in runtime_names or relative.parts[0] == "tests":
                continue
            is_python = (
                source.suffix == ".py" and relative.name in EDITABLE_PYTHON_NAMES
            )
            is_config = (
                len(relative.parts) == 2
                and relative.parts[0] == "configs"
                and source.suffix == ".json"
                and (task is None or relative.name == f"{task}.json")
            )
            if not is_python and not is_config:
                continue
            target_relative = PurePosixPath("baselines") / PurePosixPath(
                relative.as_posix()
            )
            destination = candidate_dir.joinpath(*target_relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            exported.append(target_relative.as_posix())
        return exported

    def export_runtime_with_force(
        self, candidate_dir: Path, *, force: bool
    ) -> list[str]:
        runtime_names = ("model.py", "data.py", "predict.py")
        # Runtime modules that model.py may import but the Agent cannot edit. They must
        # travel with the candidate or prediction fails on the platform.
        optional_runtime = (
            "a_pair_guard.py",
            "a_class_bias.py",
            "a_drift_router.py",
            "a_boundary_router.py",
        )
        changed_names = {PurePosixPath(path).name for path in self.changed_paths}
        if not force and not changed_names.intersection(runtime_names):
            return []
        candidate_dir = Path(candidate_dir)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        exported = list(runtime_names)
        for name in runtime_names:
            source = self.baselines / name
            if not source.is_file():
                raise AgentExperimentError(f"runtime file is missing: {name}")
            shutil.copyfile(source, candidate_dir / name)
        for name in optional_runtime:
            source = self.baselines / name
            if source.is_file() and not source.is_symlink():
                shutil.copyfile(source, candidate_dir / name)
                exported.append(name)
        return exported


def _parse_proposal(value: Any) -> ExperimentProposal:
    if not isinstance(value, dict):
        raise AgentExperimentError("proposal must be a JSON object")
    diagnosis = _bounded_text(value.get("diagnosis"), "diagnosis")
    hypothesis = _bounded_text(value.get("hypothesis"), "hypothesis")
    change_summary = _bounded_text(value.get("change_summary"), "change_summary")
    configuration = value.get("configuration")
    if not isinstance(configuration, dict):
        raise AgentExperimentError("configuration must be an object")
    try:
        encoded_configuration = json.dumps(
            configuration,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise AgentExperimentError("configuration must be finite JSON") from exc
    if len(encoded_configuration) > 32_000:
        raise AgentExperimentError("configuration exceeds 32000 bytes")
    raw_edits = value.get("edits")
    if not isinstance(raw_edits, list) or not 0 <= len(raw_edits) <= MAX_EDITS:
        raise AgentExperimentError(f"edits must contain 0..{MAX_EDITS} entries")
    edits: list[Edit] = []
    for raw_edit in raw_edits:
        if not isinstance(raw_edit, dict) or set(raw_edit) != {"path", "content"}:
            raise AgentExperimentError("each edit requires exactly path and content")
        path = _bounded_text(raw_edit.get("path"), "edit.path", limit=500)
        _safe_relative(path)
        content = raw_edit.get("content")
        if not isinstance(content, str):
            raise AgentExperimentError("edit.content must be a string")
        if len(content.encode("utf-8")) > MAX_EDIT_BYTES:
            raise AgentExperimentError("edit.content is too large")
        edits.append(Edit(path=path, content=content))
    return ExperimentProposal(
        diagnosis=diagnosis,
        hypothesis=hypothesis,
        change_summary=change_summary,
        configuration=configuration,
        edits=tuple(edits),
    )


def _message(receipt: Any) -> dict[str, Any]:
    try:
        message = receipt.response["choices"][0]["message"]
    except (AttributeError, KeyError, IndexError, TypeError) as exc:
        raise AgentExperimentError("model receipt has no assistant message") from exc
    if not isinstance(message, dict):
        raise AgentExperimentError("model assistant message is not an object")
    return message


def _tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    value = message.get("tool_calls")
    if value is None:
        return []
    if not isinstance(value, list):
        raise AgentExperimentError("message.tool_calls must be a list")
    calls = []
    for item in value:
        if not isinstance(item, dict):
            raise AgentExperimentError("tool call must be an object")
        call_id = item.get("id")
        function = item.get("function")
        if not isinstance(call_id, str) or not call_id or not isinstance(function, dict):
            raise AgentExperimentError("malformed tool call")
        name = function.get("name")
        arguments = function.get("arguments", {})
        if not isinstance(name, str) or not name:
            raise AgentExperimentError("tool name is missing")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise AgentExperimentError(f"tool arguments are invalid JSON: {name}") from exc
        if not isinstance(arguments, dict):
            raise AgentExperimentError("tool arguments must be an object")
        calls.append({"id": call_id, "name": name, "arguments": arguments})
    return calls


def _execute_tool(workspace: WorkspaceRepo, name: str, arguments: dict[str, Any]) -> str:
    if name == "list_files":
        result = workspace.list_files(
            str(arguments.get("path", EDITABLE_PREFIX)),
            int(arguments.get("max_entries", 100)),
        )
    elif name == "read_file":
        result = workspace.read_file(
            str(arguments.get("path", "")),
            int(arguments.get("start_line", 1)),
            int(arguments["end_line"]) if arguments.get("end_line") is not None else None,
        )
    elif name == "search_code":
        result = workspace.search_code(
            str(arguments.get("query", "")),
            str(arguments.get("path", EDITABLE_PREFIX)),
        )
    else:
        raise AgentExperimentError(f"unsupported read tool: {name}")
    return result[:MAX_TOOL_RESULT_CHARS]


def _extract_json_object(text: Any) -> dict[str, Any] | None:
    """Pull one JSON object out of free-form text (prose, code fences, noise)."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    candidates = [stripped]
    if "```" in stripped:
        for chunk in stripped.split("```"):
            chunk = chunk.strip()
            if chunk.lower().startswith("json"):
                chunk = chunk[4:].strip()
            if chunk.startswith("{"):
                candidates.append(chunk)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if 0 <= start < end:
        candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _plain_completion_diagnostics(receipt: Any) -> dict[str, Any]:
    """Keep a bounded diagnostic so a malformed reply can be audited later."""
    message = _message(receipt)
    content = message.get("content")
    finish_reason = None
    try:
        finish_reason = receipt.response["choices"][0].get("finish_reason")
    except (AttributeError, KeyError, IndexError, TypeError):
        pass
    text = content if isinstance(content, str) else ""
    return {
        "finish_reason": finish_reason,
        "response_chars": len(text),
        "response_preview": text[:160],
    }


def _fallback_plain_proposal(
    receipt: Any, epoch_ceiling: int, failure: str
) -> ExperimentProposal:
    """Train the inherited code when a plain model reply is unusable.

    The model call still happened, but a malformed completion must not leave the
    round with zero candidates. This fallback makes no source edits and uses a
    short, conservative continuation.
    """
    diagnostics = _plain_completion_diagnostics(receipt)
    print(
        "sdk-agent: plain completion unusable; using conservative no-edit fallback " 
        f"failure={failure!r} finish_reason={diagnostics['finish_reason']!r} " 
        f"chars={diagnostics['response_chars']}",
        file=sys.stderr,
        flush=True,
    )
    epochs = max(1, min(1, int(epoch_ceiling)))
    return ExperimentProposal(
        diagnosis=(
            "The plain model reply was unusable; preserve the inherited code."
        ),
        hypothesis=(
            "A short continuation is safer than ending the round without a candidate."
        ),
        change_summary="Discarded the model reply; no source edits.",
        configuration={
            "epochs": epochs,
            "learning_rate": 0.001,
            "response_fallback": True,
            "response_failure": failure[:200],
            **diagnostics,
        },
        edits=(),
    )


def _parse_or_fallback_plain_completion(
    receipt: Any, epoch_ceiling: int
) -> ExperimentProposal:
    message = _message(receipt)
    payload = _extract_json_object(message.get("content"))
    if payload is None:
        return _fallback_plain_proposal(
            receipt, epoch_ceiling, "no usable JSON object in response"
        )
    try:
        return _parse_proposal(payload)
    except AgentExperimentError as exc:
        return _fallback_plain_proposal(
            receipt, epoch_ceiling, f"invalid proposal: {exc}"
        )


def propose_experiment(
    rnd: Any,
    workspace: WorkspaceRepo,
    *,
    dataset_key: str,
    round_index: int,
    current_validation: dict[str, Any],
    history: list[dict[str, Any]],
    max_steps: int = 6,
    max_tokens: int | None = None,
    epoch_ceiling: int = 2,
) -> tuple[ExperimentProposal, list[str]]:
    """Run a bounded model tool loop and return one validated experiment."""
    if not 1 <= max_steps <= 10:
        raise AgentExperimentError("max_steps must be in 1..10")
    recent_history = history[-5:]
    plain_mode = os.environ.get("CONTEST_AGENT_TOOLS", "1").strip() == "0"
    context_payload = json.dumps(
        {
            "dataset_key": dataset_key,
            "round_index": round_index,
            "current_validation": current_validation,
            "recent_history": recent_history,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if plain_mode:
        prompt = (
            "Choose one conservative continuation experiment for the prepared industrial "
            "baseline. Source code is already selected for you. You cannot inspect files "
            "and you must not propose source edits in this mode. Use the inherited code "
            f"unchanged with 1 to {epoch_ceiling} training epochs and learning_rate from "
            "0.0001 through 0.01. Do not overfit the public validation set and never use "
            "validation labels for gradient training.\n"
            "Return exactly one compact JSON object and nothing else, with keys " 
            "diagnosis, hypothesis, change_summary, configuration (epochs and " 
            "learning_rate), and edits (empty list). Keep every string under 12 words. " 
            "No prose, no code fences.\n"
            + context_payload
        )
    else:
        prompt = (
            "Read the current training code, configuration, and measured history. Choose one "
            "simple experiment that is likely to improve hidden-test robustness. You may train "
            "the current copied code unchanged by submitting an empty edits list, or make one "
            "small auditable code/config change. Do not overfit the public validation set and "
            "never use validation labels for gradient training. Inspect files with the provided "
            "tools, then call submit_experiment. Use at most two tool calls in total: "
            "one look at the most relevant file, then submit.\n"
            "Python edits are limited to model.py, data.py, predict.py, and train.py; JSON edits "
            "are limited to configs/*.json. Keep the feature schema and prediction output contract "
            f"unchanged. Use 1 to {epoch_ceiling} training epochs and learning_rate 0.0001 "
            "through 0.01.\n"
            "Actions worth considering only when the history justifies them: raising the epoch "
            "count while the measured metric still improves; class weighting or a class-prior "
            "bias in train.py when a minority-class F1 is low; replaying a few rows from an "
            "earlier stage when recent rounds show the worst stage degrading. If the history "
            "does not justify a change, submit an empty edits list.\n"
            + context_payload
        )
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
    used_calls: list[str] = []
    model_limit = getattr(rnd, "max_output_tokens", 512)
    model_limit = int(model_limit)
    if model_limit < 1:
        raise AgentExperimentError("model output token limit must be positive")
    requested_tokens = 512 if max_tokens is None else int(max_tokens)
    if os.environ.get("CONTEST_AGENT_TOOLS", "1").strip() == "0":
        # A single plain completion must stay well inside the platform's per-step
        # timeout. A terse proposal fits in well under 100 tokens, and a short
        # generation keeps the step at a few seconds instead of minutes.
        requested_tokens = min(requested_tokens, 96)
    active_max_tokens = max(1, min(requested_tokens, model_limit))

    if os.environ.get("CONTEST_AGENT_TOOLS", "1").strip() == "0":
        # Plain single completion: no tools, no tool_calls, no assistant messages carrying
        # function calls. Keeps the request shape minimal, which is what the upstream
        # gateway accepts most reliably.
        receipt = rnd.model(messages, max_tokens=active_max_tokens, temperature=0)
        used_calls.append(str(receipt.call_id))
        return _parse_or_fallback_plain_completion(receipt, epoch_ceiling), used_calls

    for _ in range(max_steps):
        try:
            receipt = rnd.model(
                messages,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=active_max_tokens,
                temperature=0,
            )
        except Exception as tool_exc:  # noqa: BLE001 - gateway may reject tool calling
            # Some gateways/models only accept plain completions. Fall back once to a
            # no-tools call and parse the proposal out of the text.
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Tool calling is unavailable. Reply with ONLY the JSON object for "
                        "submit_experiment, no prose and no code fences."
                    ),
                }
            )
            receipt = rnd.model(
                messages,
                max_tokens=active_max_tokens,
                temperature=0,
            )
            used_calls.append(str(receipt.call_id))
            message = _message(receipt)
            payload = _extract_json_object(message.get("content"))
            if payload is None:
                raise AgentExperimentError(
                    f"no usable proposal without tools (after {type(tool_exc).__name__})"
                ) from tool_exc
            return _parse_proposal(payload), used_calls
        used_calls.append(str(receipt.call_id))
        message = _message(receipt)
        calls = _tool_calls(message)
        if not calls:
            content = message.get("content")
            if not isinstance(content, str):
                raise AgentExperimentError("model returned neither tools nor text")
            payload = _extract_json_object(content)
            if payload is None:
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "That reply was not a JSON experiment object. Call the "
                            "submit_experiment tool instead, or reply with only that JSON object."
                        ),
                    }
                )
                continue
            try:
                return _parse_proposal(payload), used_calls
            except AgentExperimentError as exc:
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": f"The proposal was rejected: {exc}. Fix it and call submit_experiment again.",
                    }
                )
                continue

        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": message["tool_calls"],
        }
        messages.append(assistant_message)
        rejected = False
        for call in calls:
            if call["name"] == "submit_experiment":
                try:
                    return _parse_proposal(call["arguments"]), used_calls
                except AgentExperimentError as exc:
                    rejected = True
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "name": call["name"],
                            "content": f"rejected: {exc}",
                        }
                    )
                    continue
            try:
                result = _execute_tool(workspace, call["name"], call["arguments"])
            except Exception as exc:  # noqa: BLE001 - tool errors are fed back, not fatal
                result = f"error: {type(exc).__name__}: {exc}"
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": call["name"],
                    "content": result,
                }
            )
        if rejected:
            continue
    raise AgentExperimentError("model did not submit an experiment within the tool budget")


def _tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
        },
    }


class ScriptedPreviewModel:
    """Deterministic local stand-in used to exercise the tool loop without quota."""

    def __init__(self, task: str, config_text: str, model_text: str) -> None:
        self.task = task
        self.config_text = config_text
        self.model_text = model_text
        self.sequence = 0

    def model(self, messages: list[dict[str, Any]], **options: Any) -> Any:
        if not options.get("tools"):
            raise AgentExperimentError("scripted preview expects tool definitions")
        self.sequence += 1
        call_id = f"preview-call-{self.sequence}"
        if self.sequence == 1:
            calls = [
                _tool_call(
                    f"{call_id}-list",
                    "list_files",
                    {"path": "baselines", "max_entries": 100},
                ),
                _tool_call(
                    f"{call_id}-read-config",
                    "read_file",
                    {
                        "path": f"baselines/configs/{self.task}.json",
                        "start_line": 1,
                        "end_line": 80,
                    },
                ),
            ]
        elif self.sequence == 2:
            calls = [
                _tool_call(
                    f"{call_id}-read-train",
                    "read_file",
                    {
                        "path": "baselines/train.py",
                        "start_line": 1,
                        "end_line": 180,
                    },
                ),
                _tool_call(
                    f"{call_id}-read-model",
                    "read_file",
                    {"path": "baselines/model.py", "start_line": 1, "end_line": 120},
                ),
                _tool_call(
                    f"{call_id}-search",
                    "search_code",
                    {"query": "learning_rate", "path": "baselines"},
                ),
            ]
        else:
            config = json.loads(self.config_text)
            if self.task == "A":
                config["class_weighting"] = "sqrt_inverse"
                config["max_class_weight"] = 2.0
                hypothesis = (
                    "Mild inverse-frequency class weighting should protect minority "
                    "gas classes without allowing the majority classes to dominate."
                )
                summary = "Enable sqrt inverse class weighting capped at 2.0 in profile A."
            else:
                config["learning_rate"] = max(
                    0.0001, float(config["learning_rate"]) * 0.5
                )
                hypothesis = (
                    "A lower continuation learning rate may preserve the parent model's "
                    "stable representation while still allowing a small adaptation."
                )
                summary = (
                    "Halve the continuation learning rate in the copied task profile."
                )
            summary += " The copied model runtime is stamped to verify candidate-code packaging."
            content = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
            marker = "# Agent preview runtime code path verified."
            model_content = self.model_text.rstrip() + "\n\n" + marker + "\n"
            calls = [
                _tool_call(
                    f"{call_id}-submit",
                    "submit_experiment",
                    {
                        "diagnosis": (
                            "The parent model is stable, but the copied profile leaves "
                            "one general regularization lever unused."
                        ),
                        "hypothesis": hypothesis,
                        "change_summary": summary,
                        "configuration": {
                            "task": self.task,
                            "preview_source": "scripted-local-agent",
                            "edited_profile": f"baselines/configs/{self.task}.json",
                        },
                        "edits": [
                            {
                                "path": f"baselines/configs/{self.task}.json",
                                "content": content,
                            },
                            {
                                "path": "baselines/model.py",
                                "content": model_content,
                            },
                        ],
                    },
                )
            ]
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": calls,
                    }
                }
            ]
        }
        return SimpleNamespace(call_id=call_id, response=response)


def _default_parent(task: str) -> Path:
    return PROJECT_ROOT / "tasks" / task / "checkpoint.npz"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _label_provenance(workspace: Path, task: str) -> Path:
    """Write the label provenance the trainer expects, copied from official metadata.

    The platform registers dataset A and C as `draft` and only B as `approved`. This
    helper therefore never invents an approval: it mirrors `label_status` from the
    official `tasks/<task>/baseline-info.json` and records where it came from. If that
    file is missing, the status falls back to `draft`.
    """
    path = workspace / f"{task.lower()}-label-provenance.json"
    info_path = PROJECT_ROOT / "tasks" / task / "baseline-info.json"
    status = "draft"
    method = "Official package label definition; see tasks/{}/TASK.md.".format(task)
    source = "fallback"
    if info_path.is_file():
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {}
        if isinstance(info, dict):
            declared = info.get("label_status")
            if declared in ("draft", "approved"):
                status = declared
            definition = info.get("target_definition")
            if isinstance(definition, str) and definition.strip():
                method = definition.strip()
            source = f"tasks/{task}/baseline-info.json"
    _write_json(
        path,
        {
            "status": status,
            "method": method,
            "source": source,
            "declared_by": "official package metadata (copied verbatim, not re-declared)",
        },
    )
    return path


def run_training(
    *,
    task: str,
    workspace_root: Path,
    parent: Path,
    train_path: Path,
    validation_path: Path,
    output: Path,
    epochs: int | None,
    learning_rate: float | None,
    stage_id: str,
    batch_size: int | None = None,
    timeout_seconds: int = 900,
    allow_input_migration: bool = False,
) -> dict[str, Any]:
    workspace_root = Path(workspace_root).resolve()
    config_path = workspace_root / "baselines" / "configs" / f"{task}.json"
    command = [
        sys.executable,
        "-m",
        "baselines.train",
        "--profile",
        str(config_path),
        "--train",
        str(train_path),
        "--validation",
        str(validation_path),
        "--resume",
        str(parent),
        "--output",
        str(output),
        "--stage-id",
        stage_id,
    ]
    if epochs is not None:
        if not 1 <= epochs <= 10000:
            raise AgentExperimentError("epochs must be in 1..10000")
        command.extend(["--epochs", str(epochs)])
    if learning_rate is not None:
        command.extend(["--learning-rate", str(learning_rate)])
    if batch_size is not None:
        if type(batch_size) is not int or not 1 <= batch_size <= 1_000_000:
            raise AgentExperimentError("batch_size must be in 1..1000000")
        command.extend(["--batch-size", str(batch_size)])
    if allow_input_migration:
        command.append("--allow-input-migration")
    if task == "B":
        command.extend(["--label-provenance", str(_label_provenance(workspace_root, task))])
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(workspace_root)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["BASELINE_CPU_THREADS"] = environment.get("BASELINE_CPU_THREADS", "2")
    completed = subprocess.run(
        command,
        cwd=workspace_root,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=timeout_seconds,
    )
    if completed.returncode != 0:
        details = (completed.stdout or "") + "\n" + (completed.stderr or "")
        raise AgentExperimentError(
            f"training failed with exit code {completed.returncode}\n{details[-12000:]}"
        )
    report = json.loads((output / "training.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise AgentExperimentError("training report is not a JSON object")
    _verify_continuation_report(parent, output, report, epochs)
    return report


def _prediction_probe(task: str, checkpoint: Path) -> Any:
    """Exercise the submission prediction adapter with one public sample."""
    import contest_submission

    validation_path = PROJECT_ROOT / "tasks" / task / "public" / "validation.jsonl"
    line = next(
        item for item in validation_path.read_text(encoding="utf-8").splitlines() if item.strip()
    )
    row = json.loads(line)
    previous = os.environ.get("CONTEST_ARTIFACT_PATH")
    try:
        os.environ["CONTEST_ARTIFACT_PATH"] = str(checkpoint)
        sample = SimpleNamespace(
            task="classification" if task == "A" else "regression",
            inputs=row["inputs"],
            dataset_key=task,
            context={},
        )
        output = contest_submission.predict(sample, checkpoint.parent)
    finally:
        if previous is None:
            os.environ.pop("CONTEST_ARTIFACT_PATH", None)
        else:
            os.environ["CONTEST_ARTIFACT_PATH"] = previous

    if task == "A":
        if not isinstance(output, list) or len(output) != 6:
            raise AgentExperimentError("A prediction probe did not return six classes")
        labels = {item.get("label") for item in output if isinstance(item, dict)}
        if len(labels) != 6:
            raise AgentExperimentError("A prediction probe returned duplicate classes")
        return output
    value = output.get("value") if isinstance(output, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise AgentExperimentError("regression prediction probe returned an invalid value")
    return output


def run_preview(
    *,
    task: str,
    output_root: Path,
    run_id: str,
    parent: Path | None = None,
    epochs: int = 1,
    learning_rate: float | None = None,
    model: Any | None = None,
    trainer: Callable[..., dict[str, Any]] = run_training,
    prediction_probe: Callable[[str, Path], Any] | None = None,
) -> dict[str, Any]:
    task = task.upper()
    if task not in TASK_KEYS:
        raise AgentExperimentError(f"task must be one of {TASK_KEYS}")
    if not 1 <= epochs <= 100:
        raise AgentExperimentError("epochs must be in 1..100")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", run_id):
        raise AgentExperimentError("run_id contains unsupported characters")

    output_root = Path(output_root).resolve()
    run_dir = output_root / run_id
    if run_dir.exists():
        raise AgentExperimentError(f"preview run already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    workspace = WorkspaceRepo.create(
        run_dir / "workspace",
        PROJECT_ROOT / "tasks" / task / "baselines",
    )
    config_path = workspace.root / "baselines" / "configs" / f"{task}.json"
    config_text = config_path.read_text(encoding="utf-8")
    model_text = (workspace.root / "baselines" / "model.py").read_text(encoding="utf-8")
    active_model = model or ScriptedPreviewModel(task, config_text, model_text)
    parent_path = (parent or _default_parent(task)).resolve()
    if not parent_path.is_file():
        raise AgentExperimentError(f"parent checkpoint does not exist: {parent_path}")

    history_path = PROJECT_ROOT / "runs" / task / "experiment_log.jsonl"
    history: list[dict[str, Any]] = []
    if history_path.is_file():
        for line in history_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                history.append(item)
    current_validation = (
        history[-1].get("metrics_after", {}) if history else {}
    )
    if not isinstance(current_validation, dict):
        current_validation = {}

    proposal, model_calls = propose_experiment(
        active_model,
        workspace,
        dataset_key=task,
        round_index=1,
        current_validation=current_validation,
        history=history,
    )
    workspace.apply(proposal.edits)
    diff_text = workspace.diff()
    (run_dir / "agent_changes.diff").write_text(diff_text, encoding="utf-8")

    candidate = run_dir / "candidate"
    report = trainer(
        task=task,
        workspace_root=workspace.root,
        parent=parent_path,
        train_path=PROJECT_ROOT / "tasks" / task / "public" / "train.jsonl",
        validation_path=PROJECT_ROOT / "tasks" / task / "public" / "validation.jsonl",
        output=candidate,
        epochs=epochs,
        learning_rate=learning_rate,
        stage_id=f"agent-preview-{run_id}",
    )
    import contest_submission

    runtime_files = workspace.export_runtime(candidate)
    if task == "C":
        contest_submission._prepare_c_agent_runtime(candidate)
        runtime_files = list(
            dict.fromkeys([*runtime_files, *contest_submission.C_CODE_PATHS])
        )

    before = report.get("validation_before", current_validation)
    after = report.get("validation_after", {})
    accepted, reason, before_metrics, after_metrics = contest_submission._gate_decision(
        task,
        before,
        after,
        report,
    )
    active_probe = prediction_probe or _prediction_probe
    probe_output = active_probe(task, candidate / "checkpoint.npz")
    result = {
        "format": "contest.agent-preview.v1",
        "created_at": _utc_now(),
        "task": task,
        "run_id": run_id,
        "parent_checkpoint": str(parent_path),
        "parent_checkpoint_sha256": _sha256(parent_path),
        "candidate_checkpoint_sha256": report.get("checkpoint_sha256"),
        "candidate_checkpoint": str(candidate / "checkpoint.npz"),
        "epochs": epochs,
        "model_calls": model_calls,
        "runtime_files": runtime_files,
        "prediction_probe": probe_output,
        "proposal": {
            "diagnosis": proposal.diagnosis,
            "hypothesis": proposal.hypothesis,
            "change_summary": proposal.change_summary,
            "configuration": proposal.configuration,
        },
        "changed_files": workspace.changed_paths,
        "accepted": accepted,
        "decision_reason": reason,
        "validation_before": before_metrics,
        "validation_after": after_metrics,
        "training_seconds": report.get("training_seconds"),
    }
    _write_json(run_dir / "agent_record.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_KEYS, default="A")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--parent", type=Path)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "agent_preview",
    )
    parser.add_argument(
        "--run-id",
        default=datetime.now().strftime("preview-%Y%m%d-%H%M%S"),
    )
    args = parser.parse_args(argv)
    result = run_preview(
        task=args.task,
        output_root=args.output_root,
        run_id=args.run_id,
        parent=args.parent,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
