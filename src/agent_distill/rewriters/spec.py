"""Structured rewrite specification and materialization."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_distill.schemas import Record
from agent_distill.validators.generated_task import GeneratedTaskValidationReport, validate_generated_task


@dataclass
class WorkspaceFileSpec:
    path: str
    content: str


@dataclass
class RewriteSpec:
    task_id: str
    domain: str
    prompt: str
    workspace_files: list[WorkspaceFileSpec]
    grader_code: str
    metadata: dict[str, Any] = field(default_factory=dict)
    run_config_patch: dict[str, Any] = field(default_factory=dict)
    expected_outputs: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RewriteSpec":
        return cls(
            task_id=str(data["task_id"]),
            domain=str(data["domain"]),
            prompt=str(data["prompt"]),
            workspace_files=[
                WorkspaceFileSpec(path=str(item["path"]), content=str(item.get("content", "")))
                for item in data.get("workspace_files", [])
            ],
            grader_code=str(data["grader_code"]),
            metadata=dict(data.get("metadata") or {}),
            run_config_patch=dict(data.get("run_config_patch") or {}),
            expected_outputs=[str(item) for item in data.get("expected_outputs", [])],
        )


def materialize_rewrite_spec(
    spec: RewriteSpec,
    output_root: str | Path,
    *,
    source_record: Record | None = None,
    overwrite: bool = False,
) -> GeneratedTaskValidationReport:
    task_dir = Path(output_root) / _safe_name(spec.task_id)
    if task_dir.exists():
        if not overwrite:
            return GeneratedTaskValidationReport(task_dir=str(task_dir), ok=False, errors=["task_dir_exists"])
        _remove_tree(task_dir)
    task_dir.mkdir(parents=True)
    (task_dir / "workspace").mkdir()

    for file_spec in spec.workspace_files:
        _write_workspace_file(task_dir / "workspace", file_spec)

    (task_dir / "task.md").write_text(_render_task_md(spec), encoding="utf-8")
    (task_dir / "metadata.json").write_text(
        json.dumps(_metadata(spec, source_record), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (task_dir / "run_config.json").write_text(
        json.dumps(_run_config(spec, source_record), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (task_dir / "grader.py").write_text(spec.grader_code.rstrip() + "\n", encoding="utf-8")

    return validate_generated_task(task_dir)


def rewrite_spec_from_json(text: str) -> RewriteSpec:
    data = parse_rewrite_json(text)
    if not isinstance(data, dict):
        raise ValueError("Rewrite response must be a JSON object")
    return RewriteSpec.from_dict(data)


def parse_rewrite_json(text: str) -> dict[str, Any]:
    """Parse a rewrite response with small, deterministic JSON repairs."""

    raw = _extract_json_object(text)
    attempts = [
        raw,
        _strip_trailing_commas(raw),
        _escape_raw_newlines_in_strings(_strip_trailing_commas(raw)),
    ]
    last_error: json.JSONDecodeError | None = None
    for attempt in attempts:
        try:
            data = json.loads(attempt)
            if not isinstance(data, dict):
                raise ValueError("Rewrite response must be a JSON object")
            return data
        except json.JSONDecodeError as exc:
            last_error = exc
    raise ValueError(f"Could not parse rewrite JSON: {last_error}") from last_error


def _render_task_md(spec: RewriteSpec) -> str:
    return f"# {spec.task_id}\n\n## Prompt\n\n{spec.prompt.strip()}\n"


def _metadata(spec: RewriteSpec, source_record: Record | None) -> dict[str, Any]:
    metadata = dict(spec.metadata)
    metadata.setdefault("task_id", spec.task_id)
    metadata.setdefault("source", "llm_rewrite")
    metadata.setdefault("domain", spec.domain)
    metadata.setdefault("expected_outputs", spec.expected_outputs)
    if source_record:
        metadata.setdefault("source_record_id", source_record.record_id)
        metadata.setdefault("source_task_id", source_record.task.source_task_id)
        metadata.setdefault("source_dataset", source_record.source.name)
    return metadata


def _run_config(spec: RewriteSpec, source_record: Record | None) -> dict[str, Any]:
    base = {
        "workspace_root": "/tmp_workspace",
        "timeout_seconds": 600,
        "network": "disabled",
        "model": {
            "provider": "openrouter",
            "name": "teacher",
            "temperature": 0.0,
        },
    }
    if source_record:
        base["timeout_seconds"] = source_record.environment.timeout_seconds or 600
        base["skills"] = source_record.environment.skills
        base["env_vars"] = source_record.environment.env_vars
    return _deep_merge(base, spec.run_config_patch)


def _write_workspace_file(workspace_root: Path, file_spec: WorkspaceFileSpec) -> None:
    rel = Path(file_spec.path)
    if rel.is_absolute():
        if not str(rel).startswith("/tmp_workspace/"):
            raise ValueError(f"Workspace file path must be relative or under /tmp_workspace: {file_spec.path}")
        rel = Path(str(rel).removeprefix("/tmp_workspace/"))
    if ".." in rel.parts:
        raise ValueError(f"Workspace file path must not contain '..': {file_spec.path}")
    path = workspace_root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(file_spec.content, encoding="utf-8")


def _extract_json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in rewrite response")
    return stripped[start : end + 1]


def _strip_trailing_commas(text: str) -> str:
    return re.sub(r",(\s*[}\]])", r"\1", text)


def _escape_raw_newlines_in_strings(text: str) -> str:
    result: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        if escaped:
            result.append(char)
            escaped = False
            continue
        if char == "\\":
            result.append(char)
            escaped = True
            continue
        if char == '"':
            result.append(char)
            in_string = not in_string
            continue
        if in_string and char == "\n":
            result.append("\\n")
            continue
        if in_string and char == "\r":
            result.append("\\r")
            continue
        result.append(char)
    return "".join(result)


def _safe_name(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return safe[:120] or "task"


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _remove_tree(path: Path) -> None:
    import shutil

    shutil.rmtree(path)
