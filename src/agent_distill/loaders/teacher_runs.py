"""Ingester for generated task teacher run outputs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agent_distill.normalizers.openclaw import normalize_openclaw_events
from agent_distill.schemas import (
    Artifact,
    EnvironmentSpec,
    FileSpec,
    Record,
    Score,
    SourceInfo,
    TaskSpec,
    ToolSpec,
    Usage,
    VerifierSpec,
)


def load_teacher_run_records(
    generated_tasks_root: str | Path,
    teacher_runs_root: str | Path,
    *,
    limit: int | None = None,
) -> list[Record]:
    task_root = Path(generated_tasks_root)
    runs_root = Path(teacher_runs_root)
    run_dirs = sorted(path for path in runs_root.glob("*/*") if path.is_dir())
    if limit is not None:
        run_dirs = run_dirs[:limit]
    return [teacher_run_to_record(task_root / run_dir.parent.name, run_dir) for run_dir in run_dirs]


def teacher_run_to_record(generated_task_dir: str | Path, run_dir: str | Path) -> Record:
    task_dir = Path(generated_task_dir)
    run_path = Path(run_dir)
    metadata = _load_json(task_dir / "metadata.json")
    run_config = _load_json(task_dir / "run_config.json")
    task_md = (task_dir / "task.md").read_text(encoding="utf-8")
    prompt = _extract_prompt(task_md)
    grader_code = (task_dir / "grader.py").read_text(encoding="utf-8") if (task_dir / "grader.py").exists() else None

    task_id = str(metadata.get("task_id") or task_dir.name)
    run_id = run_path.name
    return Record(
        record_id=f"teacher_run:{task_id}:{run_id}",
        source=SourceInfo(
            name="teacher_run",
            raw_path=str(run_path),
            redistribution="internal_only",
            raw={
                "generated_task_dir": str(task_dir),
                "source_record_id": metadata.get("source_record_id"),
                "source_dataset": metadata.get("source_dataset"),
            },
        ),
        task=TaskSpec(
            source_task_id=task_id,
            name=task_md.splitlines()[0].lstrip("# ").strip() if task_md.strip().startswith("#") else task_id,
            domain=metadata.get("domain"),
            domains=metadata.get("domains") or ([metadata["domain"]] if metadata.get("domain") else []),
            difficulty=metadata.get("difficulty"),
            language=metadata.get("language"),
            system_prompt=None,
            user_prompt=prompt,
            raw={"metadata": metadata},
        ),
        environment=EnvironmentSpec(
            type="docker",
            root=run_config.get("workspace_root", "/tmp_workspace"),
            workspace_path=str(task_dir / "workspace"),
            visible_files=[FileSpec(path=str(task_dir / "workspace"), kind="directory", role="input")],
            required_outputs=[FileSpec(path=path, role="output") for path in metadata.get("expected_outputs", [])],
            tools=[ToolSpec(name="openclaw", kind="tool")],
            skills=run_config.get("skills") or [],
            env_vars=run_config.get("env_vars") or [],
            network=run_config.get("network", "unknown"),
            timeout_seconds=run_config.get("timeout_seconds"),
            docker_image=run_config.get("docker_image"),
            openclaw_version=run_config.get("openclaw_version"),
            raw={"run_config": run_config},
        ),
        trajectory=_load_chat(run_path / "chat.jsonl"),
        verifier=VerifierSpec(
            type="python" if grader_code else "none",
            code=grader_code,
            metrics=_extract_score_metric_names(grader_code or ""),
        ),
        score=_load_score(run_path / "score.json"),
        usage=_load_usage(run_path / "usage.json"),
        artifacts=_collect_artifacts(run_path),
        raw={"task_md": task_md},
    )


def _load_chat(path: Path):
    events: list[dict[str, Any]] = []
    if not path.exists():
        return normalize_openclaw_events(events)
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            events.append({"type": "raw", "raw": line})
    return normalize_openclaw_events(events)


def _load_score(path: Path) -> Score:
    if not path.exists():
        return Score()
    raw = _load_json(path)
    numeric = {k: v for k, v in raw.items() if isinstance(v, (int, float))}
    overall = raw.get("overall_score")
    if overall is None and numeric:
        overall = sum(float(v) for v in numeric.values()) / len(numeric)
    return Score(
        overall=float(overall) if isinstance(overall, (int, float)) else None,
        passed=bool(overall >= 1.0) if isinstance(overall, (int, float)) else None,
        metrics=numeric,
        error=raw.get("error") if isinstance(raw.get("error"), str) else None,
        raw=raw,
    )


def _load_usage(path: Path) -> Usage:
    if not path.exists():
        return Usage()
    raw = _load_json(path)
    return Usage(
        prompt_tokens=raw.get("input_tokens") or raw.get("prompt_tokens"),
        completion_tokens=raw.get("output_tokens") or raw.get("completion_tokens"),
        cached_tokens=raw.get("cache_read_tokens") or raw.get("cached_tokens"),
        total_tokens=raw.get("total_tokens"),
        cost_usd=raw.get("cost_usd"),
        elapsed_seconds=raw.get("elapsed_time"),
        request_count=raw.get("request_count"),
        raw=raw,
    )


def _collect_artifacts(run_dir: Path) -> list[Artifact]:
    artifacts: list[Artifact] = []
    for name, role in [
        ("chat.jsonl", "trace"),
        ("agent.log", "log"),
        ("gateway.log", "log"),
        ("score.json", "score"),
        ("usage.json", "usage"),
    ]:
        path = run_dir / name
        if path.exists():
            artifacts.append(Artifact(path=str(path), role=role))
    task_output = run_dir / "task_output"
    if task_output.exists():
        artifacts.append(Artifact(path=str(task_output), role="output"))
    return artifacts


def _extract_prompt(task_md: str) -> str:
    if "## Prompt" not in task_md:
        return task_md.strip()
    rest = task_md.split("## Prompt", 1)[1]
    match = re.search(r"\n##\s+", rest)
    return (rest[: match.start()] if match else rest).strip()


def _extract_score_metric_names(code: str) -> list[str]:
    names = set(re.findall(r"""scores\[['"]([^'"]+)['"]\]""", code))
    names.update(re.findall(r"""['"]([A-Za-z0-9_-]*score[A-Za-z0-9_-]*)['"]\s*:""", code))
    return sorted(name for name in names if len(name) < 120)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
