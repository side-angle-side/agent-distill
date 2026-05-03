"""Scaffold generated task directories from normalized Records."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from agent_distill.schemas import Record
from agent_distill.validators.generated_task import validate_generated_task
from agent_distill.validators.reproducibility import assess_reproducibility


@dataclass
class ScaffoldConfig:
    output_root: Path
    model_provider: str = "openrouter"
    model_name: str = "teacher"
    network: str = "unknown"
    overwrite: bool = False


@dataclass
class ScaffoldResult:
    record_id: str
    task_dir: Path | None = None
    ok: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def scaffold_records(records: list[Record], config: ScaffoldConfig) -> list[ScaffoldResult]:
    config.output_root.mkdir(parents=True, exist_ok=True)
    return [scaffold_record(record, config) for record in records]


def scaffold_record(record: Record, config: ScaffoldConfig) -> ScaffoldResult:
    report = assess_reproducibility(record)
    if not report.ok:
        return ScaffoldResult(record_id=record.record_id, ok=False, errors=[f"not_reproducible:{item}" for item in report.missing])

    if not record.environment.workspace_path:
        return ScaffoldResult(record_id=record.record_id, ok=False, errors=["missing_workspace_path"])
    workspace_src = Path(record.environment.workspace_path)
    if not workspace_src.exists():
        return ScaffoldResult(record_id=record.record_id, ok=False, errors=[f"workspace_path_not_found:{workspace_src}"])

    task_dir = config.output_root / _safe_task_dir_name(record)
    if task_dir.exists():
        if not config.overwrite:
            return ScaffoldResult(record_id=record.record_id, task_dir=task_dir, ok=False, errors=["task_dir_exists"])
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True)

    try:
        _copy_workspace(workspace_src, task_dir / "workspace")
        (task_dir / "task.md").write_text(_render_task_md(record), encoding="utf-8")
        (task_dir / "metadata.json").write_text(
            json.dumps(_metadata(record), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        (task_dir / "run_config.json").write_text(
            json.dumps(_run_config(record, config), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        (task_dir / "grader.py").write_text(_grader_code(record), encoding="utf-8")
    except Exception as exc:
        return ScaffoldResult(record_id=record.record_id, task_dir=task_dir, ok=False, errors=[f"write_failed:{exc}"])

    validation = validate_generated_task(task_dir)
    return ScaffoldResult(
        record_id=record.record_id,
        task_dir=task_dir,
        ok=validation.ok,
        errors=validation.errors,
        warnings=validation.warnings,
    )


def _safe_task_dir_name(record: Record) -> str:
    base = record.task.source_task_id or record.record_id
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", base).strip("_")
    return safe[:120] or "task"


def _copy_workspace(src: Path, dest: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dest)
    else:
        dest.mkdir(parents=True)
        shutil.copy2(src, dest / src.name)


def _render_task_md(record: Record) -> str:
    title = record.task.name or record.task.source_task_id
    prompt = record.task.user_prompt or ""
    expected = record.task.raw.get("expected_behavior") if isinstance(record.task.raw, dict) else None
    criteria = record.task.raw.get("grading_criteria") if isinstance(record.task.raw, dict) else None

    parts = [
        f"# {title}",
        "",
        "## Prompt",
        "",
        prompt.strip(),
    ]
    if expected:
        parts.extend(["", "## Expected Behavior", "", str(expected).strip()])
    if criteria:
        parts.extend(["", "## Grading Criteria", "", str(criteria).strip()])
    return "\n".join(parts).rstrip() + "\n"


def _metadata(record: Record) -> dict:
    return {
        "task_id": _safe_task_dir_name(record),
        "source": record.source.name,
        "source_record_id": record.record_id,
        "source_task_id": record.task.source_task_id,
        "domain": record.task.domain,
        "domains": record.task.domains,
        "difficulty": record.task.difficulty,
        "language": record.task.language,
        "expected_outputs": [item.path for item in record.environment.required_outputs],
        "skills": record.environment.skills,
        "env_vars": record.environment.env_vars,
    }


def _run_config(record: Record, config: ScaffoldConfig) -> dict:
    return {
        "workspace_root": record.environment.root or "/tmp_workspace",
        "timeout_seconds": record.environment.timeout_seconds or 600,
        "network": config.network,
        "openclaw_version": record.environment.openclaw_version,
        "docker_image": record.environment.docker_image,
        "skills": record.environment.skills,
        "env_vars": record.environment.env_vars,
        "model": {
            "provider": config.model_provider,
            "name": config.model_name,
            "temperature": 0.0,
        },
    }


def _grader_code(record: Record) -> str:
    if record.verifier.code:
        return record.verifier.code.rstrip() + "\n"
    return "def grade(**kwargs):\n    return {'overall_score': 0.0, 'error': 'missing verifier'}\n"
