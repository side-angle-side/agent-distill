"""Lightweight reproducibility checks for normalized records."""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_distill.schemas import Record


@dataclass
class ReproducibilityReport:
    ok: bool
    missing: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def assess_reproducibility(record: Record) -> ReproducibilityReport:
    """Check whether a record has enough metadata for teacher rerun.

    This does not touch the filesystem. Filesystem checks belong in generated
    task validators after a task directory has been materialized.
    """

    missing: list[str] = []
    warnings: list[str] = []

    if not (record.task.user_prompt or record.task.sessions):
        missing.append("task.user_prompt_or_sessions")
    if record.environment.type in {"unknown", "none"}:
        missing.append("environment.type")
    if not record.environment.root:
        missing.append("environment.root")
    if not (
        record.environment.workspace_path
        or record.environment.visible_files
        or record.environment.required_outputs
    ):
        missing.append("environment.workspace")
    if record.verifier.type in {"unknown", "none"} and not record.verifier.code and not record.verifier.path:
        missing.append("verifier")
    if not record.environment.timeout_seconds:
        warnings.append("environment.timeout_seconds")

    return ReproducibilityReport(ok=not missing, missing=missing, warnings=warnings)

