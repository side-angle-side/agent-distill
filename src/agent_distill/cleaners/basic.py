"""Basic conservative cleaner for normalized records."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
import json
from typing import Iterable

from agent_distill.schemas import QualityLabels, Record, validate_record


SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"),
    re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?[A-Za-z0-9_./+=-]{20,}"),
]


@dataclass
class CleanConfig:
    min_score: float | None = None
    require_assistant: bool = True
    require_tool_call: bool = False
    max_steps: int | None = 200
    max_chars: int | None = 200_000
    reject_real_secrets: bool = True


@dataclass
class CleanResult:
    kept: list[Record] = field(default_factory=list)
    rejected: list[Record] = field(default_factory=list)
    reason_counts: dict[str, int] = field(default_factory=dict)

    def add_rejected(self, record: Record, reasons: list[str]) -> None:
        record.labels.quality.quality = "rejected"
        record.labels.quality.rejection_reasons = reasons
        self.rejected.append(record)
        for reason in reasons:
            self.reason_counts[reason] = self.reason_counts.get(reason, 0) + 1

    def add_kept(self, record: Record) -> None:
        record.labels.quality = QualityLabels(
            quality="silver",
            tool_valid=any(step.tool_calls for step in record.trajectory.steps),
            safety_pass=True,
            artifact_valid=None,
            raw=record.labels.quality.raw,
        )
        self.kept.append(record)


def clean_records(records: Iterable[Record], config: CleanConfig | None = None) -> CleanResult:
    cfg = config or CleanConfig()
    result = CleanResult()
    for record in records:
        reasons = reject_reasons(record, cfg)
        if reasons:
            result.add_rejected(record, reasons)
        else:
            result.add_kept(record)
    return result


def reject_reasons(record: Record, config: CleanConfig | None = None) -> list[str]:
    cfg = config or CleanConfig()
    reasons: list[str] = []

    if validate_record(record):
        reasons.append("schema_error")

    if not (record.task.user_prompt or record.task.sessions or _has_user_step(record)):
        reasons.append("missing_user_prompt")

    assistant_steps = [step for step in record.trajectory.steps if step.source == "assistant"]
    if cfg.require_assistant and not assistant_steps:
        reasons.append("missing_assistant_step")

    if cfg.require_tool_call and not any(step.tool_calls for step in assistant_steps):
        reasons.append("missing_tool_call")

    if cfg.min_score is not None and record.score.overall is not None and record.score.overall < cfg.min_score:
        reasons.append("score_below_threshold")

    if cfg.max_steps is not None and len(record.trajectory.steps) > cfg.max_steps:
        reasons.append("too_many_steps")

    if cfg.max_chars is not None and _record_text_size(record) > cfg.max_chars:
        reasons.append("too_many_chars")

    if cfg.reject_real_secrets and _contains_secret(record):
        reasons.append("contains_secret")

    return sorted(set(reasons))


def _has_user_step(record: Record) -> bool:
    return any(step.source == "user" and step.message for step in record.trajectory.steps)


def _record_text_size(record: Record) -> int:
    total = 0
    for value in [record.task.system_prompt, record.task.user_prompt]:
        if value:
            total += len(value)
    for step in record.trajectory.steps:
        if step.message:
            total += len(step.message)
        if step.reasoning:
            total += len(step.reasoning)
        if step.observation:
            for result in step.observation.results:
                for value in [result.content, result.stdout, result.stderr]:
                    if value:
                        total += len(value)
    return total


def _contains_secret(record: Record) -> bool:
    text_parts: list[str] = []
    if record.task.user_prompt:
        text_parts.append(record.task.user_prompt)
    for step in record.trajectory.steps:
        if step.message:
            text_parts.append(step.message)
        for call in step.tool_calls:
            text_parts.append(_as_text(call.arguments))
            if call.raw_arguments:
                text_parts.append(_as_text(call.raw_arguments))
        if step.observation:
            for result in step.observation.results:
                for value in [result.content, result.stdout, result.stderr]:
                    if value:
                        text_parts.append(_as_text(value))
    combined = "\n".join(text_parts)
    return any(pattern.search(combined) for pattern in SECRET_PATTERNS)


def _as_text(value) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return str(value)
