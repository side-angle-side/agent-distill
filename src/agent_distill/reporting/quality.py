"""Quality summaries for canonical records."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from agent_distill.exporters.chatml import record_to_chatml_messages
from agent_distill.schemas import Record, read_records_jsonl, validate_record
from agent_distill.validators.reproducibility import assess_reproducibility


@dataclass
class SourceQualitySummary:
    source: str
    records: int = 0
    validation_errors: int = 0
    with_user_prompt: int = 0
    with_system_prompt: int = 0
    with_steps: int = 0
    with_assistant_steps: int = 0
    with_tool_calls: int = 0
    total_steps: int = 0
    total_tool_calls: int = 0
    reproducible: int = 0
    with_workspace: int = 0
    with_verifier: int = 0
    with_score: int = 0
    passed: int = 0
    chatml_exportable: int = 0
    missing_counts: dict[str, int] = field(default_factory=dict)

    @property
    def avg_steps(self) -> float:
        return self.total_steps / self.records if self.records else 0.0

    @property
    def avg_tool_calls(self) -> float:
        return self.total_tool_calls / self.records if self.records else 0.0


def summarize_records(records: list[Record]) -> list[SourceQualitySummary]:
    by_source: dict[str, SourceQualitySummary] = {}
    for record in records:
        source_name = record.source.name or "unknown"
        summary = by_source.setdefault(source_name, SourceQualitySummary(source=source_name))
        _update_summary(summary, record)
    return sorted(by_source.values(), key=lambda item: item.source)


def load_records_from_paths(paths: list[str | Path]) -> list[Record]:
    records: list[Record] = []
    for path in paths:
        records.extend(read_records_jsonl(path))
    return records


def format_quality_table(summaries: list[SourceQualitySummary]) -> str:
    headers = [
        "source",
        "records",
        "avg_steps",
        "tool_records",
        "avg_calls",
        "repro",
        "workspace",
        "verifier",
        "score",
        "chatml",
        "errors",
    ]
    rows = [
        [
            s.source,
            str(s.records),
            f"{s.avg_steps:.1f}",
            _ratio(s.with_tool_calls, s.records),
            f"{s.avg_tool_calls:.1f}",
            _ratio(s.reproducible, s.records),
            _ratio(s.with_workspace, s.records),
            _ratio(s.with_verifier, s.records),
            _ratio(s.with_score, s.records),
            _ratio(s.chatml_exportable, s.records),
            str(s.validation_errors),
        ]
        for s in summaries
    ]
    return _format_table(headers, rows)


def format_missing_table(summaries: list[SourceQualitySummary]) -> str:
    rows: list[list[str]] = []
    for summary in summaries:
        for missing, count in sorted(summary.missing_counts.items()):
            rows.append([summary.source, missing, str(count), _ratio(count, summary.records)])
    if not rows:
        return "No missing reproducibility requirements."
    return _format_table(["source", "missing", "count", "ratio"], rows)


def _update_summary(summary: SourceQualitySummary, record: Record) -> None:
    summary.records += 1
    if validate_record(record):
        summary.validation_errors += 1

    if record.task.user_prompt or record.task.sessions:
        summary.with_user_prompt += 1
    if record.task.system_prompt:
        summary.with_system_prompt += 1

    steps = record.trajectory.steps
    summary.total_steps += len(steps)
    if steps:
        summary.with_steps += 1
    if any(step.source == "assistant" for step in steps):
        summary.with_assistant_steps += 1

    tool_calls = sum(len(step.tool_calls) for step in steps)
    summary.total_tool_calls += tool_calls
    if tool_calls:
        summary.with_tool_calls += 1

    report = assess_reproducibility(record)
    if report.ok:
        summary.reproducible += 1
    for missing in report.missing:
        summary.missing_counts[missing] = summary.missing_counts.get(missing, 0) + 1

    if record.environment.workspace_path or record.environment.visible_files or record.environment.required_outputs:
        summary.with_workspace += 1
    if record.verifier.type not in {"unknown", "none"} or record.verifier.code or record.verifier.path:
        summary.with_verifier += 1
    if record.score.overall is not None:
        summary.with_score += 1
    if record.score.passed:
        summary.passed += 1

    try:
        messages = record_to_chatml_messages(record)
        if any(message.get("role") == "assistant" for message in messages):
            summary.chatml_exportable += 1
    except Exception:
        pass


def _ratio(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "0/0"
    return f"{numerator}/{denominator} ({numerator / denominator:.0%})"


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def fmt(row: list[str]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row))

    lines = [fmt(headers), fmt(["-" * width for width in widths])]
    lines.extend(fmt(row) for row in rows)
    return "\n".join(lines)
