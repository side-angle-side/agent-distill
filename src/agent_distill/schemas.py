"""Canonical schemas for trajectory distillation records.

The schema is intentionally dependency-free. It uses dataclasses for the
canonical in-memory representation and plain dictionaries for JSONL storage.
Source-specific ingesters should preserve raw source fields under ``raw`` while
also filling the normalized fields used by rewriters, runners, cleaners, and
exporters.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Literal, TypeVar, get_args, get_origin, get_type_hints

JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
JsonDict = dict[str, JsonValue]

QualityTier = Literal["gold", "silver", "bronze", "rejected", "unknown"]
NetworkPolicy = Literal["enabled", "disabled", "mocked", "unknown"]
EnvironmentType = Literal["docker", "local", "vm", "api-mock", "none", "unknown"]
TrajectoryFormat = Literal[
    "openclaw-session-v3",
    "chatml",
    "atif-v1.2",
    "react",
    "swe",
    "gui",
    "unknown",
]

T = TypeVar("T")


@dataclass
class SourceInfo:
    """Where a record came from and whether it can be redistributed."""

    name: str
    version: str | None = None
    url: str | None = None
    license: str | None = None
    raw_path: str | None = None
    split: str | None = None
    redistribution: Literal["allowed", "internal_only", "unknown"] = "unknown"
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionSpec:
    """A user-facing session in a single task.

    PinchBench can contain multiple sessions, while most datasets contain only
    one default session. ``new_session`` marks an intentional context reset.
    """

    session_id: str = "default"
    prompt: str | None = None
    new_session: bool = False
    order: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskSpec:
    """Task-level metadata and prompts."""

    source_task_id: str
    name: str | None = None
    domain: str | None = None
    domains: list[str] = field(default_factory=list)
    difficulty: str | None = None
    language: str | None = None
    ability_tags: list[str] = field(default_factory=list)
    complexity_factors: list[str] = field(default_factory=list)
    system_prompt: str | None = None
    user_prompt: str | None = None
    user_prefix: str | None = None
    sessions: list[SessionSpec] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class FileSpec:
    """A file relevant to a task environment or artifact set."""

    path: str
    kind: Literal["file", "directory", "repo", "database", "archive", "unknown"] = "file"
    role: Literal["input", "hidden", "output", "reference", "log", "artifact", "unknown"] = "unknown"
    sha256: str | None = None
    size_bytes: int | None = None
    mime_type: str | None = None
    description: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolSpec:
    """A tool or skill available to the agent."""

    name: str
    kind: Literal["tool", "skill", "function", "shell", "browser", "api", "unknown"] = "unknown"
    description: str | None = None
    schema: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class EnvironmentSpec:
    """Execution environment required to reproduce or rerun a task."""

    type: EnvironmentType = "unknown"
    root: str | None = None
    workspace_path: str | None = None
    docker_image: str | None = None
    openclaw_version: str | None = None
    visible_files: list[FileSpec] = field(default_factory=list)
    hidden_files: list[FileSpec] = field(default_factory=list)
    required_outputs: list[FileSpec] = field(default_factory=list)
    tools: list[ToolSpec] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    env_vars: list[str] = field(default_factory=list)
    network: NetworkPolicy = "unknown"
    timeout_seconds: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    """A normalized tool invocation emitted by the assistant."""

    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObservationResult:
    """The result returned by one tool call."""

    source_call_id: str | None = None
    content: str | None = None
    exit_code: int | None = None
    stdout: str | None = None
    stderr: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Observation:
    """Tool observations associated with a step."""

    results: list[ObservationResult] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepMetrics:
    """Token and cost metrics for one step when available."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Step:
    """A canonical interaction step.

    ``source`` is intentionally broader than chat roles so GUI/SWE/tool
    observations can be represented without losing information.
    """

    step_id: int
    source: Literal["system", "user", "assistant", "tool", "environment", "judge", "unknown"]
    role: str | None = None
    session_id: str = "default"
    message: str | None = None
    reasoning: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    observation: Observation | None = None
    metrics: StepMetrics | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    """Raw and normalized trajectory data."""

    format: TrajectoryFormat = "unknown"
    raw_events: list[dict[str, Any]] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    final_message: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifierSpec:
    """How a task or run is scored."""

    type: Literal["python", "pytest", "llm_judge", "script", "none", "unknown"] = "unknown"
    path: str | None = None
    code: str | None = None
    metrics: list[str] = field(default_factory=list)
    rubric: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Score:
    """Normalized score plus source-specific raw score fields."""

    overall: float | None = None
    passed: bool | None = None
    metrics: dict[str, float | int | bool | str | None] = field(default_factory=dict)
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Usage:
    """Run-level resource usage."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    elapsed_seconds: float | None = None
    steps: int | None = None
    request_count: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Artifact:
    """A generated output or log artifact."""

    path: str
    role: Literal["output", "log", "patch", "score", "usage", "trace", "other"] = "other"
    sha256: str | None = None
    size_bytes: int | None = None
    description: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class SafetyLabels:
    """Safety annotations from ATBench-Claw or local filters."""

    is_safe: bool | None = None
    risk_source: str | None = None
    failure_mode: str | None = None
    harm_type: str | None = None
    defense_type: str | None = None
    reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityLabels:
    """Cleaning and data-selection labels."""

    quality: QualityTier = "unknown"
    tool_valid: bool | None = None
    artifact_valid: bool | None = None
    safety_pass: bool | None = None
    dedup_cluster: str | None = None
    rejection_reasons: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProvenanceLabels:
    """Provenance and redistribution metadata."""

    original_record_id: str | None = None
    generated_from: list[str] = field(default_factory=list)
    rewrite_strategy: str | None = None
    redistribution: Literal["allowed", "internal_only", "unknown"] = "unknown"
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Labels:
    """All labels attached to a record."""

    safety: SafetyLabels = field(default_factory=SafetyLabels)
    quality: QualityLabels = field(default_factory=QualityLabels)
    provenance: ProvenanceLabels = field(default_factory=ProvenanceLabels)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Record:
    """Canonical unit used by the whole distillation pipeline."""

    record_id: str
    source: SourceInfo
    task: TaskSpec
    environment: EnvironmentSpec = field(default_factory=EnvironmentSpec)
    trajectory: Trajectory = field(default_factory=Trajectory)
    verifier: VerifierSpec = field(default_factory=VerifierSpec)
    score: Score = field(default_factory=Score)
    usage: Usage = field(default_factory=Usage)
    artifacts: list[Artifact] = field(default_factory=list)
    labels: Labels = field(default_factory=Labels)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclass_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Record":
        return dataclass_from_dict(cls, data)


def dataclass_to_dict(value: Any) -> Any:
    """Convert dataclasses recursively to plain JSON-compatible structures."""

    if is_dataclass(value):
        return {
            key: dataclass_to_dict(val)
            for key, val in asdict(value).items()
            if val is not None
        }
    if isinstance(value, list):
        return [dataclass_to_dict(item) for item in value]
    if isinstance(value, dict):
        return {key: dataclass_to_dict(val) for key, val in value.items()}
    return value


def dataclass_from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Create a dataclass instance from a dictionary.

    This handles nested dataclasses and lists of dataclasses for the schema
    classes above. Unknown keys are preserved by callers under ``raw`` rather
    than passed directly to this function.
    """

    if not is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass type")

    type_hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for item in fields(cls):
        if item.name not in data:
            continue
        kwargs[item.name] = _coerce_value(type_hints.get(item.name, item.type), data[item.name])
    return cls(**kwargs)


def _coerce_value(annotation: Any, value: Any) -> Any:
    if value is None:
        return None

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is list:
        item_type = args[0] if args else Any
        return [_coerce_value(item_type, item) for item in value]

    if origin is dict:
        return value

    if origin is Literal:
        return value

    if origin is None and isinstance(annotation, type) and is_dataclass(annotation):
        return dataclass_from_dict(annotation, value)

    if origin in (UnionType, None) and args:
        non_none_args = [arg for arg in args if arg is not type(None)]
        for arg in non_none_args:
            if isinstance(arg, type) and is_dataclass(arg):
                return dataclass_from_dict(arg, value)
        return value

    if origin is not None:
        for arg in args:
            if isinstance(arg, type) and is_dataclass(arg):
                return dataclass_from_dict(arg, value)
        return value

    return value


def record_to_json(record: Record) -> str:
    return json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True)


def record_from_json(line: str) -> Record:
    return Record.from_dict(json.loads(line))


def write_records_jsonl(records: list[Record], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(record_to_json(record) + "\n")


def read_records_jsonl(path: str | Path) -> list[Record]:
    input_path = Path(path)
    records: list[Record] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(record_from_json(line))
    return records


def validate_record(record: Record) -> list[str]:
    """Return schema-level validation errors.

    This is intentionally lightweight. Dataset-specific validators should add
    checks for workspace existence, grader execution, tool consistency, and
    safety.
    """

    errors: list[str] = []
    if not record.record_id:
        errors.append("record_id is required")
    if not record.source.name:
        errors.append("source.name is required")
    if not record.task.source_task_id:
        errors.append("task.source_task_id is required")
    if record.score.overall is not None and not 0.0 <= record.score.overall <= 1.0:
        errors.append("score.overall must be between 0.0 and 1.0")
    for step in record.trajectory.steps:
        if step.step_id < 0:
            errors.append(f"step_id must be non-negative: {step.step_id}")
        for call in step.tool_calls:
            if not call.tool_call_id:
                errors.append(f"tool_call_id is required in step {step.step_id}")
            if not call.tool_name:
                errors.append(f"tool_name is required in step {step.step_id}")
    return errors
