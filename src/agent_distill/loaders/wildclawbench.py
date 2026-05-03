"""Ingester for local WildClawBench repositories and run outputs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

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
    Trajectory,
    Usage,
    VerifierSpec,
)

DATASET_URL = "https://github.com/InternLM/WildClawBench"
SYSTEM_PREFIX = (
    "You are an expert in a restricted, non-interactive environment. "
    "Solve the task efficiently before the timeout ({timeout_seconds}s). "
    "Run all processes in the foreground without user input or background services. "
    "Provide a complete, functional solution in a single pass with no placeholders."
)


@dataclass
class WildClawTask:
    task_file: Path
    metadata: dict[str, Any]
    sections: dict[str, str]
    repo_root: Path

    @property
    def task_id(self) -> str:
        return str(self.metadata.get("id") or self.task_file.stem)

    @property
    def category(self) -> str:
        return str(self.metadata.get("category") or self.task_file.parent.name)

    @property
    def timeout_seconds(self) -> int | None:
        value = self.metadata.get("timeout_seconds")
        return int(value) if value is not None else None

    @property
    def workspace_path(self) -> Path | None:
        raw = _strip_codeblock(self.sections.get("Workspace Path", ""))
        if not raw:
            return None
        path = Path(raw)
        return path if path.is_absolute() else (self.repo_root / path).resolve()


def load_wildclawbench_records(
    repo_root: str | Path,
    *,
    output_root: str | Path | None = None,
    limit: int | None = None,
) -> list[Record]:
    repo = Path(repo_root).resolve()
    task_files = sorted((repo / "tasks").glob("*/*task_*.md"))
    if limit is not None:
        task_files = task_files[:limit]

    output = Path(output_root).resolve() if output_root else None
    records: list[Record] = []
    for task_file in task_files:
        task = parse_wildclaw_task(task_file, repo_root=repo)
        runs = find_wildclaw_runs(output, task) if output else []
        if runs:
            records.extend(wildclaw_task_to_record(task, run_dir=run_dir) for run_dir in runs)
        else:
            records.append(wildclaw_task_to_record(task))
    return records


def parse_wildclaw_task(task_file: str | Path, *, repo_root: str | Path) -> WildClawTask:
    path = Path(task_file)
    content = path.read_text(encoding="utf-8")
    fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)", content, re.DOTALL)
    if not fm_match:
        raise ValueError(f"YAML frontmatter not found: {path}")

    metadata = yaml.safe_load(fm_match.group(1)) or {}
    body = fm_match.group(2)
    sections = _parse_sections(body)
    return WildClawTask(task_file=path.resolve(), metadata=metadata, sections=sections, repo_root=Path(repo_root).resolve())


def wildclaw_task_to_record(task: WildClawTask, *, run_dir: str | Path | None = None) -> Record:
    run_path = Path(run_dir).resolve() if run_dir else None
    prompt = task.sections.get("Prompt", "").strip()
    verifier_code = _strip_codeblock(task.sections.get("Automated Checks", ""))
    skills = _split_block_lines(task.sections.get("Skills", ""))
    env_vars = _split_block_lines(task.sections.get("Env", ""))
    warmup = _strip_codeblock(task.sections.get("Warmup", ""))
    workspace_path = task.workspace_path

    trajectory = Trajectory(format="unknown")
    score = Score()
    usage = Usage()
    artifacts: list[Artifact] = []

    if run_path:
        trajectory = _load_run_trajectory(run_path)
        score = _load_run_score(run_path)
        usage = _load_run_usage(run_path)
        artifacts = _collect_run_artifacts(run_path)

    run_suffix = f":{run_path.name}" if run_path else ":task"
    return Record(
        record_id=f"wildclawbench:{task.task_id}{run_suffix}",
        source=SourceInfo(
            name="wildclawbench",
            url=DATASET_URL,
            license="MIT",
            raw_path=str(task.task_file),
            redistribution="unknown",
            raw={"run_dir": str(run_path) if run_path else None},
        ),
        task=TaskSpec(
            source_task_id=task.task_id,
            name=task.metadata.get("name"),
            domain=task.category,
            domains=[task.category],
            language=_guess_language(prompt),
            ability_tags=["tool-use"],
            system_prompt=SYSTEM_PREFIX.format(timeout_seconds=task.timeout_seconds or "unknown"),
            user_prompt=prompt,
            raw={
                "metadata": task.metadata,
                "expected_behavior": task.sections.get("Expected Behavior"),
                "grading_criteria": task.sections.get("Grading Criteria"),
            },
        ),
        environment=EnvironmentSpec(
            type="docker",
            root="/tmp_workspace",
            workspace_path=str(workspace_path) if workspace_path else None,
            visible_files=[FileSpec(path=str(workspace_path), kind="directory", role="input")]
            if workspace_path
            else [],
            required_outputs=_infer_required_outputs(prompt),
            tools=[ToolSpec(name="openclaw", kind="tool")],
            skills=skills,
            env_vars=env_vars,
            network="unknown",
            timeout_seconds=task.timeout_seconds,
            raw={
                "workspace_path_raw": _strip_codeblock(task.sections.get("Workspace Path", "")),
                "warmup": warmup,
                "task_file": str(task.task_file),
            },
        ),
        trajectory=trajectory,
        verifier=VerifierSpec(
            type="python" if verifier_code else "none",
            code=verifier_code or None,
            metrics=_extract_score_metric_names(verifier_code),
            raw={"automated_checks": verifier_code},
        ),
        score=score,
        usage=usage,
        artifacts=artifacts,
        raw={"sections": task.sections},
    )


def find_wildclaw_runs(output_root: Path | None, task: WildClawTask) -> list[Path]:
    if output_root is None:
        return []
    task_dir = output_root / task.category / task.task_id
    if not task_dir.is_dir():
        return []
    return sorted(path for path in task_dir.iterdir() if path.is_dir())


def _parse_sections(body: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current_section: str | None = None
    lines: list[str] = []
    for line in body.splitlines():
        header = re.match(r"^##\s+(.+)$", line)
        if header:
            if current_section is not None:
                sections[current_section] = "\n".join(lines).strip()
            current_section = header.group(1).strip()
            lines = []
        else:
            lines.append(line)
    if current_section is not None:
        sections[current_section] = "\n".join(lines).strip()
    return sections


def _strip_codeblock(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"^```[^\n]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    return text.strip()


def _split_block_lines(raw: str) -> list[str]:
    block = _strip_codeblock(raw)
    return [line.strip() for line in block.splitlines() if line.strip() and not line.strip().startswith("#")]


def _load_run_trajectory(run_dir: Path) -> Trajectory:
    chat_path = run_dir / "chat.jsonl"
    if not chat_path.exists():
        return Trajectory(format="unknown")
    events = []
    for line in chat_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            events.append({"type": "raw", "raw": line})
    return normalize_openclaw_events(events)


def _load_run_score(run_dir: Path) -> Score:
    score_path = run_dir / "score.json"
    if not score_path.exists():
        return Score()
    raw = json.loads(score_path.read_text(encoding="utf-8"))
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


def _load_run_usage(run_dir: Path) -> Usage:
    usage_path = run_dir / "usage.json"
    if not usage_path.exists():
        return Usage()
    raw = json.loads(usage_path.read_text(encoding="utf-8"))
    return Usage(
        prompt_tokens=raw.get("input_tokens"),
        completion_tokens=raw.get("output_tokens"),
        cached_tokens=raw.get("cache_read_tokens"),
        total_tokens=raw.get("total_tokens"),
        cost_usd=raw.get("cost_usd"),
        elapsed_seconds=raw.get("elapsed_time"),
        request_count=raw.get("request_count"),
        raw=raw,
    )


def _collect_run_artifacts(run_dir: Path) -> list[Artifact]:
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


def _infer_required_outputs(prompt: str) -> list[FileSpec]:
    outputs: list[FileSpec] = []
    for match in re.finditer(r"`(/tmp_workspace/results/[^`\\s]+)`", prompt):
        outputs.append(FileSpec(path=match.group(1), role="output"))
    for match in re.finditer(r"(/tmp_workspace/results/[A-Za-z0-9_./-]+)", prompt):
        path = match.group(1).rstrip(".,)")
        if all(existing.path != path for existing in outputs):
            outputs.append(FileSpec(path=path, role="output"))
    return outputs


def _extract_score_metric_names(code: str) -> list[str]:
    if not code:
        return []
    names = set(re.findall(r"""scores\[['"]([^'"]+)['"]\]""", code))
    names.update(re.findall(r"ALL_CRITERIA\s*=\s*\[(.*?)\]", code, flags=re.DOTALL))
    return sorted(name for name in names if len(name) < 120)


def _guess_language(text: str) -> str | None:
    chinese_chars = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    if chinese_chars > 10:
        return "zh"
    if text:
        return "en"
    return None
