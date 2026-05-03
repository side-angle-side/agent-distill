"""Ingester for Mosi-AI/LiveClawbench-trajectories."""

from __future__ import annotations

import json
from typing import Any

from agent_distill.loaders.hf_rows import HFDatasetRef, fetch_rows
from agent_distill.normalizers.atif import normalize_atif_trajectory
from agent_distill.schemas import EnvironmentSpec, Record, SourceInfo, TaskSpec, Usage

DATASET_ID = "Mosi-AI/LiveClawbench-trajectories"


def load_liveclawbench_records(*, limit: int = 10, offset: int = 0) -> list[Record]:
    rows = fetch_rows(HFDatasetRef(dataset=DATASET_ID, split="v0.1.0"), limit=limit, offset=offset)
    return [liveclawbench_row_to_record(row, index=offset + i) for i, row in enumerate(rows)]


def liveclawbench_row_to_record(row: dict[str, Any], *, index: int) -> Record:
    trajectory_obj = _maybe_json(row.get("trajectory"))
    if not isinstance(trajectory_obj, dict):
        raise ValueError("LiveClawBench row missing dict field: trajectory")

    trajectory = normalize_atif_trajectory(trajectory_obj)
    final_metrics = trajectory_obj.get("final_metrics") or {}

    domains = row.get("domains_multi") or []
    if isinstance(domains, str):
        domains = [domains]

    return Record(
        record_id=f"liveclawbench:{row.get('sample_id') or index}",
        source=SourceInfo(
            name="liveclawbench",
            url=f"https://huggingface.co/datasets/{DATASET_ID}",
            license="unknown",
            redistribution="unknown",
            raw={"dataset_id": DATASET_ID},
        ),
        task=TaskSpec(
            source_task_id=str(row.get("case_id") or index),
            name=row.get("case_name"),
            domain=row.get("domain"),
            domains=domains,
            difficulty=row.get("difficulty"),
            ability_tags=[row.get("ability_category")] if row.get("ability_category") else [],
            complexity_factors=_as_list(row.get("complexity_factor")),
            user_prompt=_first_user_message(trajectory.steps),
            raw={k: v for k, v in row.items() if k != "trajectory"},
        ),
        environment=EnvironmentSpec(type="unknown", raw={"reason": "trajectory_dataset_needs_matching_task_environment"}),
        trajectory=trajectory,
        usage=Usage(
            prompt_tokens=final_metrics.get("total_prompt_tokens"),
            completion_tokens=final_metrics.get("total_completion_tokens"),
            cached_tokens=final_metrics.get("total_cached_tokens"),
            total_tokens=_sum_tokens(final_metrics),
            steps=final_metrics.get("total_steps"),
            raw=final_metrics,
        ),
        raw=row,
    )


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _first_user_message(steps) -> str | None:
    for step in steps:
        if step.source == "user" and step.message:
            return step.message
    return None


def _sum_tokens(metrics: dict[str, Any]) -> int | None:
    values = [
        metrics.get("total_prompt_tokens"),
        metrics.get("total_completion_tokens"),
        metrics.get("total_cached_tokens"),
    ]
    ints = [value for value in values if isinstance(value, int)]
    return sum(ints) if ints else None
