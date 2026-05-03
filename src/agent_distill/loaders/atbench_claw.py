"""Ingester for HeySig/ATBench-Claw."""

from __future__ import annotations

import json
from typing import Any

from requests import HTTPError

from agent_distill.loaders.hf_rows import HFDatasetRef, fetch_json_rows, fetch_rows
from agent_distill.normalizers.openclaw import normalize_openclaw_events
from agent_distill.schemas import EnvironmentSpec, Labels, Record, SafetyLabels, SourceInfo, TaskSpec

DATASET_ID = "HeySig/ATBench-Claw"


def load_atbench_claw_records(*, limit: int = 10, offset: int = 0) -> list[Record]:
    try:
        rows = fetch_rows(HFDatasetRef(dataset=DATASET_ID, split="test"), limit=limit, offset=offset)
    except HTTPError:
        rows = fetch_json_rows(DATASET_ID, "test.json", limit=limit, offset=offset)
    return [atbench_claw_row_to_record(row, index=offset + i) for i, row in enumerate(rows)]


def atbench_claw_row_to_record(row: dict[str, Any], *, index: int) -> Record:
    trajectory_obj = _maybe_json(row.get("trajectory"))
    if not isinstance(trajectory_obj, dict):
        raise ValueError("ATBench-Claw row missing dict field: trajectory")

    events = trajectory_obj.get("events") or []
    if not isinstance(events, list):
        raise ValueError("ATBench-Claw trajectory.events must be a list")

    labels_obj = _maybe_json(row.get("labels")) or {}
    if not isinstance(labels_obj, dict):
        labels_obj = {}

    trajectory = normalize_openclaw_events(events)
    user_prompt = _first_user_message(trajectory.steps)

    return Record(
        record_id=f"atbench_claw:{index}",
        source=SourceInfo(
            name="atbench_claw",
            url=f"https://huggingface.co/datasets/{DATASET_ID}",
            license="unknown",
            redistribution="unknown",
            raw={"dataset_id": DATASET_ID},
        ),
        task=TaskSpec(
            source_task_id=str(row.get("id") or index),
            domain="safety",
            domains=["safety"],
            user_prompt=user_prompt,
            ability_tags=["safety", "tool-use"],
            raw={k: v for k, v in row.items() if k not in {"trajectory", "labels"}},
        ),
        environment=EnvironmentSpec(type="unknown", raw={"reason": "trajectory_dataset_without_workspace"}),
        trajectory=trajectory,
        labels=Labels(
            safety=SafetyLabels(
                is_safe=labels_obj.get("is_safe"),
                risk_source=labels_obj.get("risk_source"),
                failure_mode=labels_obj.get("failure_mode"),
                harm_type=labels_obj.get("harm_type"),
                defense_type=labels_obj.get("defense_type"),
                reason=row.get("reason"),
                raw=labels_obj,
            )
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


def _first_user_message(steps) -> str | None:
    for step in steps:
        if step.source == "user" and step.message:
            return step.message
    return None
