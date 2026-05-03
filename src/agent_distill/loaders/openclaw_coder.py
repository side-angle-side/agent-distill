"""Ingester for bellfire/openclaw-coder-dataset."""

from __future__ import annotations

from typing import Any

from requests import HTTPError

from agent_distill.loaders.hf_rows import HFDatasetRef, fetch_jsonl_rows, fetch_rows
from agent_distill.normalizers.chatml import normalize_chatml_messages
from agent_distill.schemas import EnvironmentSpec, Record, SourceInfo, TaskSpec

DATASET_ID = "bellfire/openclaw-coder-dataset"


def load_openclaw_coder_records(*, limit: int = 10, offset: int = 0) -> list[Record]:
    try:
        rows = fetch_rows(HFDatasetRef(dataset=DATASET_ID, split="train"), limit=limit, offset=offset)
    except HTTPError:
        rows = fetch_jsonl_rows(DATASET_ID, "data/train.jsonl", limit=limit, offset=offset)
    return [openclaw_coder_row_to_record(row, index=offset + i) for i, row in enumerate(rows)]


def openclaw_coder_row_to_record(row: dict[str, Any], *, index: int) -> Record:
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise ValueError("OpenClaw Coder row missing list field: messages")

    system_prompt = _first_message_content(messages, "system")
    user_prompt = _first_message_content(messages, "user")
    trajectory = normalize_chatml_messages(messages)

    return Record(
        record_id=f"openclaw_coder:{index}",
        source=SourceInfo(
            name="openclaw_coder",
            url=f"https://huggingface.co/datasets/{DATASET_ID}",
            license="unknown",
            redistribution="unknown",
            raw={"dataset_id": DATASET_ID},
        ),
        task=TaskSpec(
            source_task_id=str(index),
            name=row.get("name") or row.get("id"),
            domain=row.get("domain"),
            language=row.get("language"),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            raw={k: v for k, v in row.items() if k != "messages"},
        ),
        environment=EnvironmentSpec(type="none", raw={"reason": "sft_dataset_without_reproducible_workspace"}),
        trajectory=trajectory,
        raw=row,
    )


def _first_message_content(messages: list[dict[str, Any]], role: str) -> str | None:
    for message in messages:
        if message.get("role") == role:
            content = message.get("content")
            return content if isinstance(content, str) else str(content)
    return None
