"""Small Hugging Face dataset-server client.

This keeps the first ingestion stage lightweight. It avoids requiring
``datasets``/``pyarrow`` for smoke tests while still reading real dataset rows.
For full-scale ingestion we can add a local parquet/datasets backend later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


DATASET_SERVER = "https://datasets-server.huggingface.co"
HF_RAW = "https://huggingface.co/datasets"


@dataclass(frozen=True)
class HFDatasetRef:
    dataset: str
    config: str = "default"
    split: str = "train"


def fetch_rows(ref: HFDatasetRef, *, limit: int = 10, offset: int = 0, timeout: int = 60) -> list[dict[str, Any]]:
    """Fetch rows from Hugging Face dataset server.

    Returns the raw row objects from the server response. The API supports
    parquet-backed datasets without local pyarrow.
    """

    if limit <= 0:
        return []

    response = requests.get(
        f"{DATASET_SERVER}/rows",
        params={
            "dataset": ref.dataset,
            "config": ref.config,
            "split": ref.split,
            "offset": offset,
            "length": limit,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if "rows" not in payload:
        raise ValueError(f"Unexpected Hugging Face rows response keys: {sorted(payload)}")
    return [item["row"] for item in payload["rows"]]


def fetch_jsonl_rows(
    dataset: str,
    filename: str,
    *,
    limit: int = 10,
    offset: int = 0,
    revision: str = "main",
    timeout: int = 60,
) -> list[dict[str, Any]]:
    """Fetch the first rows from a JSONL file in a Hugging Face dataset repo."""

    if limit <= 0:
        return []

    url = f"{HF_RAW}/{dataset}/resolve/{revision}/{filename}"
    response = requests.get(url, stream=True, timeout=timeout)
    response.raise_for_status()

    rows: list[dict[str, Any]] = []
    for line_index, raw_line in enumerate(response.iter_lines(decode_unicode=True)):
        if line_index < offset:
            continue
        if not raw_line:
            continue
        rows.append(requests.models.complexjson.loads(raw_line))
        if len(rows) >= limit:
            break
    return rows


def fetch_json_rows(
    dataset: str,
    filename: str,
    *,
    limit: int = 10,
    offset: int = 0,
    revision: str = "main",
    timeout: int = 60,
) -> list[dict[str, Any]]:
    """Fetch rows from a JSON file in a Hugging Face dataset repo."""

    if limit <= 0:
        return []

    url = f"{HF_RAW}/{dataset}/resolve/{revision}/{filename}"
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, list):
        return payload[offset : offset + limit]
    if isinstance(payload, dict):
        for key in ("data", "rows", "records"):
            if isinstance(payload.get(key), list):
                return payload[key][offset : offset + limit]
    raise ValueError(f"Unsupported JSON dataset file shape: {filename}")


def list_configs_and_splits(dataset: str, *, timeout: int = 60) -> dict[str, Any]:
    response = requests.get(
        f"{DATASET_SERVER}/splits",
        params={"dataset": dataset},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()
