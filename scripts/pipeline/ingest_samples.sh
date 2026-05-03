#!/usr/bin/env bash
set -euo pipefail

LIMIT="${LIMIT:-10}"
OUT_DIR="${OUT_DIR:-data/normalized}"
mkdir -p "$OUT_DIR"

uv run python scripts/ingest_dataset.py openclaw_coder \
  --limit "$LIMIT" \
  --output "$OUT_DIR/openclaw_coder.sample.jsonl"

uv run python scripts/ingest_dataset.py atbench_claw \
  --limit "$LIMIT" \
  --output "$OUT_DIR/atbench_claw.sample.jsonl"

uv run python scripts/ingest_dataset.py liveclawbench \
  --limit "$LIMIT" \
  --output "$OUT_DIR/liveclawbench.sample.jsonl"

if [[ -n "${WILDCLAW_REPO_ROOT:-}" ]]; then
  WILDCLAW_OUTPUT_ARGS=()
  if [[ -n "${WILDCLAW_OUTPUT_ROOT:-}" ]]; then
    WILDCLAW_OUTPUT_ARGS=(--output-root "$WILDCLAW_OUTPUT_ROOT")
  fi
  uv run python scripts/ingest_dataset.py wildclawbench \
    --repo-root "$WILDCLAW_REPO_ROOT" \
    "${WILDCLAW_OUTPUT_ARGS[@]}" \
    --limit "$LIMIT" \
    --output "$OUT_DIR/wildclawbench.sample.jsonl"
fi

uv run python scripts/summarize_records.py "$OUT_DIR"/*.sample.jsonl --show-missing
