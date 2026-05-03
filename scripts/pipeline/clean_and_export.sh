#!/usr/bin/env bash
set -euo pipefail

INPUT_PATTERN="${INPUT_PATTERN:-data/normalized/*.jsonl}"
CLEAN_OUT="${CLEAN_OUT:-data/clean/records.jsonl}"
REJECTED_OUT="${REJECTED_OUT:-data/clean/rejected.jsonl}"
DISTILL_OUT="${DISTILL_OUT:-data/distill}"
MIN_SCORE_ARGS=()
REQUIRE_TOOL_ARGS=()

if [[ -n "${MIN_SCORE:-}" ]]; then
  MIN_SCORE_ARGS=(--min-score "$MIN_SCORE")
fi
if [[ "${REQUIRE_TOOL_CALL:-0}" == "1" ]]; then
  REQUIRE_TOOL_ARGS=(--require-tool-call)
fi

uv run python scripts/clean_records.py \
  --input "$INPUT_PATTERN" \
  --output "$CLEAN_OUT" \
  --rejected-output "$REJECTED_OUT" \
  "${MIN_SCORE_ARGS[@]}" \
  "${REQUIRE_TOOL_ARGS[@]}"

uv run python scripts/export_distill.py \
  --input "$CLEAN_OUT" \
  --output-dir "$DISTILL_OUT"

uv run python scripts/summarize_records.py "$CLEAN_OUT" --show-missing

