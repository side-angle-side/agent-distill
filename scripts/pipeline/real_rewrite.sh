#!/usr/bin/env bash
set -euo pipefail

INPUT="${INPUT:?Set INPUT to one or more normalized JSONL files or a glob}"
GENERATED_ROOT="${GENERATED_ROOT:-data/generated_tasks_rewrite_real}"
LIMIT_ARGS=()

if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_ARGS=(--limit "$LIMIT")
fi

: "${REWRITE_BASE_URL:?Set REWRITE_BASE_URL}"
: "${REWRITE_API_KEY:?Set REWRITE_API_KEY}"
: "${REWRITE_MODEL:?Set REWRITE_MODEL}"

uv run python scripts/rewrite_tasks.py \
  --input "$INPUT" \
  --output-root "$GENERATED_ROOT" \
  --client openai \
  "${LIMIT_ARGS[@]}" \
  --overwrite

uv run python scripts/validate_generated_tasks.py "$GENERATED_ROOT"

