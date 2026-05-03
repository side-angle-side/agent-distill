#!/usr/bin/env bash
set -euo pipefail

GENERATED_ROOT="${GENERATED_ROOT:?Set GENERATED_ROOT to generated task root}"
TEACHER_RUNS_ROOT="${TEACHER_RUNS_ROOT:-data/teacher_runs_openclaw}"
TEACHER_RECORDS="${TEACHER_RECORDS:-data/normalized/teacher_runs_openclaw.jsonl}"

: "${AGENT_DISTILL_OPENCLAW_BIN:?Set AGENT_DISTILL_OPENCLAW_BIN}"
: "${AGENT_DISTILL_OPENCLAW_STATE_DIR:?Set AGENT_DISTILL_OPENCLAW_STATE_DIR}"
: "${AGENT_DISTILL_WORKSPACE_MOUNT:?Set AGENT_DISTILL_WORKSPACE_MOUNT}"

uv run python scripts/run_teacher.py "$GENERATED_ROOT" \
  --backend openclaw \
  --output-root "$TEACHER_RUNS_ROOT" \
  --openclaw-bin "$AGENT_DISTILL_OPENCLAW_BIN" \
  --openclaw-state-dir "$AGENT_DISTILL_OPENCLAW_STATE_DIR" \
  --workspace-mount "$AGENT_DISTILL_WORKSPACE_MOUNT" \
  --overwrite

uv run python scripts/ingest_teacher_runs.py \
  --generated-tasks-root "$GENERATED_ROOT" \
  --teacher-runs-root "$TEACHER_RUNS_ROOT" \
  --output "$TEACHER_RECORDS"

uv run python scripts/summarize_records.py "$TEACHER_RECORDS" --show-missing
