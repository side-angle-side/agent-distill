#!/usr/bin/env bash
set -euo pipefail

INPUT="${INPUT:-data/normalized/demo_scaffold.sample.jsonl}"
GENERATED_ROOT="${GENERATED_ROOT:-data/generated_tasks_rewrite_demo}"
TEACHER_RUNS_ROOT="${TEACHER_RUNS_ROOT:-data/teacher_runs_demo}"
TEACHER_RECORDS="${TEACHER_RECORDS:-data/normalized/teacher_runs_demo.jsonl}"
CLEAN_OUT="${CLEAN_OUT:-data/clean/teacher_runs_demo.records.jsonl}"
REJECTED_OUT="${REJECTED_OUT:-data/clean/teacher_runs_demo.rejected.jsonl}"
DISTILL_OUT="${DISTILL_OUT:-data/distill_teacher_runs_demo}"

uv run python scripts/rewrite_tasks.py \
  --input "$INPUT" \
  --output-root "$GENERATED_ROOT" \
  --client mock \
  --overwrite

uv run python scripts/validate_generated_tasks.py "$GENERATED_ROOT"

uv run python scripts/run_teacher.py "$GENERATED_ROOT" \
  --backend mock \
  --output-root "$TEACHER_RUNS_ROOT" \
  --overwrite

uv run python scripts/ingest_teacher_runs.py \
  --generated-tasks-root "$GENERATED_ROOT" \
  --teacher-runs-root "$TEACHER_RUNS_ROOT" \
  --output "$TEACHER_RECORDS"

uv run python scripts/clean_records.py \
  --input "$TEACHER_RECORDS" \
  --output "$CLEAN_OUT" \
  --rejected-output "$REJECTED_OUT"

uv run python scripts/export_distill.py \
  --input "$CLEAN_OUT" \
  --output-dir "$DISTILL_OUT"

uv run python scripts/summarize_records.py "$TEACHER_RECORDS" --show-missing

