#!/usr/bin/env python3
"""Ingest teacher run outputs back into normalized Record JSONL."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent_distill.loaders.teacher_runs import load_teacher_run_records
from agent_distill.schemas import validate_record, write_records_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-tasks-root", type=Path, required=True)
    parser.add_argument("--teacher-runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/normalized/teacher_runs.jsonl"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    records = load_teacher_run_records(
        args.generated_tasks_root,
        args.teacher_runs_root,
        limit=args.limit,
    )
    errors = [(record.record_id, validate_record(record)) for record in records]
    errors = [(rid, err) for rid, err in errors if err]
    if errors:
        for rid, err in errors:
            print(f"VALIDATION ERROR {rid}: {err}")
        return 1

    write_records_jsonl(records, args.output)
    print(f"Wrote {len(records)} records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
