#!/usr/bin/env python3
"""Clean normalized Record JSONL files with basic conservative rules."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from agent_distill.cleaners.basic import CleanConfig, clean_records
from agent_distill.schemas import read_records_jsonl, write_records_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Input Record JSONL files or glob patterns")
    parser.add_argument("--output", type=Path, default=Path("data/clean/records.jsonl"))
    parser.add_argument("--rejected-output", type=Path, default=Path("data/clean/rejected.jsonl"))
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--require-tool-call", action="store_true")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--max-chars", type=int, default=200_000)
    parser.add_argument("--allow-secrets", action="store_true")
    args = parser.parse_args()

    paths = _expand_paths(args.input)
    if not paths:
        parser.error("No input files matched")

    records = []
    for path in paths:
        records.extend(read_records_jsonl(path))

    result = clean_records(
        records,
        CleanConfig(
            min_score=args.min_score,
            require_tool_call=args.require_tool_call,
            max_steps=args.max_steps,
            max_chars=args.max_chars,
            reject_real_secrets=not args.allow_secrets,
        ),
    )
    write_records_jsonl(result.kept, args.output)
    write_records_jsonl(result.rejected, args.rejected_output)

    print(f"Read: {len(records)}")
    print(f"Kept: {len(result.kept)} -> {args.output}")
    print(f"Rejected: {len(result.rejected)} -> {args.rejected_output}")
    if result.reason_counts:
        print("Rejection reasons:")
        for reason, count in sorted(result.reason_counts.items()):
            print(f"  {reason}: {count}")
    return 0


def _expand_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            paths.extend(Path(match) for match in sorted(matches))
        else:
            paths.append(Path(pattern))
    return [path for path in paths if path.exists()]


if __name__ == "__main__":
    raise SystemExit(main())
