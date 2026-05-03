#!/usr/bin/env python3
"""Summarize quality and reproducibility of normalized Record JSONL files."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from agent_distill.reporting.quality import (
    format_missing_table,
    format_quality_table,
    load_records_from_paths,
    summarize_records,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="JSONL files or glob patterns")
    parser.add_argument("--show-missing", action="store_true", help="Print reproducibility missing-field table")
    args = parser.parse_args()

    paths = _expand_paths(args.paths)
    if not paths:
        parser.error("No input files matched")

    records = load_records_from_paths(paths)
    summaries = summarize_records(records)
    print(format_quality_table(summaries))
    if args.show_missing:
        print()
        print(format_missing_table(summaries))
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
