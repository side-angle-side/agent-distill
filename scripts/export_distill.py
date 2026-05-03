#!/usr/bin/env python3
"""Export normalized Records into distillation JSONL files."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from agent_distill.exporters.distill import export_distill_records
from agent_distill.schemas import read_records_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Input Record JSONL files or glob patterns")
    parser.add_argument("--output-dir", type=Path, default=Path("data/distill"))
    args = parser.parse_args()

    paths = _expand_paths(args.input)
    if not paths:
        parser.error("No input files matched")

    records = []
    for path in paths:
        records.extend(read_records_jsonl(path))

    counts = export_distill_records(records, args.output_dir)
    print(f"Read {len(records)} records from {len(paths)} files")
    for name, count in counts.items():
        print(f"{name}: {count}")
    print(f"Output directory: {args.output_dir}")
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
