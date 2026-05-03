#!/usr/bin/env python3
"""Scaffold generated task directories from normalized Record JSONL files."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from agent_distill.generators.scaffold import ScaffoldConfig, scaffold_records
from agent_distill.schemas import read_records_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Input Record JSONL files or glob patterns")
    parser.add_argument("--output-root", type=Path, default=Path("data/generated_tasks"))
    parser.add_argument("--model-provider", default="openrouter")
    parser.add_argument("--model-name", default="teacher")
    parser.add_argument("--network", default="unknown")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    paths = _expand_paths(args.input)
    if not paths:
        parser.error("No input files matched")

    records = []
    for path in paths:
        records.extend(read_records_jsonl(path))

    results = scaffold_records(
        records,
        ScaffoldConfig(
            output_root=args.output_root,
            model_provider=args.model_provider,
            model_name=args.model_name,
            network=args.network,
            overwrite=args.overwrite,
        ),
    )

    ok = sum(1 for result in results if result.ok)
    failed = len(results) - ok
    for result in results:
        status = "OK" if result.ok else "SKIP"
        path = f" -> {result.task_dir}" if result.task_dir else ""
        print(f"{status} {result.record_id}{path}")
        for error in result.errors:
            print(f"  error: {error}")
        for warning in result.warnings:
            print(f"  warning: {warning}")

    print(f"\nScaffolded {ok}, skipped {failed}, total {len(results)}")
    return 1 if failed else 0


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
