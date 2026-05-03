#!/usr/bin/env python3
"""Validate generated task directories before teacher rerun."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent_distill.validators.generated_task import validate_generated_task, validate_generated_tasks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="A generated task directory or a root containing task directories")
    parser.add_argument("--single", action="store_true", help="Treat path as one task directory")
    args = parser.parse_args()

    reports = [validate_generated_task(args.path)] if args.single else validate_generated_tasks(args.path)
    failed = 0
    for report in reports:
        status = "OK" if report.ok else "FAIL"
        print(f"{status} {report.task_dir}")
        if report.errors:
            failed += 1
            for error in report.errors:
                print(f"  error: {error}")
        for warning in report.warnings:
            print(f"  warning: {warning}")
        if report.referenced_paths:
            print(f"  referenced_paths: {len(report.referenced_paths)}")
        print(f"  workspace_files: {report.workspace_file_count}")
        print(f"  workspace_bytes: {report.workspace_total_bytes}")

    print(f"\nValidated {len(reports)} task(s), failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
