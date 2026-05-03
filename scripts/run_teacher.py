#!/usr/bin/env python3
"""Run teacher backend on generated task directories."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent_distill.runners.teacher import TeacherRunConfig, run_generated_task


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Generated task directory or root containing task directories")
    parser.add_argument("--single", action="store_true", help="Treat path as one task directory")
    parser.add_argument("--backend", choices=["mock", "openclaw"], default="mock")
    parser.add_argument("--output-root", type=Path, default=Path("data/teacher_runs"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--run-id", default=None, help="Explicit run id; only valid with --single")
    parser.add_argument("--openclaw-bin", default=None, help="OpenClaw executable path for --backend openclaw")
    parser.add_argument("--openclaw-state-dir", type=Path, default=None, help="Isolated OpenClaw state directory")
    parser.add_argument("--openclaw-profile", default=None, help="OpenClaw profile name")
    parser.add_argument("--workspace-mount", type=Path, default=None, help="Filesystem path mounted/symlinked to runtime workspace")
    parser.add_argument("--thinking", default=None, help="OpenClaw thinking level")
    args = parser.parse_args()

    task_dirs = [args.path] if args.single else sorted(path for path in args.path.iterdir() if path.is_dir())
    if args.run_id and len(task_dirs) != 1:
        parser.error("--run-id requires --single or exactly one task")

    failed = 0
    for task_dir in task_dirs:
        result = run_generated_task(
            task_dir,
            TeacherRunConfig(
                output_root=args.output_root,
                backend=args.backend,
                overwrite=args.overwrite,
                run_id=args.run_id,
                openclaw_bin=args.openclaw_bin,
                openclaw_state_dir=args.openclaw_state_dir,
                openclaw_profile=args.openclaw_profile,
                workspace_mount=args.workspace_mount,
                thinking=args.thinking,
            ),
        )
        status = "OK" if result.ok else "FAIL"
        print(f"{status} {task_dir}")
        if result.run_dir:
            print(f"  run_dir: {result.run_dir}")
        if result.score is not None:
            print(f"  score: {result.score}")
        if result.error:
            print(f"  error: {result.error}")
        if not result.ok:
            failed += 1

    print(f"\nRan {len(task_dirs)} task(s), failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
