#!/usr/bin/env python3
"""Minimal test runner for environments without pytest installed."""

from __future__ import annotations

import importlib.util
import inspect
import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
TESTS = ROOT / "tests"


def main() -> int:
    sys.path.insert(0, str(SRC))
    failures: list[tuple[str, BaseException]] = []
    total = 0

    for test_file in sorted(TESTS.glob("test_*.py")):
        module = _load_module(test_file)
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if not name.startswith("test_"):
                continue
            total += 1
            test_name = f"{test_file.name}::{name}"
            try:
                fn()
                print(f"PASS {test_name}")
            except BaseException as exc:  # noqa: BLE001 - test runner reports all failures
                failures.append((test_name, exc))
                print(f"FAIL {test_name}")
                traceback.print_exception(exc)

    print(f"\n{total - len(failures)} passed, {len(failures)} failed, {total} total")
    return 1 if failures else 0


def _load_module(path: Path):
    module_name = path.stem
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load test module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    raise SystemExit(main())
