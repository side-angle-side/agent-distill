# Repository Guidelines

## Project Structure & Module Organization

This repository builds an OpenClaw trajectory distillation pipeline.

- `src/agent_distill/`: reusable Python package code.
  - `schemas.py`: canonical `Record` schema and JSONL helpers.
  - `loaders/`: dataset ingesters for OpenClaw Coder, ATBench-Claw, LiveClawBench, and WildClawBench.
  - `normalizers/`: source trajectory format converters.
  - `exporters/`: SFT/tool/step-action export logic.
  - `cleaners/`, `validators/`, `reporting/`: filtering, validation, and reports.
- `scripts/`: thin CLI entry points.
- `tests/`: pytest tests, named `test_*.py`.
- `data/`: generated local artifacts. Treat outputs here as reproducible working data, not source code.
- `docs/`: design notes and implementation plans.

## Build, Test, and Development Commands

Use `uv` for the Python environment.

```bash
uv sync --dev
```

Install project and development dependencies.

```bash
uv run pytest -q
```

Run the full test suite.

```bash
uv run python scripts/ingest_dataset.py openclaw_coder --limit 10
uv run python scripts/summarize_records.py 'data/normalized/*.jsonl' --show-missing
uv run python scripts/clean_records.py --input 'data/normalized/*.jsonl'
uv run python scripts/export_distill.py --input data/clean/records.jsonl
```

Run ingestion, quality reporting, cleaning, and distillation export.

## Coding Style & Naming Conventions

Use Python 3.12+ syntax and 4-space indentation. Keep scripts small; put reusable logic under `src/agent_distill/`. Prefer dataclasses and explicit type hints for schema objects. Use snake_case for modules, functions, variables, and JSONL output names. Preserve raw source fields under `raw` when normalizing dataset records.

## Testing Guidelines

Tests use `pytest`. Add tests for every loader, normalizer, cleaner, validator, and exporter change. Prefer small fixtures and deterministic local tests. Live dataset tests must remain opt-in:

```bash
RUN_LIVE_DATASET_TESTS=1 uv run pytest -q tests/test_real_dataset_loaders.py
```

Do not require network access in the default test suite.

## Commit & Pull Request Guidelines

This workspace has no established Git history, so use concise imperative commit messages, for example `Add WildClawBench loader` or `Implement distill exporter`. Pull requests should include a short summary, affected modules, test results, and any generated data files intentionally added or refreshed.

## Security & Data Handling

Do not commit real API keys, tokens, private keys, or user data. Cleaner rules scan for obvious secrets, but contributors must still review generated `data/` outputs before sharing. For reproducible OpenClaw tasks, keep `task.md`, `workspace/`, `grader.py`, `metadata.json`, and `run_config.json` together.
