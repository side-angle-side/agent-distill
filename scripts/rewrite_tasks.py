#!/usr/bin/env python3
"""Rewrite normalized Records into generated task directories."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from agent_distill.rewriters.client import MockRewriteClient, OpenAICompatibleRewriteClient
from agent_distill.rewriters.prompts import build_rewrite_prompt
from agent_distill.rewriters.spec import materialize_rewrite_spec, rewrite_spec_from_json
from agent_distill.schemas import read_records_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Input Record JSONL files or glob patterns")
    parser.add_argument("--output-root", type=Path, default=Path("data/generated_tasks_rewrite"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--client", choices=["mock", "openai"], default="mock")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL; overrides REWRITE_BASE_URL")
    parser.add_argument("--api-key", default=None, help="API key; overrides REWRITE_API_KEY")
    parser.add_argument("--model", default=None, help="Rewrite model; overrides REWRITE_MODEL")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--max-retries", type=int, default=None)
    parser.add_argument("--no-response-format-json", action="store_true")
    parser.add_argument("--failure-dir", type=Path, default=Path("data/rewrite_failures"))
    args = parser.parse_args()

    records = []
    for path in _expand_paths(args.input):
        records.extend(read_records_jsonl(path))
    if args.limit is not None:
        records = records[: args.limit]

    if args.client == "mock":
        client = MockRewriteClient()
    else:
        client = _openai_client_from_args(args)

    ok = 0
    failed = 0
    for record in records:
        try:
            prompt = build_rewrite_prompt(record)
            response = client.rewrite(record, prompt)
            spec = rewrite_spec_from_json(response)
            report = materialize_rewrite_spec(spec, args.output_root, source_record=record, overwrite=args.overwrite)
        except Exception as exc:
            failed += 1
            print(f"FAIL {record.record_id}")
            print(f"  error: rewrite_failed:{exc}")
            _write_failure(args.failure_dir, record.record_id, locals().get("prompt"), locals().get("response"), str(exc))
            continue

        if report.ok:
            ok += 1
            print(f"OK {record.record_id} -> {report.task_dir}")
        else:
            failed += 1
            print(f"FAIL {record.record_id} -> {report.task_dir}")
            for error in report.errors:
                print(f"  error: {error}")
            for warning in report.warnings:
                print(f"  warning: {warning}")

    print(f"\nRewritten {ok}, failed {failed}, total {len(records)}")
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


def _openai_client_from_args(args) -> OpenAICompatibleRewriteClient:
    if args.base_url or args.api_key or args.model:
        import os

        base_url = args.base_url or os.environ.get("REWRITE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        api_key = args.api_key or os.environ.get("REWRITE_API_KEY") or os.environ.get("OPENAI_API_KEY")
        model = args.model or os.environ.get("REWRITE_MODEL")
        if not base_url or not api_key or not model:
            raise ValueError("--base-url/--api-key/--model or REWRITE_* env vars are required")
        return OpenAICompatibleRewriteClient(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            model=model,
            temperature=args.temperature if args.temperature is not None else 0.2,
            timeout=args.timeout if args.timeout is not None else 120,
            max_retries=args.max_retries if args.max_retries is not None else 3,
            response_format_json=not args.no_response_format_json,
        )

    client = OpenAICompatibleRewriteClient.from_env()
    if args.temperature is not None:
        client.temperature = args.temperature
    if args.timeout is not None:
        client.timeout = args.timeout
    if args.max_retries is not None:
        client.max_retries = args.max_retries
    if args.no_response_format_json:
        client.response_format_json = False
    return client


def _write_failure(failure_dir: Path, record_id: str, prompt: str | None, response: str | None, error: str) -> None:
    failure_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in record_id)[:160]
    path = failure_dir / f"{safe}.json"
    path.write_text(
        json.dumps(
            {
                "record_id": record_id,
                "prompt": prompt,
                "response": response,
                "error": error,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
