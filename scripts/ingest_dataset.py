#!/usr/bin/env python3
"""Ingest a supported real dataset into canonical Record JSONL."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent_distill.loaders.atbench_claw import load_atbench_claw_records
from agent_distill.loaders.liveclawbench import load_liveclawbench_records
from agent_distill.loaders.openclaw_coder import load_openclaw_coder_records
from agent_distill.loaders.wildclawbench import load_wildclawbench_records
from agent_distill.schemas import validate_record, write_records_jsonl


LOADERS = {
    "openclaw_coder": load_openclaw_coder_records,
    "atbench_claw": load_atbench_claw_records,
    "liveclawbench": load_liveclawbench_records,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted([*LOADERS, "wildclawbench"]))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--repo-root", type=Path, default=None, help="Local benchmark repo root for local ingesters")
    parser.add_argument("--output-root", type=Path, default=None, help="Optional benchmark run output root")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path. Defaults to data/normalized/<dataset>.jsonl",
    )
    args = parser.parse_args()

    if args.dataset == "wildclawbench":
        if args.offset:
            parser.error("--offset is not supported for wildclawbench")
        if args.repo_root is None:
            parser.error("wildclawbench requires --repo-root")
        records = load_wildclawbench_records(
            args.repo_root,
            output_root=args.output_root,
            limit=args.limit,
        )
    else:
        records = LOADERS[args.dataset](limit=args.limit, offset=args.offset)
    errors = [(record.record_id, validate_record(record)) for record in records]
    errors = [(rid, err) for rid, err in errors if err]
    if errors:
        for rid, err in errors:
            print(f"VALIDATION ERROR {rid}: {err}")
        return 1

    output = args.output or Path("data/normalized") / f"{args.dataset}.jsonl"
    write_records_jsonl(records, output)
    print(f"Wrote {len(records)} records to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
