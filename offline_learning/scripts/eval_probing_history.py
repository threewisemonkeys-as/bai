#!/usr/bin/env python3
"""Prepare/run native FD-1 with history-aware perception inputs and targets."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probing_common import read_json  # noqa: E402
from probing_eval import OpenRouterClient, execute, prepared_protocol, score_jobs  # noqa: E402
from probing_history import prepare_history  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("analysis/probing/manifest_head.json.gz"))
    parser.add_argument("--reference", type=Path, default=Path("analysis/probing/final_selected"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="use already prepared jobs and model settings")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--max-calls", type=int, default=750)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("this output directory already has a running evaluator")
        if args.resume:
            prepared, protocol = prepared_protocol(args.out)
            model = protocol["config"]["model"]
        else:
            model = {"id": "openai/gpt-oss-20b", "provider": "groq", "reasoning": {"effort": "low"},
                     "temperature": 0.0, "max_output_tokens": 8192, "timeout_s": 120}
            prepared = prepare_history(read_json(args.manifest), args.reference, args.out, model)
        print(json.dumps(prepared, indent=2), flush=True)
        if args.execute:
            async def run():
                client = OpenRouterClient(model)
                try:
                    return await execute(args.out, client, concurrency=args.concurrency,
                        attempts=args.attempts, max_calls=args.max_calls, retry_errors=args.retry_errors)
                finally:
                    await client.close()
            print("Execution:", json.dumps(asyncio.run(run())), flush=True)
        print("Coverage:", json.dumps(score_jobs(args.out)), flush=True)


if __name__ == "__main__":
    main()
