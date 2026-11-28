"""Measure ONLY q4/q5 expansion on an empty temporary SQLite; never reuse hot responses."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from eval.acquisition import HTTPBudget
from src.algorithms.coupling_ppr import CouplingOptions, expand_by_coupling
from src.backends.live_backend import LiveBackend

COLD_TASKS = {
    "q4": ["oa:W3042441546", "oa:W4226052359", "oa:W2967227187"],
    "q5": ["oa:W4402670531", "oa:W4404783000", "oa:W4389520670"],
}


def estimate_requests(cache):
    rows = []
    for task, seeds in COLD_TASKS.items():
        papers = [cache.paper(s) for s in seeds]
        if any(p is None for p in papers):
            rows.append({"task": task, "known": False, "missing_seed_metadata": True})
            continue
        refs = sorted({r for p in papers for r in p["references"]})
        foundations = [r for r in refs if (cache.paper(r) or {}).get("cited_by_count", 0) <= 10000]
        # Requires each seed to resolve, seed references, one seed-citer query, <=10 foundations.
        mandatory = len(seeds) + math.ceil(len(refs) / 100) + 1 + min(10, len(foundations))
        rows.append(
            {
                "task": task,
                "seeds": seeds,
                "known": True,
                "seed_reference_count": len(refs),
                "planned_initial_and_foundation_attempts": mandatory,
                "conditional_shared_degree_batches": "ceil(new shared reference IDs /100), unknown before responses",
                "qualification": "full-acquisition plan; actual production 45s cutoff may stop early; not a latency prediction",
            }
        )
    return rows


def run_task(task, *, http_limit, api_key=None, transport=None, clock=time.perf_counter):
    budget = HTTPBudget(http_limit, transport=transport)
    options = CouplingOptions()
    with tempfile.TemporaryDirectory(prefix="citelode_cold_") as directory:
        path = Path(directory) / "empty.sqlite3"
        assert not path.exists()
        started = clock()
        backend = LiveBackend(
            path, api_key=api_key, max_retries=0, transport=budget, slot=lambda _url: nullcontext()
        )
        try:
            result = expand_by_coupling(backend, COLD_TASKS[task], limit=8, options=options)
            record = {
                "status": "partial" if result.truncated else "complete",
                "candidates": [asdict(i) for i in result.items],
                "truncated": result.truncated,
                "notes": result.truncation_notes,
            }
        except Exception as exc:
            record = {"status": "failed", "error": type(exc).__name__, "candidates": []}
        finally:
            backend.close()
        elapsed = clock() - started
    return {
        "task": task,
        "cache_policy": "empty_temporary_sqlite",
        "measured_operation": "expand_by_coupling_only",
        "elapsed_seconds": elapsed,
        "http_attempts": budget.attempts,
        "http_log": budget.records,
        "options": asdict(options),
        **record,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=COLD_TASKS, default=list(COLD_TASKS))
    p.add_argument("--http-limit", type=int, default=0)
    p.add_argument("--output", type=Path)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    if not args.execute or args.http_limit < 1:
        p.error("network execution requires --execute and a positive --http-limit")
    import os

    # One budget for both tasks; failures consume the same global allowance.
    records = []
    remaining = args.http_limit
    for task in args.tasks:
        result = run_task(task, http_limit=remaining, api_key=os.environ.get("OPENALEX_API_KEY"))
        records.append(result)
        remaining -= result["http_attempts"]
    text = json.dumps(records, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
