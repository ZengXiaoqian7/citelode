"""Run the E4 product-level comparison: bare native web agent vs full CiteLode plugin."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from eval.run_agentic import evaluate_four_arms, load_tasks_from_file
from src.config import PROJECT_ROOT

DEFAULT_TASKS = Path("eval/e4_naturalistic_tasks.jsonl")
DEFAULT_PROMPT = Path("eval/e4_system_prompt.txt")
E4_ARMS = ["bare_agent", "ours_full"]
PILOT_TASK_ID = "e4_n01_singable_lyrics_melody"


def compact_run_view(report: dict[str, Any]) -> dict[str, Any]:
    """Small operator-facing view of cost, latency, and tool-use per arm/run."""
    runs_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in E4_ARMS}
    for run in report.get("runs", []):
        arm = run.get("arm")
        if arm not in runs_by_arm:
            continue
        runs_by_arm[arm].append(
            {
                "task_id": run.get("task_id"),
                "repeat_index": run.get("repeat_index"),
                "completed": run.get("completed"),
                "elapsed_ms": run.get("elapsed_ms"),
                "api_total_tokens": run.get("api_total_tokens"),
                "api_prompt_tokens": run.get("api_prompt_tokens"),
                "api_completion_tokens": run.get("api_completion_tokens"),
                "api_cost_usd": run.get("api_cost_usd"),
                "cli_num_turns": run.get("turns"),
                "tool_call_count": run.get("tool_call_count"),
                "mcp_tool_call_count": run.get("mcp_tool_call_count"),
                "native_tool_call_count": run.get("native_tool_call_count"),
                "native_tool_counts": run.get("native_tool_counts"),
                "recommended_ids": run.get("recommended_ids"),
                "error_or_failure_reason": run.get("error_or_failure_reason"),
            }
        )
    return {
        "budget_policy": report.get("budget_policy"),
        "max_turns": report.get("max_turns"),
        "timeout_sec": report.get("timeout_sec"),
        "allow_native_web": report.get("allow_native_web"),
        "system_prompt_sha256": report.get("system_prompt_sha256"),
        "summary_path": report.get("summary_path"),
        "arms": {
            arm: {
                "completion_rate": report["arms"].get(arm, {}).get("completion_rate"),
                "avg_elapsed_ms": report["arms"].get(arm, {}).get("avg_elapsed_ms"),
                "avg_api_total_tokens": report["arms"].get(arm, {}).get("avg_api_total_tokens"),
                "avg_api_cost_usd": report["arms"].get(arm, {}).get("avg_api_cost_usd"),
                "avg_tool_calls": report["arms"].get(arm, {}).get("avg_tool_calls"),
                "avg_mcp_tool_calls": report["arms"].get(arm, {}).get("avg_mcp_tool_calls"),
                "avg_native_tool_calls": report["arms"].get(arm, {}).get("avg_native_tool_calls"),
                "native_tool_counts": report["arms"].get(arm, {}).get("native_tool_counts"),
                "runs": runs_by_arm[arm],
            }
            for arm in E4_ARMS
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--system-prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--pilot", action="store_true", help="Run exactly one frozen pilot task.")
    parser.add_argument("--task-id", default=None, help="Optional exact task ID filter.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    tasks = load_tasks_from_file(args.tasks, seed=args.seed)
    task_id = args.task_id or (PILOT_TASK_ID if args.pilot else None)
    if task_id:
        tasks = [task for task in tasks if task.task_id == task_id]
        if not tasks:
            parser.error(f"task_id not found in {args.tasks}: {task_id}")
    elif args.pilot:
        tasks = tasks[:1]
    if not tasks:
        parser.error("no E4 tasks selected")

    label = "pilot" if args.pilot else "full"
    output_dir = args.output_dir or Path(f"outputs/e4_{label}")
    log_dir = args.log_dir or Path(f"logs/e4_{label}")
    cache_path = PROJECT_ROOT / "data" / "cache" / "e4_live.sqlite3"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    environ = dict(os.environ)
    environ["CITELODE_SQLITE_PATH"] = str(cache_path)
    environ["CITELODE_LIVE_CACHE_ISOLATION"] = "per-session"

    report = evaluate_four_arms(
        arms=E4_ARMS,  # type: ignore[arg-type]
        backend_spec="live",
        driver="claude",
        tasks=tasks,
        log_dir=log_dir,
        output_dir=output_dir,
        model=args.model,
        max_turns=0,
        environ=environ,
        system_prompt_text=args.system_prompt.read_text(encoding="utf-8"),
        allow_native_web=True,
        repeats=args.repeats,
        workers=args.workers,
        timeout_sec=0,
        resume=args.resume,
    )
    compact = compact_run_view(report)
    compact_path = output_dir / "operator_summary.json"
    compact_path.write_text(json.dumps(compact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    print(f"\noperator_summary: {compact_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
