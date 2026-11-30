"""Post-hoc paired task-level statistics for completed E4 pooled adjudication."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence

from eval.run_e4_pool_audit import bootstrap_ci, exact_signflip_p


def _vals(rows: Sequence[Dict[str, Any]], key: str) -> List[float]:
    return [float(r[key]) for r in rows if r.get(key) is not None]


def holm_adjust(pvals: Sequence[Optional[float]]) -> List[Optional[float]]:
    indexed = [(i, p) for i, p in enumerate(pvals) if p is not None]
    m = len(indexed)
    out: List[Optional[float]] = [None] * len(pvals)
    ordered = sorted(indexed, key=lambda x: x[1])
    running = 0.0
    for rank, (idx, p) in enumerate(ordered):
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)
        out[idx] = running
    return out


def analyze(adjudication_dir: Path) -> Dict[str, Any]:
    pool = json.loads((adjudication_dir / "pool_judgments.json").read_text())
    rows = pool["scored"]["runs"]
    tasks = sorted({r["task_id"] for r in rows})
    by = {(r["task_id"], r["arm"]): r for r in rows}
    metrics = {
        "quality": [
            ("strict_precision", "primary strict precision", "higher"),
            ("precision_at_5", "precision@5", "higher"),
            ("misattribution_trap_rate", "trap rate", "lower"),
        ],
        "coverage": [
            ("strict_valid_count", "verified yield", "higher"),
            ("relative_pooled_recall", "relative pooled recall", "higher"),
            ("recommended_count", "recommended count", "descriptive"),
        ],
        "efficiency": [
            ("elapsed_ms", "elapsed ms", "lower"),
            ("api_cost_usd", "API cost USD", "lower"),
            ("api_total_tokens", "API total tokens", "lower"),
            ("tool_call_count", "tool calls", "lower"),
        ],
    }
    result: Dict[str, Any] = {"contrast": "ours_full - bare_agent", "families": {}}
    for family, specs in metrics.items():
        entries = []
        for key, label, direction in specs:
            deltas, bare_vals, ours_vals = [], [], []
            for tid in tasks:
                b, o = by.get((tid, "bare_agent")), by.get((tid, "ours_full"))
                if not b or not o or b.get(key) is None or o.get(key) is None:
                    continue
                bare_vals.append(float(b[key]))
                ours_vals.append(float(o[key]))
                deltas.append(float(o[key]) - float(b[key]))
            entries.append({
                "metric": key,
                "label": label,
                "direction_better": direction,
                "bare_mean": mean(bare_vals) if bare_vals else None,
                "ours_mean": mean(ours_vals) if ours_vals else None,
                "delta_mean": mean(deltas) if deltas else None,
                "ci95": bootstrap_ci(deltas),
                "exact_signflip_p": exact_signflip_p(deltas),
                "n_tasks": len(deltas),
                "task_deltas": dict(zip(tasks, deltas)),
            })
        adjusted = holm_adjust([e["exact_signflip_p"] for e in entries])
        for e, p in zip(entries, adjusted):
            e["holm_p_within_family"] = p
        result["families"][family] = entries

    micro = {}
    for arm in ("bare_agent", "ours_full"):
        arm_rows = [r for r in rows if r["arm"] == arm]
        valid = sum(int(r["strict_valid_count"]) for r in arm_rows)
        rec = sum(int(r["recommended_count"]) for r in arm_rows)
        cost = sum(float(r.get("api_cost_usd") or 0) for r in arm_rows)
        elapsed = sum(float(r.get("elapsed_ms") or 0) for r in arm_rows)
        micro[arm] = {
            "valid": valid,
            "recommended": rec,
            "micro_precision": valid / rec if rec else None,
            "total_cost_usd": cost,
            "cost_per_valid_usd": cost / valid if valid else None,
            "total_elapsed_min": elapsed / 60000,
            "minutes_per_valid": elapsed / 60000 / valid if valid else None,
        }
    result["micro"] = micro
    result["caveats"] = [
        "single repeat per task; inference is task-level only",
        "relative pooled recall is not absolute corpus recall",
        "Codex judgments require human calibration before strong confirmatory claims",
    ]
    return result


def write_outputs(result: Dict[str, Any], adjudication_dir: Path) -> None:
    (adjudication_dir / "e4_joint_statistics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# E4 paired joint statistics", "", "Contrast: `ours_full - bare_agent`; negative efficiency deltas favor ours_full.", ""]
    for family, entries in result["families"].items():
        lines += [f"## {family}", "", "| metric | bare | ours | Δ mean | CI95 | signflip p | Holm p |", "|---|---:|---:|---:|---:|---:|---:|"]
        for e in entries:
            lines.append(f"| {e['label']} | {e['bare_mean']:.4f} | {e['ours_mean']:.4f} | {e['delta_mean']:.4f} | [{e['ci95'][0]:.4f}, {e['ci95'][1]:.4f}] | {e['exact_signflip_p']:.4f} | {e['holm_p_within_family']:.4f} |")
        lines.append("")
    lines += ["## Micro efficiency", "", "| arm | valid/recs | micro precision | cost/valid | minutes/valid |", "|---|---:|---:|---:|---:|"]
    for arm, x in result["micro"].items():
        lines.append(f"| {arm} | {x['valid']}/{x['recommended']} | {x['micro_precision']:.4f} | ${x['cost_per_valid_usd']:.4f} | {x['minutes_per_valid']:.3f} |")
    lines += ["", "Caveats: " + "; ".join(result["caveats"]) + "."]
    (adjudication_dir / "e4_joint_statistics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--adjudication-dir", type=Path, default=Path("outputs/e4_full/adjudication_codex"))
    args = ap.parse_args()
    result = analyze(args.adjudication_dir)
    write_outputs(result, args.adjudication_dir)
    print(json.dumps({"written": str(args.adjudication_dir), "primary": result["families"]["quality"][0]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
