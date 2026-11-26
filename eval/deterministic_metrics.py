"""Judgment-side retrieval/diversity metrics, independent of tool implementations."""

from __future__ import annotations

import math
from collections import Counter
from typing import Mapping, Sequence


class EvaluationError(ValueError):
    """Invalid protocol, judgments or a prediction escaping the declared scope."""


def unique_ids(values: Sequence[str]) -> list[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise EvaluationError("Expected an ID sequence")
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise EvaluationError("IDs must be nonempty strings")
    return list(dict.fromkeys(values))


def _cutoff(k: int) -> None:
    if type(k) is not int or k < 1:
        raise EvaluationError("Metric cutoff must be a positive integer")


def recall_at_k(ranking: Sequence[str], relevant: set[str], k: int) -> float | None:
    _cutoff(k)
    ids = unique_ids(ranking)
    return len(set(ids[:k]) & relevant) / len(relevant) if relevant else None


def reciprocal_rank(ranking: Sequence[str], relevant: set[str]) -> float | None:
    ids = unique_ids(ranking)
    if not relevant:
        return None
    return next((1 / i for i, pid in enumerate(ids, 1) if pid in relevant), 0.0)


def aspect_coverage_at_k(
    ranking: Sequence[str],
    aspects: Mapping[str, set[str]],
    required: set[str],
    k: int,
    *,
    official_pool: set[str],
) -> float | None:
    _cutoff(k)
    ids = _validate_pool(ranking, aspects, required, official_pool)
    covered = set().union(*(aspects[pid] & required for pid in ids[:k]))
    return len(covered) / len(required) if required else None


def _validate_pool(ranking, aspects, required, pool):
    ids = unique_ids(ranking)
    if set(ids) - pool:
        raise EvaluationError(
            "Prediction contains out-of-pool IDs; do not filter them away"
        )
    if set(aspects) != pool:
        raise EvaluationError(
            "Every official pool member needs explicit aspect judgments"
        )
    if any(not values <= required for values in aspects.values()):
        raise EvaluationError("Aspect judgments contain undeclared aspects")
    return ids


def alpha_ndcg_at_k(
    ranking: Sequence[str],
    aspects: Mapping[str, set[str]],
    required: set[str],
    k: int,
    *,
    official_pool: set[str],
    alpha: float = 0.5,
) -> dict:
    """Binary alpha-DCG / greedy ideal DCG; the approximation is never clipped.

    The greedy denominator need not be the global optimum. Return it explicitly,
    including its deterministic tie-break, rather than asserting a strict [0,1] bound.
    """
    _cutoff(k)
    if (
        type(alpha) not in (int, float)
        or not math.isfinite(alpha)
        or not 0 <= alpha < 1
    ):
        raise EvaluationError("alpha must be finite and in [0,1)")
    ids = _validate_pool(ranking, aspects, required, official_pool)

    def dcg(sequence):
        seen = Counter()
        total = 0.0
        for rank, pid in enumerate(sequence[:k], 1):
            gain = sum((1 - alpha) ** seen[a] for a in sorted(aspects[pid] & required))
            total += gain / math.log2(rank + 1)
            seen.update(aspects[pid] & required)
        return total

    remaining, seen, ideal = set(official_pool), Counter(), []
    for _ in range(min(k, len(remaining))):
        best = min(
            remaining,
            key=lambda pid: (
                -sum((1 - alpha) ** seen[a] for a in sorted(aspects[pid] & required)),
                pid,
            ),
        )
        ideal.append(best)
        remaining.remove(best)
        seen.update(aspects[best] & required)
    observed, denominator = dcg(ids), dcg(ideal)
    return {
        "value": observed / denominator if denominator > 0 else None,
        "dcg": observed,
        "ideal_dcg": denominator,
        "ideal_method": "greedy_marginal_gain_then_paper_id",
        "ideal_ids": ideal,
        "alpha": alpha,
    }


def summarize(rows: Sequence[dict], expected_variants: Sequence[str]) -> dict:
    """Keep failures/null denominators visible; paired comparisons exclude neither silently."""
    result = {}
    for variant in expected_variants:
        selected = [row for row in rows if row["variant"] == variant]
        keys = sorted({key for row in selected for key in (row.get("metrics") or {})})
        metrics = {}
        for key in keys:
            values = [
                row["metrics"][key]
                for row in selected
                if row["status"] == "complete"
                and row.get("metrics", {}).get(key) is not None
            ]
            metrics[key] = {
                "mean_complete": sum(values) / len(values) if values else None,
                "defined_complete_count": len(values),
                "total_attempt_count": len(selected),
                "undefined_or_incomplete_count": len(selected) - len(values),
            }
        result[variant] = {
            "attempt_count": len(selected),
            "complete_count": sum(row["status"] == "complete" for row in selected),
            "partial_count": sum(row["status"] == "partial" for row in selected),
            "failed_count": sum(row["status"] == "failed" for row in selected),
            "metrics": metrics,
        }
    return result


def paired_comparisons(
    rows: Sequence[dict], pairs: Sequence[tuple[str, str]]
) -> list[dict]:
    result = []
    for left, right in pairs:
        selected = {
            (r["query_id"], r["variant"]): r
            for r in rows
            if r["variant"] in (left, right)
        }
        queries = sorted({query for query, _ in selected})
        keys = sorted(
            {key for row in selected.values() for key in row.get("metrics", {})}
        )
        metrics = {}
        for key in keys:
            deltas, excluded = {}, {}
            for query in queries:
                a, b = selected.get((query, left)), selected.get((query, right))
                if (
                    a is None
                    or b is None
                    or a["status"] != "complete"
                    or b["status"] != "complete"
                ):
                    excluded[query] = "missing_or_incomplete_pair"
                elif a["metrics"].get(key) is None or b["metrics"].get(key) is None:
                    excluded[query] = "undefined_metric"
                else:
                    deltas[query] = b["metrics"][key] - a["metrics"][key]
            metrics[key] = {
                "mean_delta_right_minus_left": (
                    sum(deltas.values()) / len(deltas) if deltas else None
                ),
                "paired_count": len(deltas),
                "per_query_delta": deltas,
                "excluded_queries": excluded,
            }
        result.append(
            {
                "left": left,
                "right": right,
                "query_count": len(queries),
                "metrics": metrics,
            }
        )
    return result


def conductance(
    member_ids: set[str], all_ids: set[str], edges: Sequence[tuple[str, str, float]]
) -> float | None:
    if not member_ids or not member_ids < all_ids:
        return None
    volume, complement, cut = 0.0, 0.0, 0.0
    for source, target, weight in edges:
        if source not in all_ids or target not in all_ids or source == target:
            continue
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
            raise EvaluationError("Conductance needs finite nonnegative weights")
        volume += weight * ((source in member_ids) + (target in member_ids))
        complement += weight * ((source not in member_ids) + (target not in member_ids))
        if (source in member_ids) != (target in member_ids):
            cut += weight
    denominator = min(volume, complement)
    return cut / denominator if denominator > 0 else None


def ndcg_at_k(ranking: Sequence[str], relevant: set[str], k: int) -> float | None:
    """Binary nDCG with an exact ideal denominator."""
    _cutoff(k)
    ids = unique_ids(ranking)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    gain = sum(1 / math.log2(i + 2) for i, pid in enumerate(ids[:k]) if pid in relevant)
    return gain / ideal if ideal else None
