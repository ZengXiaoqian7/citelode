"""Hand-calculated metric oracles and explicit unknown/failure denominators."""

import math
import unittest

from eval.deterministic_metrics import (
    EvaluationError,
    alpha_ndcg_at_k,
    aspect_coverage_at_k,
    conductance,
    paired_comparisons,
    recall_at_k,
    reciprocal_rank,
    summarize,
)


class TestDeterministicMetrics(unittest.TestCase):
    def test_recall_and_rr_use_unique_papers_and_full_gold_denominator(self):
        ranking = ["x", "x", "a", "b"]
        self.assertEqual(recall_at_k(ranking, {"a", "b", "unretrieved"}, 2), 1 / 3)
        self.assertEqual(reciprocal_rank(ranking, {"a", "b"}), 0.5)
        self.assertEqual(reciprocal_rank(["x"], {"a"}), 0)

    def test_zero_gold_is_undefined_and_invalid_cutoffs_are_rejected(self):
        self.assertIsNone(recall_at_k([], set(), 10))
        self.assertIsNone(reciprocal_rank([], set()))
        for k in (0, -1, True):
            with self.subTest(k=k), self.assertRaises(EvaluationError):
                recall_at_k([], {"a"}, k)

    def test_aspect_coverage_has_an_independent_requirement_denominator(self):
        aspects = {"a": {"A"}, "b": {"A"}, "c": {"B"}}
        self.assertEqual(
            aspect_coverage_at_k(
                ["a", "b", "c"], aspects, {"A", "B"}, 2, official_pool=set(aspects)
            ),
            0.5,
        )
        self.assertEqual(
            aspect_coverage_at_k(
                ["a", "b", "c"], aspects, {"A", "B"}, 3, official_pool=set(aspects)
            ),
            1,
        )

    def test_unjudged_and_out_of_pool_are_errors_not_condensed_negatives(self):
        with self.assertRaisesRegex(EvaluationError, "out-of-pool"):
            aspect_coverage_at_k(
                ["outsider", "a"], {"a": {"A"}}, {"A"}, 1, official_pool={"a"}
            )
        with self.assertRaisesRegex(EvaluationError, "explicit aspect"):
            aspect_coverage_at_k(
                ["a"], {"a": {"A"}}, {"A"}, 1, official_pool={"a", "b"}
            )

    def test_alpha_ndcg_matches_novelty_discount_and_greedy_ideal_by_hand(self):
        aspects = {"a": {"A"}, "b": {"A"}, "c": {"B"}}
        result = alpha_ndcg_at_k(
            ["a", "b", "c"], aspects, {"A", "B"}, 3, official_pool=set(aspects)
        )
        numerator = 1 + 0.5 / math.log2(3) + 1 / 2
        denominator = 1 + 1 / math.log2(3) + 0.5 / 2
        self.assertAlmostEqual(result["value"], numerator / denominator)
        self.assertEqual(result["ideal_ids"], ["a", "c", "b"])
        self.assertEqual(result["ideal_method"], "greedy_marginal_gain_then_paper_id")
        # A tied greedy choice can miss the global optimum: do not silently clip.
        overlapping = {"a": {"A", "B"}, "b": {"A", "C"}, "c": {"B", "D"}}
        better = alpha_ndcg_at_k(
            ["b", "c"],
            overlapping,
            {"A", "B", "C", "D"},
            2,
            official_pool=set(overlapping),
        )
        self.assertGreater(better["value"], 1)

    def test_empty_requirements_and_zero_ideal_are_not_fabricated_perfect_scores(self):
        self.assertIsNone(
            aspect_coverage_at_k(["a"], {"a": set()}, set(), 1, official_pool={"a"})
        )
        self.assertIsNone(
            alpha_ndcg_at_k(["a"], {"a": set()}, {"A"}, 1, official_pool={"a"})["value"]
        )
        for alpha in (-1, 1, float("nan"), True):
            with self.subTest(alpha=alpha), self.assertRaises(EvaluationError):
                alpha_ndcg_at_k([], {}, set(), 1, official_pool=set(), alpha=alpha)

    def test_conductance_uses_both_partition_volumes_and_marks_undefined(self):
        ids = {"a", "b", "c", "d"}
        edges = [("a", "b", 1.0), ("b", "c", 2.0), ("c", "d", 1.0)]
        self.assertAlmostEqual(conductance({"a", "b"}, ids, edges), 0.5)
        self.assertIsNone(conductance(ids, ids, edges))
        self.assertIsNone(conductance({"a"}, ids, []))
        self.assertIsNone(conductance({"a", "b"}, ids, [("a", "b", 1.0)]))

    def test_failures_null_metrics_and_paired_exclusions_keep_denominators_visible(
        self,
    ):
        rows = [
            {
                "query_id": "q1",
                "variant": "a",
                "status": "complete",
                "metrics": {"rr": 0.5},
            },
            {
                "query_id": "q1",
                "variant": "b",
                "status": "complete",
                "metrics": {"rr": 1.0},
            },
            {"query_id": "q2", "variant": "a", "status": "failed", "metrics": {}},
            {
                "query_id": "q2",
                "variant": "b",
                "status": "complete",
                "metrics": {"rr": 0.1},
            },
            {
                "query_id": "q3",
                "variant": "a",
                "status": "complete",
                "metrics": {"rr": None},
            },
            {
                "query_id": "q3",
                "variant": "b",
                "status": "complete",
                "metrics": {"rr": None},
            },
        ]
        summary = summarize(rows, ["a", "b"])
        self.assertEqual(summary["a"]["failed_count"], 1)
        self.assertEqual(summary["a"]["metrics"]["rr"]["defined_complete_count"], 1)
        self.assertEqual(summary["a"]["metrics"]["rr"]["total_attempt_count"], 3)
        paired = paired_comparisons(rows, [("a", "b")])[0]["metrics"]["rr"]
        self.assertEqual(paired["mean_delta_right_minus_left"], 0.5)
        self.assertEqual(paired["paired_count"], 1)
        self.assertEqual(
            paired["excluded_queries"],
            {"q2": "missing_or_incomplete_pair", "q3": "undefined_metric"},
        )


if __name__ == "__main__":
    unittest.main()
