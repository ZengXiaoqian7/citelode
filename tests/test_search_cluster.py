"""
Unit Tests for Tool 1 (`src/algorithms/search_cluster.py`).
"""

from __future__ import annotations

import unittest

from src.algorithms.search_cluster import (
    generate_lsh_candidate_pairs,
    has_conflicting_version_or_part,
    is_verified_duplicate,
    search_and_cluster,
)
from src.backends.fixture_backend import FixtureBackend
from src.contracts import ID_NAMESPACE_PRIORITY, PaperNode


class TestSearchAndCluster(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = FixtureBackend(default_citing_cap=6)

    def test_lsh_merges_cross_namespace_h2o_and_persists_alias(self) -> None:
        """Scenario 1: LSH proposes H2O oa/arxiv pair, exact check approves, keeps oa: ID, registers alias."""
        out = search_and_cluster(
            self.backend,
            queries=[
                "H2O Heavy-Hitter Oracle KV cache eviction",
                "LSH sparse attention KV cache generation",
                "2-bit KV cache quantization",
            ],
            top_n_per_cluster=5,
        )

        # Canonical oa:W_H2O_CONF retained; arxiv:2306.14048 absorbed into aliases (never a synthetic ID)
        self.assertIn(("oa:W_H2O_CONF", "arxiv:2306.14048"), out.dedup_merges)
        all_returned_ids = {rp.node.paper_id for c in out.clusters for rp in c.members} | {
            rp.node.paper_id for rp in out.direct_hits
        }
        self.assertIn("oa:W_H2O_CONF", all_returned_ids)
        self.assertNotIn("arxiv:2306.14048", all_returned_ids)
        for pid in all_returned_ids:
            self.assertTrue(any(pid.startswith(prefix) for prefix in ID_NAMESPACE_PRIORITY))

        # Merged node combines code_urls and paper_url from arXiv version
        h2o_rp = next(rp for rp in out.direct_hits if rp.node.paper_id == "oa:W_H2O_CONF")
        self.assertIn("arxiv:2306.14048", h2o_rp.node.aliases)
        self.assertIn("https://github.com/FMInference/H2O", h2o_rp.node.code_urls)
        self.assertEqual(h2o_rp.node.paper_url, "https://arxiv.org/abs/2306.14048")

        # Downstream backend resolution recognizes both bare and prefixed arXiv alias
        resolved = self.backend.resolve_papers(["2306.14048", "arxiv:2306.14048"])
        self.assertEqual(resolved["2306.14048"].paper_id, "oa:W_H2O_CONF")
        self.assertEqual(resolved["arxiv:2306.14048"].paper_id, "oa:W_H2O_CONF")

    def test_anti_false_merge_guards_part_roman_version_and_authors(self) -> None:
        """Scenario 2 & Workshop Series: Part I/II, v1/v2, Study #1..#6, and disjoint-author surveys never merge."""
        out = search_and_cluster(
            self.backend,
            queries=[
                "Comprehensive Survey Part KV Cache Compression",
                "FlashKV Sparse Attention Kernel Long Contexts",
                "Adaptive Layer-Wise Heavy-Hitter Budget Allocation Study",
            ],
            top_n_per_cluster=4,
        )

        all_ids = {rp.node.paper_id for c in out.clusters for rp in c.members} | {
            rp.node.paper_id for rp in out.direct_hits
        }
        # LSH must have checked near-duplicate pairs as candidates; ONLY the true H2O pair merges,
        # while Part I/II, v1/v2, and Study #1..#6 remain strictly separate!
        self.assertGreater(out.lsh_candidate_pairs_checked, 3)
        self.assertEqual(out.dedup_merges, [("oa:W_H2O_CONF", "arxiv:2306.14048")])
        self.assertIn("oa:W_SURVEY_P1", all_ids)
        self.assertIn("oa:W_SURVEY_P2", all_ids)
        self.assertIn("oa:W_FLASH_V1", all_ids)
        self.assertIn("oa:W_FLASH_V2", all_ids)
        for idx in range(1, 7):
            self.assertIn(f"oa:W_FOLLOWUP_{idx}", all_ids)

        # Explicit unit checks on Llama 2 vs Llama 3 and disjoint-author surveys
        self.assertTrue(
            has_conflicting_version_or_part(
                "Llama 2: Open Foundation and Fine-Tuned Chat Models",
                "Llama 3: Open Foundation and Fine-Tuned Chat Models",
            )
        )
        survey_alice = PaperNode(
            paper_id="oa:W_S_ALICE",
            title="A Survey of Efficient Large Language Model Inference",
            authors=["Alice Wang", "Bob Li"],
            year=2024,
        )
        survey_charlie = PaperNode(
            paper_id="arxiv:2405.99999",
            title="A Survey on Efficient Large Language Model Inference",
            authors=["Charlie Zhao", "Diana Sun"],
            year=2024,
        )
        cand = generate_lsh_candidate_pairs([survey_alice, survey_charlie])
        self.assertIn((0, 1), cand)
        self.assertFalse(is_verified_duplicate(survey_alice, survey_charlie))

    def test_deterministic_louvain_conductance_noise_stripping_and_directory_cap(self) -> None:
        """Hybrid clustering separates lineages deterministically, strips mega-hub noise, and caps directory."""
        queries = [
            "KV cache heavy hitter eviction streaming",
            "LSH hashing sparse attention KV cache",
            "KV cache 2-bit quantization per-channel",
            "attention Adam",  # Deliberately pulls in W_NOISE_VIT and W_NOISE_PROTEIN
        ]
        out1 = search_and_cluster(self.backend, queries=queries, top_n_per_cluster=3)
        out2 = search_and_cluster(FixtureBackend(default_citing_cap=6), queries=queries, top_n_per_cluster=3)

        # Fixed-seed Louvain produces identical cluster assignments across fresh runs
        sig1 = [[rp.node.paper_id for rp in c.members] for c in out1.clusters]
        sig2 = [[rp.node.paper_id for rp in c.members] for c in out2.clusters]
        self.assertEqual(sig1, sig2)
        self.assertGreaterEqual(len(out1.clusters), 2)

        # Off-topic medical/protein papers sharing ONLY Attention+Adam stay out of every cluster,
        # but are never discarded: they are listed (with titles) as unclustered candidates.
        clustered_ids = {rp.node.paper_id for c in out1.clusters for rp in c.members}
        unclustered_ids = {rp.node.paper_id for rp in out1.unclustered}
        self.assertEqual(out1.stripped_noise, [])
        for noise_id in ("oa:W_NOISE_VIT", "oa:W_NOISE_PROTEIN"):
            self.assertNotIn(noise_id, clustered_ids)
            self.assertIn(noise_id, unclustered_ids)
            self.assertIn(f"[{noise_id}]", out1.formatted_text)

        # Compact directory enforces top_n_per_cluster=3 (direct hits are referenced, not re-listed)
        direct_ids = {rp.node.paper_id for rp in out1.direct_hits}
        large_clusters = [c for c in out1.clusters if len(c.members) > 3]
        self.assertGreaterEqual(len(large_clusters), 1)
        for lc in large_clusters:
            n_direct = sum(1 for rp in lc.members if rp.node.paper_id in direct_ids)
            self.assertLessEqual(len(lc.displayed_members), 3)
            self.assertEqual(lc.remaining_count, len(lc.members) - n_direct - len(lc.displayed_members))
            self.assertGreaterEqual(lc.conductance, 0.0)
            self.assertLessEqual(lc.conductance, 1.0)
            self.assertTrue(len(lc.lift_phrases) >= 1)
        self.assertTrue(any(c.remaining_count > 0 for c in out1.clusters))
        self.assertTrue(out1.truncated)
        self.assertIn("## Top direct hits", out1.formatted_text)
        self.assertIn("## Clusters", out1.formatted_text)
        self.assertEqual(out1.formatted_text.count("Pagination/Truncation Note:"), 1)

    def test_empty_queries_graceful(self) -> None:
        out = search_and_cluster(self.backend, queries=["", "   "])
        self.assertEqual(out.direct_hits, [])
        self.assertEqual(out.clusters, [])
        self.assertFalse(out.truncated)

    def test_30_case_dedup_ablation_and_audit_export(self) -> None:
        """
        Verify `eval/run_dedup_eval.py` separates pair vs entity-cluster false merge rates,
        proves guard ablation (`naive_lsh` > `4shingle_only` > `citelode_full` = 0% false merge),
        and exports human-audit CSV/JSONL sheets.
        """
        import tempfile
        from pathlib import Path

        from eval.run_dedup_eval import (
            DedupQueryTopic,
            evaluate_live_30_deduplication,
            evaluate_stress_deduplication,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "dedup_out"
            stress = evaluate_stress_deduplication(out_dir)
            self.assertEqual(stress["num_topics"], 30)
            v = stress["variants"]
            self.assertGreater(
                v["naive_lsh_union"]["pair_false_merge_rate_over_lsh_nondups"],
                v["lsh_plus_4shingle_no_guard"]["pair_false_merge_rate_over_lsh_nondups"],
            )
            self.assertGreater(
                v["lsh_plus_4shingle_no_guard"]["pair_false_merge_rate_over_merges"],
                0.0,
            )
            self.assertEqual(
                v["citelode_full_verified"]["pair_false_merge_rate_over_merges"],
                0.0,
            )
            self.assertEqual(
                v["citelode_full_verified"]["entity_cluster_false_merge_rate"],
                0.0,
            )
            self.assertEqual(
                v["citelode_full_verified"]["synthetic_id_violations"],
                0,
            )
            self.assertGreaterEqual(
                v["citelode_full_verified"]["duplicate_elimination_rate"],
                0.65,
            )
            self.assertTrue((out_dir / "dedup_stress_candidate_pairs_audit.csv").exists())
            self.assertTrue((out_dir / "dedup_stress_summary.md").exists())

            live_probe = evaluate_live_30_deduplication(
                out_dir,
                topics=(
                    DedupQueryTopic(
                        "probe_h2o",
                        ("H2O heavy-hitter KV cache", "Comprehensive Survey Part KV Cache"),
                    ),
                ),
                backend_override=self.backend,
                environ={},
            )
            self.assertEqual(live_probe["summary"]["num_topics_completed"], 1)
            self.assertGreater(
                live_probe["summary"]["denominators"]["verified_merged_pairs"],
                0,
            )
            self.assertGreater(
                live_probe["summary"]["denominators"]["version_or_part_guard_rejections"],
                0,
            )
            self.assertTrue((out_dir / "dedup_live_candidate_pairs_audit.csv").exists())


if __name__ == "__main__":
    unittest.main()
