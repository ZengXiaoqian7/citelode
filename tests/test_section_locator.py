"""
Unit Tests for Tool 3 (`src/algorithms/section_locator.py`).
"""

from __future__ import annotations

import unittest

from src.algorithms.search_cluster import search_and_cluster
from src.algorithms.section_locator import (
    classify_section_role,
    locate_evidence,
    locate_evidence_in_passages,
    score_paper_by_evidence,
)
from src.backends.fixture_backend import FixtureBackend
from src.contracts import EvidenceStatus, PassageSourceScope, SectionPassage, SectionRole


class TestSectionLocator(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = FixtureBackend(default_citing_cap=6)

    def test_three_honest_states_scenarios_5_and_6(self) -> None:
        """Verify MATCH_FOUND, NO_MATCH_IN_FULLTEXT, and ABSTRACT_ONLY_NO_MATCH."""
        out = locate_evidence(
            self.backend,
            paper_ids=["oa:W_H2O_CONF", "oa:W_IEEE_LEGACY"],
            conditions=[
                "training-free KV cache eviction",
                "differential privacy",
                "privacy budget",  # Partial 1/2 word overlap ('budget') must NOT false-match!
                "on-chip SRAM eviction",
            ],
        )
        by_key = {(r.paper_id, r.condition): r for r in out.results}

        # H2O has fulltext: matches training-free, honestly reports NO_MATCH_IN_FULLTEXT on absent conditions
        r_h2o_hit = by_key[("oa:W_H2O_CONF", "training-free KV cache eviction")]
        self.assertEqual(r_h2o_hit.status, EvidenceStatus.MATCH_FOUND)
        self.assertEqual(r_h2o_hit.source_scope, PassageSourceScope.FULLTEXT)
        self.assertGreaterEqual(len(r_h2o_hit.snippets), 1)
        self.assertLessEqual(len(r_h2o_hit.snippets), 2)

        r_h2o_dp = by_key[("oa:W_H2O_CONF", "differential privacy")]
        self.assertEqual(r_h2o_dp.status, EvidenceStatus.NO_MATCH_IN_FULLTEXT)
        self.assertEqual(r_h2o_dp.source_scope, PassageSourceScope.FULLTEXT)

        r_h2o_partial = by_key[("oa:W_H2O_CONF", "privacy budget")]
        self.assertEqual(r_h2o_partial.status, EvidenceStatus.NO_MATCH_IN_FULLTEXT)

        # IEEE Legacy has NO fulltext -> ABSTRACT_ONLY_NO_MATCH when unmatched, MATCH_FOUND on SRAM abstract
        r_leg_miss = by_key[("oa:W_IEEE_LEGACY", "training-free KV cache eviction")]
        self.assertEqual(r_leg_miss.status, EvidenceStatus.ABSTRACT_ONLY_NO_MATCH)
        self.assertEqual(r_leg_miss.source_scope, PassageSourceScope.ABSTRACT_FALLBACK)

        r_leg_hit = by_key[("oa:W_IEEE_LEGACY", "on-chip SRAM eviction")]
        self.assertEqual(r_leg_hit.status, EvidenceStatus.MATCH_FOUND)
        self.assertEqual(r_leg_hit.source_scope, PassageSourceScope.ABSTRACT_FALLBACK)
        self.assertTrue(r_leg_hit.paper_url.startswith("https://doi.org/"))

    def test_scenario_7b_related_work_trap_and_section_weighting_ablation(self) -> None:
        """Section weighting promotes §3 Methodology ('NOT training-free') over §2 Related Work trap."""
        conds = ["training-free without fine-tuning", "wall-clock decoding throughput"]
        weighted_out = locate_evidence(
            self.backend,
            paper_ids=["oa:W_QSKETCH_BRIDGE", "oa:W_FINETUNE_TRAP"],
            conditions=conds,
            enable_section_weights=True,
        )
        uniform_out = locate_evidence(
            self.backend,
            paper_ids=["oa:W_QSKETCH_BRIDGE", "oa:W_FINETUNE_TRAP"],
            conditions=conds,
            enable_section_weights=False,
        )

        w_map = {(r.paper_id, r.condition): r for r in weighted_out.results}
        u_map = {(r.paper_id, r.condition): r for r in uniform_out.results}

        # Under section weighting, W_FINETUNE_TRAP top snippet for training-free MUST be §3 Methodology ("NOT training-free")
        trap_w = w_map[("oa:W_FINETUNE_TRAP", "training-free without fine-tuning")]
        self.assertEqual(trap_w.status, EvidenceStatus.MATCH_FOUND)
        self.assertEqual(trap_w.snippets[0].section_role, SectionRole.METHOD)
        self.assertIn("NOT training-free", trap_w.snippets[0].text)

        # Under uniform BM25 (NoSecWeight), §2 Related Work competes more strongly; any Related Work snippet carries caution
        trap_u_tp = u_map[("oa:W_FINETUNE_TRAP", "wall-clock decoding throughput")]
        rw_snips = [s for s in trap_u_tp.snippets if s.section_role == SectionRole.RELATED_WORK]
        self.assertTrue(all("CAUTION" in s.caution_note for s in rw_snips))

        # True training-free + throughput paper (W_QSKETCH_BRIDGE) outscores trap paper when weighted
        qsketch_results = [r for r in weighted_out.results if r.paper_id == "oa:W_QSKETCH_BRIDGE"]
        trap_results = [r for r in weighted_out.results if r.paper_id == "oa:W_FINETUNE_TRAP"]
        self.assertGreater(
            score_paper_by_evidence(qsketch_results),
            score_paper_by_evidence(trap_results),
        )

    def test_windowing_cap_and_4shingle_deduplication(self) -> None:
        """Long sections are windowed (never dumped whole) and near-duplicate sentences are deduplicated."""
        repeated_sent = (
            "Our streaming Count-Sketch controller achieves 3.1x wall-clock decoding throughput on H100 GPUs."
        )
        filler = " ".join(
            f"Background implementation detail sentence {i} describing tensor layout alignment."
            for i in range(18)
        )
        long_passages = [
            SectionPassage(
                paper_id="oa:W_TEST",
                section_title="4.1 Throughput Benchmarks",
                text=f"{repeated_sent} {filler} {repeated_sent}",
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=0,
            ),
            SectionPassage(
                paper_id="oa:W_TEST",
                section_title="5 Conclusion",
                text="In summary, our streaming Count-Sketch controller achieves 3.1x wall-clock decoding throughput on H100 GPUs.",
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=1,
            ),
        ]
        res = locate_evidence_in_passages(
            paper_id="oa:W_TEST",
            paper_title="Test Paper",
            paper_url="https://example.org/paper",
            passages=long_passages,
            conditions=["wall-clock decoding throughput H100"],
            enable_section_weights=True,
            max_snippets_per_condition=2,
        )
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].status, EvidenceStatus.MATCH_FOUND)
        # Near-identical Conclusion sentence should be filtered by 4-shingle deduplication -> only 1 snippet kept!
        self.assertEqual(len(res[0].snippets), 1)
        self.assertLessEqual(len(res[0].snippets[0].text), 430)

    def test_alias_continuity_from_search_to_locate_evidence(self) -> None:
        """IDs or arXiv aliases unified in Tool 1 resolve seamlessly in Tool 3."""
        search_and_cluster(self.backend, queries=["H2O Heavy-Hitter Oracle KV cache"])
        ev = locate_evidence(self.backend, paper_ids=["2306.14048"], conditions=["training-free"])
        self.assertEqual(len(ev.results), 1)
        self.assertEqual(ev.results[0].paper_id, "oa:W_H2O_CONF")
        self.assertEqual(ev.results[0].status, EvidenceStatus.MATCH_FOUND)
        self.assertEqual(ev.results[0].paper_url, "https://arxiv.org/abs/2306.14048")

    def test_section_role_classifier(self) -> None:
        self.assertEqual(classify_section_role("2 Related Work"), SectionRole.RELATED_WORK)
        self.assertEqual(classify_section_role("3.1 Sublinear Count-Sketch Key Tracking"), SectionRole.METHOD)
        self.assertEqual(classify_section_role("4.2 Wall-Clock Throughput Experiments"), SectionRole.EXPERIMENTS)
        self.assertEqual(classify_section_role("Abstract"), SectionRole.ABSTRACT_CONCLUSION)


if __name__ == "__main__":
    unittest.main()
