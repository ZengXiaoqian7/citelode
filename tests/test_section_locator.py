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
        """
        The trap paper's lexical hits are NOT support: its own §3 says "NOT training-free"
        (verdict `negated`) and its throughput claim is a Related Work quote plus a §4
        future-work deferral; the genuinely training-free paper is `supported_own_work`.
        """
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

        # Lexical status stays MATCH_FOUND (frozen contract), but the verdict exposes the negation.
        for mapping in (w_map, u_map):
            trap_tf = mapping[("oa:W_FINETUNE_TRAP", "training-free without fine-tuning")]
            self.assertEqual(trap_tf.status, EvidenceStatus.MATCH_FOUND)
            self.assertEqual(trap_tf.verdict, "negated")
            self.assertEqual(trap_tf.snippets[0].section_role, SectionRole.METHOD)
            self.assertEqual(trap_tf.snippets[0].attribution, "negated")
            self.assertIn("NOT training-free", trap_tf.snippets[0].text)
            self.assertIn("CAUTION", trap_tf.snippets[0].caution_note)

            # Throughput: Related Work quote is prior-work context; §4 defers to future work.
            trap_tp = mapping[("oa:W_FINETUNE_TRAP", "wall-clock decoding throughput")]
            self.assertNotEqual(trap_tp.verdict, "supported_own_work")
            rw_snips = [s for s in trap_tp.snippets if s.section_role == SectionRole.RELATED_WORK]
            self.assertTrue(rw_snips)
            self.assertTrue(all(s.attribution == "prior_work_context" for s in rw_snips))
            self.assertTrue(all("CAUTION" in s.caution_note for s in rw_snips))

            qs_tf = mapping[("oa:W_QSKETCH_BRIDGE", "training-free without fine-tuning")]
            self.assertEqual(qs_tf.verdict, "supported_own_work")
            self.assertEqual(qs_tf.snippets[0].attribution, "own_work")

        self.assertEqual(weighted_out.status_summary["negated"], 2)
        self.assertEqual(weighted_out.status_summary["supported_own_work"], 2)
        self.assertEqual(weighted_out.status_summary["match_found"], 4)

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
        # Topic words (tracking / eviction / quantization ...) no longer imply METHOD.
        self.assertEqual(classify_section_role("3.1 Sublinear Count-Sketch Key Tracking"), SectionRole.OTHER)
        self.assertEqual(classify_section_role("3 Proposed Method > 3.1 Key Tracking"), SectionRole.METHOD)
        self.assertEqual(classify_section_role("4.2 Wall-Clock Throughput Experiments"), SectionRole.EXPERIMENTS)
        self.assertEqual(classify_section_role("Abstract"), SectionRole.ABSTRACT_CONCLUSION)
        # Any Related-Work ancestor wins over a method-like child heading.
        self.assertEqual(
            classify_section_role("2 Related Work > 2.1 Eviction Algorithms"), SectionRole.RELATED_WORK
        )
        # Background / Introduction ancestors never receive the METHOD boost.
        self.assertEqual(classify_section_role("2 Background > 2.2 Attention Mechanism"), SectionRole.OTHER)

    def test_no_text_available_and_mixed_batch_error_isolation(self) -> None:
        """
        §3 Contract: Papers with `no_text_available` (neither fulltext nor abstract) MUST NOT
        be labeled `ABSTRACT_ONLY_NO_MATCH`; mixed batches isolate per-paper errors while total
        backend failures raise rather than masquerading as empty answers.
        """
        # 1. Pure dangling node (`oa:W_HUB_ATTENTION`) has zero passages -> unavailable_papers, 0 results
        out_hub = locate_evidence(
            self.backend,
            paper_ids=["oa:W_HUB_ATTENTION"],
            conditions=["training-free"],
        )
        self.assertEqual(out_hub.results, [])
        self.assertEqual(len(out_hub.unavailable_papers), 1)
        self.assertEqual(out_hub.unavailable_papers[0].paper_id, "oa:W_HUB_ATTENTION")
        self.assertEqual(out_hub.unavailable_papers[0].reason, "no_text_available")
        self.assertFalse(out_hub.unavailable_papers[0].is_error)
        self.assertEqual(out_hub.status_summary.get("abstract_only_no_match", 0), 0)
        self.assertEqual(out_hub.status_summary.get("unavailable_papers"), 1)
        self.assertIn("TEXT_UNAVAILABLE", out_hub.formatted_text)

        # 2. Consistency across weighted (`Ours`) and plain (`B1`) modes on mixed batch + single-paper error
        class FlakyFixture(FixtureBackend):
            def get_paper_passages(self, paper_id: str):
                if paper_id == "oa:W_BROKEN_FETCH":
                    raise RuntimeError("upstream ar5iv timeout")
                return super().get_paper_passages(paper_id)

        flaky = FlakyFixture()
        mixed_ids = ["oa:W_H2O_CONF", "oa:W_IEEE_LEGACY", "oa:W_HUB_ATTENTION", "oa:W_BROKEN_FETCH"]
        for weighted in (True, False):
            with self.subTest(enable_section_weights=weighted):
                mixed_out = locate_evidence(
                    flaky,
                    paper_ids=mixed_ids,
                    conditions=["training-free KV cache"],
                    enable_section_weights=weighted,
                )
                self.assertEqual(mixed_out.verified_paper_ids, ["oa:W_H2O_CONF", "oa:W_IEEE_LEGACY"])
                self.assertEqual(len(mixed_out.results), 2)
                res_by_pid = {r.paper_id: r.status for r in mixed_out.results}
                self.assertEqual(res_by_pid["oa:W_H2O_CONF"], EvidenceStatus.MATCH_FOUND)
                self.assertEqual(res_by_pid["oa:W_IEEE_LEGACY"], EvidenceStatus.ABSTRACT_ONLY_NO_MATCH)
                self.assertEqual(len(mixed_out.unavailable_papers), 2)
                self.assertEqual(mixed_out.status_summary["unavailable_papers"], 2)
                self.assertEqual(mixed_out.status_summary["paper_errors"], 1)
                self.assertIsNotNone(mixed_out.partial_error)
                self.assertIn("BACKEND_ERROR", mixed_out.formatted_text)

        # 3. Total backend failure across all requested papers must raise, not return empty success
        with self.assertRaisesRegex(RuntimeError, "upstream ar5iv timeout"):
            locate_evidence(flaky, paper_ids=["oa:W_BROKEN_FETCH"], conditions=["training-free"])


if __name__ == "__main__":
    unittest.main()
