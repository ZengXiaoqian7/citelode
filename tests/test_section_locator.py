"""
Unit Tests for Tool 3 (`src/algorithms/section_locator.py`).
"""

from __future__ import annotations

import unittest

from src.algorithms.search_cluster import search_and_cluster
from src.algorithms.section_locator import (
    locate_evidence,
    locate_evidence_in_passages,
)
from src.backends.fixture_backend import FixtureBackend
from src.contracts import EvidenceStatus, PassageSourceScope, SectionPassage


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

    def test_lexical_hits_have_no_semantic_labels(self) -> None:
        out = locate_evidence(self.backend, ["oa:W_FINETUNE_TRAP"], ["training-free"])
        self.assertEqual(out.results[0].status, EvidenceStatus.MATCH_FOUND)
        self.assertFalse(hasattr(out.results[0], "verdict"))
        self.assertTrue(all(s.caution_note == "" for s in out.results[0].snippets))
        for symbol in ("✓", "⚠", "✗", "?"):
            self.assertNotIn(symbol, out.formatted_text)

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

    def test_derivational_stemming_negation_guard_and_per_paper_bm25_independence(self) -> None:
        passages_a = [
            SectionPassage(
                paper_id="oa:W_NEG",
                section_title="3 Method",
                text="We perform supervised fine-tuning on LLaMA-2 for 2,000 steps.",
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=0,
            ),
            SectionPassage(
                paper_id="oa:W_NEG",
                section_title="4 Ablation",
                text="Evicting compressed keys increases sparsity with zero fine-tuning overhead.",
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=1,
            ),
        ]
        res = locate_evidence_in_passages(
            paper_id="oa:W_NEG",
            paper_title="Test",
            paper_url="https://example.org/p",
            passages=passages_a,
            conditions=[
                "no fine-tuning",
                "key eviction compression",
                "sparse evaluations",
            ],
        )
        by_cond = {r.condition: r for r in res}
        # Affirmative fine-tuning sentence must NOT steal the match for "no fine-tuning"
        self.assertEqual(by_cond["no fine-tuning"].status, EvidenceStatus.MATCH_FOUND)
        self.assertEqual(len(by_cond["no fine-tuning"].snippets), 1)
        self.assertIn("zero fine-tuning", by_cond["no fine-tuning"].snippets[0].text)
        # Derivational alignment: eviction/evicting, compression/compressed
        self.assertEqual(by_cond["key eviction compression"].status, EvidenceStatus.MATCH_FOUND)

        # Per-paper BM25 independence: adding a second paper to locate_evidence never alters Paper 1's scores
        solo = locate_evidence(self.backend, ["oa:W_H2O_CONF"], ["training-free KV cache"])
        paired = locate_evidence(
            self.backend, ["oa:W_H2O_CONF", "oa:W_FINETUNE_TRAP"], ["training-free KV cache"]
        )
        solo_score = solo.results[0].snippets[0].score
        paired_score = next(r for r in paired.results if r.paper_id == "oa:W_H2O_CONF").snippets[0].score
        self.assertEqual(solo_score, paired_score)


if __name__ == "__main__":
    unittest.main()
