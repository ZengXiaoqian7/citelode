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
        self.assertTrue(
            all(
                not hasattr(s, "caution_note") and not hasattr(s, "section_role")
                for s in out.results[0].snippets
            )
        )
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
            section_labels=True,
            section_diversity=True,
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
            with self.subTest(structured=weighted):
                mixed_out = locate_evidence(
                    flaky,
                    paper_ids=mixed_ids,
                    conditions=["training-free KV cache"],
                    section_labels=weighted,
                    section_diversity=weighted,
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


def _run_locator_case(items, condition="training-free", **kwargs):
    passages = [
        SectionPassage("oa:T", title, text, PassageSourceScope.FULLTEXT, i)
        for i, (title, text) in enumerate(items)
    ]
    return locate_evidence_in_passages(
        "oa:T", "Test", "https://example.org/t", passages, [condition], **kwargs
    )[0]


def test_negative_baseline_and_survey_remain_unjudged_verbatim():
    for title, text in [
        ("4 Experiments > 4.1 Baselines", "Quest is training-free, but our approach is not."),
        ("3 Compression > 3.2 Methods", "These models are not, in general, training-free."),
        ("2 Related Work > 2.1 Systems", "We study fine-tuning pre-trained models."),
    ]:
        condition = "fine-tuning" if "fine-tuning" in text else "training-free"
        result = _run_locator_case([(title, text)], condition)
        assert result.status == EvidenceStatus.MATCH_FOUND
        assert result.snippets[0].text == text
        assert result.snippets[0].section_title == title
        assert not hasattr(result, "verdict")
        assert not hasattr(result.snippets[0], "attribution")
        assert not hasattr(result.snippets[0], "caution_note")
        assert not hasattr(result.snippets[0], "section_role")


def test_top_two_prefer_different_top_level_sections_without_keyword_roles():
    items = [
        ("2 Foundations > 2.1 A", "Training-free training-free training-free caching."),
        ("2 Foundations > 2.2 B", "Training-free tensor layout."),
        ("7 検証 > 7.1 C", "Training-free decoding improves latency on GPUs with large tensor blocks in memory layouts."),
    ]
    structured = _run_locator_case(items)
    flat = _run_locator_case(items, section_labels=False, section_diversity=False)
    assert len(structured.snippets) == 2
    assert structured.snippets[0].section_title.startswith("2 Foundations")
    assert structured.snippets[1].section_title.startswith("7 検証")
    assert all(s.section_title == "" for s in flat.snippets)
    assert structured.snippets[0].text == flat.snippets[0].text
    assert structured.snippets[0].score == flat.snippets[0].score
    flat_out = locate_evidence(
        FixtureBackend(), ["oa:W_H2O_CONF"], ["training-free"],
        section_labels=False, section_diversity=False,
    )
    assert flat_out.section_labels is False and flat_out.section_diversity is False


def test_unbundled_labels_without_diversity_keeps_same_section_second_pick():
    items = [
        ("2 Foundations > 2.1 A", "Training-free training-free training-free caching."),
        ("2 Foundations > 2.2 B", "Training-free tensor layout."),
        ("7 検証 > 7.1 C", "Training-free decoding improves latency on GPUs with large tensor blocks in memory layouts."),
    ]
    labelled = _run_locator_case(items, section_labels=True, section_diversity=False)
    assert len(labelled.snippets) == 2
    # Without the diversity preference the second pick stays in the higher-scoring
    # same section, yet the snippet still carries its heading path label.
    assert labelled.snippets[1].section_title.startswith("2 Foundations")
    assert all(s.section_title for s in labelled.snippets)


def test_unbundled_diversity_without_labels_hides_paths_but_still_diversifies():
    items = [
        ("2 Foundations > 2.1 A", "Training-free training-free training-free caching."),
        ("2 Foundations > 2.2 B", "Training-free tensor layout."),
        ("7 検証 > 7.1 C", "Training-free decoding improves latency on GPUs with large tensor blocks in memory layouts."),
    ]
    out = _run_locator_case(items, section_labels=False, section_diversity=True)
    assert len(out.snippets) == 2
    assert all(s.section_title == "" for s in out.snippets)
    # Diversity selection is independent of display: the cross-section window is picked
    # even though its path is hidden from the output.
    assert "latency on GPUs" in out.snippets[1].text


def test_weak_cross_section_hit_does_not_displace_strong_second_hit():
    items = [
        ("3 A", "Training-free training-free caching."),
        ("3 A > B", "Training-free hardware decoding is efficient."),
        ("4 C", "Training-free " + " ".join(["background"] * 180) + "."),
    ]
    assert all(s.section_title.startswith("3 A") for s in _run_locator_case(items).snippets)


def test_standard_okapi_score_without_virtual_background_or_role_boost():
    import math

    r = _run_locator_case([("Abstract", "quasar quasar pulsar.")], "quasar")
    assert r.snippets[0].score == round(math.log(1 + 0.5 / 1.5) * (2 * 2.5) / (2 + 1.5), 4)


def test_hyphenated_term_does_not_count_twice_for_coverage():
    r = _run_locator_case([("3 A", "Training-free inference is efficient.")], "training-free privacy budget")
    assert r.status == EvidenceStatus.NO_MATCH_IN_FULLTEXT


def test_synonym_alternatives_and_heading_alone_does_not_match():
    r = _run_locator_case([("3 Training-free", "No fine-tuning is required.")], "training-free | no fine-tuning")
    assert r.status == EvidenceStatus.MATCH_FOUND
    assert _run_locator_case([("3 Training-free", "Unrelated words.")]).snippets == []


def test_complete_long_sentence_and_nonoverlapping_windows():
    sentence = "We are not, " + " ".join(["in general"] * 90) + ", training-free [12]."
    r = _run_locator_case([("4 Experiments > " + "Long path " * 20, sentence)])
    assert r.snippets[0].text == sentence
    r = _run_locator_case([("3 A", " ".join(f"Training-free test {i} " + "word " * 40 + "." for i in range(6)))])
    assert len(r.snippets) <= 2
    assert all(s.text.endswith(".") for s in r.snippets)


def test_fulltext_scope_never_labels_an_abstract_only_hit_as_fulltext():
    passages = [
        SectionPassage(
            "oa:T", "Abstract", "Training-free decoding.", PassageSourceScope.ABSTRACT_FALLBACK, 0
        ),
        SectionPassage("oa:T", "3 A", "Other fulltext content.", PassageSourceScope.FULLTEXT, 1),
    ]
    result = locate_evidence_in_passages("oa:T", "Test", "", passages, ["training-free"])[0]
    assert result.status == EvidenceStatus.NO_MATCH_IN_FULLTEXT
    assert not result.snippets


def test_scholarly_abbreviation_does_not_split_sentence_subject_from_quote():
    sentence = "Unlike Jones et al. (2024), our algorithm is not training-free."
    result = _run_locator_case([("3 A", " ".join([sentence] * 10))])
    assert all(s.text.startswith("Unlike Jones et al.") for s in result.snippets)


class _ThreadSafeFixture(FixtureBackend):
    thread_safe_acquisition = True


class TestParallelPassagePrefetch(unittest.TestCase):
    def test_parallel_prefetch_output_identical_to_serial(self):
        ids = ["oa:W_H2O_CONF", "oa:W_IEEE_LEGACY"]
        conds = ["training-free KV cache eviction", "on-chip SRAM eviction"]
        serial = locate_evidence(FixtureBackend(default_citing_cap=6), ids, conds)
        parallel = locate_evidence(_ThreadSafeFixture(default_citing_cap=6), ids, conds)
        self.assertEqual(serial.formatted_text, parallel.formatted_text)
        self.assertEqual(
            [(r.paper_id, r.condition, r.status) for r in serial.results],
            [(r.paper_id, r.condition, r.status) for r in parallel.results],
        )


if __name__ == "__main__":
    unittest.main()
