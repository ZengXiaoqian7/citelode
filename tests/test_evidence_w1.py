"""
W1 tests for attribution-aware evidence localization (`locate_evidence`, Tool 3):
generic negation, hierarchical Related-Work / Introduction attribution, verdicts,
plain-BM25 baseline honesty, and the compact matrix output.
"""

from __future__ import annotations

import unittest
from typing import List, Sequence, Tuple

from src.algorithms.section_locator import (
    classify_attribution_context,
    locate_evidence,
    locate_evidence_in_passages,
    score_paper_by_evidence,
)
from src.backends.fixture_backend import FixtureBackend
from src.contracts import EvidenceStatus, PassageSourceScope, SectionPassage
from src.trace_logger import count_tokens


def _passages(
    items: Sequence[Tuple[str, str]], scope=PassageSourceScope.FULLTEXT
) -> List[SectionPassage]:
    return [
        SectionPassage(
            paper_id="oa:W_T",
            section_title=title,
            text=text,
            source_scope=scope,
            passage_index=i,
        )
        for i, (title, text) in enumerate(items)
    ]


def _run(items, conditions, **kwargs):
    return locate_evidence_in_passages(
        paper_id="oa:W_T",
        paper_title="Test",
        paper_url="https://example.org/t",
        passages=_passages(items),
        conditions=conditions,
        **kwargs,
    )


class TestAttributionContext(unittest.TestCase):
    def test_any_ancestor_decides_prior_context(self) -> None:
        cases = {
            "2 Related Work > 2.1 Graph methods": "prior_work_context",
            "1 Introduction": "prior_work_context",
            "2 Background > 2.3 Attention": "prior_work_context",
            "3 Preliminaries": "prior_work_context",
            "Motivation": "prior_work_context",
            "Abstract": "own_work",
            "4 Experiments > 4.1 Setup": "own_work",
            "3 Our Approach > 3.2 Sketch Update": "own_work",
            "6 Conclusion": "own_work",
            "A Appendix > A.1 Proofs": "own_work",
            "5 Analysis": "own_work",
            "3.1 Sublinear Count-Sketch Key Tracking": "unknown",
            "Body": "unknown",
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(classify_attribution_context(title), expected)

    def test_flat_subsection_inherits_parent_context_by_number(self) -> None:
        # Flat (legacy) titles: "2.1 ..." belongs to "2 Related Work"; "3.1 ..." follows it.
        res = _run(
            [
                ("2 Related Work", "We survey earlier systems."),
                ("2.1 Sketch Structures", "Count-Min sketches are training-free summaries."),
                ("3.1 Counter Updates", "Our counters are updated per token in constant time."),
            ],
            ["training-free", "constant time"],
        )
        by_cond = {r.condition: r for r in res}
        self.assertEqual(by_cond["training-free"].verdict, "prior_work_only")
        self.assertEqual(by_cond["training-free"].snippets[0].attribution, "prior_work_context")
        self.assertEqual(by_cond["constant time"].verdict, "supported_own_work")


class TestOwnClaimsInsidePriorContexts(unittest.TestCase):
    def test_contribution_headings_under_introduction_are_own_work(self) -> None:
        for title in (
            "1 Introduction > Contributions and outline.",
            "1 Introduction > Our contributions",
            "1 Introduction > Summary of contributions",
            "1 Introduction > Main results",
            "2 Background > Outline",
        ):
            with self.subTest(title=title):
                self.assertEqual(classify_attribution_context(title), "own_work")
        # An explicit Related-Work ancestor is never overridden.
        self.assertEqual(
            classify_attribution_context("2 Related Work > Contributions of prior methods"),
            "prior_work_context",
        )
        res = _run(
            [
                (
                    "1 Introduction > Contributions and outline.",
                    "LASER reduces over-squashing while preserving locality of the graph.",
                ),
                ("1 Introduction", "Message passing networks suffer from bottlenecks."),
                ("3 Rewiring", "The rewiring adds edges by connectivity."),
            ],
            ["over-squashing"],
        )
        self.assertEqual(res[0].verdict, "supported_own_work")
        # The contributions sub-heading must not turn section 1 into "own" for numbering:
        # unlabeled section 3 is own only because it follows the Introduction.
        res3 = _run(
            [
                ("1 Introduction > Contributions", "We summarise our work."),
                ("1.2 Graph rewiring", "Rewiring methods such as SDRF reduce over-squashing."),
            ],
            ["over-squashing"],
        )
        self.assertEqual(res3[0].verdict, "prior_work_only")

    def test_first_person_claim_in_introduction_is_own_work(self) -> None:
        for text in (
            "We show that LASER reduces over-squashing without hurting locality.",
            "In this work, our rewiring provably mitigates over-squashing.",
            "This paper introduces a rewiring scheme that alleviates over-squashing.",
        ):
            with self.subTest(text=text):
                res = _run([("1 Introduction", text)], ["over-squashing"])
                self.assertEqual(res[0].verdict, "supported_own_work")
                self.assertEqual(res[0].snippets[0].attribution, "own_work")

    def test_third_person_or_cited_mentions_stay_prior_work(self) -> None:
        for text in (
            "Topping et al. show that curvature-based rewiring reduces over-squashing.",
            "SDRF (2022) was proposed to reduce over-squashing.",
            "Rewiring [12] reduces over-squashing on molecular graphs.",
            "Previous methods reduce over-squashing, and we build on them.",
            "Graph transformers also reduce over-squashing.",
        ):
            with self.subTest(text=text):
                res = _run([("1 Introduction", text)], ["over-squashing"])
                self.assertEqual(res[0].verdict, "prior_work_only")

    def test_counter_example_first_person_contrast_is_not_support(self) -> None:
        for title in ("1 Introduction", "2 Related Work"):
            with self.subTest(title=title):
                res = _run(
                    [(title, "Unlike prior work [3], which is training-free, we fine-tune.")],
                    ["training-free"],
                )
                self.assertIn(res[0].verdict, ("negated", "prior_work_only"))
                self.assertNotEqual(res[0].snippets[0].attribution, "own_work")
        # A first-person sentence that negates the condition is ✗, never ✓.
        res = _run(
            [("1 Introduction", "In this work we do not rely on training-free heuristics.")],
            ["training-free"],
        )
        self.assertNotEqual(res[0].verdict, "supported_own_work")


class TestNegationDetection(unittest.TestCase):
    METHOD = "3 Method"

    def _verdict(self, text: str, condition: str) -> str:
        res = _run([(self.METHOD, text)], [condition])
        self.assertEqual(len(res), 1)
        return res[0].verdict

    def test_generic_negators_before_condition_terms(self) -> None:
        negated = [
            ("Our model is not training-free and needs adapters.", "training-free"),
            ("The system cannot run on a single GPU.", "single GPU"),
            ("This design doesn't support streaming decoding.", "streaming decoding"),
            ("The encoder does not use contrastive pretraining.", "contrastive pretraining"),
            ("We distil a student rather than fine-tuning the teacher.", "fine-tuning"),
            ("It never exceeds linear memory but fails to scale to long context.", "long context"),
            ("The method lacks theoretical guarantees.", "theoretical guarantees"),
            ("We train adapters with gradient descent instead of prompt tuning.", "prompt tuning"),
            (
                "Kernel fusion for decoding throughput is left to future work.",
                "decoding throughput",
            ),
            ("Fine-tuning is not required for retrieval quality.", "fine-tuning"),
        ]
        for text, cond in negated:
            with self.subTest(text=text):
                self.assertEqual(self._verdict(text, cond), "negated")

    def test_non_negating_patterns_stay_supported(self) -> None:
        supported = [
            ("This is a non-trivial training-free extension.", "training-free"),
            ("The method is not only training-free but also fast.", "training-free"),
            ("Without loss of generality, our sketch is training-free.", "training-free"),
            ("With no extra memory, our training-free sketch runs online.", "training-free"),
            # Contrastive sentence: one mention negated, the paper's own mention positive.
            (
                "Unlike LoRA baselines, which are not training-free; our sketch is training-free.",
                "training-free",
            ),
            ("Our approach is training free and runs post hoc.", "training-free"),
        ]
        for text, cond in supported:
            with self.subTest(text=text):
                self.assertEqual(self._verdict(text, cond), "supported_own_work")

    def test_condition_internal_negators_match_by_polarity(self) -> None:
        # The condition's own "no"/"without" must not be mistaken for negation ...
        for text in (
            "The policy requires no fine-tuning of the base model.",
            "It requires zero fine-tuning and runs at inference time.",
            "The policy works without any fine-tuning.",
            "Fine-tuning is not required by our policy.",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    self._verdict(text, "requires no fine-tuning"), "supported_own_work"
                )
        # ... while an un-negated mention contradicts a negated condition.
        self.assertEqual(
            self._verdict("We fine-tune adapters for 2,000 steps.", "requires no fine-tuning"),
            "negated",
        )
        # Two independently negated concepts are not a double negation.
        self.assertEqual(
            self._verdict(
                "Our sketch is strictly training-free and works without fine-tuning.",
                "training-free without fine-tuning",
            ),
            "supported_own_work",
        )


class TestVerdictsAndOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = FixtureBackend()

    def test_related_work_subsection_and_intro_are_prior_work_only(self) -> None:
        res = _run(
            [
                ("1 Introduction", "Training-free eviction such as H2O reduces memory."),
                (
                    "2 Related Work > 2.1 Eviction Methods",
                    "StreamingLLM is a training-free cache policy.",
                ),
                ("3 Method", "We learn a gating network with supervised labels."),
            ],
            ["training-free"],
        )
        self.assertEqual(res[0].status, EvidenceStatus.MATCH_FOUND)  # lexical status unchanged
        self.assertEqual(res[0].verdict, "prior_work_only")
        self.assertTrue(all(s.attribution == "prior_work_context" for s in res[0].snippets))
        self.assertTrue(all("CAUTION" in s.caution_note for s in res[0].snippets))
        self.assertLess(score_paper_by_evidence(res), res[0].snippets[0].score)

    def test_own_work_support_beats_higher_scoring_related_work(self) -> None:
        res = _run(
            [
                (
                    "2 Related Work",
                    "Training-free training-free policies are common; training-free H2O and training-free SnapKV.",
                ),
                ("4 Experiments > 4.2 Ablation", "Our policy is training-free."),
            ],
            ["training-free"],
        )
        self.assertEqual(res[0].verdict, "supported_own_work")
        self.assertEqual(res[0].snippets[0].attribution, "own_work")

    def test_heading_alone_never_creates_a_match(self) -> None:
        res = _run(
            [("3 Training-Free Method", "We compress the cache with sketches.")], ["training-free"]
        )
        self.assertEqual(res[0].status, EvidenceStatus.NO_MATCH_IN_FULLTEXT)
        self.assertEqual(res[0].verdict, "no_match")

    def test_plain_mode_has_no_labels_or_cautions(self) -> None:
        items = [
            ("2 Related Work", "StreamingLLM is a training-free cache policy."),
            ("3 Method", "Our model is not training-free."),
        ]
        res = _run(items, ["training-free"], attribution_aware=False, enable_section_weights=False)
        self.assertEqual(res[0].status, EvidenceStatus.MATCH_FOUND)
        self.assertEqual(res[0].verdict, "lexical_match")
        self.assertTrue(all(s.attribution == "" and s.caution_note == "" for s in res[0].snippets))

        out = locate_evidence(
            self.backend,
            ["oa:W_FINETUNE_TRAP", "oa:W_HUB_ATTENTION"],
            ["training-free"],
            enable_section_weights=False,
            attribution_aware=False,
        )
        text = out.formatted_text
        for marker in ("✓", "⚠", "✗", "CAUTION", "role=", "Related Work/Intro"):
            self.assertNotIn(marker, text)
        self.assertIn("UNAVAILABLE_PAPERS=1", text)
        self.assertNotIn("supported_own_work", out.status_summary)
        self.assertEqual(out.status_summary["match_found"], 1)

    def test_compact_matrix_format_and_summary_keys(self) -> None:
        pids = [
            "oa:W_FINETUNE_TRAP",
            "oa:W_QSKETCH_BRIDGE",
            "oa:W_H2O_CONF",
            "oa:W_IEEE_LEGACY",
            "oa:W_HUB_ATTENTION",
        ]
        conds = ["training-free", "requires no fine-tuning"]
        out = locate_evidence(self.backend, pids, conds)
        text = out.formatted_text
        lines = text.splitlines()

        self.assertTrue(any(line.startswith("Legend: ✓ own-work support") for line in lines))
        self.assertIn("not verified truth", text)
        self.assertIn("C1=`training-free`", text)
        # No per-cell miss boilerplate.
        self.assertNotIn("Full text searched", text)
        self.assertNotIn("do NOT conclude", text)

        rows = {line.split("]", 1)[0][1:]: line for line in lines if line.startswith("[")}
        self.assertIn("C1 ✗  C2 ✗", rows["oa:W_FINETUNE_TRAP"])
        self.assertIn("(fulltext)", rows["oa:W_FINETUNE_TRAP"])
        self.assertIn("C1 ✓  C2 ·", rows["oa:W_QSKETCH_BRIDGE"])
        self.assertIn("C1 ✓  C2 ✓", rows["oa:W_H2O_CONF"])
        self.assertIn("(abstract-only)", rows["oa:W_IEEE_LEGACY"])
        self.assertIn("C1 ·  C2 ·", rows["oa:W_IEEE_LEGACY"])

        # Unavailable papers only after the runner's split marker.
        body, _, tail = text.partition("\n## Unavailable Papers")
        self.assertNotIn("oa:W_HUB_ATTENTION", body)
        self.assertIn("[oa:W_HUB_ATTENTION]", tail)
        self.assertIn("(no text)", tail)
        self.assertIn("TEXT_UNAVAILABLE", tail)

        # Snippet lines only for ✓/⚠/✗/? cells; quotes never contain bracketed IDs.
        snippet_lines = [line for line in lines if line.startswith("  C")]
        self.assertTrue(snippet_lines)
        for line in snippet_lines:
            quote = line.split('"', 1)[1]
            self.assertNotIn("[", quote)
        self.assertFalse(any("IEEE" in line for line in snippet_lines))

        summary = out.status_summary
        for key in ("match_found", "no_match_in_fulltext", "abstract_only_no_match"):
            self.assertIn(key, summary)
        self.assertEqual(summary["supported_own_work"], 3)
        self.assertEqual(summary["negated"], 2)
        self.assertEqual(summary["prior_work_only"], 0)
        self.assertEqual(summary["unavailable_papers"], 1)
        self.assertIn("MATCH_FOUND=", text)

    def test_compact_output_is_cheaper_than_legacy_budget(self) -> None:
        out = locate_evidence(
            self.backend,
            ["oa:W_FINETUNE_TRAP", "oa:W_QSKETCH_BRIDGE", "oa:W_H2O_CONF"],
            ["training-free", "requires no fine-tuning"],
        )
        # The pre-W1 verbose rendering of this exact call measured 915 tokens.
        self.assertLess(count_tokens(out.formatted_text), 700)

    def test_bracketed_ids_in_source_text_are_neutralised_in_quotes(self) -> None:
        res = _run([("3 Method", "Our sketch [oa:W999] is training-free [12].")], ["training-free"])
        self.assertIn("[oa:W999]", res[0].snippets[0].text)  # structured snippet stays verbatim
        from src.algorithms.section_locator import _format_attribution_matrix

        text = _format_attribution_matrix(
            clean_pids=["oa:W_T"],
            clean_conds=["training-free"],
            verified_count=1,
            results=res,
            unavailable_papers=[],
            status_summary={},
            enable_section_weights=True,
            truncation_notes=[],
        )
        self.assertNotIn("[oa:W999]", text)
        self.assertIn("[oa:W_T]", text)


if __name__ == "__main__":
    unittest.main()
