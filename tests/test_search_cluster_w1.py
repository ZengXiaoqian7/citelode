"""
Regression tests for Tool 1 output integrity: no relevant paper is discarded, cluster labels are
built from adjacent words, version guards only use standalone markers, explicit identity wins over
title digits, and every paper is printed exactly once.
"""

from __future__ import annotations

import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

from src.algorithms.search_cluster import (
    extract_lift_phrases,
    has_conflicting_version_or_part,
    is_verified_duplicate,
    label_terms,
    normalize_title_raw,
    search_and_cluster,
)
from src.backends.fixture_backend import FixtureBackend
from src.contracts import PagedResult, PaperNode

_ID_RE = re.compile(r"\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\]")
_ANCHOR_RE = re.compile(
    r"(?:Centrality Anchor|Query-Top Anchor):\s*\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\]"
)

QUERY_SETS: List[List[str]] = [
    ["H2O heavy-hitter KV cache", "count sketch streaming"],
    ["LSH sparse attention KV cache", "polytope routing key value memory"],
    [
        "KV cache heavy hitter eviction streaming",
        "LSH hashing sparse attention KV cache",
        "KV cache 2-bit quantization per-channel",
        "attention Adam",
    ],
    ["sublinear polytope routing autoregressive"],
]


class _ManyResultsBackend:
    """Minimal backend returning `n` unrelated papers for a single query."""

    def __init__(self, n: int) -> None:
        self.nodes = [
            PaperNode(
                paper_id=f"oa:W_MANY_{i:03d}",
                title=f"Distinct Topic Number {chr(65 + i % 26)}{chr(65 + (i // 26) % 26)} Survey Item",
                year=2020,
                cited_by_count=i,
            )
            for i in range(n)
        ]

    def search_papers(self, query: str, limit: int = 50, offset: int = 0) -> PagedResult[PaperNode]:
        items = self.nodes[:limit]
        return PagedResult(items=items, truncated=False, fetched_count=len(items), total_estimate=len(items))

    def get_papers_batch(self, paper_ids: Sequence[str]) -> Dict[str, PaperNode]:
        return {}

    def register_alias_merge(self, canonical_id: str, merged_node: PaperNode) -> None:
        return None


def _all_candidates(out) -> Dict[str, PaperNode]:
    pool = {rp.node.paper_id: rp.node for rp in out.direct_hits}
    for c in out.clusters:
        pool.update({rp.node.paper_id: rp.node for rp in c.members})
    pool.update({rp.node.paper_id: rp.node for rp in out.unclustered})
    return pool


class TestNoRelevantPaperDiscarded(unittest.TestCase):
    def test_zero_citation_preprint_and_trap_are_listed_with_titles(self) -> None:
        out = search_and_cluster(
            FixtureBackend(default_citing_cap=6),
            ["LSH sparse attention KV cache", "polytope routing key value memory"],
        )
        self.assertEqual(out.stripped_noise, [])
        lines = out.formatted_text.splitlines()
        for pid, title_fragment in (
            ("arxiv:2611.09981", "Sublinear Polytope Routing for Autoregressive Key-Value Memory"),
            ("oa:W_FINETUNE_TRAP", "AdapterKV: Task-Specific LoRA Calibration"),
        ):
            hit_lines = [ln for ln in lines if f"[{pid}]" in ln]
            self.assertEqual(len(hit_lines), 1, pid)
            self.assertIn(title_fragment, hit_lines[0])
            self.assertRegex(hit_lines[0], r"\(\d{4}, cited by \d+\)")
        self.assertIn("## Unclustered but relevant", out.formatted_text)
        self.assertIn("arxiv:2611.09981", _all_candidates(out))
        self.assertNotIn("isolated off-topic", out.formatted_text)

    def test_every_retrieved_candidate_is_reported(self) -> None:
        for queries in QUERY_SETS:
            out = search_and_cluster(FixtureBackend(default_citing_cap=6), queries, top_n_per_cluster=50)
            listed = set(_ID_RE.findall(out.formatted_text))
            self.assertEqual(listed, set(_all_candidates(out)), queries)


class TestLiftPhrases(unittest.TestCase):
    def test_bigrams_use_raw_adjacent_tokens_and_skip_boilerplate(self) -> None:
        text = (
            "Code is available at https://github.com/hsu-lab/kvtool. Smith et al. study compression "
            "for comprehensive caches. Heavy-Hitter Oracle keeps attention sinks."
        )
        terms = label_terms(text)
        for bad in ("available https", "et al", "compression comprehensive", "study compression"):
            self.assertNotIn(bad, terms)
        for term in terms:
            for frag in ("https", "github", "hsu", "kvtool", "et", "al"):
                self.assertNotIn(frag, term.split())
        self.assertIn("heavy hitter", terms)
        self.assertIn("attention sinks", terms)

    def test_cluster_labels_are_adjacent_phrases_from_members(self) -> None:
        for queries in QUERY_SETS:
            out = search_and_cluster(FixtureBackend(default_citing_cap=6), queries)
            for c in out.clusters:
                self.assertGreaterEqual(len(c.lift_phrases), 1)
                self.assertLessEqual(len(c.lift_phrases), 3)
                member_texts = [
                    " " + normalize_title_raw(f"{rp.node.title} {rp.node.abstract or ''}") + " "
                    for rp in c.members
                ]
                for phrase in c.lift_phrases:
                    self.assertNotIn(phrase, {"et al", "available https"})
                    self.assertTrue(
                        any(f" {phrase} " in t for t in member_texts),
                        f"label {phrase!r} is not an adjacent phrase of any member of C{c.cluster_id}",
                    )

    def test_extract_lift_phrases_ignores_url_fragments(self) -> None:
        nodes = [
            PaperNode(paper_id=f"oa:W_L{i}", title=f"Token Eviction Policy {t}",
                      abstract="Code available at https://github.com/hsu/repo et al.")
            for i, t in enumerate(("Alpha", "Beta", "Gamma"))
        ] + [
            PaperNode(paper_id=f"oa:W_M{i}", title=f"Graph Rewiring Curvature {t}",
                      abstract="See https://github.com/hsu/other et al.")
            for i, t in enumerate(("Delta", "Echo", "Foxtrot"))
        ]
        phrases = extract_lift_phrases({0, 1, 2}, nodes, top_k=3)
        self.assertTrue(phrases)
        joined = " ".join(phrases)
        for frag in ("https", "github", "hsu", "et al", "available"):
            self.assertNotIn(frag, joined)
        self.assertTrue({"token eviction", "eviction policy"} & set(phrases), phrases)


class TestVersionGuardAndIdentity(unittest.TestCase):
    def test_h2o_style_names_merge(self) -> None:
        a_title = "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models"
        b_title = "Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models"
        self.assertFalse(has_conflicting_version_or_part(a_title, b_title))
        a = PaperNode(paper_id="oa:W_A", title=a_title, authors=["Zhenyu Zhang", "Ying Sheng"], year=2023)
        b = PaperNode(paper_id="arxiv:2306.14048", title=b_title, authors=["Zhenyu Zhang"], year=2023)
        self.assertTrue(is_verified_duplicate(a, b))

    def test_version_part_and_generation_markers_stay_separate(self) -> None:
        pairs = [
            ("FlashKV v1: Fast Sparse Attention Kernel for Long Contexts",
             "FlashKV v2: Fast Sparse Attention Kernel for Long Contexts"),
            ("A Comprehensive Survey of KV Cache Compression: Part I",
             "A Comprehensive Survey of KV Cache Compression: Part II"),
            ("Benchmarking Sublinear Speculative Decoding on Llama 2 Models",
             "Benchmarking Sublinear Speculative Decoding on Llama 3 Models"),
            ("Benchmarking Sublinear Speculative Decoding on Llama2 Models",
             "Benchmarking Sublinear Speculative Decoding on Llama3 Models"),
            ("Polytope Key Routing Architecture Alpha Edition",
             "Polytope Key Routing Architecture Beta Edition"),
        ]
        for t_a, t_b in pairs:
            self.assertTrue(has_conflicting_version_or_part(t_a, t_b), (t_a, t_b))
            a = PaperNode(paper_id="oa:W_X1", title=t_a, authors=["Lin Chen"], year=2024)
            b = PaperNode(paper_id="oa:W_X2", title=t_b, authors=["Lin Chen"], year=2024)
            self.assertFalse(is_verified_duplicate(a, b), (t_a, t_b))

    def test_stress_h2o_pairs_all_merge(self) -> None:
        from eval.run_dedup_eval import build_30_stress_dedup_cases

        h2o_cases = [pool for _t, pool in build_30_stress_dedup_cases() if pool[0][0].title.startswith("H2O")]
        self.assertEqual(len(h2o_cases), 6)
        for pool in h2o_cases:
            self.assertTrue(is_verified_duplicate(pool[0][0], pool[1][0]), pool[0][0].title)

    def test_same_doi_merges_despite_differing_digits(self) -> None:
        a = PaperNode(
            paper_id="oa:W_DOI_A",
            title="KVQuant: Towards 10 Million Context Length LLM Inference",
            authors=["Coleman Hooper"],
            year=2024,
            doi="10.48550/arXiv.2401.18079",
        )
        b = PaperNode(
            paper_id="arxiv:2401.18079",
            title="KVQuant: Towards 10 Million Context Length LLM Inference v2",
            authors=["Coleman Hooper"],
            year=2024,
            doi="https://doi.org/10.48550/arxiv.2401.18079",
        )
        self.assertTrue(has_conflicting_version_or_part(a.title, b.title))
        self.assertTrue(is_verified_duplicate(a, b))


class TestOutputIntegrity(unittest.TestCase):
    def test_each_id_printed_once_and_anchors_parseable(self) -> None:
        for queries in QUERY_SETS:
            out = search_and_cluster(FixtureBackend(default_citing_cap=6), queries, top_n_per_cluster=3)
            text = out.formatted_text
            counts = Counter(_ID_RE.findall(text))
            self.assertTrue(counts, queries)
            self.assertEqual({k: v for k, v in counts.items() if v > 1}, {}, queries)
            # Only real candidates ever appear inside brackets
            self.assertTrue(set(counts) <= set(_all_candidates(out)), queries)
            # Every cluster anchor is recoverable by the agentic harness anchor regex
            expected_anchors = {
                a.node.paper_id
                for c in out.clusters
                for a in (c.anchor_central, c.anchor_relevant)
                if a is not None
            }
            self.assertEqual(set(_ANCHOR_RE.findall(text)), expected_anchors, queries)
            # First bracketed ID is the top direct hit
            self.assertEqual(_ID_RE.findall(text)[0], out.direct_hits[0].node.paper_id)
            self.assertLessEqual(text.count("Pagination/Truncation Note:"), 1)
            self.assertNotIn("RRF", text)
            self.assertNotIn("φ", text)
            if out.truncation_notes:
                self.assertTrue(text.rstrip().splitlines()[-1].startswith("Pagination/Truncation Note:"))

    def test_single_query_rank_floor_is_reported(self) -> None:
        out = search_and_cluster(_ManyResultsBackend(50), ["distinct topic survey"], per_query_limit=50)
        self.assertTrue(out.truncated)
        self.assertTrue(any("omitted by the relevance floor" in n for n in out.truncation_notes))
        self.assertIn("15 result(s)", out.formatted_text)
        self.assertEqual(len(_all_candidates(out)), 35)

    def test_dedup_stress_metrics_are_bounded(self) -> None:
        from eval.run_dedup_eval import evaluate_stress_deduplication

        with tempfile.TemporaryDirectory() as tmpdir:
            stress = evaluate_stress_deduplication(Path(tmpdir) / "dedup")
        for name, m in stress["variants"].items():
            for key in (
                "duplicate_elimination_rate",
                "pair_merge_precision",
                "pair_merge_recall",
                "merge_decision_precision",
                "pair_false_merge_rate_over_merges",
            ):
                self.assertGreaterEqual(m[key], 0.0, (name, key))
                self.assertLessEqual(m[key], 1.0, (name, key))
        full = stress["variants"]["citelode_full_verified"]
        self.assertEqual(full["pair_merge_precision"], 1.0)
        self.assertEqual(full["over_merged_records"], 0)
        # All 6 H2O cross-source pairs now merge (digit inside the name `H2O` is not a version);
        # the remaining misses are acronym-expansion titles (`LLM` vs `Large Language Model`).
        self.assertGreaterEqual(full["pair_merge_recall"], 0.85)
        self.assertAlmostEqual(full["duplicate_elimination_rate"], full["pair_merge_recall"], places=4)
        naive = stress["variants"]["naive_lsh_union"]
        self.assertGreater(naive["over_merged_records"], 0)
        self.assertLess(naive["pair_merge_precision"], 1.0)


if __name__ == "__main__":
    unittest.main()


def test_default_clusters_have_three_members_and_paper_handoff():
    out = search_and_cluster(FixtureBackend(), ["KV cache eviction", "LSH sparse attention"])
    assert all(len(c.members) >= 3 for c in out.clusters)
    h2o_line = next(line for line in out.formatted_text.splitlines() if "[oa:W_H2O_CONF]" in line)
    assert h2o_line.endswith("arxiv:2306.14048")


def test_reference_lookup_budget_is_stable_across_python_hash_seeds():
    import json
    import os
    import subprocess
    import sys

    code = '''
import json
from types import SimpleNamespace
from src.algorithms.search_cluster import _build_citation_idf_vectors
from src.contracts import PaperNode
requested = []
def batch(ids):
    requested.extend(ids)
    return {}
refs = [f'oa:R{i:03}' for i in range(140)]
_build_citation_idf_vectors([PaperNode('oa:A', 'A', references=refs),
                            PaperNode('oa:B', 'B', references=refs)],
                           SimpleNamespace(get_papers_batch=batch))
print(json.dumps(requested))
'''
    results = [json.loads(subprocess.check_output([sys.executable, '-c', code],
               env={**os.environ, 'PYTHONHASHSEED': seed}, text=True)) for seed in ('1', '7')]
    assert results[0] == results[1] == [f'oa:R{i:03}' for i in range(120)]
