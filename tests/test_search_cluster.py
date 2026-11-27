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


_ID_RE = __import__("re").compile(r"\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\]")
_ANCHOR_RE = __import__("re").compile(
    r"(?:Centrality Anchor|Query-Top Anchor):\s*\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\]"
)

QUERY_SETS = [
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

    def search_papers(self, query: str, limit: int = 50, offset: int = 0):
        from src.contracts import PagedResult

        items = self.nodes[:limit]
        return PagedResult(items=items, truncated=False, fetched_count=len(items), total_estimate=len(items))

    def get_papers_batch(self, paper_ids):
        return {}

    def register_alias_merge(self, canonical_id: str, merged_node: PaperNode) -> None:
        return None


def _all_candidates(out):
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
        from src.algorithms.search_cluster import label_terms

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
        from src.algorithms.search_cluster import normalize_title_raw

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
        from src.algorithms.search_cluster import extract_lift_phrases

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
        from collections import Counter

        for queries in QUERY_SETS:
            out = search_and_cluster(FixtureBackend(default_citing_cap=6), queries, top_n_per_cluster=3)
            text = out.formatted_text
            counts = Counter(_ID_RE.findall(text))
            self.assertTrue(counts, queries)
            self.assertEqual({k: v for k, v in counts.items() if v > 1}, {}, queries)
            self.assertTrue(set(counts) <= set(_all_candidates(out)), queries)
            expected_anchors = {
                a.node.paper_id
                for c in out.clusters
                for a in (c.anchor_central, c.anchor_relevant)
                if a is not None
            }
            self.assertEqual(set(_ANCHOR_RE.findall(text)), expected_anchors, queries)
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


if __name__ == "__main__":
    unittest.main()
