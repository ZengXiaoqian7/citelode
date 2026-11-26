"""Numerical oracles, acquisition boundaries and stable ranking continuations."""

from __future__ import annotations

import gc
import math
import unittest
import weakref
from copy import deepcopy

from src.algorithms.coupling_ppr import (
    CouplingExpander,
    CouplingOptions,
    PPRConvergenceError,
    RankingSnapshotError,
    aggregate_ppr_scores,
    build_coupling_graph,
    expand_by_coupling,
    personalized_pagerank,
)
from src.backends.fixture_backend import FixtureBackend
from src.contracts import CorpusBackend, PagedResult, PaperNode, merge_paper_nodes


def paper(identifier, references=(), *, degree=0, aliases=()):
    return PaperNode(
        identifier,
        identifier,
        references=list(references),
        cited_by_count=degree,
        aliases=list(aliases),
    )


class MemoryBackend(CorpusBackend):
    """Small explicit corpus; no algorithm-specific answers or precomputed scores."""

    def __init__(self, papers, citing_cap=None):
        self.papers = {node.paper_id: deepcopy(node) for node in papers}
        self.aliases = {
            alias: node.paper_id
            for node in papers
            for alias in (node.paper_id, *node.aliases)
        }
        self.citing_cap = citing_cap
        self.calls = []
        self.fail = False

    def search_papers(self, query, limit=50, date_to=None):
        return PagedResult([])

    def resolve_papers(self, identifiers):
        self.calls.append(("resolve", tuple(identifiers)))
        return {
            value: deepcopy(self.papers[self.aliases[value]])
            for value in identifiers
            if value in self.aliases
        }

    def get_papers_batch(self, paper_ids):
        self.calls.append(("batch", tuple(paper_ids)))
        return {
            value: deepcopy(self.papers[self.aliases[value]])
            for value in paper_ids
            if value in self.aliases
        }

    def get_citing_papers(self, paper_ids, limit=100, date_to=None):
        self.calls.append(("citing", tuple(paper_ids)))
        if self.fail:
            raise OSError("synthetic backend request failure")
        targets = {self.aliases.get(value, value) for value in paper_ids}
        nodes = [
            deepcopy(node)
            for key, node in sorted(self.papers.items())
            if targets & {self.aliases.get(ref, ref) for ref in node.references}
        ]
        cap = min(limit, self.citing_cap) if self.citing_cap is not None else limit
        return PagedResult(
            nodes[:cap],
            truncated=len(nodes) > cap,
            total_estimate=len(nodes),
            source_note="synthetic citing scope",
        )

    def get_paper_passages(self, paper_id):
        return PagedResult([], source_note="no_text_available")

    def register_alias_merge(self, canonical_id, merged_node):
        self.papers[canonical_id] = deepcopy(merged_node)
        for alias in (canonical_id, *merged_node.aliases):
            self.aliases[alias] = canonical_id


def small_corpus():
    return MemoryBackend(
        [
            paper("oa:S", ["oa:R"], aliases=["arxiv:1111.11111"]),
            paper("oa:A", ["oa:R"]),
            paper("oa:B", ["oa:R"]),
            paper("oa:C", ["oa:R"]),
            paper("oa:R", degree=20),
        ]
    )


class TestCouplingNumerics(unittest.TestCase):
    def test_two_node_ppr_matches_exact_stationary_solution(self):
        result = personalized_pagerank({"s": {"a": 1}, "a": {"s": 1}}, "s")
        self.assertAlmostEqual(result["s"], 4 / 7, places=11)
        self.assertAlmostEqual(result["a"], 3 / 7, places=11)
        self.assertAlmostEqual(sum(result.values()), 1.0, places=14)

    def test_weighted_star_matches_exact_solution_and_keeps_disconnected_zero(self):
        result = personalized_pagerank(
            {"s": {"a": 1, "b": 3}, "a": {"s": 1}, "b": {"s": 3}, "u": {}}, "s"
        )
        for key, expected in {"s": 4 / 7, "a": 3 / 28, "b": 9 / 28, "u": 0}.items():
            self.assertAlmostEqual(result[key], expected, places=11)

    def test_dangling_mass_returns_to_seed_in_directed_graph(self):
        result = personalized_pagerank({"s": {"a": 1}, "a": {}}, "s")
        self.assertAlmostEqual(result["s"], 4 / 7, places=11)
        self.assertAlmostEqual(result["a"], 3 / 7, places=11)
        self.assertEqual(
            personalized_pagerank({"s": {}, "u": {}}, "s"), {"s": 1.0, "u": 0.0}
        )

    def test_zero_continuation_and_nonconvergence_are_explicit(self):
        graph = {"s": {"a": 1}, "a": {"s": 1}}
        self.assertEqual(
            personalized_pagerank(graph, "s", continuation_probability=0),
            {"a": 0.0, "s": 1.0},
        )
        with self.assertRaises(PPRConvergenceError):
            personalized_pagerank(graph, "s", max_iterations=1)

    def test_invalid_probability_weights_and_endpoints_are_rejected(self):
        for graph in (
            {"s": {"a": 1}},
            {"s": {"s": -1}},
            {"s": {"s": float("nan")}},
            {"s": {"s": True}},
        ):
            with self.subTest(graph=graph), self.assertRaises(ValueError):
                personalized_pagerank(graph, "s")
        for kwargs in (
            {"continuation_probability": 1},
            {"continuation_probability": -0.1},
            {"tolerance": 0},
            {"max_iterations": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                personalized_pagerank({"s": {}}, "s", **kwargs)

    def test_single_seed_aggregation_reduces_to_its_ppr(self):
        vector = {"a": 0.1, "b": 0.9, "c": 0.0}
        for key, expected in vector.items():
            self.assertAlmostEqual(
                aggregate_ppr_scores([vector])[key], expected, places=14
            )

    def test_multiseed_aggregation_rewards_overlap_and_isolates_sum_ablation(self):
        vectors = [{"a": 0.25, "b": 0.0}, {"a": 0.25, "b": 1.0}]
        self.assertEqual(aggregate_ppr_scores(vectors), {"a": 1.0, "b": 1.0})
        self.assertEqual(aggregate_ppr_scores(vectors, "sum"), {"a": 0.5, "b": 1.0})
        self.assertEqual(aggregate_ppr_scores([]), {})
        with self.assertRaises(ValueError):
            aggregate_ppr_scores([{"a": -1}])

    def test_shared_reference_weights_use_global_degrees_and_deduplicate_references(
        self,
    ):
        nodes = {
            node.paper_id: node
            for node in [paper("s", ["r", "h", "r"]), paper("a", ["r", "h"])]
        }
        graph = build_coupling_graph(nodes, {"r": 0, "h": 50000}, normalization="none")
        expected = 1 + 1 / math.log(math.e + 50000)
        self.assertAlmostEqual(graph.adjacency["s"]["a"], expected)
        self.assertEqual(graph.adjacency["s"]["a"], graph.adjacency["a"]["s"])
        self.assertEqual(graph.shared_references[("a", "s")], ("h", "r"))
        self.assertEqual(graph.degree_notes, [])
        self.assertEqual(
            build_coupling_graph(
                nodes, degree_penalty=False, normalization="none"
            ).adjacency["s"]["a"],
            2,
        )

    def test_missing_degree_uses_observed_lower_bound_instead_of_real_zero(self):
        nodes = {
            node.paper_id: node
            for node in [paper("s", ["missing"]), paper("a", ["missing"])]
        }
        graph = build_coupling_graph(nodes, normalization="none")
        self.assertAlmostEqual(graph.adjacency["s"]["a"], 1 / math.log(math.e + 2))
        self.assertIn("missing=2", graph.degree_notes[0])
        known = build_coupling_graph(nodes, {"missing": 0}, normalization="none")
        self.assertEqual(known.adjacency["s"]["a"], 1)
        self.assertEqual(known.degree_notes, [])

    def test_hub_penalty_changes_ranking_on_the_same_candidate_graph(self):
        nodes = {
            node.paper_id: node
            for node in [
                paper("s", ["r", "h"]),
                paper("niche", ["r"]),
                paper("hub_peer", ["h"]),
            ]
        }
        weighted = build_coupling_graph(nodes, {"r": 0, "h": 50000}, normalization="none")
        plain = build_coupling_graph(nodes, degree_penalty=False, normalization="none")
        scores = personalized_pagerank(weighted.adjacency, "s")
        unweighted = personalized_pagerank(plain.adjacency, "s")
        self.assertGreater(scores["niche"], scores["hub_peer"])
        self.assertAlmostEqual(unweighted["niche"], unweighted["hub_peer"])

    def test_direct_citations_and_coupling_contributions_are_both_visible(self):
        nodes = {
            node.paper_id: node
            for node in [paper("s", ["a", "r", "s"]), paper("a", ["r"])]
        }
        graph = build_coupling_graph(nodes, {"r": 0}, normalization="none")
        self.assertEqual(graph.adjacency["s"]["a"], 2)
        self.assertNotIn("s", graph.adjacency["s"])
        self.assertEqual(
            {edge.edge_type for edge in graph.trace_edges}, {"cites", "bib_coupling"}
        )
        self.assertAlmostEqual(
            sum(edge.weight for edge in graph.trace_edges), graph.adjacency["s"]["a"]
        )


class TestCouplingAcquisition(unittest.TestCase):
    def test_fixture_discovers_zero_citation_peer_through_niche_foundation(self):
        result = expand_by_coupling(FixtureBackend(), ["oa:W_MAGICPIG"], limit=100)
        peer = next(
            item for item in result.items if item.node.paper_id == "arxiv:2611.09981"
        )
        self.assertEqual(peer.node.cited_by_count, 0)
        self.assertIn("oa:W_NICHE_ANGULAR_LSH", peer.shared_reference_ids)
        self.assertNotIn("oa:W_MAGICPIG", peer.node.references)
        self.assertTrue(
            any(edge.edge_type == "bib_coupling" for edge in result.trace_edges)
        )

    def test_excludes_filter_output_without_changing_scores_or_propagation(self):
        backend = FixtureBackend()
        # Fixture starts with two versions; Tool 1 normally registers this merge.
        versions = backend.get_papers_batch(["oa:W_H2O_CONF", "arxiv:2306.14048"])
        merged = merge_paper_nodes(
            versions["oa:W_H2O_CONF"], versions["arxiv:2306.14048"]
        )
        backend.register_alias_merge(merged.paper_id, merged)
        full = expand_by_coupling(backend, ["oa:W_MAGICPIG"], limit=100)
        filtered = expand_by_coupling(
            backend, ["oa:W_MAGICPIG"], ["arxiv:2306.14048"], limit=100
        )
        self.assertNotIn(
            "oa:W_H2O_CONF", [item.node.paper_id for item in filtered.items]
        )
        self.assertIn("oa:W_H2O_CONF", [node.paper_id for node in filtered.trace_nodes])
        expected = {item.node.paper_id: item.score for item in full.items}
        for item in filtered.items:
            self.assertEqual(item.score, expected[item.node.paper_id])
        self.assertEqual(full.trace_edges, filtered.trace_edges)

    def test_seed_aliases_and_duplicates_do_not_add_extra_personalization_vectors(self):
        backend = small_corpus()
        one = CouplingExpander(backend).expand(["oa:S"], limit=100)
        duplicate = CouplingExpander(backend).expand(
            ["arxiv:1111.11111", "oa:S", "oa:S"], limit=100
        )
        self.assertEqual(
            [(item.node.paper_id, item.score) for item in one.items],
            [(item.node.paper_id, item.score) for item in duplicate.items],
        )
        self.assertNotIn("oa:S", [item.node.paper_id for item in duplicate.items])

    def test_reference_aliases_are_canonicalized_before_coupling(self):
        backend = MemoryBackend(
            [
                paper("oa:S", ["s2:old"]),
                paper("oa:A", ["oa:R"]),
                paper("oa:R", aliases=["s2:old"], degree=5),
            ]
        )
        result = CouplingExpander(backend).expand(["oa:S"], limit=100)
        target = next(item for item in result.items if item.node.paper_id == "oa:A")
        self.assertEqual(target.shared_reference_ids, ["oa:R"])

    def test_unknown_reference_metadata_is_retained_and_flagged_without_fake_paper(
        self,
    ):
        backend = MemoryBackend(
            [paper("oa:S", ["oa:unknown"]), paper("oa:A", ["oa:unknown"])]
        )
        result = CouplingExpander(backend).expand(["oa:S"], limit=100)
        self.assertEqual([item.node.paper_id for item in result.items], ["oa:A"])
        self.assertEqual(result.items[0].shared_reference_ids, ["oa:unknown"])
        self.assertNotIn("oa:unknown", [node.paper_id for node in result.trace_nodes])
        # Degree lower bounds are informational: kept as notes, not source truncation.
        self.assertFalse(result.truncated)
        self.assertTrue(
            any(
                "observed_local_lower_bound" in note for note in result.truncation_notes
            )
        )

    def test_foundation_cutoff_boundary_and_each_query_scope_are_explicit(self):
        backend = MemoryBackend(
            [
                paper("oa:S", ["oa:R", "oa:H"]),
                paper("oa:R", degree=10000),
                paper("oa:H", degree=10001),
            ]
        )
        result = CouplingExpander(backend).expand(["oa:S"])
        queries = [call[1] for call in backend.calls if call[0] == "citing"]
        self.assertIn(("oa:R",), queries)
        self.assertNotIn(("oa:H",), queries)
        self.assertFalse(result.truncated)

    def test_live_backend_policy_skips_zero_citation_foundations_but_retains_coupling_refs(self):
        backend = MemoryBackend(
            [
                paper("oa:S", ["oa:ZERO", "oa:LIVE"]),
                paper("oa:ZERO", degree=0),
                paper("oa:LIVE", degree=3),
                paper("oa:PEER", ["oa:ZERO", "oa:LIVE"]),
            ]
        )
        backend.skip_zero_citation_foundations = True
        result = CouplingExpander(backend).expand(["oa:S"])
        queries = [call[1] for call in backend.calls if call[0] == "citing"]
        self.assertIn(("oa:LIVE",), queries)
        self.assertNotIn(("oa:ZERO",), queries)
        self.assertTrue(
            any("zero-citation references not expanded: 1" in n for n in result.truncation_notes)
        )
        peer = next(i for i in result.items if i.node.paper_id == "oa:PEER")
        self.assertEqual(peer.shared_reference_ids, ["oa:LIVE", "oa:ZERO"])

    def test_bridge_budget_and_upstream_truncation_do_not_become_hidden_complete_graphs(
        self,
    ):
        backend = MemoryBackend(
            [
                paper("oa:S", ["oa:R", "oa:Q"]),
                paper("oa:R", degree=0),
                paper("oa:Q", degree=1),
                paper("oa:A", ["oa:R"]),
                paper("oa:B", ["oa:R"]),
            ],
            citing_cap=1,
        )
        result = CouplingExpander(
            backend, CouplingOptions(bridge_reference_limit=1)
        ).expand(["oa:S"], limit=100)
        self.assertTrue(result.truncated)
        self.assertTrue(
            any("bridge_reference_limit" in note for note in result.truncation_notes)
        )
        self.assertTrue(
            any("bridge_citations" in note for note in result.truncation_notes)
        )
        self.assertEqual(result.remaining_count, 0)

    def test_backend_failure_propagates_and_does_not_cache_a_success(self):
        backend = small_corpus()
        engine = CouplingExpander(backend)
        backend.fail = True
        with self.assertRaisesRegex(OSError, "synthetic"):
            engine.expand(["oa:S"])
        backend.fail = False
        self.assertTrue(engine.expand(["oa:S"]).items)

    def test_duplicate_citing_records_union_references_instead_of_last_record_wins(
        self,
    ):
        class DuplicateBackend(MemoryBackend):
            def get_citing_papers(self, paper_ids, limit=100, date_to=None):
                return PagedResult(
                    [paper("oa:A", ["oa:R"]), paper("oa:A", ["oa:Q"])], total_estimate=2
                )

        backend = DuplicateBackend(
            [paper("oa:S", ["oa:R", "oa:Q"]), paper("oa:R"), paper("oa:Q")]
        )
        result = CouplingExpander(backend).expand(["oa:S"])
        candidate = next(item for item in result.items if item.node.paper_id == "oa:A")
        self.assertEqual(candidate.node.references, ["oa:Q", "oa:R"])
        self.assertEqual(candidate.shared_reference_ids, ["oa:Q", "oa:R"])

    def test_isolated_seed_returns_honest_empty_result(self):
        result = CouplingExpander(MemoryBackend([paper("oa:S")])).expand(["oa:S"])
        self.assertEqual(result.items, [])
        self.assertEqual(result.remaining_count, 0)
        self.assertIn("No recommendations", result.formatted_text)
        self.assertFalse(result.truncated)

    def test_text_shows_reference_examples_but_preserves_all_structured_support(self):
        references = [f"oa:R{index:02d}" for index in range(10)]
        backend = MemoryBackend(
            [
                paper("oa:S", references),
                paper("oa:A", references),
                *[paper(ref) for ref in references],
            ]
        )
        result = CouplingExpander(backend).expand(["oa:S"], limit=100)
        candidate = next(item for item in result.items if item.node.paper_id == "oa:A")
        self.assertEqual(candidate.shared_reference_ids, references)
        # Text names shared foundations by title (never bracketed IDs), two at most.
        self.assertIn(
            "Shared foundations: oa:R00; oa:R01 (+8 more)", result.formatted_text
        )
        self.assertNotIn("Shared foundations: [", result.formatted_text)

    def test_unknown_seeds_and_invalid_inputs_fail_before_misleading_output(self):
        engine = CouplingExpander(small_corpus())
        for seeds, kwargs in (
            ([], {}),
            ("oa:S", {}),
            ([""], {}),
            (["oa:S"], {"limit": 0}),
            (["oa:S"], {"offset": -1}),
            (["oa:S"], {"exclude_ids": "oa:A"}),
            (["oa:S"], {"limit": True}),
            (["oa:unknown"], {}),
        ):
            with (
                self.subTest(seeds=seeds, kwargs=kwargs),
                self.assertRaises(ValueError),
            ):
                engine.expand(seeds, **kwargs)


class TestCouplingSnapshots(unittest.TestCase):
    def test_pages_slice_one_frozen_ranking_without_new_backend_reads(self):
        backend = small_corpus()
        engine = CouplingExpander(backend)
        full = engine.expand(["oa:S"], limit=100)
        calls = deepcopy(backend.calls)
        first = engine.expand(["oa:S"], limit=2)
        backend.papers["oa:D"] = paper("oa:D", ["oa:R"])
        second = engine.expand(["oa:S"], offset=2, limit=100)
        self.assertEqual(first.ranking_snapshot_id, second.ranking_snapshot_id)
        self.assertEqual(
            [item.node.paper_id for item in first.items + second.items],
            [item.node.paper_id for item in full.items],
        )
        self.assertEqual(backend.calls, calls)
        self.assertEqual(first.remaining_count, len(second.items))
        self.assertFalse(first.truncated)

    def test_result_mutation_cannot_poison_cached_ranking_or_trace(self):
        engine = CouplingExpander(small_corpus())
        result = engine.expand(["oa:S"])
        expected = result.to_dict()
        result.items[0].score = 999
        result.items[0].node.references.append("corruption")
        result.trace_nodes[0].title = "corruption"
        result.trace_edges.clear()
        self.assertEqual(engine.expand(["oa:S"]).to_dict(), expected)

    def test_missing_expired_and_changed_request_snapshots_require_first_page(self):
        clock = [0.0]
        engine = CouplingExpander(
            small_corpus(), snapshot_ttl_seconds=10, clock=lambda: clock[0]
        )
        with self.assertRaises(RankingSnapshotError):
            engine.expand(["oa:S"], offset=1)
        first = engine.expand(["oa:S"])
        with self.assertRaises(RankingSnapshotError):
            engine.expand(["oa:S"], ["oa:A"], offset=1)
        clock[0] = 10.0
        with self.assertRaises(RankingSnapshotError):
            engine.expand(["oa:S"], offset=1)
        self.assertNotEqual(
            engine.expand(["oa:S"]).ranking_snapshot_id, first.ranking_snapshot_id
        )

    def test_cache_eviction_and_new_backend_instance_do_not_silently_recompute_pages(
        self,
    ):
        engine = CouplingExpander(small_corpus(), max_snapshots=1)
        engine.expand(["oa:S"])
        engine.expand(["oa:A"])
        with self.assertRaises(RankingSnapshotError):
            engine.expand(["oa:S"], offset=1)
        expand_by_coupling(small_corpus(), ["oa:S"])
        with self.assertRaises(RankingSnapshotError):
            expand_by_coupling(small_corpus(), ["oa:S"], offset=1)

    def test_snapshot_ttl_starts_after_slow_acquisition_completes(self):
        clock = [0.0]

        class SlowBackend(MemoryBackend):
            def get_citing_papers(self, paper_ids, limit=100, date_to=None):
                clock[0] += 20
                return super().get_citing_papers(paper_ids, limit, date_to)

        source = small_corpus()
        engine = CouplingExpander(
            SlowBackend(list(source.papers.values())),
            snapshot_ttl_seconds=10,
            clock=lambda: clock[0],
        )
        first = engine.expand(["oa:S"])
        self.assertGreater(clock[0], 10)
        second = engine.expand(["oa:S"], offset=1)
        self.assertEqual(second.ranking_snapshot_id, first.ranking_snapshot_id)

    def test_seed_order_and_duplicate_input_have_one_default_snapshot(self):
        backend = small_corpus()
        first = expand_by_coupling(backend, ["oa:S", "oa:A"])
        second = expand_by_coupling(backend, ["oa:A", "oa:S", "oa:S"], offset=1)
        self.assertEqual(first.ranking_snapshot_id, second.ranking_snapshot_id)

    def test_default_cache_accepts_unhashable_backend_and_does_not_keep_it_alive(self):
        class UnhashableBackend(MemoryBackend):
            __hash__ = None

        source = small_corpus()
        backend = UnhashableBackend(list(source.papers.values()))
        first = expand_by_coupling(backend, ["oa:S"], limit=1)
        self.assertEqual(
            expand_by_coupling(backend, ["oa:S"], offset=1).ranking_snapshot_id,
            first.ranking_snapshot_id,
        )
        owner = weakref.ref(backend)
        del backend
        gc.collect()
        self.assertIsNone(owner())

    def test_options_and_cache_settings_reject_unsafe_numeric_values(self):
        for values in (
            {"bridge_reference_limit": -1},
            {"citing_limit": 0},
            {"degree_penalty": 1},
            {"aggregation": "unknown"},
            {"continuation_probability": float("nan")},
            {"continuation_probability": 1},
            {"tolerance": 0},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                CouplingOptions(**values)
        for values in ({"snapshot_ttl_seconds": 0}, {"max_snapshots": 0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                CouplingExpander(small_corpus(), **values)


if __name__ == "__main__":
    unittest.main()
