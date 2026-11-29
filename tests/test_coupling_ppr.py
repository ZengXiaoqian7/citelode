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
from src.backends.live_http import LiveRequestError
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


def _merge_w1_coupling_tests():
    return None


def _w1_paper(identifier, references=(), *, degree=0, title=None, venue="", abstract=""):
    return PaperNode(
        identifier,
        title if title is not None else identifier,
        references=list(references),
        cited_by_count=degree,
        venue=venue,
        abstract=abstract,
    )


class _CountingBackend(MemoryBackend):
    """Records `calls`, `batched_ids`, and optional synthetic `citing_cost` on top of MemoryBackend."""

    def __init__(self, papers, clock=None, citing_cost=0.0):
        super().__init__(papers)
        self.batched_ids = []
        self.clock = clock
        self.citing_cost = citing_cost

    def get_papers_batch(self, paper_ids):
        self.batched_ids.extend(paper_ids)
        return super().get_papers_batch(paper_ids)

    def get_citing_papers(self, paper_ids, limit=100, date_to=None):
        if self.clock is not None:
            self.clock[0] += self.citing_cost
        return super().get_citing_papers(paper_ids, limit=limit, date_to=date_to)


_LEGACY_W1 = CouplingOptions(
    normalization="none",
    hub_ref_max_candidates=None,
    collapse_sibling_chapters=False,
    survey_penalty=1.0,
    time_budget_s=None,
    group_page_by_relation=False,
    min_coupling_share=0.0,
)


def _candidate_lines(text):
    return [
        line
        for line in text.splitlines()
        if not line.startswith(("Observation note:", "(+"))
    ]


class TestSaltonNormalization(unittest.TestCase):
    def test_salton_divides_coupling_channel_by_reference_list_lengths(self):
        nodes = {
            n.paper_id: n
            for n in [_w1_paper("s", ["r1", "r2", "r3", "r4"]), _w1_paper("a", ["r1", "r2"])]
        }
        degrees = {f"r{i}": 0 for i in range(1, 5)}
        raw = build_coupling_graph(nodes, degrees, normalization="none")
        salton = build_coupling_graph(nodes, degrees, normalization="salton")
        self.assertEqual(raw.adjacency["s"]["a"], 2)
        self.assertAlmostEqual(salton.adjacency["s"]["a"], 2 / math.sqrt(4 * 2))
        self.assertEqual(salton.shared_references[("a", "s")], ("r1", "r2"))

    def test_salton_normalizes_both_channels_on_the_same_pair_scale(self):
        nodes = {n.paper_id: n for n in [_w1_paper("s", ["a", "r"]), _w1_paper("a", ["r"])]}
        graph = build_coupling_graph(nodes, {"r": 0}, normalization="salton")
        self.assertAlmostEqual(graph.adjacency["s"]["a"], 2 / math.sqrt(2))
        cites = [e for e in graph.trace_edges if e.edge_type == "cites"]
        self.assertEqual([e.weight for e in cites], [1 / math.sqrt(2)])

    def test_salton_demotes_long_reference_lists_that_tie_without_it(self):
        long_refs = ["r1", "r2", *[f"x{i}" for i in range(38)]]
        nodes = {
            n.paper_id: n
            for n in [
                _w1_paper("s", ["r1", "r2"]),
                _w1_paper("focused", ["r1", "r2"]),
                _w1_paper("sprawling", long_refs),
            ]
        }
        degrees = {"r1": 0, "r2": 0}
        plain = personalized_pagerank(
            build_coupling_graph(nodes, degrees, normalization="none").adjacency, "s"
        )
        salton = personalized_pagerank(
            build_coupling_graph(nodes, degrees, normalization="salton").adjacency, "s"
        )
        self.assertAlmostEqual(plain["focused"], plain["sprawling"])
        self.assertGreater(salton["focused"], 2 * salton["sprawling"])

    def test_default_options_are_production_choices(self):
        options = CouplingOptions()
        self.assertEqual(options.min_coupling_share, 0.0)
        self.assertEqual(options.normalization, "salton")
        self.assertEqual(options.hub_ref_max_candidates, 150)
        self.assertTrue(options.collapse_sibling_chapters)
        self.assertEqual(options.survey_penalty, 0.5)
        self.assertEqual(options.time_budget_s, 45.0)
        self.assertEqual((options.citing_limit, options.bridge_reference_limit), (40, 10))
        self.assertGreater(options.hub_ref_max_candidates, options.citing_limit)


class TestHubPruning(unittest.TestCase):
    def test_reference_shared_by_too_many_papers_is_skipped_for_pairs(self):
        nodes = {
            n.paper_id: n
            for n in [
                _w1_paper("s", ["h", "r"]),
                _w1_paper("a", ["h", "r"]),
                *[_w1_paper(f"p{i}", ["h"]) for i in range(3)],
            ]
        }
        graph = build_coupling_graph(
            nodes, {"h": 0, "r": 0}, normalization="none", hub_ref_max_candidates=3
        )
        self.assertEqual(graph.pruned_hub_references, ["h"])
        self.assertEqual(graph.shared_references, {("a", "s"): ("r",)})
        self.assertEqual(graph.adjacency["p0"], {})
        unpruned = build_coupling_graph(nodes, {"h": 0, "r": 0}, normalization="none")
        self.assertEqual(unpruned.pruned_hub_references, [])
        self.assertEqual(unpruned.adjacency["s"]["a"], 2)

    def test_expansion_notes_hub_pruning_once_without_marking_truncation(self):
        papers = [
            _w1_paper("oa:S", ["oa:F", "oa:H"]),
            _w1_paper("oa:F", degree=3),
            _w1_paper("oa:H", degree=50),
            *[_w1_paper(f"oa:P{i}", ["oa:F", "oa:H"], title=f"Peer {i}") for i in range(4)],
            *[_w1_paper(f"oa:Q{i}", ["oa:H"], title=f"Hub follower {i}") for i in range(4)],
        ]
        options = CouplingOptions(hub_ref_max_candidates=5)
        result = CouplingExpander(_CountingBackend(papers), options).expand(
            ["oa:S"], limit=100
        )
        hub_notes = [n for n in result.truncation_notes if "hub_ref_max_candidates" in n]
        self.assertEqual(len(hub_notes), 1)
        self.assertFalse(result.truncated)
        peer = next(i for i in result.items if i.node.paper_id == "oa:P0")
        self.assertEqual(peer.shared_reference_ids, ["oa:F", "oa:H"])
        self.assertFalse(
            any(
                e.edge_type == "bib_coupling" and e.shared_via == "oa:H"
                and "oa:Q0" in (e.source, e.target)
                for e in result.trace_edges
            )
        )


def _encyclopedia_corpus():
    book_refs = [f"oa:B{i}" for i in range(10)]
    papers = [_w1_paper("oa:S", book_refs, title="Seed retrieval paper")]
    papers += [_w1_paper(ref, degree=5, title=f"Foundation {ref}") for ref in book_refs]
    papers += [
        _w1_paper(
            f"oa:CH{i}",
            book_refs,
            title=f"Encyclopedia of IR, chapter {i}",
            venue="Encyclopedia of Information Retrieval",
        )
        for i in range(10)
    ]
    papers += [
        _w1_paper(
            f"oa:P{i}",
            [book_refs[i], book_refs[(i + 1) % 10], f"oa:U{i}a", f"oa:U{i}b"],
            title=f"Independent peer {i}",
        )
        for i in range(6)
    ]
    return papers


class TestSiblingCollapse(unittest.TestCase):
    def test_q5_chapters_fill_the_top_ten_without_collapse(self):
        result = CouplingExpander(_CountingBackend(_encyclopedia_corpus()), _LEGACY_W1).expand(
            ["oa:S"], limit=10
        )
        ids = [item.node.paper_id for item in result.items]
        self.assertTrue(all(pid.startswith("oa:CH") for pid in ids), ids)
        self.assertEqual(len({item.score for item in result.items}), 1)

    def test_identical_chapter_records_collapse_to_one_representative(self):
        result = CouplingExpander(_CountingBackend(_encyclopedia_corpus())).expand(
            ["oa:S"], limit=10
        )
        ids = [item.node.paper_id for item in result.items]
        chapters = [pid for pid in ids if pid.startswith("oa:CH")]
        self.assertEqual(len(chapters), 1)
        self.assertGreaterEqual(sum(pid.startswith("oa:P") for pid in ids), 4)
        representative = next(i for i in result.items if i.node.paper_id in chapters)
        self.assertIn("sibling_group", representative.flags)
        self.assertEqual(len(representative.sibling_ids), 9)
        self.assertIn(
            "(+9 sibling records sharing the same reference list)",
            result.formatted_text,
        )
        for sibling in representative.sibling_ids:
            self.assertNotIn(f"[{sibling}]", result.formatted_text)
        self.assertTrue(
            any("sibling_collapse" in n for n in result.truncation_notes)
        )
        only = CouplingExpander(_CountingBackend(_encyclopedia_corpus())).expand(
            ["oa:S"], limit=10, relation_filter="coupling_only"
        )
        self.assertEqual(
            sorted(i.node.paper_id for i in only.items),
            ["oa:CH0", *[f"oa:P{i}" for i in range(6)]],
        )

    def test_coupling_only_share_floor_without_burying_direct_neighbours(self):
        options = CouplingOptions(min_coupling_share=0.5)
        full = CouplingExpander(_CountingBackend(_encyclopedia_corpus()), options).expand(
            ["oa:S"], limit=100
        )
        ranked = sorted(full.items, key=lambda i: (-i.score, i.node.paper_id))
        top = CouplingExpander(
            _CountingBackend(_encyclopedia_corpus()), options
        ).expand(["oa:S"], limit=6)
        self.assertGreaterEqual(
            sum(i.relation == "coupling_only" for i in top.items), 3
        )
        self.assertTrue(any(i.relation == "cited_by_seed" for i in full.items))
        self.assertEqual(top.items[0].relation, "coupling_only")
        self.assertEqual(
            {i.node.paper_id for i in full.items}, {i.node.paper_id for i in ranked}
        )
        pure = CouplingExpander(
            _CountingBackend(_encyclopedia_corpus()),
            CouplingOptions(min_coupling_share=0.0, group_page_by_relation=False),
        ).expand(["oa:S"], limit=100)
        self.assertEqual(
            [i.node.paper_id for i in pure.items], [i.node.paper_id for i in ranked]
        )

    def test_short_lists_and_different_venues_are_not_collapsed(self):
        refs = [f"oa:B{i}" for i in range(10)]
        papers = [
            _w1_paper("oa:S", refs),
            *[_w1_paper(r, degree=1) for r in refs],
            _w1_paper("oa:X", refs, venue="Venue One"),
            _w1_paper("oa:Y", refs, venue="Venue Two"),
            _w1_paper("oa:Z1", refs[:3]),
            _w1_paper("oa:Z2", refs[:3]),
        ]
        result = CouplingExpander(_CountingBackend(papers)).expand(["oa:S"], limit=100)
        ids = {item.node.paper_id for item in result.items}
        self.assertTrue({"oa:X", "oa:Y", "oa:Z1", "oa:Z2"} <= ids)
        self.assertFalse(any(item.sibling_ids for item in result.items))


class TestSurveyPenalty(unittest.TestCase):
    def corpus(self):
        return [
            _w1_paper("oa:S", ["oa:F1", "oa:F2"]),
            _w1_paper("oa:F1", degree=2),
            _w1_paper("oa:F2", degree=2),
            _w1_paper("oa:A", ["oa:F1", "oa:F2"], title="Sparse attention for KV caches"),
            _w1_paper(
                "oa:B",
                ["oa:F1", "oa:F2"],
                title="KV Cache Compression: A Comprehensive Survey",
            ),
        ]

    def test_survey_titles_are_flagged_and_down_weighted(self):
        result = CouplingExpander(_CountingBackend(self.corpus())).expand(
            ["oa:S"], limit=100
        )
        by_id = {item.node.paper_id: item for item in result.items}
        self.assertEqual(by_id["oa:B"].flags, ["survey"])
        self.assertAlmostEqual(by_id["oa:B"].score, 0.5 * by_id["oa:A"].score)
        ids = [item.node.paper_id for item in result.items]
        self.assertLess(ids.index("oa:A"), ids.index("oa:B"))
        self.assertIn("[survey]", result.formatted_text)

    def test_penalty_of_one_flags_without_changing_scores(self):
        result = CouplingExpander(
            _CountingBackend(self.corpus()), CouplingOptions(survey_penalty=1.0)
        ).expand(["oa:S"], limit=100)
        by_id = {item.node.paper_id: item for item in result.items}
        self.assertEqual(by_id["oa:B"].flags, ["survey"])
        self.assertEqual(by_id["oa:B"].score, by_id["oa:A"].score)

    def test_survey_title_heuristic(self):
        from src.algorithms.coupling_ppr import is_survey_title

        for title in (
            "A Survey on Efficient Inference",
            "Large Language Models: A Review",
            "An Overview of Retrieval",
            "Tutorial on Graph Mining",
            "A comprehensive study of KV caches",
            "A Systematic Literature Mapping",
        ):
            self.assertTrue(is_survey_title(title), title)
        for title in ("Surveillance video retrieval", "H2O: Heavy-Hitter Oracle"):
            self.assertFalse(is_survey_title(title), title)


def _relation_corpus():
    return [
        _w1_paper("oa:S", ["oa:F", "oa:D"], title="Seed"),
        _w1_paper("oa:F", degree=3, title="Niche foundation"),
        _w1_paper("oa:D", ["oa:S"], degree=4, title="Mutual neighbour"),
        _w1_paper("oa:A", ["oa:F", "oa:U1"], title="Coupling-only peer A", abstract=(
            "Short context. We propose a sketch-based cache that needs no training. "
            "More detail follows."
        )),
        _w1_paper("oa:A2", ["oa:F", "oa:U2"], title="Coupling-only peer A2"),
        _w1_paper("oa:B", ["oa:S", "oa:F"], title="Citing paper B"),
    ]


class TestRelationLabels(unittest.TestCase):
    def test_relations_follow_seed_reference_lists_and_citing_observations(self):
        result = CouplingExpander(_CountingBackend(_relation_corpus())).expand(
            ["oa:S"], limit=100
        )
        relations = {item.node.paper_id: item.relation for item in result.items}
        self.assertEqual(
            relations,
            {
                "oa:A": "coupling_only",
                "oa:A2": "coupling_only",
                "oa:B": "cites_seed",
                "oa:F": "cited_by_seed",
                "oa:D": "cites_and_cited_by_seed",
            },
        )
        roles = {node.paper_id: node.role for node in result.trace_nodes}
        self.assertEqual(roles["oa:S"], "seed")
        self.assertEqual(roles["oa:A"], "coupling_only")
        self.assertEqual(roles["oa:F"], "bridge")
        peer = next(i for i in result.items if i.node.paper_id == "oa:A")
        self.assertEqual(peer.shared_reference_ids, ["oa:F"])
        self.assertEqual(peer.shared_foundation_titles, ["Niche foundation"])

    def test_page_groups_coupling_only_first_and_items_follow_text_order(self):
        import re

        result = CouplingExpander(_CountingBackend(_relation_corpus())).expand(
            ["oa:S"], limit=100
        )
        text = result.formatted_text
        same = text.index("## Same foundations, no direct citation link (2)")
        direct = text.index("## Direct neighbours of the seeds (3)")
        self.assertLess(same, direct)
        listed = re.findall(r"\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\]", "\n".join(_candidate_lines(text)))
        self.assertEqual(set(listed), {item.node.paper_id for item in result.items})
        self.assertTrue(all(
            next(item for item in result.items if item.node.paper_id == pid).relation == "coupling_only"
            for pid in listed[:2]
        ))
        self.assertIn(
            "[oa:A] Coupling-only peer A (n.d., cited by 0) — shares foundations "
            "with the seeds, no direct citation link",
            text,
        )
        self.assertIn("   Shared foundations: Niche foundation", text)
        self.assertIn(
            "   Summary: We propose a sketch-based cache that needs no training.", text
        )

    def test_coupling_only_filter_has_its_own_snapshot_and_pagination(self):
        engine = CouplingExpander(_CountingBackend(_relation_corpus()))
        engine.expand(["oa:S"], limit=1)
        with self.assertRaises(RankingSnapshotError):
            engine.expand(["oa:S"], offset=1, relation_filter="coupling_only")
        first = engine.expand(["oa:S"], limit=1, relation_filter="coupling_only")
        self.assertIn(
            "More: call expand_by_coupling again with offset=1, "
            "relation_filter=coupling_only",
            first.formatted_text,
        )
        second = engine.expand(["oa:S"], offset=1, relation_filter="coupling_only")
        self.assertEqual(first.ranking_snapshot_id, second.ranking_snapshot_id)
        ids = [i.node.paper_id for i in first.items + second.items]
        self.assertEqual(set(ids), {"oa:A", "oa:A2"})
        self.assertEqual(second.remaining_count, 0)
        with self.assertRaises(ValueError):
            engine.expand(["oa:S"], relation_filter="direct")

    def test_public_entry_accepts_filter_and_options(self):
        backend = _CountingBackend(_relation_corpus())
        result = expand_by_coupling(
            backend, ["oa:S"], relation_filter="coupling_only", options=_LEGACY_W1
        )
        self.assertEqual({i.relation for i in result.items}, {"coupling_only"})
        with self.assertRaises(ValueError):
            expand_by_coupling(backend, ["oa:S"], options={"normalization": "none"})

    def test_fixture_magicpig_zero_citation_peer_is_coupling_only(self):
        result = expand_by_coupling(
            FixtureBackend(), ["oa:W_MAGICPIG"], limit=100, relation_filter="coupling_only"
        )
        peer = next(
            i for i in result.items if i.node.paper_id == "arxiv:2611.09981"
        )
        self.assertEqual(peer.relation, "coupling_only")
        self.assertNotIn("oa:W_HASH_ATTN", [i.node.paper_id for i in result.items])

    def test_candidate_contract_defaults_remain_backward_compatible(self):
        from src.algorithms.coupling_contracts import CouplingCandidate

        node = _w1_paper("oa:X")
        legacy = CouplingCandidate(node, 0.1, ["oa:R"])
        self.assertEqual(
            (legacy.relation, legacy.flags, legacy.shared_foundation_titles),
            ("unspecified", [], []),
        )
        with self.assertRaises(ValueError):
            CouplingCandidate(node, 0.1, relation="neighbour")
        with self.assertRaises(ValueError):
            CouplingCandidate(node, 0.1, sibling_ids=["oa:X"])


class TestSeedDuplicates(unittest.TestCase):
    def corpus(self):
        refs = [f"oa:F{i}" for i in range(10)]
        title = "Learning Fine-Grained Grounded Citations for Attributed Large Language Models"
        return [
            _w1_paper("oa:SEED", refs, degree=53, title=title),
            *[_w1_paper(r, degree=3, title=f"Foundation {r}") for r in refs],
            _w1_paper("oa:DUP_TITLE", refs[:4], degree=15, title=title.upper() + "."),
            _w1_paper(
                "oa:DUP_REFS",
                refs,
                title="Learning Fine Grained Grounded Citations for Attributed Large Models",
            ),
            _w1_paper("oa:SAME_REFS", refs, title="Citation recall benchmarks for RAG"),
            _w1_paper("oa:PEER", refs[:3], title="Attribution evaluation for LLM answers"),
        ]

    def test_duplicate_records_of_seeds_are_dropped_from_output_only(self):
        result = CouplingExpander(_CountingBackend(self.corpus())).expand(
            ["oa:SEED"], limit=100
        )
        ids = [item.node.paper_id for item in result.items]
        self.assertNotIn("oa:DUP_TITLE", ids)
        self.assertNotIn("oa:DUP_REFS", ids)
        self.assertIn("oa:SAME_REFS", ids)
        self.assertIn("oa:PEER", ids)
        self.assertNotIn("[oa:DUP_TITLE]", result.formatted_text)
        notes = [n for n in result.truncation_notes if "duplicate record" in n]
        self.assertEqual(notes, ["dropped 2 duplicate record(s) of seeds"])
        self.assertFalse(result.truncated)
        self.assertIn("oa:DUP_TITLE", [n.paper_id for n in result.trace_nodes])
        self.assertTrue(
            any("oa:DUP_REFS" in (e.source, e.target) for e in result.trace_edges)
        )

    def test_duplicate_heuristic(self):
        from src.algorithms.coupling_ppr import is_duplicate_of_seed, normalized_title

        self.assertEqual(
            normalized_title("  H2O: Heavy-Hitter   Oracle! "), "h2o heavy hitter oracle"
        )
        seed = _w1_paper("oa:S", ["a", "b"], title="Same Long Specific Title")
        self.assertTrue(
            is_duplicate_of_seed(_w1_paper("oa:X", [], title="same-long specific TITLE"), seed)
        )
        short_seed = _w1_paper("oa:S2", ["a", "b"], title="Count sketch")
        self.assertFalse(
            is_duplicate_of_seed(_w1_paper("oa:X2", ["c"], title="Count sketch"), short_seed)
        )
        self.assertFalse(
            is_duplicate_of_seed(_w1_paper("oa:Y", ["a", "b"], title="Other words"), seed)
        )
        untitled = _w1_paper("oa:S", [], title="")
        self.assertFalse(is_duplicate_of_seed(_w1_paper("oa:Z", [], title=""), untitled))


class TestCostControl(unittest.TestCase):
    def corpus(self):
        papers = [
            _w1_paper("oa:S", ["oa:F1", "oa:F2"]),
            _w1_paper("oa:F1", degree=10),
            _w1_paper("oa:F2", degree=10),
        ]
        for i in range(20):
            private = [f"oa:X{i}_{k}" for k in range(15)]
            shared = [f"oa:PAIR{i // 2}"]
            papers.append(
                _w1_paper(f"oa:C{i}", [f"oa:F{1 + i % 2}", *private, *shared], degree=i)
            )
        papers += [_w1_paper(f"oa:PAIR{k}", degree=7) for k in range(10)]
        return papers

    def test_metadata_is_fetched_only_for_references_shared_by_two_papers(self):
        backend = _CountingBackend(self.corpus())
        result = CouplingExpander(backend).expand(["oa:S"], limit=100)
        known = {"oa:S", "oa:F1", "oa:F2", *(f"oa:C{i}" for i in range(20))}
        old_volume = len(
            {
                ref
                for node in self.corpus()
                if node.paper_id in known
                for ref in node.references
            }
            - known
        )
        self.assertEqual(old_volume, 20 * 15 + 10)
        new_volume = len(backend.batched_ids) - 2
        self.assertEqual(new_volume, 10)
        self.assertLess(new_volume * 20, old_volume)
        self.assertEqual(result.backend_calls, len(backend.calls))
        self.assertIn(f"Backend calls: {len(backend.calls)}.", result.formatted_text)
        pair = next(i for i in result.items if i.node.paper_id == "oa:C0")
        self.assertTrue(
            any(
                e.edge_type == "bib_coupling" and {e.source, e.target} == {"oa:C0", "oa:C1"}
                for e in result.trace_edges
            )
        )
        self.assertEqual(pair.shared_reference_ids, ["oa:F1"])

    def test_cached_pages_report_the_ranking_calls_without_new_reads(self):
        backend = _CountingBackend(self.corpus())
        engine = CouplingExpander(backend)
        first = engine.expand(["oa:S"], limit=5)
        calls = len(backend.calls)
        second = engine.expand(["oa:S"], offset=5, limit=5)
        self.assertEqual(len(backend.calls), calls)
        self.assertEqual(second.backend_calls, first.backend_calls)

    def test_time_budget_stops_foundation_expansion_with_one_note(self):
        clock = [0.0]
        papers = [
            _w1_paper("oa:S", ["oa:F1", "oa:F2", "oa:F3"]),
            *[_w1_paper(f"oa:F{i}", degree=i) for i in (1, 2, 3)],
            *[_w1_paper(f"oa:C{i}", [f"oa:F{i}", "oa:Z"]) for i in (1, 2, 3)],
            _w1_paper("oa:D", ["oa:F1", "oa:Z"]),
        ]
        backend = _CountingBackend(papers, clock=clock, citing_cost=20)
        result = CouplingExpander(
            backend, CouplingOptions(time_budget_s=30), clock=lambda: clock[0]
        ).expand(["oa:S"], limit=100)
        citing = [c[1] for c in backend.calls if c[0] == "citing"]
        self.assertEqual(citing, [("oa:S",), ("oa:F1",)])
        budget = [n for n in result.truncation_notes if "time_budget_s" in n]
        self.assertEqual(len(budget), 1)
        self.assertIn("expanded 1/3 foundations", budget[0])
        self.assertIn("skipped degree lookup for 1 shared references", budget[0])
        self.assertTrue(result.truncated)
        self.assertIn("oa:D", [i.node.paper_id for i in result.items])
        self.assertNotIn("oa:C2", [i.node.paper_id for i in result.items])

        unlimited = _CountingBackend(papers)
        full = CouplingExpander(
            unlimited, CouplingOptions(time_budget_s=None)
        ).expand(["oa:S"], limit=100)
        self.assertEqual(
            len([c for c in unlimited.calls if c[0] == "citing"]), 4
        )
        self.assertFalse(full.truncated)


class TestAgentFacingText(unittest.TestCase):
    def test_text_drops_internal_details_and_caps_notes(self):
        import re

        unknown = [f"oa:U{i}" for i in range(6)]
        book_refs = [f"oa:BK{i}" for i in range(6)]
        seed = _w1_paper("oa:S", ["oa:HUB", *unknown], title="Seed Sketch Paper")
        backend = _CountingBackend(
            [
                seed,
                _w1_paper("oa:HUB", degree=50, title="Hub Foundation"),
                _w1_paper(
                    "oa:A",
                    ["oa:HUB", *unknown, *book_refs],
                    title="Peer A",
                    venue="Handbook of IR",
                ),
                _w1_paper(
                    "oa:B",
                    ["oa:HUB", *unknown, *book_refs],
                    title="Peer B",
                    venue="Handbook of IR",
                ),
                _w1_paper("oa:C", ["oa:HUB"], title="Peer C"),
            ]
        )
        result = CouplingExpander(
            backend,
            CouplingOptions(hub_ref_max_candidates=2, max_shared_degree_lookups=1),
        ).expand(["oa:S"], limit=1)
        text = result.formatted_text
        for banned in ("Ranking snapshot", "Aggregation", "score=", "coupling-"):
            self.assertNotIn(banned, text)
        notes = [line for line in text.splitlines() if line.startswith("Observation note:")]
        self.assertEqual(len(notes), 3)
        self.assertGreater(len(result.truncation_notes), 3)
        self.assertIn(
            f"(+{len(result.truncation_notes) - 3} more notes in trace)", text
        )
        self.assertFalse(result.truncated)
        self.assertTrue(text.rstrip().endswith("again with offset=1"))
        self.assertEqual(
            re.findall(r"\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\]", "\n".join(_candidate_lines(text))),
            [item.node.paper_id for item in result.items],
        )

    def test_fixture_text_lists_only_candidates_in_brackets(self):
        import re

        result = expand_by_coupling(
            FixtureBackend(), ["oa:W_MAGICPIG", "oa:W_H2O_CONF"], limit=8
        )
        listed = re.findall(r"\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\]", "\n".join(_candidate_lines(result.formatted_text)))
        self.assertEqual(set(listed), {item.node.paper_id for item in result.items})
        self.assertEqual(len(listed), len(result.items))
        self.assertNotIn("[oa:W_MAGICPIG]", result.formatted_text)
        self.assertTrue(result.truncated)


class TestOptionValidation(unittest.TestCase):
    def test_new_options_reject_unsafe_values(self):
        for values in (
            {"normalization": "cosine"},
            {"hub_ref_max_candidates": 1},
            {"hub_ref_max_candidates": True},
            {"collapse_sibling_chapters": 1},
            {"sibling_min_references": 0},
            {"sibling_jaccard": 0},
            {"sibling_jaccard": 1.5},
            {"survey_penalty": 0},
            {"survey_penalty": 2},
            {"time_budget_s": 0},
            {"time_budget_s": float("inf")},
            {"group_page_by_relation": "yes"},
            {"min_coupling_share": -0.1},
            {"min_coupling_share": 1.5},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                CouplingOptions(**values)
        with self.assertRaises(ValueError):
            build_coupling_graph({}, normalization="cosine")


def test_arxiv_peers_with_identical_references_are_not_book_chapters():
    refs = [f"oa:B{i}" for i in range(10)]
    nodes = [_w1_paper("oa:S", refs), *[_w1_paper(r) for r in refs],
             _w1_paper("oa:X", refs, venue="arXiv"), _w1_paper("oa:Y", refs, venue="arXiv")]
    result = CouplingExpander(_CountingBackend(nodes)).expand(["oa:S"], limit=100)
    assert {"oa:X", "oa:Y"} <= {i.node.paper_id for i in result.items}
    assert not any(i.sibling_ids for i in result.items)


def test_work_type_review_is_flagged_without_title_hint():
    nodes = TestSurveyPenalty().corpus()
    nodes[-1].title = "Efficient transformer inference"
    nodes[-1].work_type = "review"
    result = CouplingExpander(_CountingBackend(nodes)).expand(["oa:S"], limit=100)
    assert next(i for i in result.items if i.node.paper_id == "oa:B").flags == ["survey"]


def test_chapter_topic_in_article_title_is_not_book_provenance():
    refs = [f"oa:B{i}" for i in range(10)]
    x = _w1_paper("oa:X", refs, venue="ACM Multimedia", title="Chapter-aware video summarization")
    y = _w1_paper("oa:Y", refs, venue="ACM Multimedia", title="Chapter boundary prediction with transformers")
    x.work_type = y.work_type = "article"
    nodes = [_w1_paper("oa:S", refs), *[_w1_paper(r) for r in refs], x, y]
    result = CouplingExpander(_CountingBackend(nodes)).expand(["oa:S"], limit=100)
    assert {"oa:X", "oa:Y"} <= {i.node.paper_id for i in result.items}


def test_grouped_page_keeps_true_score_positions():
    import re

    result = CouplingExpander(_CountingBackend(_relation_corpus())).expand(["oa:S"], limit=100)
    ranked = sorted(result.items, key=lambda i: (-i.score, i.node.paper_id))
    positions = {item.node.paper_id: i for i, item in enumerate(ranked, 1)}
    for line in _candidate_lines(result.formatted_text):
        match = re.search(r"\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\]", line)
        if match is None:
            continue
        pid = match.group(1)
        assert int(line.split(".", 1)[0]) == positions[pid]


def test_default_structured_items_retain_pure_score_ranking():
    result = CouplingExpander(FixtureBackend()).expand(["oa:W_H2O_CONF"], limit=100)
    assert result.items == sorted(result.items, key=lambda i: (-i.score, i.node.paper_id))


def test_multiseed_shared_foundations_expand_before_single_seed_low_degree_noise():
    shared_core = _w1_paper("oa:F_SHARED", degree=120, title="Core Shared Sketch Foundation")
    noise_refs = [_w1_paper(f"oa:N{i}", degree=1 + i, title=f"Peripheral note {i}") for i in range(5)]
    s1 = _w1_paper("oa:S1", ["oa:F_SHARED", *[n.paper_id for n in noise_refs]])
    s2 = _w1_paper("oa:S2", ["oa:F_SHARED"])
    peer = _w1_paper("oa:PEER_GOLD", ["oa:F_SHARED"], title="Blind-spot peer on shared foundation")
    backend = _CountingBackend([s1, s2, shared_core, *noise_refs, peer])
    result = CouplingExpander(backend, CouplingOptions(bridge_reference_limit=2)).expand(
        ["oa:S1", "oa:S2"], limit=10
    )
    citing_targets = [c[1] for c in backend.calls if c[0] == "citing"]
    assert ("oa:F_SHARED",) in citing_targets
    assert "oa:PEER_GOLD" in [i.node.paper_id for i in result.items]


def test_shared_degree_lookup_is_chunked_and_bounded_by_cap_and_clock():
    clock = [0.0]
    shared_refs = [f"oa:SH{i:03d}" for i in range(250)]
    nodes = [
        _w1_paper("oa:S", ["oa:F"]),
        _w1_paper("oa:F", degree=5),
        _w1_paper("oa:C1", ["oa:F", *shared_refs]),
        _w1_paper("oa:C2", ["oa:F", *shared_refs]),
        *[_w1_paper(r, degree=10) for r in shared_refs],
    ]

    class SlowBatchBackend(_CountingBackend):
        def get_papers_batch(self, paper_ids):
            if len(paper_ids) > 10:
                clock[0] += 25.0
            return super().get_papers_batch(paper_ids)

    backend = SlowBatchBackend(nodes, clock=clock)
    res = CouplingExpander(
        backend,
        CouplingOptions(max_shared_degree_lookups=150, time_budget_s=20.0),
        clock=lambda: clock[0],
    ).expand(["oa:S"], limit=10)
    batch_calls = [c[1] for c in backend.calls if c[0] == "batch"]
    assert len(batch_calls) == 2
    assert res.truncated
    assert any("skipped degree lookup for 150 shared references" in n for n in res.truncation_notes)


def test_exclude_ids_matches_locally_across_doi_arxiv_title_without_remote_resolve():
    seed = _w1_paper("oa:S", ["oa:F"], title="Seed Sketch Paper")
    fnd = _w1_paper("oa:F", degree=8, title="Foundation Sketch")
    c_doi = _w1_paper("oa:C_DOI", ["oa:F"], title="Candidate By DOI")
    c_doi.doi = "10.1145/3589334.3645001"
    c_arxiv = _w1_paper("oa:C_ARXIV", ["oa:F"], title="Candidate By ArXiv")
    c_arxiv.aliases = ["arxiv:2409.12345"]
    c_title = _w1_paper(
        "oa:C_TITLE", ["oa:F"], title="Excluded Title Variant: With Punctuation!"
    )
    c_keep = _w1_paper("oa:C_KEEP", ["oa:F"], title="Retained Coupling Peer")

    class StrictSeedOnlyResolveBackend(_CountingBackend):
        def resolve_papers(self, identifiers):
            if tuple(identifiers) != ("oa:S",):
                raise RuntimeError(f"Unexpected remote resolve_papers call: {identifiers!r}")
            return super().resolve_papers(identifiers)

    backend = StrictSeedOnlyResolveBackend([seed, fnd, c_doi, c_arxiv, c_title, c_keep])
    res = CouplingExpander(backend).expand(
        ["oa:S"],
        exclude_ids=[
            "oa:F",
            "doi:10.1145/3589334.3645001",
            "https://arxiv.org/abs/2409.12345v3",
            "excluded title variant with punctuation",
            "arxiv:2612.99999",  # Unindexed preprint must never trigger remote resolve or crash
        ],
        limit=20,
    )
    resolve_calls = [c for c in backend.calls if c[0] == "resolve"]
    assert len(resolve_calls) == 1
    returned_ids = [item.node.paper_id for item in res.items]
    assert returned_ids == ["oa:C_KEEP"]


def test_multiple_lower_bound_degree_notes_collapse_preserving_hub_and_sibling_diagnostics():
    from src.algorithms.coupling_ppr import build_coupling_graph

    unresolved_refs = [f"oa:EXT_UNRES_{i}" for i in range(6)]
    book_refs = [f"oa:BOOK_REF_{i}" for i in range(8)]
    seed = _w1_paper("oa:S", ["oa:F_BRIDGE", "oa:HUB_SHARED"])
    fnd = _w1_paper("oa:F_BRIDGE", degree=5)
    hub = _w1_paper("oa:HUB_SHARED", degree=50)
    ch1 = _w1_paper(
        "oa:CH1",
        ["oa:F_BRIDGE", "oa:HUB_SHARED", *unresolved_refs, *book_refs],
        venue="Handbook of Streaming Algorithms",
        title="Chapter 1: Heavy Hitters",
    )
    ch2 = _w1_paper(
        "oa:CH2",
        ["oa:F_BRIDGE", "oa:HUB_SHARED", *unresolved_refs, *book_refs],
        venue="Handbook of Streaming Algorithms",
        title="Chapter 2: Frequency Moments",
    )
    ch1.work_type = ch2.work_type = "book-chapter"
    extra_hub_holder = _w1_paper("oa:EXTRA_HUB", ["oa:F_BRIDGE", "oa:HUB_SHARED"])

    # 1. Raw CouplingGraph.degree_notes retains per-reference details
    raw_graph = build_coupling_graph(
        {"oa:CH1": ch1, "oa:CH2": ch2},
        {},
        degree_penalty=True,
    )
    assert len(raw_graph.degree_notes) >= 6

    # 2. _make_ranking collapses lower-bound flood into 1 note so hub & sibling notes stay in Top-3
    backend = _CountingBackend(
        [seed, fnd, hub, ch1, ch2, extra_hub_holder, *[_w1_paper(r) for r in book_refs]]
    )
    res = CouplingExpander(
        backend,
        CouplingOptions(hub_ref_max_candidates=2, collapse_sibling_chapters=True),
    ).expand(["oa:S"], limit=10)
    lb_notes = [n for n in res.truncation_notes if "degree_source=observed_local_lower_bound:" in n]
    assert len(lb_notes) == 1
    assert "6 unresolved references" in lb_notes[0]
    assert "hub_ref_max_candidates=2" in res.formatted_text
    assert "sibling_collapse: 1" in res.formatted_text


class _ThreadSafeCountingBackend(_CountingBackend):
    """MemoryBackend variant opting into concurrent acquisition (no artificial clock)."""

    thread_safe_acquisition = True


class _DelayedThreadSafeBackend(_ThreadSafeCountingBackend):
    """Adds controllable per-call latency to prove in-flight overlap."""

    def __init__(self, papers, delay=0.0):
        super().__init__(papers)
        self.delay = delay

    def get_citing_papers(self, paper_ids, limit=100, date_to=None):
        if self.delay:
            import time as _time

            _time.sleep(self.delay)
        return super().get_citing_papers(paper_ids, limit=limit, date_to=date_to)


def _wave_corpus(n_foundations=6):
    papers = [
        _w1_paper("oa:S", [f"oa:F{i}" for i in range(n_foundations)]),
        *[_w1_paper(f"oa:F{i}", degree=5 + i) for i in range(n_foundations)],
    ]
    for i in range(n_foundations):
        papers.append(
            _w1_paper(f"oa:C{i}", [f"oa:F{i}", "oa:F0"] if i else ["oa:F0"], degree=2)
        )
    return papers


class TestWaveAcquisition(unittest.TestCase):
    def test_parallel_output_identical_to_serial(self):
        papers = _wave_corpus()
        serial = CouplingExpander(
            _ThreadSafeCountingBackend(papers),
            CouplingOptions(time_budget_s=None, acquisition_workers=1),
        ).expand(["oa:S"], limit=20)
        parallel = CouplingExpander(
            _ThreadSafeCountingBackend(papers),
            CouplingOptions(time_budget_s=None, acquisition_workers=6),
        ).expand(["oa:S"], limit=20)
        self.assertEqual(serial.formatted_text, parallel.formatted_text)
        self.assertEqual(
            [c.node.paper_id for c in serial.items],
            [c.node.paper_id for c in parallel.items],
        )

    def test_parallel_overlap_bounds_wall_clock(self):
        import time as _time

        papers = _wave_corpus(n_foundations=6)
        backend = _DelayedThreadSafeBackend(papers, delay=0.25)
        start = _time.monotonic()
        CouplingExpander(
            backend,
            CouplingOptions(time_budget_s=None, acquisition_workers=6),
        ).expand(["oa:S"], limit=20)
        elapsed = _time.monotonic() - start
        # 7 independent citing queries x 0.25 s would exceed 1.7 s serialized;
        # overlapping them must finish well below that bound.
        self.assertLess(elapsed, 1.2)

        serial_backend = _DelayedThreadSafeBackend(papers, delay=0.1)
        serial_start = _time.monotonic()
        CouplingExpander(
            serial_backend,
            CouplingOptions(time_budget_s=None, acquisition_workers=1),
        ).expand(["oa:S"], limit=20)
        self.assertGreaterEqual(_time.monotonic() - serial_start, 0.6)

    def test_wave_error_keeps_successful_foundations(self):
        papers = _wave_corpus()
        backend = _ThreadSafeCountingBackend(papers)
        original = MemoryBackend.get_citing_papers

        def flaky(self, paper_ids, limit=100, date_to=None):
            if tuple(paper_ids) == ("oa:F2",):
                raise LiveRequestError("openalex", 429, None)
            return original(self, paper_ids, limit=limit, date_to=date_to)

        backend.get_citing_papers = flaky.__get__(backend, type(backend))
        res = CouplingExpander(
            backend,
            CouplingOptions(time_budget_s=None, acquisition_workers=6),
        ).expand(["oa:S"], limit=20)
        self.assertTrue(res.truncated)
        self.assertTrue(any("live_request_interrupted" in n for n in res.truncation_notes))
        # Successful foundations still contribute candidates despite the interruption.
        self.assertIn("oa:C0", [c.node.paper_id for c in res.items])

    def test_serial_wave_degenerates_to_legacy_budget_semantics(self):
        clock = [0.0]
        papers = [
            _w1_paper("oa:S", ["oa:F1", "oa:F2", "oa:F3"]),
            *[_w1_paper(f"oa:F{i}", degree=i) for i in (1, 2, 3)],
            *[_w1_paper(f"oa:C{i}", [f"oa:F{i}", "oa:Z"]) for i in (1, 2, 3)],
        ]
        backend = _CountingBackend(papers, clock=clock, citing_cost=20)
        backend.thread_safe_acquisition = True
        result = CouplingExpander(
            backend,
            CouplingOptions(time_budget_s=30, acquisition_workers=1),
            clock=lambda: clock[0],
        ).expand(["oa:S"], limit=100)
        citing = [c[1] for c in backend.calls if c[0] == "citing"]
        self.assertEqual(citing, [("oa:S",), ("oa:F1",)])
        budget = [n for n in result.truncation_notes if "time_budget_s" in n]
        self.assertEqual(len(budget), 1)
        self.assertIn("expanded 1/3 foundations", budget[0])


if __name__ == "__main__":
    unittest.main()

