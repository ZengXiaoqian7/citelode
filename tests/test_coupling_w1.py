"""W1 behaviour of expand_by_coupling: relation labels, Salton normalization,
hub pruning, sibling-record collapse, survey down-weighting, cost control and
agent-facing text. All tests are offline and use explicit in-memory corpora."""

from __future__ import annotations

import math
import re
import unittest
from copy import deepcopy

from src.algorithms.coupling_contracts import CouplingCandidate
from src.algorithms.coupling_ppr import (
    CouplingExpander,
    CouplingOptions,
    RankingSnapshotError,
    build_coupling_graph,
    expand_by_coupling,
    is_duplicate_of_seed,
    is_survey_title,
    normalized_title,
    personalized_pagerank,
)
from src.backends.fixture_backend import FixtureBackend
from src.contracts import CorpusBackend, PagedResult, PaperNode

_BRACKETED_ID = re.compile(r"\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\]")

# Every W1 feature off: reproduces the pre-W1 ranking numerics.
LEGACY = CouplingOptions(
    normalization="none",
    hub_ref_max_candidates=None,
    collapse_sibling_chapters=False,
    survey_penalty=1.0,
    time_budget_s=None,
    group_page_by_relation=False,
    min_coupling_share=0.0,
)


def paper(identifier, references=(), *, degree=0, title=None, venue="", abstract=""):
    return PaperNode(
        identifier,
        title if title is not None else identifier,
        references=list(references),
        cited_by_count=degree,
        venue=venue,
        abstract=abstract,
    )


class CountingBackend(CorpusBackend):
    """Explicit corpus that records every call and every batched metadata ID."""

    def __init__(self, papers, clock=None, citing_cost=0.0):
        self.papers = {node.paper_id: deepcopy(node) for node in papers}
        self.calls = []
        self.batched_ids = []
        self.clock = clock
        self.citing_cost = citing_cost

    def search_papers(self, query, limit=50, date_to=None):
        return PagedResult([])

    def resolve_papers(self, identifiers):
        self.calls.append(("resolve", tuple(identifiers)))
        return {v: deepcopy(self.papers[v]) for v in identifiers if v in self.papers}

    def get_papers_batch(self, paper_ids):
        self.calls.append(("batch", tuple(paper_ids)))
        self.batched_ids.extend(paper_ids)
        return {v: deepcopy(self.papers[v]) for v in paper_ids if v in self.papers}

    def get_citing_papers(self, paper_ids, limit=100, date_to=None):
        self.calls.append(("citing", tuple(paper_ids)))
        if self.clock is not None:
            self.clock[0] += self.citing_cost
        targets = set(paper_ids)
        nodes = [
            deepcopy(node)
            for _, node in sorted(self.papers.items())
            if targets & set(node.references)
        ]
        return PagedResult(
            nodes[:limit], truncated=len(nodes) > limit, total_estimate=len(nodes)
        )

    def get_paper_passages(self, paper_id):
        return PagedResult([], source_note="no_text_available")

    def register_alias_merge(self, canonical_id, merged_node):
        self.papers[canonical_id] = deepcopy(merged_node)


def candidate_lines(text):
    return [
        line
        for line in text.splitlines()
        if not line.startswith(("Observation note:", "(+"))
    ]


class TestSaltonNormalization(unittest.TestCase):
    def test_salton_divides_coupling_channel_by_reference_list_lengths(self):
        nodes = {
            n.paper_id: n
            for n in [paper("s", ["r1", "r2", "r3", "r4"]), paper("a", ["r1", "r2"])]
        }
        degrees = {f"r{i}": 0 for i in range(1, 5)}
        raw = build_coupling_graph(nodes, degrees, normalization="none")
        salton = build_coupling_graph(nodes, degrees, normalization="salton")
        self.assertEqual(raw.adjacency["s"]["a"], 2)
        self.assertAlmostEqual(salton.adjacency["s"]["a"], 2 / math.sqrt(4 * 2))
        self.assertEqual(salton.shared_references[("a", "s")], ("r1", "r2"))

    def test_salton_normalizes_both_channels_on_the_same_pair_scale(self):
        nodes = {n.paper_id: n for n in [paper("s", ["a", "r"]), paper("a", ["r"])]}
        graph = build_coupling_graph(nodes, {"r": 0}, normalization="salton")
        # cites: w(a)=1 (degree 0); coupling: w(r)=1 / sqrt(|R(s)|=2 * |R(a)|=1)
        self.assertAlmostEqual(graph.adjacency["s"]["a"], 2 / math.sqrt(2))
        cites = [e for e in graph.trace_edges if e.edge_type == "cites"]
        self.assertEqual([e.weight for e in cites], [1 / math.sqrt(2)])

    def test_salton_demotes_long_reference_lists_that_tie_without_it(self):
        long_refs = ["r1", "r2", *[f"x{i}" for i in range(38)]]
        nodes = {
            n.paper_id: n
            for n in [
                paper("s", ["r1", "r2"]),
                paper("focused", ["r1", "r2"]),
                paper("sprawling", long_refs),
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
                paper("s", ["h", "r"]),
                paper("a", ["h", "r"]),
                *[paper(f"p{i}", ["h"]) for i in range(3)],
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
            paper("oa:S", ["oa:F", "oa:H"]),
            paper("oa:F", degree=3),
            paper("oa:H", degree=50),
            *[paper(f"oa:P{i}", ["oa:F", "oa:H"], title=f"Peer {i}") for i in range(4)],
            *[paper(f"oa:Q{i}", ["oa:H"], title=f"Hub follower {i}") for i in range(4)],
        ]
        options = CouplingOptions(hub_ref_max_candidates=5)
        result = CouplingExpander(CountingBackend(papers), options).expand(
            ["oa:S"], limit=100
        )
        hub_notes = [n for n in result.truncation_notes if "hub_ref_max_candidates" in n]
        self.assertEqual(len(hub_notes), 1)
        self.assertFalse(result.truncated)
        peer = next(i for i in result.items if i.node.paper_id == "oa:P0")
        # Shared foundations stay visible even when the hub carries no coupling edge.
        self.assertEqual(peer.shared_reference_ids, ["oa:F", "oa:H"])
        self.assertFalse(
            any(
                e.edge_type == "bib_coupling" and e.shared_via == "oa:H"
                and "oa:Q0" in (e.source, e.target)
                for e in result.trace_edges
            )
        )


def encyclopedia_corpus():
    """q5 scenario: ten chapter records of one encyclopedia with identical
    reference lists, plus genuine coupling peers sharing fewer foundations."""
    book_refs = [f"oa:B{i}" for i in range(10)]
    papers = [paper("oa:S", book_refs, title="Seed retrieval paper")]
    papers += [paper(ref, degree=5, title=f"Foundation {ref}") for ref in book_refs]
    papers += [
        paper(
            f"oa:CH{i}",
            book_refs,
            title=f"Encyclopedia of IR, chapter {i}",
            venue="Encyclopedia of Information Retrieval",
        )
        for i in range(10)
    ]
    papers += [
        paper(
            f"oa:P{i}",
            [book_refs[i], book_refs[(i + 1) % 10], f"oa:U{i}a", f"oa:U{i}b"],
            title=f"Independent peer {i}",
        )
        for i in range(6)
    ]
    return papers


class TestSiblingCollapse(unittest.TestCase):
    def test_q5_chapters_fill_the_top_ten_without_collapse(self):
        result = CouplingExpander(CountingBackend(encyclopedia_corpus()), LEGACY).expand(
            ["oa:S"], limit=10
        )
        ids = [item.node.paper_id for item in result.items]
        self.assertTrue(all(pid.startswith("oa:CH") for pid in ids), ids)
        self.assertEqual(len({item.score for item in result.items}), 1)

    def test_identical_chapter_records_collapse_to_one_representative(self):
        result = CouplingExpander(CountingBackend(encyclopedia_corpus())).expand(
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
        only = CouplingExpander(CountingBackend(encyclopedia_corpus())).expand(
            ["oa:S"], limit=10, relation_filter="coupling_only"
        )
        self.assertEqual(
            sorted(i.node.paper_id for i in only.items),
            ["oa:CH0", *[f"oa:P{i}" for i in range(6)]],
        )

    def test_coupling_only_share_floor_without_burying_direct_neighbours(self):
        options = CouplingOptions(min_coupling_share=0.5)
        full = CouplingExpander(CountingBackend(encyclopedia_corpus()), options).expand(
            ["oa:S"], limit=100
        )
        ranked = sorted(full.items, key=lambda i: (-i.score, i.node.paper_id))
        top = CouplingExpander(
            CountingBackend(encyclopedia_corpus()), options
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
            CountingBackend(encyclopedia_corpus()),
            CouplingOptions(min_coupling_share=0.0, group_page_by_relation=False),
        ).expand(["oa:S"], limit=100)
        self.assertEqual(
            [i.node.paper_id for i in pure.items], [i.node.paper_id for i in ranked]
        )

    def test_short_lists_and_different_venues_are_not_collapsed(self):
        refs = [f"oa:B{i}" for i in range(10)]
        papers = [
            paper("oa:S", refs),
            *[paper(r, degree=1) for r in refs],
            paper("oa:X", refs, venue="Venue One"),
            paper("oa:Y", refs, venue="Venue Two"),
            paper("oa:Z1", refs[:3]),
            paper("oa:Z2", refs[:3]),
        ]
        result = CouplingExpander(CountingBackend(papers)).expand(["oa:S"], limit=100)
        ids = {item.node.paper_id for item in result.items}
        self.assertTrue({"oa:X", "oa:Y", "oa:Z1", "oa:Z2"} <= ids)
        self.assertFalse(any(item.sibling_ids for item in result.items))


class TestSurveyPenalty(unittest.TestCase):
    def corpus(self):
        return [
            paper("oa:S", ["oa:F1", "oa:F2"]),
            paper("oa:F1", degree=2),
            paper("oa:F2", degree=2),
            paper("oa:A", ["oa:F1", "oa:F2"], title="Sparse attention for KV caches"),
            paper(
                "oa:B",
                ["oa:F1", "oa:F2"],
                title="KV Cache Compression: A Comprehensive Survey",
            ),
        ]

    def test_survey_titles_are_flagged_and_down_weighted(self):
        result = CouplingExpander(CountingBackend(self.corpus())).expand(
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
            CountingBackend(self.corpus()), CouplingOptions(survey_penalty=1.0)
        ).expand(["oa:S"], limit=100)
        by_id = {item.node.paper_id: item for item in result.items}
        self.assertEqual(by_id["oa:B"].flags, ["survey"])
        self.assertEqual(by_id["oa:B"].score, by_id["oa:A"].score)

    def test_survey_title_heuristic(self):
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


def relation_corpus():
    return [
        paper("oa:S", ["oa:F", "oa:D"], title="Seed"),
        paper("oa:F", degree=3, title="Niche foundation"),
        paper("oa:D", ["oa:S"], degree=4, title="Mutual neighbour"),
        paper("oa:A", ["oa:F", "oa:U1"], title="Coupling-only peer A", abstract=(
            "Short context. We propose a sketch-based cache that needs no training. "
            "More detail follows."
        )),
        paper("oa:A2", ["oa:F", "oa:U2"], title="Coupling-only peer A2"),
        paper("oa:B", ["oa:S", "oa:F"], title="Citing paper B"),
    ]


class TestRelationLabels(unittest.TestCase):
    def test_relations_follow_seed_reference_lists_and_citing_observations(self):
        result = CouplingExpander(CountingBackend(relation_corpus())).expand(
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
        result = CouplingExpander(CountingBackend(relation_corpus())).expand(
            ["oa:S"], limit=100
        )
        text = result.formatted_text
        same = text.index("## Same foundations, no direct citation link (2)")
        direct = text.index("## Direct neighbours of the seeds (3)")
        self.assertLess(same, direct)
        listed = _BRACKETED_ID.findall("\n".join(candidate_lines(text)))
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
        engine = CouplingExpander(CountingBackend(relation_corpus()))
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
        self.assertEqual(ids, sorted(ids, key=lambda pid: ids.index(pid)))
        self.assertEqual(set(ids), {"oa:A", "oa:A2"})
        self.assertEqual(second.remaining_count, 0)
        with self.assertRaises(ValueError):
            engine.expand(["oa:S"], relation_filter="direct")

    def test_public_entry_accepts_filter_and_options(self):
        backend = CountingBackend(relation_corpus())
        result = expand_by_coupling(
            backend, ["oa:S"], relation_filter="coupling_only", options=LEGACY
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
        node = paper("oa:X")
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
            paper("oa:SEED", refs, degree=53, title=title),
            *[paper(r, degree=3, title=f"Foundation {r}") for r in refs],
            # Duplicate OpenAlex record of the seed: same title, different casing/punctuation.
            paper("oa:DUP_TITLE", refs[:4], degree=15, title=title.upper() + "."),
            # Near-identical references and title wording.
            paper(
                "oa:DUP_REFS",
                refs,
                title="Learning Fine Grained Grounded Citations for Attributed Large Models",
            ),
            # Same references, different work: kept.
            paper("oa:SAME_REFS", refs, title="Citation recall benchmarks for RAG"),
            paper("oa:PEER", refs[:3], title="Attribution evaluation for LLM answers"),
        ]

    def test_duplicate_records_of_seeds_are_dropped_from_output_only(self):
        result = CouplingExpander(CountingBackend(self.corpus())).expand(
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
        # Still part of the propagation graph.
        self.assertIn("oa:DUP_TITLE", [n.paper_id for n in result.trace_nodes])
        self.assertTrue(
            any("oa:DUP_REFS" in (e.source, e.target) for e in result.trace_edges)
        )

    def test_duplicate_heuristic(self):
        self.assertEqual(
            normalized_title("  H2O: Heavy-Hitter   Oracle! "), "h2o heavy hitter oracle"
        )
        seed = paper("oa:S", ["a", "b"], title="Same Long Specific Title")
        self.assertTrue(
            is_duplicate_of_seed(paper("oa:X", [], title="same-long specific TITLE"), seed)
        )
        short_seed = paper("oa:S2", ["a", "b"], title="Count sketch")
        self.assertFalse(
            is_duplicate_of_seed(paper("oa:X2", ["c"], title="Count sketch"), short_seed)
        )
        self.assertFalse(
            is_duplicate_of_seed(paper("oa:Y", ["a", "b"], title="Other words"), seed)
        )
        untitled = paper("oa:S", [], title="")
        self.assertFalse(is_duplicate_of_seed(paper("oa:Z", [], title=""), untitled))


class TestCostControl(unittest.TestCase):
    def corpus(self):
        papers = [
            paper("oa:S", ["oa:F1", "oa:F2"]),
            paper("oa:F1", degree=10),
            paper("oa:F2", degree=10),
        ]
        for i in range(20):
            private = [f"oa:X{i}_{k}" for k in range(15)]
            shared = [f"oa:PAIR{i // 2}"]  # citers 2k and 2k+1 share one extra ref
            papers.append(
                paper(f"oa:C{i}", [f"oa:F{1 + i % 2}", *private, *shared], degree=i)
            )
        papers += [paper(f"oa:PAIR{k}", degree=7) for k in range(10)]
        return papers

    def test_metadata_is_fetched_only_for_references_shared_by_two_papers(self):
        backend = CountingBackend(self.corpus())
        result = CouplingExpander(backend).expand(["oa:S"], limit=100)
        # Pre-W1 behaviour fetched every unresolved reference of every candidate.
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
        new_volume = len(backend.batched_ids) - 2  # minus the seed-reference batch
        self.assertEqual(new_volume, 10)  # exactly the PAIR references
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
        backend = CountingBackend(self.corpus())
        engine = CouplingExpander(backend)
        first = engine.expand(["oa:S"], limit=5)
        calls = len(backend.calls)
        second = engine.expand(["oa:S"], offset=5, limit=5)
        self.assertEqual(len(backend.calls), calls)
        self.assertEqual(second.backend_calls, first.backend_calls)

    def test_time_budget_stops_foundation_expansion_with_one_note(self):
        clock = [0.0]
        papers = [
            paper("oa:S", ["oa:F1", "oa:F2", "oa:F3"]),
            *[paper(f"oa:F{i}", degree=i) for i in (1, 2, 3)],
            *[paper(f"oa:C{i}", [f"oa:F{i}", "oa:Z"]) for i in (1, 2, 3)],
            paper("oa:D", ["oa:F1", "oa:Z"]),
        ]
        backend = CountingBackend(papers, clock=clock, citing_cost=20)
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

        unlimited = CountingBackend(papers)
        full = CouplingExpander(
            unlimited, CouplingOptions(time_budget_s=None)
        ).expand(["oa:S"], limit=100)
        self.assertEqual(
            len([c for c in unlimited.calls if c[0] == "citing"]), 4
        )
        self.assertFalse(full.truncated)


class TestAgentFacingText(unittest.TestCase):
    def test_text_drops_internal_details_and_caps_notes(self):
        unknown = [f"oa:U{i}" for i in range(6)]
        backend = CountingBackend(
            [
                paper("oa:S", unknown),
                paper("oa:A", unknown, title="Peer A"),
                paper("oa:B", unknown[:2], title="Peer B"),
            ]
        )
        result = CouplingExpander(backend).expand(["oa:S"], limit=1)
        text = result.formatted_text
        for banned in ("Ranking snapshot", "Aggregation", "score=", "coupling-"):
            self.assertNotIn(banned, text)
        notes = [line for line in text.splitlines() if line.startswith("Observation note:")]
        self.assertEqual(len(notes), 3)
        self.assertGreater(len(result.truncation_notes), 3)
        self.assertIn(
            f"(+{len(result.truncation_notes) - 3} more notes in trace)", text
        )
        # Only informational degree notes: not a source truncation.
        self.assertFalse(result.truncated)
        self.assertTrue(text.rstrip().endswith("again with offset=1"))
        self.assertEqual(
            _BRACKETED_ID.findall("\n".join(candidate_lines(text))),
            [item.node.paper_id for item in result.items],
        )

    def test_fixture_text_lists_only_candidates_in_brackets(self):
        result = expand_by_coupling(
            FixtureBackend(), ["oa:W_MAGICPIG", "oa:W_H2O_CONF"], limit=8
        )
        listed = _BRACKETED_ID.findall("\n".join(candidate_lines(result.formatted_text)))
        self.assertEqual(set(listed), {item.node.paper_id for item in result.items})
        self.assertEqual(len(listed), len(result.items))
        self.assertNotIn("[oa:W_MAGICPIG]", result.formatted_text)
        self.assertTrue(result.truncated)  # fixture citing pages are capped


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


if __name__ == "__main__":
    unittest.main()


def test_arxiv_peers_with_identical_references_are_not_book_chapters():
    refs = [f"oa:B{i}" for i in range(10)]
    nodes = [paper("oa:S", refs), *[paper(r) for r in refs],
             paper("oa:X", refs, venue="arXiv"), paper("oa:Y", refs, venue="arXiv")]
    result = CouplingExpander(CountingBackend(nodes)).expand(["oa:S"], limit=100)
    assert {"oa:X", "oa:Y"} <= {i.node.paper_id for i in result.items}
    assert not any(i.sibling_ids for i in result.items)


def test_work_type_review_is_flagged_without_title_hint():
    nodes = TestSurveyPenalty().corpus()
    nodes[-1].title = "Efficient transformer inference"
    nodes[-1].work_type = "review"
    result = CouplingExpander(CountingBackend(nodes)).expand(["oa:S"], limit=100)
    assert next(i for i in result.items if i.node.paper_id == "oa:B").flags == ["survey"]


def test_chapter_topic_in_article_title_is_not_book_provenance():
    refs = [f'oa:B{i}' for i in range(10)]
    x = paper('oa:X', refs, venue='ACM Multimedia', title='Chapter-aware video summarization')
    y = paper('oa:Y', refs, venue='ACM Multimedia', title='Chapter boundary prediction with transformers')
    x.work_type = y.work_type = 'article'
    nodes = [paper('oa:S', refs), *[paper(r) for r in refs], x, y]
    result = CouplingExpander(CountingBackend(nodes)).expand(['oa:S'], limit=100)
    assert {'oa:X', 'oa:Y'} <= {i.node.paper_id for i in result.items}


def test_grouped_page_keeps_true_score_positions():
    result = CouplingExpander(CountingBackend(relation_corpus())).expand(['oa:S'], limit=100)
    ranked = sorted(result.items, key=lambda i: (-i.score, i.node.paper_id))
    positions = {item.node.paper_id: i for i, item in enumerate(ranked, 1)}
    for line in candidate_lines(result.formatted_text):
        match = _BRACKETED_ID.search(line)
        if match is None:
            continue
        pid = match.group(1)
        assert int(line.split('.', 1)[0]) == positions[pid]


def test_default_structured_items_retain_pure_score_ranking():
    result = CouplingExpander(FixtureBackend()).expand(['oa:W_H2O_CONF'], limit=100)
    assert result.items == sorted(result.items, key=lambda i: (-i.score, i.node.paper_id))


def test_multiseed_shared_foundations_expand_before_single_seed_low_degree_noise():
    shared_core = paper("oa:F_SHARED", degree=120, title="Core Shared Sketch Foundation")
    noise_refs = [paper(f"oa:N{i}", degree=1 + i, title=f"Peripheral note {i}") for i in range(5)]
    s1 = paper("oa:S1", ["oa:F_SHARED", *[n.paper_id for n in noise_refs]])
    s2 = paper("oa:S2", ["oa:F_SHARED"])
    peer = paper("oa:PEER_GOLD", ["oa:F_SHARED"], title="Blind-spot peer on shared foundation")
    backend = CountingBackend([s1, s2, shared_core, *noise_refs, peer])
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
        paper("oa:S", ["oa:F"]),
        paper("oa:F", degree=5),
        paper("oa:C1", ["oa:F", *shared_refs]),
        paper("oa:C2", ["oa:F", *shared_refs]),
        *[paper(r, degree=10) for r in shared_refs],
    ]

    class SlowBatchBackend(CountingBackend):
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
    # Only the first 100-ID chunk runs before clock reaches 25s >= 20s; remaining 150 are skipped.
    batch_calls = [c[1] for c in backend.calls if c[0] == "batch"]
    assert len(batch_calls) == 2  # 1 seed-ref batch + 1 chunk of 100 shared refs
    assert res.truncated
    assert any("skipped degree lookup for 150 shared references" in n for n in res.truncation_notes)
