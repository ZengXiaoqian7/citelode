"""Track A boundary tests; real Track B hooks activate when that branch is available.

Run with python -m unittest discover -s tests -v. The mounting probes use explicit
stub modules and never claim that Live, Bench or the coupling algorithm already exist.
"""

from __future__ import annotations

import importlib.util
import inspect
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from src.algorithms.coupling_contracts import CouplingCandidate, CouplingExpansionResult
from src.backends.fixture_backend import FixtureBackend
from src.contracts import CorpusBackend
from src.trace_logger import TraceEdgeSnapshot, TraceNodeSnapshot, read_trace_events

HAS_TRACK_B = importlib.util.find_spec("src.servers.ours_mcp") is not None
HAS_TRACK_A_ALGORITHM = importlib.util.find_spec("src.algorithms.coupling_ppr") is not None


class TestTrackABoundaries(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = FixtureBackend()
        self.paper = self.backend.get_papers_batch(["oa:W_H2O_CONF"])["oa:W_H2O_CONF"]

    def test_six_backend_methods_remain_synchronous(self) -> None:
        expected = {
            "search_papers",
            "resolve_papers",
            "get_papers_batch",
            "get_citing_papers",
            "get_paper_passages",
            "register_alias_merge",
        }
        self.assertEqual(CorpusBackend.__abstractmethods__, expected)
        for name in expected:
            self.assertFalse(inspect.iscoroutinefunction(getattr(CorpusBackend, name)))

    def test_alias_lookup_keys_are_the_original_inputs(self) -> None:
        inputs = ["2306.14048", "arxiv:2306.14048", "oa:W_H2O_CONF"]
        resolved = self.backend.resolve_papers(inputs)
        self.assertEqual(set(resolved), set(inputs))
        aliases = ["arxiv:2306.14048", "oa:W_H2O_CONF"]
        batch = self.backend.get_papers_batch(aliases)
        self.assertEqual(set(batch), set(aliases))

    def test_output_separates_source_truncation_from_recommendation_pages(self) -> None:
        result = CouplingExpansionResult(
            formatted_text="Synthetic output: one candidate; two known results remain.",
            items=[CouplingCandidate(self.paper, 0.25, ["oa:W_NICHE_COUNT_SKETCH"])],
            remaining_count=2,
        )
        self.assertFalse(result.truncated)
        self.assertEqual(result.to_dict()["items"][0]["node"]["paper_id"], self.paper.paper_id)
        result.truncated = True
        with self.assertRaisesRegex(ValueError, "truncation explanation"):
            result.to_dict()

    def test_invalid_scores_pagination_and_duplicate_work_are_rejected(self) -> None:
        for score in (-1, float("nan"), float("inf"), True):
            with self.subTest(score=score), self.assertRaises(ValueError):
                CouplingCandidate(self.paper, score)
        for values in ({"limit": 0}, {"offset": -1}, {"offset": 1}, {"remaining_count": True}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                CouplingExpansionResult("Synthetic output", **values)
        candidate = CouplingCandidate(self.paper, 0.1)
        with self.assertRaisesRegex(ValueError, "repeat"):
            CouplingExpansionResult("Duplicate work", items=[candidate, candidate])

    def test_trace_payloads_use_shared_snapshot_classes(self) -> None:
        with self.assertRaisesRegex(ValueError, "TraceNodeSnapshot"):
            CouplingExpansionResult(
                "Synthetic output", trace_nodes=[{"paper_id": self.paper.paper_id}]
            )


@unittest.skipUnless(HAS_TRACK_B, "Track B MCP modules are not merged into this checkout")
class TestTrackBMounting(unittest.TestCase):
    def test_dynamic_hook_calls_the_discovered_module_and_preserves_metadata(self) -> None:
        from src.servers import ours_mcp

        backend = FixtureBackend()
        paper = backend.get_papers_batch(["oa:W_H2O_CONF"])["oa:W_H2O_CONF"]
        calls = []
        result = CouplingExpansionResult(
            formatted_text="Synthetic Track A mounting probe; no PPR was executed.",
            items=[CouplingCandidate(paper, 0.1)],
            truncated=True,
            truncation_notes=["synthetic upstream page cap"],
            limit=3,
            trace_nodes=[TraceNodeSnapshot(paper.paper_id, paper.title)],
            trace_edges=[TraceEdgeSnapshot(paper.paper_id, "oa:W_NICHE_COUNT_SKETCH", "cites")],
        )

        def expand_by_coupling(backend, seeds, exclude_ids=None, limit=12, offset=0):
            calls.append((backend, seeds, exclude_ids, limit, offset))
            return result

        module = ModuleType("src.algorithms.coupling_ppr")
        module.expand_by_coupling = expand_by_coupling
        with tempfile.TemporaryDirectory() as temporary:
            with patch.dict("sys.modules", {module.__name__: module}):
                with patch.object(
                    ours_mcp,
                    "_builtin_coupling_ppr_fallback",
                    side_effect=AssertionError("fallback must not be called"),
                ):
                    service = ours_mcp.OursMCPService(backend, log_dir=Path(temporary))
                    self.assertIs(service._coupling_fn, expand_by_coupling)
                    output = service.expand_by_coupling(
                        [paper.paper_id], ["oa:W_MAGICPIG"], limit=3
                    )
            self.assertEqual(output, result.formatted_text)
            self.assertEqual(calls, [(backend, [paper.paper_id], ["oa:W_MAGICPIG"], 3, 0)])
            events = read_trace_events(service.logger.trace_path)
            self.assertTrue(events[0]["truncated"])
            self.assertEqual(events[0]["truncation_notes"], result.truncation_notes)
            self.assertEqual(events[0]["nodes"][0]["paper_id"], paper.paper_id)
            self.assertEqual(events[0]["edges"][0]["edge_type"], "cites")

    def test_backend_factory_matches_the_track_a_constructor_keywords(self) -> None:
        from src.servers._runtime import create_backend

        class LiveProbe(FixtureBackend):
            def __init__(self, cache_path="data/cache/live.sqlite3", mailto=None):
                super().__init__()
                self.received = (cache_path, mailto)

        class BenchProbe(FixtureBackend):
            def __init__(self, dataset="litsearch", data_dir="data", query_id=None):
                super().__init__()
                self.received = (dataset, data_dir, query_id)

        live = ModuleType("src.backends.live_backend")
        live.LiveBackend = LiveProbe
        bench = ModuleType("src.backends.bench_backend")
        bench.BenchBackend = BenchProbe
        environment = {
            "CITELODE_SQLITE_PATH": "synthetic-cache.sqlite3",
            "CITELODE_OPENALEX_MAILTO": "test@example.org",
            "CITELODE_DATA_DIR": "synthetic-data",
        }
        with patch.dict("sys.modules", {live.__name__: live, bench.__name__: bench}):
            with patch.dict("os.environ", environment):
                live_instance, live_name = create_backend("live")
                bench_instance, bench_name = create_backend("doris", query_id="q-synthetic")
        self.assertIsInstance(live_instance, CorpusBackend)
        self.assertEqual(live_name, "live")
        self.assertEqual(live_instance.received, ("synthetic-cache.sqlite3", "test@example.org"))
        self.assertEqual(bench_name, "doris")
        self.assertEqual(bench_instance.received, ("doris", "synthetic-data", "q-synthetic"))

    @unittest.skipUnless(
        HAS_TRACK_A_ALGORITHM, "Real Track A coupling algorithm is not implemented yet"
    )
    def test_real_track_a_algorithm_is_used_instead_of_the_fallback(self) -> None:
        from src.algorithms.coupling_ppr import expand_by_coupling
        from src.servers import ours_mcp

        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(
                ours_mcp,
                "_builtin_coupling_ppr_fallback",
                side_effect=AssertionError("real algorithm must be mounted"),
            ):
                service = ours_mcp.OursMCPService(FixtureBackend(), log_dir=Path(temporary))
                self.assertIs(service._coupling_fn, expand_by_coupling)
                output = service.expand_by_coupling(["oa:W_H2O_CONF"], limit=3)
                self.assertTrue(output.strip())
        self.assertFalse(inspect.iscoroutinefunction(expand_by_coupling))


if __name__ == "__main__":
    unittest.main()
