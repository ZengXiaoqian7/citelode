"""
Unit Tests for `src/servers/ours_mcp.py`, `src/servers/baseline_mcp.py`, and `_runtime.py`.
"""

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path

from src.backends.fixture_backend import FixtureBackend
from src.servers._runtime import handle_jsonrpc_message, has_mcp_sdk
from src.servers.baseline_mcp import BaselineMCPService
from src.servers.ours_mcp import OursMCPService
from src.trace_logger import read_trace_events


class TestMCPServers(unittest.TestCase):
    @unittest.skipUnless(has_mcp_sdk(), "official mcp SDK is not installed")
    def test_sdk_server_exposes_parameter_descriptions_and_defaults(self) -> None:
        """SDK hosts build inputSchema from the handler signature; descriptions must survive."""
        import asyncio

        from src.servers._runtime import build_sdk_mcp_server

        with tempfile.TemporaryDirectory() as tmpdir:
            for svc in (
                OursMCPService(FixtureBackend(), log_dir=Path(tmpdir), session_id="sdk_o"),
                BaselineMCPService(FixtureBackend(), mode="b0", log_dir=Path(tmpdir)),
                BaselineMCPService(FixtureBackend(), mode="b1", log_dir=Path(tmpdir)),
            ):
                registered = {t.name: t for t in svc.registered_tools()}
                server = build_sdk_mcp_server("t", "t", list(registered.values()))
                listed = asyncio.run(server.list_tools())
                self.assertEqual({t.name for t in listed}, set(registered))
                for tool in listed:
                    schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema")
                    expected = registered[tool.name].parameters_schema
                    self.assertEqual(set(schema["required"]), set(expected["required"]))
                    for name, prop in expected["properties"].items():
                        self.assertIn(name, schema["properties"])
                        got = schema["properties"][name]
                        self.assertTrue(got.get("description"), (tool.name, name))
                        if "default" in prop:
                            self.assertEqual(got.get("default"), prop["default"])
                        if "enum" in prop:
                            self.assertEqual(got.get("enum"), prop["enum"])
            ours = OursMCPService(FixtureBackend(), log_dir=Path(tmpdir), session_id="sdk_c")
            server = build_sdk_mcp_server("t", "t", ours.registered_tools())
            result = asyncio.run(
                server.call_tool("expand_by_coupling", {"seeds": ["oa:W_H2O_CONF"], "limit": 3})
            )
            self.assertIn("[", str(result))
    def test_ours_mcp_stateless_signatures_and_red_lines(self) -> None:
        """Enforce Red Lines 1, 2, 3: exact 3 tools, no graph_id, no token_budget, no fulltext reader."""
        with tempfile.TemporaryDirectory() as tmpdir:
            svc = OursMCPService(
                FixtureBackend(),
                backend_name="fixture",
                log_dir=Path(tmpdir),
                session_id="sig_check",
            )
            tools = svc.registered_tools()
            self.assertEqual([t.name for t in tools], [
                "search_and_cluster",
                "expand_by_coupling",
                "locate_evidence",
            ])

            for t in tools:
                props = set(t.parameters_schema.get("properties", {}).keys())
                self.assertNotIn("graph_id", props)
                self.assertNotIn("token_budget", props)

            sig_t1 = list(inspect.signature(svc.search_and_cluster).parameters.keys())
            sig_t2 = list(inspect.signature(svc.expand_by_coupling).parameters.keys())
            sig_t3 = list(inspect.signature(svc.locate_evidence).parameters.keys())
            self.assertEqual(sig_t1, ["queries", "top_n_per_cluster"])
            self.assertEqual(sig_t2, ["seeds", "exclude_ids", "limit", "offset", "relation_filter"])
            self.assertEqual(sig_t3, ["paper_ids", "conditions"])

            if has_mcp_sdk():
                sdk_srv = svc.build_sdk_server()
                self.assertIsNotNone(sdk_srv)

    def test_end_to_end_three_tool_chain_and_trace_logging(self) -> None:
        """Full chain: search_and_cluster -> expand_by_coupling -> locate_evidence -> trace JSONL."""
        with tempfile.TemporaryDirectory() as tmpdir:
            svc = OursMCPService(
                FixtureBackend(default_citing_cap=6),
                backend_name="fixture",
                log_dir=Path(tmpdir),
                session_id="e2e_chain",
            )

            # Step 1: Search & Cluster
            t1_text = svc.search_and_cluster(
                queries=["H2O heavy-hitter KV cache eviction", "MagicPIG LSH KV cache"],
                top_n_per_cluster=4,
            )
            self.assertIn("oa:W_H2O_CONF", t1_text)
            self.assertIn("oa:W_MAGICPIG", t1_text)

            # Step 2: Expand by Coupling (discovers 0-citation preprint arxiv:2611.09981 & QSketch bridge!)
            # Also verify exclude_ids hides oa:W_HASH_ATTN from output WITHOUT breaking walks!
            t2_text = svc.expand_by_coupling(
                seeds=["oa:W_MAGICPIG", "2306.14048"],  # Uses arXiv alias merged in Step 1!
                exclude_ids=["oa:W_HASH_ATTN"],
                limit=10,
                offset=0,
            )
            self.assertIn("arxiv:2611.09981", t2_text)
            self.assertIn("oa:W_QSKETCH_BRIDGE", t2_text)
            self.assertNotIn("[oa:W_HASH_ATTN]", t2_text)
            self.assertNotIn("[oa:W_MAGICPIG]", t2_text)
            self.assertNotIn("[oa:W_H2O_CONF]", t2_text)

            # Step 3: Locate Evidence horizontally
            t3_text = svc.locate_evidence(
                paper_ids=["oa:W_QSKETCH_BRIDGE", "arxiv:2611.09981", "oa:W_FINETUNE_TRAP", "oa:W_IEEE_LEGACY"],
                conditions=["training-free without fine-tuning", "wall-clock decoding throughput"],
            )
            self.assertIn("MATCH_FOUND", t3_text)
            self.assertIn("ABSTRACT_ONLY_NO_MATCH", t3_text)
            self.assertIn("Interpret subject, negation and support", t3_text)

            # Inspect JSONL session trace
            events = read_trace_events(svc.logger.trace_path)
            self.assertEqual(len(events), 3)
            self.assertEqual([e["tool_name"] for e in events], [
                "search_and_cluster",
                "expand_by_coupling",
                "locate_evidence",
            ])
            self.assertEqual([e["phase"] for e in events], [
                "exploration",
                "exploration",
                "verification",
            ])
            # Scenario 4 truncation propagated into Step 2 trace
            self.assertTrue(events[1]["truncated"])
            self.assertGreater(len(events[1]["truncation_notes"]), 0)
            self.assertGreater(len(events[0]["clusters"]), 0)
            self.assertGreater(len(events[1]["edges"]), 0)
            self.assertIn("match_found", events[2]["status_summary"])

            totals = svc.logger.phase_token_totals
            self.assertGreater(totals["exploration"], 0)
            self.assertGreater(totals["verification"], 0)

    def test_track_a_coupling_plugin_injection(self) -> None:
        """Verify `OursMCPService` adapts an injected coupling callable's contract result."""
        from src.algorithms.coupling_contracts import (
            CouplingCandidate,
            CouplingExpansionResult,
        )

        backend = FixtureBackend()

        def mock_track_a_coupling(
            backend: FixtureBackend,
            seeds: list[str],
            exclude_ids: list[str] = [],
            limit: int = 12,
            offset: int = 0,
        ) -> CouplingExpansionResult:
            paper = backend.get_papers_batch(["arxiv:2611.09981"])["arxiv:2611.09981"]
            return CouplingExpansionResult(
                formatted_text=f"1. [{paper.paper_id}] {paper.title}",
                items=[CouplingCandidate(node=paper, score=0.1)],
                truncated=True,
                truncation_notes=["mock_track_a_truncated"],
                limit=limit,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            svc = OursMCPService(
                backend,
                log_dir=Path(tmpdir),
                session_id="plugin_test",
                coupling_fn=mock_track_a_coupling,
            )
            out_text = svc.expand_by_coupling(seeds=["oa:W_MAGICPIG"], limit=5)
            self.assertIn("arxiv:2611.09981", out_text)
            events = read_trace_events(svc.logger.trace_path)
            self.assertTrue(events[0]["truncated"])
            self.assertIn("mock_track_a_truncated", events[0]["truncation_notes"])

            # Verify full CouplingExpansionResult contract (offset > 0, ranking_snapshot_id, shared_reference_ids)
            from eval.run_agentic import extract_paper_ids_from_text
            from src.algorithms.coupling_contracts import (
                CouplingCandidate,
                CouplingExpansionResult,
            )
            from src.trace_logger import TraceEdgeSnapshot, TraceNodeSnapshot

            cand_node = backend.get_papers_batch(["oa:W_QSKETCH_BRIDGE"])["oa:W_QSKETCH_BRIDGE"]

            def mock_contract_coupling(
                backend: FixtureBackend,
                seeds: list[str],
                exclude_ids: list[str] = [],
                limit: int = 12,
                offset: int = 0,
            ) -> CouplingExpansionResult:
                return CouplingExpansionResult(
                    formatted_text=(
                        "=== Coupling & multi-seed PPR: local observed graph ===\n"
                        "Ranking snapshot: coupling-test-snap-1\n"
                        f"4. [{cand_node.paper_id}] {cand_node.title} ({cand_node.year}) | score=0.22\n"
                        "   Shared references with seeds (2): oa:W_H2O_CONF, oa:W_NICHE_COUNT_SKETCH\n"
                        "Observation note: bridge_citations[oa:W_STREAM_BASE]: fetched 6/10; truncated"
                    ),
                    items=[
                        CouplingCandidate(
                            node=cand_node,
                            score=0.22,
                            shared_reference_ids=["oa:W_H2O_CONF", "oa:W_NICHE_COUNT_SKETCH"],
                        )
                    ],
                    truncated=True,
                    truncation_notes=["bridge_citations[oa:W_STREAM_BASE]: fetched 6/10; truncated"],
                    trace_nodes=[TraceNodeSnapshot(cand_node.paper_id, cand_node.title, role="candidate")],
                    trace_edges=[
                        TraceEdgeSnapshot(
                            "oa:W_H2O_CONF",
                            cand_node.paper_id,
                            "bib_coupling",
                            0.22,
                            "oa:W_NICHE_COUNT_SKETCH",
                        )
                    ],
                    offset=offset,
                    limit=limit,
                    remaining_count=5,
                    ranking_snapshot_id="coupling-test-snap-1",
                )

            svc_contract = OursMCPService(
                backend,
                log_dir=Path(tmpdir),
                session_id="contract_page2",
                coupling_fn=mock_contract_coupling,
            )
            p2_text = svc_contract.expand_by_coupling(seeds=["oa:W_H2O_CONF"], limit=3, offset=3)
            self.assertEqual(extract_paper_ids_from_text(p2_text), [cand_node.paper_id])
            c_ev = read_trace_events(svc_contract.logger.trace_path)[0]
            self.assertEqual(c_ev["status_summary"]["offset"], 3)
            self.assertEqual(c_ev["status_summary"]["limit"], 3)
            self.assertEqual(c_ev["status_summary"]["returned_candidates"], 1)
            self.assertEqual(c_ev["status_summary"]["remaining_count"], 5)
            self.assertEqual(c_ev["status_summary"]["shared_ref_candidates"], 1)
            self.assertEqual(c_ev["status_summary"]["shared_ref_links"], 2)
            self.assertEqual(c_ev["status_summary"]["has_ranking_snapshot"], 1)

    def test_baseline_b0_and_b1_services_and_jsonrpc_protocol(self) -> None:
        """Verify B0 vs B1 toolsets, phase accounting, and JSON-RPC 2.0 handler."""
        with tempfile.TemporaryDirectory() as tmpdir:
            b0 = BaselineMCPService(FixtureBackend(), mode="b0", log_dir=Path(tmpdir), session_id="b0_t")
            b1 = BaselineMCPService(FixtureBackend(), mode="b1", log_dir=Path(tmpdir), session_id="b1_t")

            self.assertEqual([t.name for t in b0.registered_tools()], [
                "raw_search",
                "raw_citations",
                "raw_fulltext",
            ])
            self.assertEqual([t.name for t in b1.registered_tools()], [
                "raw_search",
                "raw_citations",
                "plain_bm25",
            ])

            # Execute B0 fulltext vs B1 plain_bm25 and compare verification token accounting
            b0.raw_search("H2O KV cache", limit=5)
            b0.raw_citations("oa:W_H2O_CONF", direction="both", limit=5)
            b0.raw_fulltext("oa:W_H2O_CONF")

            b1.raw_search("H2O KV cache", limit=5)
            b1.plain_bm25(["oa:W_H2O_CONF"], ["training-free"])

            self.assertGreater(b0.logger.phase_token_totals["exploration"], 0)
            self.assertGreater(b0.logger.phase_token_totals["verification"], 0)
            self.assertGreater(b1.logger.phase_token_totals["verification"], 0)

            # Verify JSON-RPC 2.0 stdio protocol handler
            tools_map = {t.name: t for t in b1.registered_tools()}
            init_resp = handle_jsonrpc_message(
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                "test-srv",
                tools_map,
            )
            self.assertIsNotNone(init_resp)
            self.assertIn("protocolVersion", init_resp["result"])  # type: ignore[index]

            list_resp = handle_jsonrpc_message(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                "test-srv",
                tools_map,
            )
            self.assertEqual(len(list_resp["result"]["tools"]), 3)  # type: ignore[index]

            call_resp = handle_jsonrpc_message(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "plain_bm25",
                        "arguments": {
                            "paper_ids": ["oa:W_H2O_CONF"],
                            "conditions": ["training-free"],
                        },
                    },
                },
                "test-srv",
                tools_map,
            )
            self.assertFalse(call_resp["result"]["isError"])  # type: ignore[index]
            self.assertIn("MATCH_FOUND", call_resp["result"]["content"][0]["text"])  # type: ignore[index]

    def test_cli_to_config_to_factory_precedence_and_no_env_reread(self) -> None:
        """
        §4 Contract: CLI builders resolve `defaults < TOML < env < explicit CLI` via `load_settings`,
        pass `RuntimeSettings` into `create_backend(settings=...)` without re-reading `os.environ`,
        and enforce `plain_bm25` / `locate_evidence` availability consistency.
        """
        import os
        from unittest.mock import patch

        from src.config import load_settings
        from src.servers._runtime import create_backend
        from src.servers.baseline_mcp import build_baseline_service_from_argv
        from src.servers.ours_mcp import build_ours_service_from_argv

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            toml_file = tmp_path / "custom.toml"
            toml_file.write_text(
                'schema_version = "0.2"\n'
                "[backend]\n"
                'mode = "fixture"\n'
                "default_citing_cap = 4\n"
                "[tracing]\n"
                f'directory = "{(tmp_path / "toml_logs").as_posix()}"\n',
                encoding="utf-8",
            )

            # 1. Verify create_backend(settings=...) ignores mutated os.environ
            resolved = load_settings(toml_file, environ={})
            with patch.dict(os.environ, {"CITELODE_FIXTURE_CITING_CAP": "99"}, clear=False):
                backend_inst, b_name = create_backend(settings=resolved)
            self.assertEqual(b_name, "fixture")
            self.assertEqual(backend_inst.default_citing_cap, 4)  # type: ignore[attr-defined]

            # 2. CLI explicit `--no-sec-weight` and `--log-dir` override TOML & env
            cli_logs = tmp_path / "cli_logs"
            ours_svc, ours_settings, ours_tools = build_ours_service_from_argv(
                [
                    "--config",
                    str(toml_file),
                    "--no-sec-weight",
                    "--log-dir",
                    str(cli_logs),
                    "--session-id",
                    "cli_s1",
                ],
                environ={"CITELODE_SECTION_WEIGHTING": "true"},
            )
            self.assertFalse(ours_svc.enable_section_weights)
            self.assertEqual(ours_settings.log_dir, cli_logs.resolve())
            self.assertEqual(
                ours_tools,
                ("search_and_cluster", "expand_by_coupling", "locate_evidence"),
            )

            # 3. Baseline CLI `--mode b1` enforces group tool list & rejects conflicting explicit weights
            import contextlib
            import io

            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                build_baseline_service_from_argv(
                    ["--config", str(toml_file), "--mode", "b1"],
                    environ={"CITELODE_SECTION_WEIGHTING": "true"},
                )

            b1_svc, _b1_settings, b1_tools = build_baseline_service_from_argv(
                ["--config", str(toml_file), "--mode", "b1", "--log-dir", str(cli_logs)],
                environ={},
            )
            self.assertEqual(b1_tools, ("raw_search", "raw_citations", "plain_bm25"))

            ours_out = ours_svc.locate_evidence(["oa:W_H2O_CONF", "oa:W_HUB_ATTENTION"], ["training-free"])
            b1_out = b1_svc.plain_bm25(["oa:W_H2O_CONF", "oa:W_HUB_ATTENTION"], ["training-free"])
            self.assertIn("UNAVAILABLE_PAPERS=1", ours_out)
            self.assertIn("UNAVAILABLE_PAPERS=1", b1_out)

            ours_ev = read_trace_events(ours_svc.logger.trace_path)[-1]
            b1_ev = read_trace_events(b1_svc.logger.trace_path)[-1]
            self.assertEqual(ours_ev["status_summary"].get("unavailable_papers"), 1)
            self.assertEqual(b1_ev["status_summary"].get("unavailable_papers"), 1)

    def test_stateless_coupling_pagination_recovers_on_modified_excludes_or_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            svc = OursMCPService(
                FixtureBackend(default_citing_cap=6),
                backend_name="fixture",
                log_dir=Path(tmpdir),
                session_id="stateless_page",
            )
            p1 = svc.expand_by_coupling(seeds=["oa:W_H2O_CONF", "oa:W_MAGICPIG"], limit=2, offset=0)
            self.assertIn("Showing 1-2", p1)
            # Agent adds exclude_ids or switches relation_filter while requesting offset=1 without prior matching key
            p2 = svc.expand_by_coupling(
                seeds=["oa:W_H2O_CONF", "oa:W_MAGICPIG"],
                exclude_ids=["oa:W_HASH_ATTN"],
                limit=2,
                offset=1,
                relation_filter="coupling_only",
            )
            self.assertIn("expand_by_coupling", p2)


class TestBackendAndCouplingContracts(unittest.TestCase):
    """Merged from `test_track_a_integration.py` to enforce CorpusBackend & CouplingExpansionResult invariants."""

    def setUp(self) -> None:
        self.backend = FixtureBackend()
        self.paper = self.backend.get_papers_batch(["oa:W_H2O_CONF"])["oa:W_H2O_CONF"]

    def test_six_backend_methods_remain_synchronous(self) -> None:
        from src.contracts import CorpusBackend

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
        from src.algorithms.coupling_contracts import CouplingCandidate, CouplingExpansionResult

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
        from src.algorithms.coupling_contracts import CouplingCandidate, CouplingExpansionResult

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
        from src.algorithms.coupling_contracts import CouplingExpansionResult

        with self.assertRaisesRegex(ValueError, "TraceNodeSnapshot"):
            CouplingExpansionResult(
                "Synthetic output", trace_nodes=[{"paper_id": self.paper.paper_id}]
            )

    def test_backend_factory_forwards_environment_keywords_and_mounts_real_coupling(self) -> None:
        from unittest.mock import patch

        from src.algorithms.coupling_ppr import expand_by_coupling
        from src.contracts import CorpusBackend
        from src.servers import _runtime, ours_mcp

        class LiveProbe(FixtureBackend):
            def __init__(self, cache_path="data/cache/live.sqlite3", mailto=None):
                super().__init__()
                self.received = (cache_path, mailto)

        class SnapshotProbe(FixtureBackend):
            def __init__(self, snapshot_dir=None, target_paper_id=None, cutoff_date=None):
                super().__init__()
                self.received = (snapshot_dir, target_paper_id, cutoff_date)

        environment = {
            "CITELODE_SQLITE_PATH": "synthetic-cache.sqlite3",
            "CITELODE_OPENALEX_MAILTO": "test@example.org",
            "CITELODE_SNAPSHOT_DIR": "synthetic-snapshot",
            "CITELODE_CUTOFF_DATE": "2025-01-01",
        }
        with (
            patch.object(_runtime, "LiveBackend", LiveProbe),
            patch.object(_runtime, "SnapshotBackend", SnapshotProbe),
            patch.dict("os.environ", environment, clear=True),
        ):
            live_instance, live_name = _runtime.create_backend("live")
            snap_instance, snap_name = _runtime.create_backend(
                "snapshot", target_paper_id="oa:W_TARGET"
            )
        self.assertIsInstance(live_instance, CorpusBackend)
        self.assertEqual(live_name, "live")
        self.assertEqual(live_instance.received, ("synthetic-cache.sqlite3", "test@example.org"))
        self.assertEqual(snap_name, "snapshot")
        self.assertEqual(
            snap_instance.received, ("synthetic-snapshot", "oa:W_TARGET", "2025-01-01")
        )
        with self.assertRaises(TypeError):
            _runtime.create_backend("fixture", unknown_kwarg=1)

        with tempfile.TemporaryDirectory() as temporary:
            service = ours_mcp.OursMCPService(FixtureBackend(), log_dir=Path(temporary))
            self.assertIs(service._coupling_fn, expand_by_coupling)
            self.assertTrue(service.expand_by_coupling(["oa:W_H2O_CONF"], limit=3).strip())
        self.assertFalse(inspect.iscoroutinefunction(expand_by_coupling))


if __name__ == "__main__":
    unittest.main()
