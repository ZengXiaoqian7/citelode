"""
Unit Tests for `eval/run_agentic.py` and `inspector_ui/server.py`.
"""

from __future__ import annotations

import json
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from eval.run_agentic import (
    compute_alpha_ndcg_at_k,
    compute_aspect_coverage_at_k,
    evaluate_four_arms,
    run_milestone1_closed_loop,
)
from inspector_ui.server import (
    create_inspector_http_server,
    list_trace_files,
    load_trace_events,
)


class TestAgenticEvalAndInspectorUI(unittest.TestCase):
    def test_milestone1_five_query_closed_loop_and_ui_replay(self) -> None:
        """Milestone 1 runner executes 5 queries end-to-end and Inspector UI serves static + trace routes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir) / "logs"
            summary = run_milestone1_closed_loop(backend_spec="fixture", log_dir=log_dir)

            self.assertEqual(summary["num_queries"], 5)
            self.assertEqual(summary["completed_count"], 5)
            self.assertEqual(summary["completion_rate"], 1.0)
            self.assertGreater(summary["avg_payload_tokens"], 0)

            traces = list_trace_files(log_dir)
            self.assertEqual(len(traces), 5)
            first_fname = traces[0]["filename"]
            detail = load_trace_events(log_dir, first_fname)
            self.assertEqual(len(detail["events"]), 3)

            # Verify live HTTP endpoints of Inspector UI + path traversal protection
            srv = create_inspector_http_server(host="127.0.0.1", port=0, log_dir=log_dir)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r_html:
                    self.assertEqual(r_html.status, 200)
                    html_body = r_html.read().decode("utf-8")
                    self.assertIn("CiteLode Inspector", html_body)
                    self.assertIn('<script src="demo_suite.js"></script>', html_body)

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/demo_suite.js", timeout=5) as r_demo:
                    self.assertEqual(r_demo.status, 200)
                    demo_js = r_demo.read().decode("utf-8")
                    self.assertTrue(demo_js.startswith("window.BUILTIN_DEMO_SUITE="))

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/traces", timeout=5) as r_list:
                    data_list = json.loads(r_list.read().decode("utf-8"))
                    self.assertEqual(len(data_list["traces"]), 5)
                    self.assertEqual(len(data_list["traces"][0]["events"]), 3)

                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/traces/{first_fname}", timeout=5
                ) as r_det:
                    data_det = json.loads(r_det.read().decode("utf-8"))
                    self.assertEqual(len(data_det["events"]), 3)

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/traces/..%2Fsecret.jsonl", timeout=5)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_four_arm_ablation_ladder_and_audit_export(self) -> None:
        """Compare b0 -> b1 -> ours_no_sec_weight -> ours_full on dual token metrics & trap avoidance."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir) / "logs"
            out_dir = Path(tmpdir) / "eval_out"
            report = evaluate_four_arms(
                arms=["b0", "b1", "ours_no_sec_weight", "ours_full"],
                backend_spec="fixture",
                driver="scripted",
                log_dir=log_dir,
                output_dir=out_dir,
            )

            arms = report["arms"]
            self.assertEqual(set(arms.keys()), {"b0", "b1", "ours_no_sec_weight", "ours_full"})

            # Scripted selection tests plumbing, not semantic support or trap avoidance.
            self.assertIsNotNone(arms["ours_full"]["avg_gold_recall"])
            self.assertGreaterEqual(arms["ours_full"]["trap_hit_count"], 0)
            self.assertLess(
                arms["ours_full"]["avg_cumulative_conversation_tokens"],
                arms["b0"]["avg_cumulative_conversation_tokens"],
            )

            # Audit files exported for two-person human verification
            self.assertTrue(Path(report["audit_jsonl_path"]).exists())
            self.assertTrue(Path(report["audit_csv_path"]).exists())
            audit_lines = Path(report["audit_jsonl_path"]).read_text(encoding="utf-8").strip().splitlines()
            self.assertGreater(len(audit_lines), 0)
            self.assertEqual(
                arms["b1"]["tools"],
                ["raw_search", "raw_citations", "plain_bm25"],
            )
            self.assertGreater(arms["ours_full"]["avg_verified_paper_count"], 0)

    def test_runner_cli_config_propagation_and_zero_text_honesty(self) -> None:
        """Verify `eval.run_agentic.main` propagates `--config` and flags zero-text candidates honestly."""
        import contextlib
        import io

        from eval.run_agentic import AgenticTaskSpec
        from eval.run_agentic import main as agentic_main
        from src.backends.fixture_backend import FixtureBackend
        from src.contracts import PagedResult

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg_path = tmp / "runtime.toml"
            log_dir = tmp / "cfg_logs"
            cfg_path.write_text(
                'schema_version = "0.2"\n'
                "[backend]\n"
                'mode = "fixture"\n'
                "default_citing_cap = 3\n"
                "[tracing]\n"
                f'directory = "{log_dir.as_posix()}"\n',
                encoding="utf-8",
            )
            q_path = tmp / "one_q.jsonl"
            q_path.write_text(
                json.dumps(
                    {
                        "task_id": "cli_q1",
                        "prompt": "Find H2O training-free KV eviction.",
                        "search_queries": ["H2O heavy-hitter KV cache"],
                        "conditions": ["training-free"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = agentic_main(
                    [
                        "--config",
                        str(cfg_path),
                        "--driver",
                        "milestone1",
                        "--queries-jsonl",
                        str(q_path),
                    ],
                    environ={},
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["runtime"]["backend"]["default_citing_cap"], 3)
            self.assertEqual(Path(parsed["runtime"]["tracing"]["directory"]), log_dir.resolve())
            self.assertGreater(parsed["runs"][0]["verified_paper_count"], 0)

            # Zero-text backend must mark run incomplete (`completed=False`), never falsely verified
            class ZeroTextBackend(FixtureBackend):
                def get_paper_passages(self, paper_id: str):
                    return PagedResult(items=[], truncated=False, fetched_count=0, source_note="no_text_available")

            from unittest.mock import patch

            with patch("eval.run_agentic.create_backend", return_value=(ZeroTextBackend(), "fixture")):
                z_res = run_milestone1_closed_loop(
                    queries=[
                        AgenticTaskSpec(
                            task_id="zero_txt",
                            prompt="Test zero text",
                            search_queries=["H2O KV cache"],
                            conditions=["training-free"],
                        )
                    ],
                    log_dir=tmp / "z_logs",
                    environ={},
                )
            self.assertEqual(z_res["completed_count"], 0)
            self.assertFalse(z_res["runs"][0]["completed"])
            self.assertEqual(z_res["runs"][0]["verified_paper_count"], 0)
            self.assertGreater(len(z_res["runs"][0]["unavailable_paper_ids"]), 0)

    def test_doris_aspect_coverage_and_alpha_ndcg(self) -> None:
        """Verify Aspect Coverage@K and alpha-nDCG@K reward aspect diversity over single-cluster redundancy."""
        doc_aspects = {
            "doris:1": {"asp_eviction"},
            "doris:2": {"asp_eviction"},
            "doris:3": {"asp_eviction"},
            "doris:4": {"asp_lsh"},
            "doris:5": {"asp_quant"},
        }
        req = {"asp_eviction", "asp_lsh", "asp_quant"}

        redundant_rank = ["doris:1", "doris:2", "doris:3"]
        diverse_rank = ["doris:1", "doris:4", "doris:5"]

        self.assertAlmostEqual(compute_aspect_coverage_at_k(redundant_rank, doc_aspects, req, k=3), 0.3333, places=3)
        self.assertEqual(compute_aspect_coverage_at_k(diverse_rank, doc_aspects, req, k=3), 1.0)
        self.assertGreater(
            compute_alpha_ndcg_at_k(diverse_rank, doc_aspects, req, k=3),
            compute_alpha_ndcg_at_k(redundant_rank, doc_aspects, req, k=3),
        )

        # Red Line 6: Out-of-pool unannotated IDs at rank 1-2 must be ignored, not penalized as negatives
        mixed_with_out_of_pool = ["oa:OUT_OF_POOL_1", "oa:OUT_OF_POOL_2", "doris:1", "doris:4", "doris:5"]
        self.assertEqual(
            compute_aspect_coverage_at_k(
                mixed_with_out_of_pool,
                doc_aspects,
                req,
                k=3,
                official_pool_ids=set(doc_aspects.keys()),
            ),
            1.0,
        )

    def test_stage2_token_accounting_external_benchmarks_and_blind_review_pack(self) -> None:
        """
        Verify Stage 2 upgrades:
        1. `token_count_method` separates local payload estimates from genuine LLM API `usage`.
        2. External `.json` loader parses LitSearch & DORIS-MAE pool tasks and forwards `query_id`.
        3. Presentation `comparison_summary.md`/`.csv` and 30-item blind review sheets export cleanly.
        """
        import csv
        from unittest.mock import patch

        from eval.run_agentic import (
            compute_human_audit_metrics,
            export_blind_review_pack,
            load_tasks_from_file,
        )
        from src.backends.fixture_backend import FixtureBackend

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            suite_json = tmp / "external_suite.json"
            suite_json.write_text(
                json.dumps(
                    {
                        "queries": [
                            {
                                "id": "lit_inline_1",
                                "query": "Find H2O heavy-hitter KV cache eviction methods that are training-free.",
                                "corpusids": [25817921],
                                "query_type": "inline",
                            },
                            {
                                "query_id": "doris_q_kv",
                                "prompt": "Compare KV cache eviction, LSH sparse attention, and 2-bit quantization.",
                                "search_queries": [
                                    "H2O heavy-hitter KV cache eviction",
                                    "MagicPIG LSH sparse attention",
                                    "2-bit KV cache quantization",
                                ],
                                "conditions": ["training-free", "2-bit precision"],
                                "candidate_pool_ids": [
                                    "oa:W_H2O_CONF",
                                    "oa:W_MAGICPIG",
                                    "oa:W_KIVI_QUANT",
                                    "oa:W_HUB_ATTENTION",
                                ],
                                "doc_to_aspects": {
                                    "oa:W_H2O_CONF": ["eviction"],
                                    "oa:W_MAGICPIG": ["lsh"],
                                    "oa:W_KIVI_QUANT": ["quantization"],
                                },
                                "required_aspects": ["eviction", "lsh", "quantization"],
                                "trap_ids": ["oa:W_FINETUNE_TRAP"],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            loaded = load_tasks_from_file(suite_json)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].dataset, "litsearch")
            self.assertEqual(loaded[0].gold_ids, ["s2:25817921"])
            self.assertTrue(loaded[0].inline_citation_context)
            self.assertEqual(loaded[1].dataset, "doris-mae")
            self.assertEqual(loaded[1].query_id, "doris_q_kv")

            # Verify DORIS `query_id` forwarding & scripted non-billing accounting + MD/CSV exports
            seen_kwargs = []
            orig_fb = FixtureBackend

            def _spy_backend(*args, **kwargs):
                seen_kwargs.append(dict(kwargs))
                return orig_fb(), "doris"

            with patch("eval.run_agentic.create_backend", side_effect=_spy_backend):
                scripted_rep = evaluate_four_arms(
                    arms=["b1", "ours_full"],
                    backend_spec="doris",
                    driver="scripted",
                    tasks=[loaded[1]],
                    log_dir=tmp / "s_logs",
                    output_dir=tmp / "s_out",
                    environ={},
                )

            self.assertTrue(any(kw.get("query_id") == "doris_q_kv" for kw in seen_kwargs))
            self.assertFalse(scripted_rep["token_accounting"]["is_exact_provider_billing"])
            ours_s = scripted_rep["arms"]["ours_full"]
            self.assertIsNone(ours_s["avg_api_prompt_tokens"])
            self.assertIn("local_scripted_estimate:", ours_s["conversation_token_count_method"])
            self.assertIsNotNone(ours_s["avg_doris_aspect_coverage"])
            self.assertEqual(ours_s["trap_avoidance_rate"], 1.0)
            self.assertTrue(Path(scripted_rep["comparison_markdown_path"]).exists())
            self.assertTrue(Path(scripted_rep["comparison_csv_path"]).exists())
            md_text = Path(scripted_rep["comparison_markdown_path"]).read_text(encoding="utf-8")
            self.assertIn("Token Accounting & Evaluation Scope Notes", md_text)

            # Verify genuine `llm` driver records exact provider API usage (prompt/completion/cached/reasoning)
            llm_turns = [
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "locate_evidence",
                                            "arguments": json.dumps(
                                                {
                                                    "paper_ids": [
                                                        "oa:W_H2O_CONF",
                                                        "oa:W_HUB_ATTENTION",
                                                    ],
                                                    "conditions": ["training-free"],
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 410,
                        "completion_tokens": 45,
                        "total_tokens": 455,
                        "prompt_tokens_details": {"cached_tokens": 128},
                        "completion_tokens_details": {"reasoning_tokens": 16},
                    },
                },
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '{"recommended_ids": ["oa:W_H2O_CONF"], "notes": "verified"}',
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 690,
                        "completion_tokens": 30,
                        "total_tokens": 720,
                        "prompt_tokens_details": {"cached_tokens": 384},
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            ]

            with patch("eval.run_agentic._openai_chat_completion", side_effect=llm_turns):
                llm_rep = evaluate_four_arms(
                    arms=["ours_full"],
                    backend_spec="fixture",
                    driver="llm",
                    tasks=[loaded[1]],
                    log_dir=tmp / "l_logs",
                    output_dir=tmp / "l_out",
                    environ={"OPENAI_API_KEY": "sk-test-dummy"},
                )

            self.assertTrue(llm_rep["token_accounting"]["is_exact_provider_billing"])
            llm_arm = llm_rep["arms"]["ours_full"]
            self.assertEqual(llm_arm["token_count_method"], "provider_api_usage")
            self.assertEqual(llm_arm["conversation_token_count_method"], "provider_api_usage")
            self.assertEqual(llm_arm["avg_api_prompt_tokens"], 1100.0)
            self.assertEqual(llm_arm["avg_api_completion_tokens"], 75.0)
            self.assertEqual(llm_arm["avg_api_total_tokens"], 1175.0)
            self.assertEqual(llm_arm["avg_api_cached_tokens"], 512.0)
            self.assertEqual(llm_rep["runs"][0]["api_reasoning_tokens"], 16)

            # Verify unavailable paper `oa:W_HUB_ATTENTION` is pre-marked undetermined in blind review sheet
            with open(llm_rep["blind_review_csv_path"], "r", encoding="utf-8") as fh:
                blind_rows = list(csv.DictReader(fh))
            self.assertGreaterEqual(len(blind_rows), 2)
            self.assertNotIn("arm", blind_rows[0])
            unavail_entries = [b for b in blind_rows if b["paper_id"] == "oa:W_HUB_ATTENTION"]
            self.assertEqual(len(unavail_entries), 1)
            self.assertEqual(unavail_entries[0]["undetermined"], "true")
            self.assertEqual(unavail_entries[0]["unavailable_reason"], "no_text_available")

            # Verify 30-item cap on stratified blind review sampling over >30 population
            synthetic_pop = [
                {
                    "run_id": f"r_{i}",
                    "task_id": f"q_{i % 5}",
                    "arm": "ours_full" if i % 2 == 0 else "b1",
                    "paper_id": f"oa:W_{i}",
                    "paper_title": f"Paper {i}",
                    "paper_url": "",
                    "condition": "cond",
                    "source_scope": "fulltext",
                    "snippet_rank": 1,
                    "section_title": "Related Work" if i % 7 == 0 else "Method",
                    "section_role": "related_work" if i % 7 == 0 else "method",
                    "score": 4.2,
                    "caution_note": "CAUTION" if i % 7 == 0 else "",
                    "snippet_text": f"Snippet {i}",
                    "unavailable_reason": "",
                    "claim_supported": "yes" if i % 3 != 0 else "no",
                    "self_vs_prior_work_attribution": (
                        "prior_related_work" if i % 7 == 0 else "self_contribution"
                    ),
                    "undetermined": "false",
                }
                for i in range(48)
            ]
            pack_30 = export_blind_review_pack(
                synthetic_pop, tmp / "pack30", sample_size=30, seed=42
            )
            self.assertEqual(pack_30["sampled_count"], 30)
            self.assertEqual(pack_30["sampling_method"], "stratified_seeded_blind_sample")
            metrics = compute_human_audit_metrics(synthetic_pop[:10])
            self.assertIsNotNone(metrics["condition_support_accuracy_decidable"])
            self.assertIsNotNone(metrics["prior_work_misattribution_rate"])

    def test_stage3_inspector_unavailable_coupling_and_arm_comparison(self) -> None:
        """
        Verify Inspector UI raw-trace contract, external `demo_suite.js` bundle, and
        frontend multi-arm / unavailable / coupling UI components.
        """
        from src.backends.fixture_backend import FixtureBackend
        from src.servers.ours_mcp import OursMCPService

        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir) / "ui_logs"

            class MixedErrorBackend(FixtureBackend):
                def get_paper_passages(self, paper_id: str):
                    if paper_id == "oa:W_BROKEN_FETCH":
                        raise RuntimeError("simulated ar5iv timeout")
                    return super().get_paper_passages(paper_id)

            svc = OursMCPService(
                MixedErrorBackend(),
                log_dir=log_dir,
                session_id="ours_mixed_unavail",
            )
            svc.expand_by_coupling(
                seeds=["oa:W_H2O_CONF", "oa:W_MAGICPIG"],
                exclude_ids=["oa:W_KVQUANT"],
                limit=6,
                offset=0,
            )
            svc.locate_evidence(
                paper_ids=["oa:W_H2O_CONF", "oa:W_HUB_ATTENTION", "oa:W_BROKEN_FETCH"],
                conditions=["training-free"],
            )

            events = load_trace_events(log_dir, "trace_ours_mixed_unavail.jsonl")["events"]
            self.assertEqual(len(events), 2)
            self.assertTrue(any(n.get("role") == "coupling_only" for n in events[0]["nodes"]))
            self.assertTrue(any(e.get("shared_via") for e in events[0]["edges"]))
            self.assertEqual(events[1]["status_summary"]["unavailable_papers"], 2)
            self.assertEqual(events[1]["status_summary"]["paper_errors"], 1)
            self.assertIn("simulated ar5iv timeout", events[1]["error"])

            srv = create_inspector_http_server(host="127.0.0.1", port=0, log_dir=log_dir)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/demo_suite.js", timeout=5) as r_demo:
                    demo_js = r_demo.read().decode("utf-8").strip()
                    demo_suite = json.loads(demo_js[len("window.BUILTIN_DEMO_SUITE=") : -1])
                    self.assertEqual(len(demo_suite), 3)

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r_html:
                    html_text = r_html.read().decode("utf-8")
                    self.assertIn('<script src="demo_suite.js"></script>', html_text)
                    self.assertIn("arm-compare-band", html_text)
                    self.assertIn("UNAVAILABLE_PAPERS", html_text)
                    self.assertIn("SHARED FOUNDATIONS DRIVING COUPLING", html_text)
                    self.assertIn("同题多实验臂一键切换对比", html_text)
                    self.assertNotIn("fonts.googleapis.com", html_text)
                    self.assertNotIn("fonts.gstatic.com", html_text)
                    self.assertIn("codex|claude", html_text)
                    self.assertIn("STRUCTURED QUOTE MATRIX", html_text)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_host_cli_codex_and_claude_drivers_with_isolated_cwd_and_mock_subprocesses(self) -> None:
        """
        Verify `--driver claude` and `--driver codex`:
        1. `ours_no_sec_weight` and `ours_full` load the exact same `SKILL.md` byte-for-byte.
        2. Every `(task, arm)` executes in a fresh empty temporary `cwd` outside `PROJECT_ROOT`
           with built-in repo/web tools disabled and only that arm's MCP tools mounted.
        3. Provider usage tokens (`input_tokens`, `cached_tokens`, `output_tokens`, `reasoning_tokens`)
           are accurately accounted alongside `TraceLogger` payload tokens (`null` when omitted).
        """
        import subprocess
        from unittest.mock import patch

        from eval.run_agentic import (
            PROJECT_ROOT,
            AgenticTaskSpec,
            load_arm_skill_instructions,
        )
        from src.backends.fixture_backend import FixtureBackend
        from src.servers.baseline_mcp import BaselineMCPService
        from src.servers.ours_mcp import OursMCPService

        # 1. Exact prompt symmetry between `ours_no_sec_weight` and `ours_full`
        instr_b0 = load_arm_skill_instructions("b0")
        instr_b1 = load_arm_skill_instructions("b1")
        instr_no_sec = load_arm_skill_instructions("ours_no_sec_weight")
        instr_full = load_arm_skill_instructions("ours_full")
        self.assertEqual(instr_no_sec, instr_full)
        self.assertIn("search_and_cluster", instr_full)
        self.assertIn("NO_TEXT", instr_full)
        self.assertIn("raw_fulltext", instr_b0)
        self.assertIn("plain_bm25", instr_b1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_claude = tmp / "fake_claude"
            fake_codex = tmp / "fake_codex"
            fake_claude.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_codex.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_claude.chmod(0o755)
            fake_codex.chmod(0o755)

            task = AgenticTaskSpec(
                task_id="host_smoke_q1",
                prompt="Find training-free KV cache eviction and LSH sparse attention papers.",
                search_queries=["H2O heavy-hitter KV cache", "MagicPIG LSH KV cache"],
                conditions=["training-free"],
                gold_ids=["oa:W_H2O_CONF", "oa:W_MAGICPIG"],
                trap_ids=["oa:W_FINETUNE_TRAP"],
            )

            # 2. Test `--driver claude` across `b1` and `ours_full`
            claude_cwds = []

            def _mock_claude_proc(cmd, *, cwd, env, timeout_sec):
                # Must execute in a completely empty temp dir outside repo root
                self.assertEqual(list(cwd.iterdir()), [])
                self.assertFalse(cwd.resolve().is_relative_to(PROJECT_ROOT.resolve()))
                self.assertNotIn("CLAUDECODE", env)
                claude_cwds.append(str(cwd))

                self.assertIn("--strict-mcp-config", cmd)
                tools_idx = cmd.index("--tools")
                self.assertEqual(cmd[tools_idx + 1], "")
                allowed_idx = cmd.index("--allowedTools")
                allowed = cmd[allowed_idx + 1].split(",")
                self.assertEqual(len(allowed), 3)
                self.assertTrue(all(a.startswith("mcp__citelode__") for a in allowed))

                cfg_idx = cmd.index("--mcp-config")
                mcp_cfg = json.loads(Path(cmd[cfg_idx + 1]).read_text(encoding="utf-8"))
                srv_args = mcp_cfg["mcpServers"]["citelode"]["args"]
                sess_id = srv_args[srv_args.index("--session-id") + 1]
                ldir = Path(srv_args[srv_args.index("--log-dir") + 1])

                # Simulate MCP stdio server writing real TraceLogger events
                fb = FixtureBackend()
                if "src.servers.baseline_mcp" in srv_args:
                    bsvc = BaselineMCPService(fb, mode="b1", log_dir=ldir, session_id=sess_id)
                    bsvc.raw_search("H2O heavy-hitter KV cache", limit=5)
                    bsvc.plain_bm25(["oa:W_H2O_CONF", "oa:W_HUB_ATTENTION"], ["training-free"])
                else:
                    osvc = OursMCPService(fb, log_dir=ldir, session_id=sess_id)
                    osvc.search_and_cluster(["H2O heavy-hitter KV cache", "MagicPIG LSH KV cache"])
                    osvc.locate_evidence(["oa:W_H2O_CONF", "oa:W_MAGICPIG"], ["training-free"])

                stdout = "\n".join(
                    [
                        '[claude-code:unrecognized_model] {"model":"swe-2-max","query_source":"sdk"}',
                        json.dumps(
                            {
                                "type": "result",
                                "subtype": "success",
                                "is_error": False,
                                "num_turns": 3,
                                "result": '{"recommended_ids": ["oa:W_H2O_CONF", "oa:W_MAGICPIG"], "notes": "verified"}',
                                "usage": {
                                    "input_tokens": 900,
                                    "cache_creation_input_tokens": 200,
                                    "cache_read_input_tokens": 500,
                                    "output_tokens": 85,
                                    "output_tokens_details": {"thinking_tokens": 20},
                                },
                            }
                        ),
                    ]
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

            with patch("eval.run_agentic._invoke_host_subprocess", side_effect=_mock_claude_proc):
                claude_rep = evaluate_four_arms(
                    arms=["b1", "ours_full"],
                    backend_spec="fixture",
                    driver="claude",
                    tasks=[task],
                    log_dir=tmp / "claude_logs",
                    output_dir=tmp / "claude_out",
                    environ={
                        "CITELODE_CLAUDE_BIN": str(fake_claude),
                        "CLAUDECODE": "1",
                    },
                )

            self.assertEqual(len(set(claude_cwds)), 2)
            self.assertTrue(claude_rep["token_accounting"]["is_exact_provider_billing"])
            c_ours = claude_rep["arms"]["ours_full"]
            self.assertEqual(c_ours["completion_rate"], 1.0)
            self.assertEqual(c_ours["avg_gold_recall"], 1.0)
            self.assertEqual(c_ours["token_count_method"], "provider_api_usage")
            self.assertEqual(c_ours["avg_api_prompt_tokens"], 1600.0)
            self.assertEqual(c_ours["avg_api_cached_tokens"], 500.0)
            self.assertEqual(c_ours["avg_api_completion_tokens"], 85.0)
            self.assertEqual(c_ours["avg_api_total_tokens"], 1685.0)
            self.assertGreater(c_ours["avg_payload_tokens_total"], 0.0)
            ours_run = [r for r in claude_rep["runs"] if r["arm"] == "ours_full"][0]
            self.assertEqual(ours_run["api_reasoning_tokens"], 20)

            # Inspector UI lists raw `claude` traces across arms cleanly
            c_traces = list_trace_files(tmp / "claude_logs")
            self.assertEqual(len(c_traces), 2)

            # 3. Test `--driver codex` JSONL event stream (OpenAI non-double-counted cached_input_tokens)
            def _mock_codex_proc(cmd, *, cwd, env, timeout_sec):
                self.assertEqual(list(cwd.iterdir()), [])
                self.assertFalse(cwd.resolve().is_relative_to(PROJECT_ROOT.resolve()))
                self.assertIn("exec", cmd)
                self.assertIn("--json", cmd)
                self.assertIn("--skip-git-repo-check", cmd)
                self.assertIn("read-only", cmd)
                self.assertTrue(any('web_search="disabled"' in arg for arg in cmd))
                mcp_arg = [arg for arg in cmd if arg.startswith("mcp_servers={citelode=")]
                self.assertEqual(len(mcp_arg), 1)

                # Extract session_id from TOML override args and emit trace
                m_sid = re.search(r'"--session-id",\s*"([^"]+)"', mcp_arg[0])
                self.assertIsNotNone(m_sid)
                sess_id = m_sid.group(1)  # type: ignore[union-attr]
                osvc = OursMCPService(
                    FixtureBackend(), log_dir=tmp / "codex_logs", session_id=sess_id
                )
                osvc.search_and_cluster(["H2O heavy-hitter KV cache"])
                osvc.locate_evidence(["oa:W_H2O_CONF"], ["training-free"])

                stdout = "\n".join(
                    [
                        json.dumps({"type": "thread.started", "thread_id": "th_1"}),
                        json.dumps(
                            {
                                "type": "turn.completed",
                                "usage": {
                                    "input_tokens": 1200,
                                    "cached_input_tokens": 400,
                                    "output_tokens": 60,
                                },
                            }
                        ),
                        json.dumps(
                            {
                                "type": "item.completed",
                                "item": {
                                    "id": "msg_2",
                                    "type": "agent_message",
                                    "text": 'Final recommendation:\n{"recommended_ids": ["oa:W_H2O_CONF"], "notes": "ok"}',
                                },
                            }
                        ),
                        json.dumps(
                            {
                                "type": "turn.completed",
                                "usage": {
                                    "input_tokens": 1800,
                                    "cached_input_tokens": 1100,
                                    "output_tokens": 45,
                                },
                            }
                        ),
                    ]
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

            with patch("eval.run_agentic._invoke_host_subprocess", side_effect=_mock_codex_proc):
                codex_rep = evaluate_four_arms(
                    arms=["ours_full"],
                    backend_spec="fixture",
                    driver="codex",
                    tasks=[task],
                    log_dir=tmp / "codex_logs",
                    output_dir=tmp / "codex_out",
                    environ={"CITELODE_CODEX_BIN": str(fake_codex)},
                )

            x_ours = codex_rep["arms"]["ours_full"]
            self.assertEqual(x_ours["completion_rate"], 1.0)
            self.assertEqual(x_ours["avg_api_prompt_tokens"], 3000.0)
            self.assertEqual(x_ours["avg_api_cached_tokens"], 1500.0)
            self.assertEqual(x_ours["avg_api_completion_tokens"], 105.0)
            self.assertEqual(x_ours["avg_api_total_tokens"], 3105.0)
            self.assertIsNone(codex_rep["runs"][0]["api_reasoning_tokens"])


if __name__ == "__main__":
    unittest.main()


def test_neutral_prompt_is_identical_for_all_host_arms(tmp_path):
    import subprocess
    from unittest.mock import patch

    from eval.run_agentic import (
        FIXTURE_CLOSED_LOOP_QUERIES,
        NEUTRAL_SYSTEM_PROMPT,
        run_host_cli_arm_task,
    )
    from src.config import load_settings

    prompts = []

    def fake_invoke(argv, **kwargs):
        prompts.append(argv[argv.index("--system-prompt") + 1] if "--system-prompt" in argv
                       else argv[-1].split("\n\n---\n\n## Research Task", 1)[0])
        return subprocess.CompletedProcess(argv, 0, '{"result":"done"}', '')

    with patch('eval.run_agentic.resolve_host_cli_binary', return_value='/offline/claude'), \
         patch('eval.run_agentic._invoke_host_subprocess', side_effect=fake_invoke):
        for driver, arm in [(d, a) for d in ('claude', 'codex') for a in ('b0', 'b1', 'ours_full')]:
            run_host_cli_arm_task(driver, arm, FIXTURE_CLOSED_LOOP_QUERIES[0],
                                 load_settings(group=arm, environ={}), tmp_path,
                                 model=None, max_turns=1, audit_rows=[], environ={},
                                 neutral_system_prompt=True)
    assert prompts == [NEUTRAL_SYSTEM_PROMPT] * 6


def test_returned_model_and_full_answer_and_real_tool_text_persisted(tmp_path):
    import subprocess
    from unittest.mock import patch

    from eval.run_agentic import (
        FIXTURE_CLOSED_LOOP_QUERIES,
        _parse_claude_cli_output,
        run_host_cli_arm_task,
    )
    from src.backends.fixture_backend import FixtureBackend
    from src.config import load_settings
    from src.servers.ours_mcp import OursMCPService

    tmp_path = tmp_path / "host-中文-é"
    tmp_path.mkdir()
    answer = "Full final text\n" + json.dumps({"recommended_ids": ["oa:W_H2O_CONF"]})
    payload = {
        "type": "result",
        "result": answer,
        "modelUsage": {"claude-real-version": {"outputTokens": 10}},
    }
    assert _parse_claude_cli_output(json.dumps(payload))["model_id"] == "claude-real-version"
    rows = []

    def invoke(argv, **kwargs):
        with open(argv[argv.index("--mcp-config") + 1], encoding="utf-8") as stream:
            cfg = json.load(stream)
        args = cfg["mcpServers"]["citelode"]["args"]
        sid = args[args.index("--session-id") + 1]
        service = OursMCPService(FixtureBackend(), log_dir=tmp_path, session_id=sid)
        service.locate_evidence(["oa:W_H2O_CONF"], ["training-free"])
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    with (
        patch("eval.run_agentic.resolve_host_cli_binary", return_value="/offline/claude"),
        patch("eval.run_agentic._invoke_host_subprocess", side_effect=invoke),
        patch(
            "eval.run_agentic._collect_audit_rows", side_effect=AssertionError("posthoc forbidden")
        ),
    ):
        record, _ = run_host_cli_arm_task(
            "claude",
            "b1",
            FIXTURE_CLOSED_LOOP_QUERIES[0],
            load_settings(environ={}),
            tmp_path,
            model="requested-alias",
            max_turns=1,
            audit_rows=rows,
            environ={},
        )
    assert record.error_or_failure_reason is None, record.error_or_failure_reason
    assert record.final_text == answer and record.model_id == "claude-real-version"
    with open(record.run_artifact_path, encoding="utf-8") as stream:
        saved = json.load(stream)
    assert saved["final_text"] == answer and saved["tool_events"][0]["output_text"]
    assert rows == []


def test_repeats_counted_and_legacy_four_arms_retained(tmp_path):
    from eval.run_agentic import FIXTURE_CLOSED_LOOP_QUERIES, evaluate_four_arms

    report = evaluate_four_arms(
        arms=["b0", "b1", "ours_full"],
        backend_spec="fixture",
        driver="scripted",
        tasks=FIXTURE_CLOSED_LOOP_QUERIES[:1],
        log_dir=tmp_path / "logs",
        output_dir=tmp_path / "output",
        environ={},
        repeats=2,
        neutral_system_prompt=True,
    )
    assert len(report["runs"]) == 6 and report["repeats"] == 2
    assert {r["repeat_index"] for r in report["runs"]} == {0, 1}


def test_snapshot_task_guard_crosses_real_mcp_argv_boundary(tmp_path):
    from dataclasses import replace

    from eval.build_refcompletion import SnapshotWriter
    from eval.run_agentic import (
        FIXTURE_CLOSED_LOOP_QUERIES,
        _build_isolated_mcp_server_spec,
        _instantiate_task_backend,
    )
    from src.config import load_settings
    from src.contracts import PaperNode

    writer = SnapshotWriter(tmp_path / "snapshot")
    writer.paper(PaperNode("oa:W1", "Hidden", pub_date="2025-01-01"))
    writer.close()
    settings = load_settings(
        environ={},
        overrides={"backend.mode": "snapshot", "backend.snapshot_dir": str(tmp_path / "snapshot")},
    )
    task = replace(
        FIXTURE_CLOSED_LOOP_QUERIES[0], target_paper_id="oa:W1", cutoff_date="2025-01-01"
    )
    backend, _ = _instantiate_task_backend(settings, task)
    assert not backend.resolve_papers(["oa:W1"])
    backend.close()
    _, argv, env, _ = _build_isolated_mcp_server_spec(
        "b0", task, settings, tmp_path, "bound", {"OPENALEX_API_KEY": "secret"}
    )
    assert argv[argv.index("--target-paper-id") + 1] == "oa:W1"
    assert argv[argv.index("--cutoff-date") + 1] == "2025-01-01"
    assert "OPENALEX_API_KEY" not in env
