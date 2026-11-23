"""
Unit Tests for `eval/run_agentic.py` and `inspector_ui/server.py`.
"""

from __future__ import annotations

import json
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
    list_trace_summaries,
    load_trace_detail,
)


class TestAgenticEvalAndInspectorUI(unittest.TestCase):
    def test_milestone1_five_query_closed_loop_and_ui_replay(self) -> None:
        """Milestone 1 runner executes 5 queries end-to-end and Inspector UI serves cumulative graphs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir) / "logs"
            summary = run_milestone1_closed_loop(backend_spec="fixture", log_dir=log_dir)

            self.assertEqual(summary["num_queries"], 5)
            self.assertEqual(summary["completed_count"], 5)
            self.assertEqual(summary["completion_rate"], 1.0)
            self.assertGreater(summary["avg_payload_tokens"], 0)

            traces = list_trace_summaries(log_dir)
            self.assertEqual(len(traces), 5)
            first_fname = traces[0]["filename"]
            detail = load_trace_detail(log_dir, first_fname)
            self.assertEqual(len(detail["events"]), 3)
            self.assertEqual(len(detail["cumulative_graphs"]), 3)
            self.assertGreaterEqual(
                len(detail["cumulative_graphs"][2]["nodes"]),
                len(detail["cumulative_graphs"][0]["nodes"]),
            )

            # Verify live HTTP endpoints of Inspector UI + path traversal protection
            srv = create_inspector_http_server(host="127.0.0.1", port=0, log_dir=log_dir)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r_html:
                    self.assertEqual(r_html.status, 200)
                    self.assertIn("CiteLode Inspector", r_html.read().decode("utf-8"))

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/traces", timeout=5) as r_list:
                    data_list = json.loads(r_list.read().decode("utf-8"))
                    self.assertEqual(len(data_list["traces"]), 5)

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
                backend_spec="fixture",
                driver="scripted",
                log_dir=log_dir,
                output_dir=out_dir,
            )

            arms = report["arms"]
            self.assertEqual(set(arms.keys()), {"b0", "b1", "ours_no_sec_weight", "ours_full"})

            # Ours-Full achieves higher gold recall than B0/B1, zero trap hits, and fewer turns/conv tokens than B0
            self.assertGreater(arms["ours_full"]["avg_gold_recall"], arms["b0"]["avg_gold_recall"])
            self.assertEqual(arms["ours_full"]["trap_hit_count"], 0)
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
        Verify Stage 3 `inspector_ui` upgrades:
        1. Same-task `B0 / B1 / Ours-NoSecW / Ours-Full` sessions group cleanly in `/api/comparisons`.
        2. `load_trace_detail` surfaces `unavailable` nodes, `partial_error`, `excluded_from_output`,
           and `shared_reference_ids` / `step_coupling_details`.
        3. `index.html` exposes bilingual multi-arm comparison & unavailable/coupling UI components.
        """
        from eval.run_agentic import AgenticTaskSpec
        from inspector_ui.server import group_trace_comparisons
        from src.backends.fixture_backend import FixtureBackend
        from src.servers.ours_mcp import OursMCPService

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            log_dir = tmp / "ui_logs"

            # Run 4 arms on a task that also hits an unavailable no-text stub + mixed error
            class MixedErrorBackend(FixtureBackend):
                def get_paper_passages(self, paper_id: str):
                    if paper_id == "oa:W_BROKEN_FETCH":
                        raise RuntimeError("simulated ar5iv timeout")
                    return super().get_paper_passages(paper_id)

            evaluate_four_arms(
                backend_spec="fixture",
                driver="scripted",
                tasks=[
                    AgenticTaskSpec(
                        task_id="ui_cmp_q1",
                        prompt="Compare KV eviction and LSH routing.",
                        search_queries=["H2O heavy-hitter KV cache", "MagicPIG LSH KV cache"],
                        conditions=["training-free"],
                        gold_ids=["oa:W_H2O_CONF"],
                    )
                ],
                log_dir=log_dir,
                output_dir=tmp / "ui_out",
                environ={},
            )

            # Also record a dedicated session with unavailable (`oa:W_HUB_ATTENTION`) + partial_error (`oa:W_BROKEN_FETCH`)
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

            summaries = list_trace_summaries(log_dir)
            comparisons = group_trace_comparisons(summaries)
            self.assertEqual(len(comparisons), 1)
            self.assertEqual(
                [a["arm"] for a in comparisons[0]["arms"]],
                ["b0", "b1", "ours_no_sec_weight", "ours_full"],
            )
            self.assertGreater(comparisons[0]["baseline_b0_payload_tokens"], 0)

            mixed_det = load_trace_detail(log_dir, "trace_ours_mixed_unavail.jsonl")
            meta = mixed_det["session_meta"]
            self.assertEqual(meta["unavailable_paper_count"], 2)
            self.assertEqual(meta["paper_error_count"], 1)
            self.assertTrue(meta["has_error"])
            self.assertIn("simulated ar5iv timeout", meta["error_messages"][0])
            self.assertGreater(len(meta["shared_reference_ids"]), 0)
            self.assertGreater(
                len(mixed_det["step_coupling_details"][0]["shared_foundations"]),
                0,
            )

            final_nodes = {
                n["paper_id"]: n for n in mixed_det["cumulative_graphs"][-1]["nodes"]
            }
            self.assertTrue(final_nodes["oa:W_HUB_ATTENTION"]["unavailable"])
            self.assertTrue(final_nodes["oa:W_BROKEN_FETCH"]["unavailable"])

            srv = create_inspector_http_server(host="127.0.0.1", port=0, log_dir=log_dir)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/comparisons", timeout=5) as resp:
                    cmp_payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(cmp_payload["comparisons"]), 1)

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r_html:
                    html_text = r_html.read().decode("utf-8")
                    self.assertIn("arm-compare-band", html_text)
                    self.assertIn("UNAVAILABLE_PAPERS", html_text)
                    self.assertIn("SHARED FOUNDATIONS DRIVING COUPLING", html_text)
                    self.assertIn("同题多实验臂一键切换对比", html_text)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
