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
from inspector_ui.server import create_inspector_http_server, list_trace_summaries, load_trace_detail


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


if __name__ == "__main__":
    unittest.main()
