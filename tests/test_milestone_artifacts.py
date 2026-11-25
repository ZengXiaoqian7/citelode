"""Failure attribution and durable observations for the real-source preflight driver."""

from __future__ import annotations

import hashlib
import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from eval.run_agentic import (
    FIXTURE_CLOSED_LOOP_QUERIES,
    main,
    run_milestone1_closed_loop,
)
from src.backends.fixture_backend import FixtureBackend
from src.backends.live_backend import LiveBackend
from src.servers.ours_mcp import OursMCPService


class TestMilestoneArtifacts(unittest.TestCase):
    def run_one(self, directory, **kwargs):
        return run_milestone1_closed_loop(
            backend_spec="fixture",
            queries=FIXTURE_CLOSED_LOOP_QUERIES[:1],
            log_dir=Path(directory) / "logs",
            output_dir=Path(directory) / "runs",
            environ={},
            **kwargs,
        )

    def test_repeated_attempts_keep_outputs_and_all_checksums(self):
        with tempfile.TemporaryDirectory() as directory:
            first = self.run_one(directory)
            first_trace = Path(first["runs"][0]["trace_path"]).read_bytes()
            second = self.run_one(directory)
            self.assertNotEqual(first["run_id"], second["run_id"])
            self.assertEqual(
                Path(first["runs"][0]["trace_path"]).read_bytes(), first_trace
            )
            self.assertEqual(first["completed_count"], 1)
            self.assertEqual(second["completed_count"], 1)
            root = Path(first["artifact_directory"])
            record = first["runs"][0]
            task = Path(record["artifact_path"])
            for name in (
                "01_search_and_cluster",
                "02_expand_by_coupling",
                "03_locate_evidence",
            ):
                step = json.loads(
                    (task / "steps" / (name + ".json")).read_text(encoding="utf-8")
                )
                self.assertIsNone(step["error"])
                self.assertTrue(step["output_text"])
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["state"], "finished")
            self.assertEqual(
                manifest["code"]["driver_transport"], "direct_service_calls"
            )
            self.assertIsNone(manifest["code"]["model_usage"])
            for relative, digest in json.loads(
                (root / "checksums.json").read_text()
            ).items():
                self.assertEqual(
                    hashlib.sha256((root / relative).read_bytes()).hexdigest(), digest
                )
            self.assertTrue(manifest["code"]["source_sha256"])

    def test_mixed_paper_failures_are_partial_and_passages_are_not_requested_twice(
        self,
    ):
        class MixedBackend(FixtureBackend):
            def __init__(self):
                super().__init__()
                self.calls = []
                self.bad_id = None
                self.closed = False

            def get_paper_passages(self, paper_id):
                self.calls.append(paper_id)
                if self.bad_id is None:
                    self.bad_id = paper_id
                if paper_id == self.bad_id:
                    raise RuntimeError("temporary source failure")
                return super().get_paper_passages(paper_id)

            def close(self):
                self.closed = True

        backend = MixedBackend()
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "eval.run_agentic.create_backend", return_value=(backend, "fixture")
            ):
                result = self.run_one(directory)
            record = result["runs"][0]
            self.assertFalse(record["completed"])
            self.assertEqual(record["status"], "partial")
            self.assertEqual(result["partial_count"], 1)
            self.assertGreater(record["verified_paper_count"], 0)
            self.assertIn("temporary source failure", record["error"])
            self.assertEqual(len(backend.calls), len(set(backend.calls)))
            self.assertTrue(backend.closed)

    def test_error_in_an_earlier_trace_cannot_be_hidden_by_successful_verification(
        self,
    ):
        original = OursMCPService.expand_by_coupling

        def faulty_trace(service, **kwargs):
            output = original(service, **kwargs)
            path = service.logger.trace_path
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            rows[-1]["error"] = "upstream expansion partial failure"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            return output

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(OursMCPService, "expand_by_coupling", faulty_trace):
                result = self.run_one(directory)
            self.assertGreater(result["runs"][0]["verified_paper_count"], 0)
            self.assertEqual(result["completed_count"], 0)
            self.assertIn(
                "upstream expansion partial failure", result["runs"][0]["error"]
            )

    def test_factory_failure_is_saved_and_later_tasks_still_run(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "eval.run_agentic.create_backend",
                side_effect=[
                    RuntimeError("backend initialization failed"),
                    (FixtureBackend(), "fixture"),
                ],
            ):
                result = run_milestone1_closed_loop(
                    "fixture",
                    queries=FIXTURE_CLOSED_LOOP_QUERIES[:2],
                    environ={},
                    log_dir=Path(directory) / "logs",
                    output_dir=Path(directory) / "runs",
                )
            self.assertEqual(result["failed_count"], 1)
            self.assertEqual(result["completed_count"], 1)
            self.assertIn("initialization failed", result["runs"][0]["error"])
            self.assertTrue(
                (Path(result["runs"][0]["artifact_path"]) / "result.json").exists()
            )

    def test_live_driver_mounts_real_algorithm_and_archives_cached_sources(self):
        # Real LiveBackend, synthetic HTTP only; no public network in the test suite.
        from test_live_backend import HTML, Router, page, work

        def handler(host, path, query):
            if host != "api.openalex.org":
                return HTML
            if "search" in query:
                return page(
                    [
                        work(1, refs=[3], arxiv="2305.18290"),
                        work(2, refs=[3], arxiv="2306.00001"),
                    ]
                )
            if query.get("filter", "").startswith("ids.openalex:"):
                return page([work(3, count=10)])
            if query.get("filter") == "cites:W3":
                return page(
                    [
                        work(1, refs=[3], arxiv="2305.18290"),
                        work(2, refs=[3], arxiv="2306.00001"),
                    ]
                )
            return page([])

        from contextlib import nullcontext

        with tempfile.TemporaryDirectory() as directory:
            backend = LiveBackend(
                ":memory:",
                transport=Router(handler),
                slot=lambda _: nullcontext(),
                include_arxiv_search=False,
            )
            with patch(
                "eval.run_agentic.create_backend", return_value=(backend, "live")
            ):
                with patch(
                    "src.servers.ours_mcp._builtin_coupling_ppr_fallback",
                    side_effect=AssertionError("fallback must not run"),
                ):
                    result = run_milestone1_closed_loop(
                        "live",
                        queries=FIXTURE_CLOSED_LOOP_QUERIES[:1],
                        environ={},
                        log_dir=Path(directory) / "logs",
                        output_dir=Path(directory) / "runs",
                    )
            record = result["runs"][0]
            self.assertEqual(result["completed_count"], 1, record["error"])
            self.assertEqual(
                record["coupling_implementation"],
                "src.algorithms.coupling_ppr.expand_by_coupling",
            )
            task = Path(record["artifact_path"])
            documents = json.loads(
                (task / "documents.json").read_text(encoding="utf-8")
            )
            self.assertTrue(documents)
            for document in documents.values():
                text = document["normalized_text"]
                for passage in document["passages"]:
                    start = passage["char_offset"]
                    self.assertEqual(
                        text[start : start + len(passage["text"])], passage["text"]
                    )
            root = Path(result["artifact_directory"])
            self.assertFalse(list(root.rglob("*.sqlite3")))
            raw = json.loads((task / "raw_sources.json").read_text(encoding="utf-8"))
            self.assertTrue(raw["objects"])
            for digest, entry in raw["objects"].items():
                content = gzip.decompress((root / entry["path"]).read_bytes())
                self.assertEqual(hashlib.sha256(content).hexdigest(), digest)

    def test_cli_question_limit_and_output_directory_are_effective(self):
        with tempfile.TemporaryDirectory() as directory:
            stream = io.StringIO()
            with redirect_stdout(stream):
                code = main(
                    [
                        "--driver",
                        "milestone1",
                        "--backend",
                        "fixture",
                        "--question-limit",
                        "1",
                        "--log-dir",
                        str(Path(directory) / "logs"),
                        "--output-dir",
                        str(Path(directory) / "runs"),
                    ],
                    environ={},
                )
            result = json.loads(stream.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(result["num_queries"], 1)
            self.assertEqual(
                Path(result["artifact_directory"]).resolve().parent,
                (Path(directory) / "runs").resolve(),
            )

    def test_cli_returns_failure_exit_code_and_keeps_exception_output(self):
        class BrokenBackend(FixtureBackend):
            def search_papers(self, *args, **kwargs):
                raise RuntimeError("search endpoint unavailable")

        with tempfile.TemporaryDirectory() as directory:
            stream = io.StringIO()
            with patch(
                "eval.run_agentic.create_backend",
                return_value=(BrokenBackend(), "fixture"),
            ):
                with redirect_stdout(stream):
                    code = main(
                        [
                            "--backend",
                            "fixture",
                            "--question-limit",
                            "1",
                            "--log-dir",
                            str(Path(directory) / "logs"),
                        ],
                        environ={},
                    )
            result = json.loads(stream.getvalue())
            self.assertEqual(code, 1)
            self.assertEqual(result["failed_count"], 1)
            path = (
                Path(result["runs"][0]["artifact_path"])
                / "steps"
                / "01_search_and_cluster.json"
            )
            step = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(step["state"], "failed")
            self.assertIn("search endpoint unavailable", step["error"])


if __name__ == "__main__":
    unittest.main()
