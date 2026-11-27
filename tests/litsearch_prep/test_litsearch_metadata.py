"""Bounded metadata fetching and honest corpus enrichment, without public requests."""

from __future__ import annotations

import gzip
import hashlib
import json
import socket
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import numpy as np

from eval.litsearch_prep import enrich_litsearch as enrichment
from eval.litsearch_prep import s2ag_metadata as metadata
from src.backends.bench_backend import BenchBackend
from tests.test_bench_backend import bundle

REVISION = "a" * 40


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class Clock:
    def __init__(self):
        self.now = 1_700_000_000.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class LitSearchMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.preparation = self.root / "preparation"
        self.preparation.mkdir()
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.cache = self.root / "cache.sqlite3"
        self.outputs = self.root / "outputs"
        self.clock = Clock()
        self.calls = []
        self.network = patch.object(
            socket.socket, "connect", side_effect=AssertionError("Unexpected network")
        )
        self.network.start()
        self.addCleanup(self.network.stop)
        self._prepare()

    def _prepare(self):
        report = {
            "dataset": "litsearch",
            "revision": REVISION,
            "input_integrity_ok": True,
            "corpus": {"rows": 3},
            "raw_dir": str(self.raw),
            "dataset_license_in_card": None,
        }
        (self.preparation / "report.json").write_text(json.dumps(report), encoding="utf-8")
        self.rows = [
            {
                "paper_id": "s2:1",
                "title": "Original title",
                "abstract": "Official abstract",
                "references": ["s2:9"],
                "year": 2020,
            },
            {"paper_id": "s2:2", "title": "", "abstract": "", "references": [], "year": 2021},
            {
                "paper_id": "s2:3",
                "title": "Third title",
                "abstract": "Memory",
                "references": ["s2:1"],
                "year": 2022,
            },
        ]
        (self.preparation / "corpus_records.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8"
        )
        requests = [
            {
                "paper_id": f"s2:{pid}",
                "corpusid": pid,
                "externalids": {},
                "needed_fields": ["cited_by_count"],
            }
            for pid in (1, 2, 3)
        ]
        (self.preparation / "metadata_requests.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in requests), encoding="utf-8"
        )
        for name in ("queries.jsonl", "judgments.jsonl", "query_origins.jsonl"):
            # A merger must not read this deliberately invalid JSON.
            (self.preparation / name).write_text("SECRET TEST LABELS, NOT JSON", encoding="utf-8")

    def transport(self, ids, headers, timeout):
        self.calls.append((list(ids), dict(headers), timeout))
        rows = [
            {
                "paperId": str(pid) * 40,
                "corpusId": pid,
                "title": f"API title {pid}",
                "citationCount": pid - 1,
            }
            for pid in ids
        ]
        return metadata.MetadataResponse(200, json.dumps(rows).encode())

    def fetch(self, **kwargs):
        return enrichment.fetch_metadata(
            self.preparation,
            self.cache,
            output_root=self.outputs,
            transport=self.transport,
            clock=self.clock,
            sleeper=self.clock.sleep,
            **kwargs,
        )

    def merge(self):
        return enrichment.merge_metadata(self.preparation, self.cache, output_root=self.outputs)

    def test_bounded_fetch_resumes_only_remaining_ids_and_preserves_observations(self):
        first = self.fetch(batch_size=2, max_batches=1)
        self.assertEqual(first["status"], "budget_exhausted")
        self.assertEqual(first["remaining_papers"], 1)
        second = self.fetch(batch_size=2, max_batches=0)
        self.assertEqual(second["status"], "complete")
        self.assertTrue(second["all_counts_resolved"])
        self.assertEqual([call[0] for call in self.calls], [[1, 2], [3]])
        self.assertEqual(self.fetch(max_batches=0)["batches_requested"], 0)
        with closing(sqlite3.connect(self.cache)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM responses").fetchone()[0], 2)

    def test_merge_fills_only_blank_title_preserves_zero_and_never_reads_labels(self):
        original = {path.name: path.read_bytes() for path in self.preparation.iterdir()}
        self.fetch(max_batches=0)
        report = self.merge()
        directory = Path(report["directory"])
        self.assertTrue(report["metadata_complete"])
        self.assertFalse(report["ready_for_bench"])
        papers = records(directory / "papers.jsonl")
        self.assertEqual([paper["paper_id"] for paper in papers], ["s2:1", "s2:2", "s2:3"])
        self.assertEqual(
            [paper["title"] for paper in papers], ["Original title", "API title 2", "Third title"]
        )
        self.assertEqual(papers[0]["cited_by_count"], 0)
        self.assertEqual(papers[0]["abstract"], "Official abstract")
        self.assertEqual(papers[0]["references"], ["s2:9"])
        self.assertEqual(report["counts"]["titles_filled"], 1)
        self.assertEqual(report["counts"]["genuine_zero_citation_counts"], 1)
        self.assertEqual(records(directory / "unresolved.jsonl"), [])
        provenance = records(directory / "metadata_provenance.jsonl")
        self.assertEqual(provenance[1]["title_source"], "s2ag_fill_missing")
        self.assertEqual(provenance[1]["response_position"], 1)
        for name, content in original.items():
            self.assertEqual((self.preparation / name).read_bytes(), content)
        self.assertFalse((directory / "manifest.json").exists())

    def test_null_record_is_not_zero_and_is_not_automatically_refetched(self):
        def missing(ids, headers, timeout):
            return metadata.MetadataResponse(200, json.dumps([None for pid in ids]).encode())

        with patch.object(self, "transport", side_effect=missing):
            report = self.fetch(max_batches=0)
        self.assertEqual(report["observation_statuses"], {"not_found": 3})
        self.assertFalse(report["all_counts_resolved"])
        merged = self.merge()
        self.assertFalse(merged["metadata_complete"])
        directory = Path(merged["directory"])
        self.assertFalse((directory / "papers.jsonl").exists())
        self.assertTrue(
            all(
                row["cited_by_count"] is None
                for row in records(directory / "papers.incomplete.jsonl")
            )
        )
        self.assertEqual(self.fetch(max_batches=0)["batches_requested"], 0)

    def test_identity_mismatch_never_rewrites_original_paper_ids(self):
        def mismatched(ids, headers, timeout):
            rows = [
                {"corpusId": pid + 100, "title": "Wrong identity", "citationCount": 10}
                for pid in ids
            ]
            return metadata.MetadataResponse(200, json.dumps(rows).encode())

        with patch.object(self, "transport", side_effect=mismatched):
            self.fetch(max_batches=0)
        report = self.merge()
        self.assertEqual(report["counts"]["unresolved_papers"], 3)
        rows = records(Path(report["directory"]) / "papers.incomplete.jsonl")
        self.assertEqual(rows[1]["paper_id"], "s2:2")
        self.assertEqual(rows[1]["title"], "")
        self.assertTrue(all(row["cited_by_count"] is None for row in rows))

    def test_invalid_counts_cannot_be_promoted_to_global_counts(self):
        for value in (None, True, -1, 1.5, "20"):
            with self.subTest(value=value):
                row = metadata.paper_observation(1, {"corpusId": 1, "citationCount": value})
                self.assertEqual(row["status"], "missing_citation_count")
                self.assertIsNone(row["citation_count"])
        self.assertEqual(
            metadata.paper_observation(1, {"corpusId": 1, "citationCount": 0})["status"], "found"
        )

    def test_rate_limit_stops_once_and_survives_restart(self):
        def limited(ids, headers, timeout):
            self.calls.append((ids, headers, timeout))
            return metadata.MetadataResponse(429, b'{"message":"rate limit"}', "3600")

        with patch.object(self, "transport", side_effect=limited):
            first = self.fetch(max_batches=0)
        self.assertEqual(first["status"], "http_429")
        self.assertEqual(first["batches_requested"], 1)
        self.assertEqual(first["observed_papers"], 0)
        self.assertEqual(self.fetch(max_batches=0)["status"], "cooldown_active")
        self.assertEqual(len(self.calls), 1)
        self.clock.now += 3601
        self.assertEqual(self.fetch(max_batches=0)["status"], "complete")

    def test_malformed_batch_is_archived_and_not_mapped_by_partial_position(self):
        def malformed(ids, headers, timeout):
            return metadata.MetadataResponse(200, b'[{"corpusId":1,"citationCount":5}]')

        with patch.object(self, "transport", side_effect=malformed):
            report = self.fetch(max_batches=0)
        self.assertEqual(report["status"], "invalid_batch_response")
        self.assertEqual(report["observed_papers"], 0)
        with closing(sqlite3.connect(self.cache)) as db:
            body, digest = db.execute(
                "SELECT response_gzip,response_sha256 FROM responses"
            ).fetchone()
            self.assertEqual(hashlib.sha256(gzip.decompress(body)).hexdigest(), digest)

    def test_transport_failure_preserves_completed_batches_for_resume(self):
        calls = 0
        original_transport = self.transport

        def succeed_then_fail(ids, headers, timeout):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise metadata.MetadataError("transport unavailable")
            return original_transport(ids, headers, timeout)

        with patch.object(self, "transport", side_effect=succeed_then_fail):
            result = self.fetch(batch_size=2, max_batches=0)
        self.assertEqual(result["status"], "transport_error")
        self.assertEqual(result["observed_papers"], 2)
        self.assertEqual(self.fetch(max_batches=0)["remaining_papers"], 0)

    def test_api_key_is_only_passed_in_headers_not_reports_or_cache(self):
        report = self.fetch(api_key="unit-test-secret-key", max_batches=0)
        self.assertTrue(report["authenticated"])
        self.assertEqual(self.calls[0][1]["x-api-key"], "unit-test-secret-key")
        self.assertNotIn("unit-test-secret-key", json.dumps(report))
        self.assertNotIn(b"unit-test-secret-key", self.cache.read_bytes())

    def test_cache_rejects_another_revision_or_input_scope(self):
        self.fetch(max_batches=0)
        path = self.preparation / "report.json"
        report = json.loads(path.read_text())
        report["revision"] = "b" * 40
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(metadata.MetadataError, "different revision"):
            self.fetch(max_batches=0)

    def test_foreign_sqlite_cache_is_not_modified(self):
        with closing(sqlite3.connect(self.cache)) as db, db:
            db.execute("CREATE TABLE user_data (value TEXT)")
            db.execute("INSERT INTO user_data VALUES ('keep')")
        with self.assertRaisesRegex(metadata.MetadataError, "Not a CiteLode"):
            self.fetch()
        with closing(sqlite3.connect(self.cache)) as db:
            self.assertEqual(db.execute("SELECT value FROM user_data").fetchone()[0], "keep")
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0], 1
            )

    def test_pacing_and_bounded_request_options(self):
        report = self.fetch(batch_size=1, max_batches=0)
        self.assertEqual(report["batches_requested"], 3)
        self.assertTrue(all(delay >= 1 for delay in self.clock.sleeps))
        for options in ({"batch_size": 501}, {"max_batches": -1}, {"interval": 0}):
            with self.subTest(options=options), self.assertRaises(metadata.MetadataError):
                self.fetch(**options)

    def test_no_fabricated_title_when_exact_record_still_has_no_title(self):
        def missing_title(ids, headers, timeout):
            return metadata.MetadataResponse(
                200,
                json.dumps(
                    [{"corpusId": pid, "title": None, "citationCount": 0} for pid in ids]
                ).encode(),
            )

        with patch.object(self, "transport", side_effect=missing_title):
            self.fetch(max_batches=0)
        report = self.merge()
        self.assertFalse(report["metadata_complete"])
        self.assertEqual(report["counts"]["unresolved_papers"], 1)
        problems = records(Path(report["directory"]) / "unresolved.jsonl")
        self.assertEqual(problems, [{"paper_id": "s2:2", "reasons": ["title_unavailable"]}])

    def test_merge_rejects_reduced_or_reordered_corpus(self):
        self.fetch(max_batches=0)
        path = self.preparation / "corpus_records.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in self.rows[:-1]), encoding="utf-8")
        with self.assertRaisesRegex(metadata.MetadataError, "membership cannot be reduced"):
            self.merge()

    def test_raw_data_and_existing_preparation_cannot_be_output_targets(self):
        for output in (self.raw / "new", self.preparation / "new"):
            with self.subTest(output=output), self.assertRaises(metadata.MetadataError):
                enrichment.fetch_metadata(self.preparation, self.cache, output_root=output)
        with self.assertRaises(metadata.MetadataError):
            enrichment.fetch_metadata(
                self.preparation, self.raw / "cache.sqlite3", output_root=self.outputs
            )

    def test_retry_after_accepts_http_date_and_rejects_nonfinite_values(self):
        self.assertEqual(metadata.retry_delay("Thu, 01 Jan 1970 00:01:00 GMT", 0), 60)
        self.assertIsNone(metadata.retry_delay("nan", 0))
        self.assertIsNone(metadata.retry_delay("invalid", 0))

    def test_cli_failure_does_not_print_credentials(self):
        with (
            patch.dict("os.environ", {"SEMANTIC_SCHOLAR_API_KEY": "never-print"}),
            patch("builtins.print") as output,
        ):
            code = enrichment.main(
                [
                    "merge",
                    "--preparation-dir",
                    str(self.preparation),
                    "--cache-path",
                    str(self.root / "absent.sqlite3"),
                    "--output-root",
                    str(self.outputs),
                ]
            )
        self.assertEqual(code, 2)
        self.assertNotIn("never-print", str(output.call_args_list))

    def test_transport_posts_ids_with_query_fields_and_disables_redirects(self):
        response = Mock(code=200, headers={})
        response.read.return_value = b"[]"
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        opener = Mock()
        opener.open.return_value = response
        with patch.object(metadata, "build_opener", return_value=opener) as build:
            result = metadata.post_batch([1, 2], {"x-api-key": "secret"}, 20)
        self.assertEqual(result.status, 200)
        request = opener.open.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(json.loads(request.data), {"ids": ["CorpusId:1", "CorpusId:2"]})
        self.assertEqual(parse_qs(urlsplit(request.full_url).query)["fields"], [metadata.FIELDS])
        handler = build.call_args.args[0]
        self.assertIsNone(
            handler.redirect_request(request, None, 302, "redirect", {}, "https://example.invalid")
        )

    def test_transport_wraps_response_read_failures_for_checkpointing(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.side_effect = TimeoutError("interrupted response")
        opener = Mock()
        opener.open.return_value = response
        with patch.object(metadata, "build_opener", return_value=opener):
            with self.assertRaisesRegex(metadata.MetadataError, "transport failure"):
                metadata.post_batch([1], {}, 20)

    def test_enriched_papers_load_through_real_bench_backend(self):
        self.fetch(max_batches=0)
        report = self.merge()
        papers = records(Path(report["directory"]) / "papers.jsonl")
        data_root = self.root / "bench"
        directory, manifest = bundle(data_root, papers=papers)
        # These are hand-written test vectors, not model embeddings.
        np.save(
            directory / "document_vectors.npy",
            np.asarray([[1, 0], [0, 1], [-1, 0]], dtype=np.float32),
        )
        manifest["files"]["document_vectors"]["sha256"] = hashlib.sha256(
            (directory / "document_vectors.npy").read_bytes()
        ).hexdigest()
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with BenchBackend(data_dir=data_root) as backend:
            loaded = backend.get_papers_batch(["s2:1", "s2:2", "s2:3"])
        self.assertEqual(len(loaded), 3)
        self.assertEqual(loaded["s2:1"].cited_by_count, 0)
        self.assertEqual(loaded["s2:2"].title, "API title 2")

    def test_invalid_cached_count_cannot_be_exported_as_complete(self):
        self.fetch(max_batches=0)
        with closing(sqlite3.connect(self.cache)) as db, db:
            db.execute("UPDATE observations SET citation_count=-1 WHERE corpus_id=1")
        with self.assertRaisesRegex(metadata.MetadataError, "Cached global count"):
            self.merge()


if __name__ == "__main__":
    unittest.main()
