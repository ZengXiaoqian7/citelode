"""Small simulated bodies/SQLite stores; never touch historical runs or the network."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import socket
import sqlite3
import tempfile
import unittest
from contextlib import closing, nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from eval.milestone_artifacts import MilestoneArtifacts
from eval.run_agentic import (
    FIXTURE_CLOSED_LOOP_QUERIES,
    main,
    run_milestone1_closed_loop,
)
from eval.source_archive import SourceArchive
from src.backends.fixture_backend import FixtureBackend
from src.backends.live_http import (
    CachedHTTPClient,
    HTTPResponse,
    LiveRequestError,
    LiveStore,
    decode_http_body,
    encode_http_body,
)


class TestSourceArchive(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        guard = patch.object(
            socket.socket,
            "connect",
            side_effect=AssertionError("No public network in archive tests"),
        )
        guard.start()
        self.addCleanup(guard.stop)
        self.store = LiveStore(":memory:")
        self.addCleanup(self.store.close)
        self.archive = SourceArchive(self.root)

    def client(self, transport, **kwargs):
        client = CachedHTTPClient(
            self.store,
            transport=transport,
            slot=lambda _: nullcontext(),
            sleeper=lambda _: None,
            **kwargs,
        )
        return client, type("Backend", (), {"http": client})()

    def test_identical_bodies_across_tasks_share_one_gzip_object_and_preserve_cache_hits(
        self,
    ):
        body = b"<html>" + b"same source text " * 8192 + b"</html>"
        calls, previous = [], []

        def transport(url, headers, timeout):
            calls.append(url)
            return HTTPResponse(200, body, {}, url)

        client, backend = self.client(
            transport,
            response_observer=lambda response, context: previous.append(context),
        )
        for index in (1, 2):
            unwatch = self.archive.watch(backend, Path(f"tasks/{index}"))
            self.assertEqual(client.get("https://example.invalid/source").body, body)
            unwatch()
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(previous), 2)
        self.assertEqual(len(self.archive.objects), 1)
        obj = next(iter(self.archive.objects.values()))
        self.assertEqual(gzip.decompress((self.root / obj["path"]).read_bytes()), body)
        self.assertLess(obj["stored_bytes"], len(body) / 10)
        second = json.loads(
            (self.root / "tasks/2/http_requests.jsonl").read_text(encoding="utf-8")
        )
        self.assertTrue(second["cache_hit"])
        self.assertEqual(second["raw_sha256"], obj["raw_sha256"])

    def test_same_url_refresh_keeps_both_observed_versions(self):
        clock = [0.0]
        self.store.clock = lambda: clock[0]
        client, backend = self.client(
            lambda url, headers, timeout: HTTPResponse(
                200, str(clock[0]).encode(), {}, url
            ),
            ttl=1,
        )
        undo = self.archive.watch(backend, Path("tasks/1"))
        old = client.get("https://example.invalid/refresh").body
        clock[0] = 2.0
        new = client.get("https://example.invalid/refresh").body
        undo()
        self.assertNotEqual(old, new)
        self.assertEqual(len(self.archive.objects), 2)
        sources = {
            "paper": [
                {
                    "source_url": "https://example.invalid/refresh",
                    "sha256": hashlib.sha256(old).hexdigest(),
                }
            ]
        }
        linked = self.archive.link_sources(backend, sources, Path("tasks/1"))
        self.assertFalse(linked["unavailable_historical_sources"])
        self.assertEqual(
            {
                gzip.decompress((self.root / v["path"]).read_bytes())
                for v in linked["objects"].values()
            },
            {old, new},
        )

    def test_http_error_body_is_retained_without_caching_or_recording_credentials(self):
        client, backend = self.client(
            lambda url, headers, timeout: HTTPResponse(
                429,
                b"rate limited",
                {
                    "Retry-After": "123",
                    "Set-Cookie": "SECRET",
                    "Authorization": "SECRET",
                },
                url,
            ),
            api_key="SECRET",
            max_retries=0,
        )
        self.archive.watch(backend, Path("tasks/1"))
        with self.assertRaises(LiveRequestError):
            client.get("https://api.openalex.org/works")
        self.assertEqual(len(self.archive.objects), 1)
        entry = json.loads(
            (self.root / "tasks/1/http_requests.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(entry["http_status"], 429)
        self.assertEqual(entry["response_headers"], {"retry-after": "123"})
        self.assertNotIn("SECRET", json.dumps(entry))
        self.assertIsNone(
            self.store.get("http_body", client._key("https://api.openalex.org/works"))
        )

    def test_observer_write_failure_does_not_trigger_another_http_request(self):
        calls = []

        def transport(url, headers, timeout):
            calls.append(url)
            return HTTPResponse(200, b"response", {}, url)

        client, backend = self.client(transport, max_retries=3)
        self.archive.watch(backend, Path("tasks/1"))
        with patch.object(
            self.archive, "put", side_effect=OSError("archive disk full")
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                client.get("https://example.invalid/error")
        self.assertEqual(len(calls), 1)

    def test_warm_expired_source_can_be_archived_without_refresh_or_database_writes(
        self,
    ):
        clock = [0.0]
        self.store.clock = lambda: clock[0]
        raw = b"x\x9clegacy raw bytes: not a compressed cache format"
        client, backend = self.client(
            lambda url, headers, timeout: HTTPResponse(200, raw, {}, url), ttl=1
        )
        url = "https://example.invalid/warm"
        client.get(url)  # Collected before this run, so there was no observer.
        clock[0] = 5.0
        self.assertIsNone(self.store.get("http_body", client._key(url)))
        before = self.store.connection.total_changes
        client.transport = lambda *args: self.fail("Archive lookup must not refresh")
        linked = self.archive.link_sources(
            backend,
            {"paper": [{"source_url": url, "sha256": hashlib.sha256(raw).hexdigest()}]},
            Path("tasks/1"),
        )
        self.assertFalse(linked["unavailable_historical_sources"])
        obj = next(iter(linked["objects"].values()))
        self.assertEqual(gzip.decompress((self.root / obj["path"]).read_bytes()), raw)
        self.assertEqual(self.store.connection.total_changes, before)

    def test_hash_only_history_is_reported_as_unavailable_not_replaced_by_latest_bytes(
        self,
    ):
        client, backend = self.client(
            lambda url, headers, timeout: HTTPResponse(200, b"new version", {}, url)
        )
        url = "https://example.invalid/overwritten"
        client.get(url)
        missing = hashlib.sha256(b"old version").hexdigest()
        result = self.archive.link_sources(
            backend,
            {"paper": [{"source_url": url, "sha256": missing}]},
            Path("tasks/1"),
        )
        self.assertIn(missing, result["unavailable_historical_sources"])
        self.assertNotIn(missing, result["objects"])

    def test_warm_redirected_response_is_found_by_provenance_url_and_exact_hash(self):
        client, backend = self.client(
            lambda url, headers, timeout: HTTPResponse(
                200, b"redirected raw body", {}, "https://example.invalid/final"
            )
        )
        client.get("https://example.invalid/original")
        expected = hashlib.sha256(b"redirected raw body").hexdigest()
        before = self.store.connection.total_changes
        client.transport = lambda *args: self.fail(
            "Redirect audit lookup must not request a URL"
        )
        linked = self.archive.link_sources(
            backend,
            {
                "paper": [
                    {"source_url": "https://example.invalid/final", "sha256": expected}
                ]
            },
            Path("tasks/1"),
        )
        self.assertIn(expected, linked["objects"])
        self.assertFalse(linked["unavailable_historical_sources"])
        self.assertEqual(self.store.connection.total_changes, before)

    def test_transparent_http_body_compression_bijection_readonly_compat_and_compaction(
        self,
    ):
        from eval.acquisition import ReadOnlyCache

        # 1. Bijective framing on adversarial headers (zlib 0x789c, gzip 0x1f8b, own magic)
        for payload in (
            b"x\x9clegacy raw bytes: not a compressed cache format" * 20,
            b"\x1f\x8b\x08\x00adversarial gzip-like header" * 20,
            b"\x00CLZ1:adversarial magic collision" * 20,
            b"\x00CLZ0:adversarial escape collision" * 20,
            b'{"results": [' + b'{"id": "https://openalex.org/W1"}, ' * 200 + b"{}]}",
        ):
            encoded = encode_http_body(payload)
            self.assertEqual(decode_http_body(encoded), payload)

        # 2. Large JSON HTTP responses store compressed in SQLite while preserving raw SHA-256
        db_path = self.root / "compressed_live.sqlite3"
        clock = [1000.0]
        store = LiveStore(db_path, clock=lambda: clock[0], stale_grace_seconds=100.0)
        self.addCleanup(store.close)
        big_json = (
            b'{"meta":{"count":1},"results":[{"id":"https://openalex.org/W1","pad":"'
            + b"A" * 16384
            + b'"}]}'
        )
        url = "https://api.openalex.org/works?search=kv"
        client = CachedHTTPClient(
            store,
            ttl=10.0,
            slot=lambda _: nullcontext(),
            sleeper=lambda _: None,
            transport=lambda u, h, t: HTTPResponse(200, big_json, {"Content-Type": "application/json"}, u),
        )
        resp = client.get(url)
        self.assertEqual(resp.body, big_json)
        raw_sha = hashlib.sha256(big_json).hexdigest()
        self.assertEqual(client.provenance(url)["sha256"], raw_sha)

        key = client._key(url)
        stored_blob = store.get("http_body", key)
        assert stored_blob is not None
        self.assertLess(len(stored_blob), len(big_json) // 10)
        self.assertEqual(client.get(url).body, big_json)

        # ReadOnlyCache (used by offline snapshot builders) transparently decodes compressed http_body
        ro = ReadOnlyCache(db_path)
        self.addCleanup(ro.close)
        self.assertEqual(ro.response(url).body, big_json)
        self.assertEqual(ro.provenance("http_body", key)["sha256"], raw_sha)

        # 3. Legacy raw SQLite rows upgrade losslessly under compact() and warm-expired rows survive within grace
        legacy_url = "https://arxiv.org/html/2401.00001"
        legacy_key = client._key(legacy_url)
        legacy_html = b"<html><body>" + b"<p>Legacy uncompressed HTML paragraph.</p>" * 400 + b"</body></html>"
        legacy_sha = hashlib.sha256(legacy_html).hexdigest()
        with store.connection:
            store.connection.execute(
                "INSERT INTO live_cache VALUES(?,?,?,?,?)",
                ("http_body", legacy_key, legacy_html, 1005.0, 1000.0),
            )
            store.connection.execute(
                "INSERT INTO live_cache VALUES(?,?,?,?,?)",
                (
                    "http_meta",
                    legacy_key,
                    json.dumps({"status": 200, "headers": {}, "url": legacy_url, "fetched_at": 1000.0}).encode(),
                    1005.0,
                    1000.0,
                ),
            )
        clock[0] = 1020.0  # Expired by 15s (< stale_grace_seconds=100s -> kept for warm audit!)
        before_size = db_path.stat().st_size
        stats = store.compact(prune_expired=False, vacuum=True)
        self.assertEqual(stats["compressed_http_bodies"], 1)
        self.assertGreater(stats["payload_bytes_saved"], len(legacy_html) // 2)
        self.assertLessEqual(db_path.stat().st_size, before_size)
        hit = client.cached_response(legacy_url, include_expired=True, expected_sha256=legacy_sha)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0].body, legacy_html)

        # Once past grace window (clock=1200 > 1005 + 100), write-time GC prunes stale expired rows
        clock[0] = 1200.0
        store._pruned_once = False
        store.put_json("keep", "alive", {"ok": True}, ttl=None)
        self.assertIsNone(store.get("http_body", legacy_key, include_expired=True))


class CachedFixture(FixtureBackend):
    def __init__(self, path, index):
        super().__init__()
        self.store = LiveStore(path)
        self.store.put_json("test_task", str(index), {"index": index})
        self.http = CachedHTTPClient(
            self.store,
            slot=lambda _: nullcontext(),
            transport=lambda url, headers, timeout: HTTPResponse(
                200, b"shared raw payload" * 128, {}, url
            ),
        )

    def search_papers(self, *args, **kwargs):
        self.http.get("https://example.invalid/fixture")
        return super().search_papers(*args, **kwargs)

    def close(self):
        self.store.close()


class TestRunCachePolicy(unittest.TestCase):
    def run_cached(self, directory, *, backup_cache=False):
        count = [0]

        def factory(**kwargs):
            count[0] += 1
            return (
                CachedFixture(Path(directory) / "shared.sqlite3", count[0]),
                "fixture",
            )

        with patch("eval.run_agentic.create_backend", side_effect=factory):
            return run_milestone1_closed_loop(
                "fixture",
                queries=FIXTURE_CLOSED_LOOP_QUERIES[:3],
                log_dir=Path(directory) / "logs",
                output_dir=Path(directory) / "runs",
                environ={},
                backup_cache=backup_cache,
            )

    def test_default_never_creates_per_task_or_run_full_database_backups(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                MilestoneArtifacts,
                "_backup_final_cache",
                side_effect=AssertionError("Full backup not requested"),
            ):
                result = self.run_cached(directory)
            root = Path(result["artifact_directory"])
            self.assertTrue(result["all_complete"])
            self.assertFalse(list(root.rglob("*.sqlite3*")))
            self.assertEqual(len(list(root.rglob("*.bin.gz"))), 1)
            self.assertEqual(len(list(root.rglob("raw_sources.json"))), 3)

    def test_explicit_full_backup_is_one_consistent_gzip_at_run_root(self):
        original = MilestoneArtifacts._backup_final_cache
        calls = []

        def counted(artifacts):
            calls.append(artifacts.run_id)
            return original(artifacts)

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(MilestoneArtifacts, "_backup_final_cache", counted):
                result = self.run_cached(directory, backup_cache=True)
            self.assertTrue(result["all_complete"])
            self.assertEqual(len(calls), 1)
            root = Path(result["artifact_directory"])
            self.assertEqual(
                list(root.rglob("*.sqlite3.gz")), [root / "cache_snapshot.sqlite3.gz"]
            )
            self.assertFalse(list(root.rglob("*.tmp")))
            raw = gzip.decompress((root / "cache_snapshot.sqlite3.gz").read_bytes())
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                hashlib.sha256(raw).hexdigest(), manifest["cache_backup"]["raw_sha256"]
            )
            restored = Path(directory) / "restored.sqlite3"
            restored.write_bytes(raw)
            with closing(sqlite3.connect(restored)) as db:
                self.assertEqual(
                    db.execute(
                        "select count(*) from live_cache where namespace='test_task'"
                    ).fetchone()[0],
                    3,
                )
            for relative, expected in json.loads(
                (root / "checksums.json").read_text(encoding="utf-8")
            ).items():
                self.assertEqual(
                    hashlib.sha256((root / relative).read_bytes()).hexdigest(), expected
                )

    def test_requested_backup_failure_keeps_completed_questions_but_fails_run(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                MilestoneArtifacts,
                "_backup_final_cache",
                side_effect=OSError("backup unavailable"),
            ):
                result = self.run_cached(directory, backup_cache=True)
            self.assertEqual(result["completed_count"], 3)
            self.assertFalse(result["all_complete"])
            self.assertIn("backup unavailable", result["artifact_errors"][0])

    def test_backup_cli_failure_returns_nonzero_even_if_question_completed(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                MilestoneArtifacts,
                "_backup_final_cache",
                side_effect=OSError("backup error"),
            ):
                with redirect_stdout(io.StringIO()):
                    code = main(
                        [
                            "--backend",
                            "fixture",
                            "--question-limit",
                            "1",
                            "--backup-cache",
                            "--output-dir",
                            str(Path(directory) / "runs"),
                            "--log-dir",
                            str(Path(directory) / "logs"),
                        ],
                        environ={},
                    )
            self.assertEqual(code, 1)

    def test_final_sqlite_backup_includes_committed_uncheckpointed_wal(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = LiveStore(Path(directory) / "wal.sqlite3")
            try:
                cache.connection.execute("PRAGMA journal_mode=WAL")
                cache.connection.execute("PRAGMA wal_autocheckpoint=0")
                cache.put_json("proof", "committed", {"in_wal": True})
                artifacts = MilestoneArtifacts(
                    Path(directory) / "runs", {}, [], backup_cache=True
                )
                backend = type("Backend", (), {"store": cache})()
                artifacts.watch_backend(backend, Path("tasks/1"))()
                artifacts.finish({"completed_count": 0, "num_queries": 0})
                raw = gzip.decompress(
                    (artifacts.directory / "cache_snapshot.sqlite3.gz").read_bytes()
                )
                restored = Path(directory) / "restored.sqlite3"
                restored.write_bytes(raw)
                with closing(sqlite3.connect(restored)) as db:
                    row = db.execute(
                        "select value from live_cache where namespace='proof'"
                    ).fetchone()
                    self.assertEqual(json.loads(row[0]), {"in_wal": True})
            finally:
                cache.close()

    def test_requested_memory_cache_backup_is_explicitly_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = LiveStore(":memory:")
            try:
                artifacts = MilestoneArtifacts(
                    Path(directory) / "runs", {}, [], backup_cache=True
                )
                artifacts.watch_backend(
                    type("Backend", (), {"store": cache})(), Path("tasks/1")
                )()
                summary = {"completed_count": 0, "num_queries": 0}
                artifacts.finish(summary)
                self.assertFalse(summary["all_complete"])
                self.assertIn("file-backed", summary["artifact_errors"][0])
                self.assertFalse(
                    (artifacts.directory / "cache_snapshot.sqlite3.gz").exists()
                )
            finally:
                cache.close()


if __name__ == "__main__":
    unittest.main()
