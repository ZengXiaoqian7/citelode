"""Attempt-local, content-addressed gzip bodies; never back up the entire cache per task."""

from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.backends.live_http import CachedHTTPClient, HTTPResponse


class SourceArchive:
    def __init__(self, directory: Path):
        self.directory = directory
        self.objects: dict[str, dict] = {}
        self.checksums: dict[str, str] = {}
        self.request_objects: dict[str, set[str]] = {}
        self.request_counts: dict[str, int] = {}

    def put(self, body: bytes) -> dict:
        raw_hash = hashlib.sha256(body).hexdigest()
        if raw_hash not in self.objects:
            relative = Path("objects/http") / raw_hash[:2] / (raw_hash + ".bin.gz")
            path = self.directory / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            compressed = gzip.compress(body, compresslevel=6, mtime=0)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(compressed)
            temporary.replace(path)
            compressed_hash = hashlib.sha256(compressed).hexdigest()
            record = {
                "path": relative.as_posix(),
                "codec": "gzip",
                "raw_sha256": raw_hash,
                "stored_sha256": compressed_hash,
                "raw_bytes": len(body),
                "stored_bytes": len(compressed),
            }
            self.objects[raw_hash] = record
            self.checksums[relative.as_posix()] = compressed_hash
        return dict(self.objects[raw_hash])

    def watch(self, backend, task_path: Path):
        """Attach to real HTTP reads, including cache hits and unsuccessful responses."""
        client = getattr(backend, "http", None)
        if not isinstance(client, CachedHTTPClient):
            return lambda: None
        previous = client.response_observer
        task_key = task_path.as_posix()
        self.request_objects.setdefault(task_key, set())
        self.request_counts.setdefault(task_key, 0)

        def observe(response: HTTPResponse, context: dict):
            raw_object = self.put(response.body)
            record = {
                **context,
                "observed_at": datetime.now(timezone.utc).isoformat(),
                "http_status": response.status,
                "raw_sha256": raw_object["raw_sha256"],
                "object_path": raw_object["path"],
                "response_headers": {
                    k.lower(): value
                    for k, value in response.headers.items()
                    if k.lower()
                    in ("content-type", "etag", "last-modified", "retry-after")
                },
            }
            target = self.directory / task_path / "http_requests.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
            self.request_objects[task_key].add(raw_object["raw_sha256"])
            self.request_counts[task_key] += 1
            if previous is not None:
                previous(response, context)

        client.response_observer = observe

        def unwatch():
            client.response_observer = previous

        return unwatch

    def link_sources(self, backend, sources: dict, task_path: Path) -> dict:
        """Join historical provenance hashes to available bytes, preserving gaps honestly."""
        client = getattr(backend, "http", None)
        wanted, unhashed = {}, 0
        for records in sources.values():
            for record in records:
                value = record.get("sha256")
                if value:
                    wanted.setdefault(value, []).append(record.get("source_url"))
                else:
                    unhashed += 1
        objects = {
            value: dict(self.objects[value])
            for value in sorted(self.request_objects.get(task_path.as_posix(), set()))
        }
        unavailable = {}
        for value, urls in wanted.items():
            if value not in self.objects and isinstance(client, CachedHTTPClient):
                for url in dict.fromkeys(urls):
                    if not url:
                        continue
                    cached = client.cached_response(
                        url, include_expired=True, expected_sha256=value
                    )
                    if cached is not None:
                        self.put(cached[0].body)
                        break
            if value in self.objects:
                objects[value] = dict(self.objects[value])
            else:
                unavailable[value] = {
                    "source_urls": list(dict.fromkeys(urls)),
                    "reason": "historical_response_not_in_capture_or_matching_cache; hash_only",
                }
        return {
            "objects": objects,
            "unavailable_historical_sources": unavailable,
            "unhashed_source_record_count": unhashed,
            "observed_request_count": self.request_counts.get(task_path.as_posix(), 0),
            "note": "New observed responses are captured at read time; historical source hashes are not proof of retained raw bytes.",
        }
