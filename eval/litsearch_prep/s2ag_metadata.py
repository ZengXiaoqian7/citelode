"""Small, resumable Semantic Scholar metadata observations; no model services."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

ENDPOINT = "https://api.semanticscholar.org/graph/v1/paper/batch"
FIELDS = "paperId,corpusId,title,citationCount,externalIds,year"
SOURCE_URL = "https://api.semanticscholar.org/api-docs/"
LICENSE_URL = "https://www.semanticscholar.org/product/api/license"
MAX_RESPONSE_BYTES = 10 * 1024 * 1024


class MetadataError(ValueError):
    """Metadata inputs or cached observations are inconsistent."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True)
class MetadataResponse:
    status: int
    body: bytes
    retry_after: str | None = None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        # Keep x-api-key on the single explicit official endpoint.
        return None


def post_batch(corpus_ids, headers, timeout):
    request = Request(
        ENDPOINT + "?" + urlencode({"fields": FIELDS}),
        data=json_text({"ids": [f"CorpusId:{pid}" for pid in corpus_ids]}).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        try:
            response = build_opener(_NoRedirect()).open(request, timeout=timeout)
        except HTTPError as exc:
            response = exc
        with response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise MetadataError("Semantic Scholar response exceeds 10 MiB")
            return MetadataResponse(response.code, body, response.headers.get("Retry-After"))
    except (URLError, TimeoutError, OSError) as exc:
        raise MetadataError("Semantic Scholar transport failure") from exc


def retry_delay(value, now):
    if value is None:
        return None
    try:
        seconds = float(value)
        if not math.isfinite(seconds):
            return None
        return max(0.0, seconds)
    except (TypeError, ValueError):
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return max(0.0, when.timestamp() - now)
        except (TypeError, ValueError, OverflowError):
            return None


def paper_observation(requested_id, record):
    result = {
        "corpus_id": requested_id,
        "status": "not_found",
        "resolved_corpus_id": None,
        "citation_count": None,
        "title": None,
    }
    if record is None:
        return result
    if not isinstance(record, dict):
        return {**result, "status": "invalid_record"}
    resolved = record.get("corpusId")
    if type(resolved) is not int or resolved < 0:
        return {**result, "status": "invalid_record"}
    result["resolved_corpus_id"] = resolved
    if resolved != requested_id:
        return {**result, "status": "identity_mismatch"}
    title = record.get("title")
    result["title"] = title if isinstance(title, str) and title.strip() else None
    count = record.get("citationCount")
    if type(count) is not int or count < 0:
        return {**result, "status": "missing_citation_count"}
    return {**result, "status": "found", "citation_count": count}


class MetadataStore:
    """Append raw responses once; keep the first observation for each CorpusID."""

    def __init__(self, path, *, scope, readonly=False):
        self.path = Path(path).resolve()
        if readonly:
            self.connection = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        try:
            tables = {
                row[0]
                for row in self.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            expected = {"metadata_config", "responses", "observations", "control"}
            if not tables and not readonly:
                self.connection.executescript("""
                    CREATE TABLE metadata_config (scope TEXT NOT NULL);
                    CREATE TABLE responses (
                        response_id INTEGER PRIMARY KEY, fetched_at TEXT NOT NULL,
                        requested_ids TEXT NOT NULL, http_status INTEGER NOT NULL,
                        response_sha256 TEXT NOT NULL, response_gzip BLOB NOT NULL,
                        retry_after_seconds REAL, error TEXT
                    );
                    CREATE TABLE observations (
                        corpus_id INTEGER PRIMARY KEY, response_id INTEGER NOT NULL,
                        response_position INTEGER NOT NULL, status TEXT NOT NULL,
                        resolved_corpus_id INTEGER, citation_count INTEGER, title TEXT
                    );
                    CREATE TABLE control (name TEXT PRIMARY KEY, value TEXT NOT NULL);
                """)
                self.connection.execute(
                    "INSERT INTO metadata_config VALUES (?)", (json_text(scope),)
                )
                self.connection.commit()
            elif tables != expected:
                raise MetadataError("Not a CiteLode S2AG metadata cache")
            config = self.connection.execute("SELECT scope FROM metadata_config").fetchall()
            if len(config) != 1 or json.loads(config[0][0]) != scope:
                raise MetadataError(
                    "Metadata cache belongs to a different revision, ID set or API schema"
                )
        except BaseException:
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()

    def observed_ids(self):
        return {row[0] for row in self.connection.execute("SELECT corpus_id FROM observations")}

    def summary(self):
        return dict(
            self.connection.execute("SELECT status,COUNT(*) FROM observations GROUP BY status")
        )

    def get_control(self, name):
        row = self.connection.execute("SELECT value FROM control WHERE name=?", (name,)).fetchone()
        return row[0] if row is not None else None

    def set_control(self, name, value):
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO control VALUES (?,?)", (name, str(value))
            )

    def record(self, corpus_ids, response, *, now, error=None):
        observations = []
        if response.status == 200 and error is None:
            try:
                records = json.loads(response.body)
                if not isinstance(records, list) or len(records) != len(corpus_ids):
                    raise MetadataError("Batch response length or shape differs from request")
                observations = [
                    paper_observation(pid, item) for pid, item in zip(corpus_ids, records)
                ]
            except (ValueError, UnicodeError) as exc:
                error = "invalid_batch_response"
                if not isinstance(exc, (MetadataError, json.JSONDecodeError, UnicodeError)):
                    raise
        delay = retry_delay(response.retry_after, now)
        with self.connection:
            cursor = self.connection.execute(
                "INSERT INTO responses "
                "(fetched_at,requested_ids,http_status,response_sha256,response_gzip,"
                "retry_after_seconds,error) VALUES (?,?,?,?,?,?,?)",
                (
                    datetime.fromtimestamp(now, timezone.utc).isoformat(),
                    json_text(corpus_ids),
                    response.status,
                    hashlib.sha256(response.body).hexdigest(),
                    gzip.compress(response.body, mtime=0),
                    delay,
                    error,
                ),
            )
            response_id = cursor.lastrowid
            for position, item in enumerate(observations):
                self.connection.execute(
                    "INSERT INTO observations VALUES (?,?,?,?,?,?,?)",
                    (
                        item["corpus_id"],
                        response_id,
                        position,
                        item["status"],
                        item["resolved_corpus_id"],
                        item["citation_count"],
                        item["title"],
                    ),
                )
            if response.status == 429:
                # Do not retry immediately when the server omitted Retry-After.
                until = now + (delay if delay is not None else 60.0)
                self.connection.execute(
                    "INSERT OR REPLACE INTO control VALUES ('retry_not_before',?)",
                    (str(until),),
                )
        return error

    def observations(self):
        return {
            row["corpus_id"]: dict(row)
            for row in self.connection.execute(
                "SELECT o.*,r.fetched_at,r.response_sha256 "
                "FROM observations o JOIN responses r USING(response_id)"
            )
        }


def fetch_batches(
    store,
    corpus_ids,
    *,
    api_key=None,
    batch_size=500,
    max_batches=1,
    interval=1.1,
    timeout=30.0,
    transport=post_batch,
    clock=time.time,
    sleeper=time.sleep,
    progress=None,
):
    """Pace a bounded number of batches; stop on HTTP errors and preserve progress."""
    if type(batch_size) is not int or not 1 <= batch_size <= 500:
        raise MetadataError("batch_size must be between 1 and 500")
    if type(max_batches) is not int or max_batches < 0:
        raise MetadataError("max_batches must be nonnegative; zero explicitly means all")
    if not math.isfinite(interval) or interval < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise MetadataError("Use at least one second between requests and a positive timeout")
    observed = store.observed_ids()
    pending = [pid for pid in corpus_ids if pid not in observed]
    result = {
        "status": "complete" if not pending else "budget_exhausted",
        "batches_requested": 0,
        "http_status": None,
        "retry_not_before_utc": None,
    }
    not_before = float(store.get_control("retry_not_before") or 0)
    if pending and clock() < not_before:
        result.update(
            status="cooldown_active",
            retry_not_before_utc=datetime.fromtimestamp(not_before, timezone.utc).isoformat(),
        )
    else:
        headers = {"User-Agent": "CiteLode-course-project/0.1"}
        if api_key:
            headers["x-api-key"] = api_key
        previous_start = store.get_control("last_request_started")
        last_start = float(previous_start) if previous_start is not None else None
        try:
            for offset in range(0, len(pending), batch_size):
                if max_batches and result["batches_requested"] >= max_batches:
                    break
                if last_start is not None:
                    sleeper(max(0.0, interval - (clock() - last_start)))
                last_start = clock()
                store.set_control("last_request_started", last_start)
                ids = pending[offset : offset + batch_size]
                result["batches_requested"] += 1
                try:
                    response = transport(ids, headers, timeout)
                except MetadataError:
                    store.record(
                        ids, MetadataResponse(0, b""), now=clock(), error="transport_error"
                    )
                    result["status"] = "transport_error"
                    break
                error = store.record(ids, response, now=clock())
                result["http_status"] = response.status
                if error or response.status != 200:
                    result["status"] = error or f"http_{response.status}"
                    until = store.get_control("retry_not_before")
                    result["retry_not_before_utc"] = (
                        datetime.fromtimestamp(float(until), timezone.utc).isoformat()
                        if until
                        else None
                    )
                    break
                if progress is not None:
                    progress(result["batches_requested"], store.summary())
            else:
                result["status"] = "complete"
        except KeyboardInterrupt:
            result["status"] = "interrupted"
    statuses = store.summary()
    return {
        **result,
        "total_papers": len(corpus_ids),
        "observed_papers": sum(statuses.values()),
        "remaining_papers": len(corpus_ids) - sum(statuses.values()),
        "all_counts_resolved": statuses.get("found", 0) == len(corpus_ids),
        "observation_statuses": statuses,
    }
