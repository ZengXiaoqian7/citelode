"""SQLite storage and bounded, paced HTTP used by LiveBackend.

Request headers (in particular credentials) are never persisted. Successful and
not-found responses are cached; transient failures remain errors. Tests inject a
transport and request slot, so no unit test needs a network connection or delay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import threading
import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, ContextManager, Mapping, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class LiveBackendError(RuntimeError):
    """Base class for explicit source, parsing and metadata availability failures."""


class LiveRequestError(LiveBackendError):
    def __init__(
        self,
        host: str,
        status: Optional[int] = None,
        retry_after: Optional[float] = None,
    ):
        self.host = host
        self.status = status
        self.retry_after = retry_after
        message = f"Request failed for {host}: " + (
            f"HTTP {status}" if status is not None else "transport error"
        )
        if retry_after is not None:
            message += f"; retry_after={retry_after:g}s"
        super().__init__(message)


class LiveParseError(LiveBackendError):
    pass


class LiveMetadataUnavailableError(LiveBackendError):
    pass


class AmbiguousPaperError(LiveBackendError):
    pass


_HTTP_BODY_MAGIC_PREFIX = b"\x00CLZ"
_HTTP_BODY_RAW_ESCAPED = b"\x00CLZ0:"
_HTTP_BODY_ZLIB_V1 = b"\x00CLZ1:"
_HTTP_BODY_MIN_COMPRESS_BYTES = 256
DEFAULT_STALE_GRACE_SECONDS = 7 * 86400.0


def encode_http_body(raw: bytes) -> bytes:
    """Losslessly frame and zlib-compress HTTP body bytes with a versioned bijective header."""
    data = bytes(raw)
    if data.startswith(_HTTP_BODY_MAGIC_PREFIX):
        return _HTTP_BODY_RAW_ESCAPED + data
    if len(data) < _HTTP_BODY_MIN_COMPRESS_BYTES:
        return data
    compressed = zlib.compress(data, level=6)
    if len(_HTTP_BODY_ZLIB_V1) + len(compressed) < len(data):
        return _HTTP_BODY_ZLIB_V1 + compressed
    return data


def decode_http_body(stored: bytes) -> bytes:
    """Decode `encode_http_body` payloads while keeping legacy raw SQLite blobs 100% readable."""
    blob = bytes(stored)
    if blob.startswith(_HTTP_BODY_ZLIB_V1):
        try:
            return zlib.decompress(blob[len(_HTTP_BODY_ZLIB_V1) :])
        except zlib.error as exc:
            raise LiveParseError("Invalid compressed HTTP body in cache") from exc
    if blob.startswith(_HTTP_BODY_RAW_ESCAPED):
        return blob[len(_HTTP_BODY_RAW_ESCAPED) :]
    return blob


@dataclass(frozen=True)
class HTTPResponse:
    status: int
    body: bytes
    headers: Mapping[str, str]
    url: str


class _SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        redirected = super().redirect_request(
            request, fp, code, message, headers, new_url
        )
        if (
            redirected is not None
            and urlsplit(request.full_url).netloc != urlsplit(new_url).netloc
        ):
            redirected.remove_header("Authorization")
        return redirected


def urllib_transport(
    url: str, headers: Mapping[str, str], timeout: float
) -> HTTPResponse:
    request = Request(url, headers=dict(headers))
    opener = build_opener(_SafeRedirect())
    try:
        response = opener.open(request, timeout=timeout)
    except HTTPError as error:
        response = error
    with response:
        body = response.read(20 * 1024 * 1024 + 1)
        if len(body) > 20 * 1024 * 1024:
            raise LiveParseError("Source response exceeds the 20 MiB observation limit")
        return HTTPResponse(
            response.code, body, dict(response.headers), response.geturl()
        )


_PACER_LOCK = threading.Lock()
_HOST_LOCKS: dict[str, threading.Lock] = {}
_LAST_REQUEST: dict[str, float] = {}


@contextmanager
def request_slot(url: str):
    host = (urlsplit(url).hostname or "").lower()
    family = (
        "arxiv"
        if host
        in ("arxiv.org", "export.arxiv.org", "ar5iv.labs.arxiv.org", "ar5iv.org")
        else host
    )
    interval = 3.0 if family == "arxiv" else 0.12
    with _PACER_LOCK:
        lock = _HOST_LOCKS.setdefault(family, threading.Lock())
    # Shared across backend instances in this process; one connection per family.
    with lock:
        delay = interval - (time.monotonic() - _LAST_REQUEST.get(family, float("-inf")))
        if delay > 0:
            time.sleep(delay)
        _LAST_REQUEST[family] = time.monotonic()
        yield


class LiveStore:
    def __init__(
        self,
        path: str | Path,
        clock: Callable[[], float] = time.time,
        *,
        stale_grace_seconds: Optional[float] = DEFAULT_STALE_GRACE_SECONDS,
    ):
        if stale_grace_seconds is not None and (
            type(stale_grace_seconds) not in (int, float)
            or not math.isfinite(stale_grace_seconds)
            or stale_grace_seconds < 0
        ):
            raise ValueError("stale_grace_seconds must be a nonnegative finite number or None")
        location = str(path)
        is_new_file = False
        if location != ":memory:":
            resolved = Path(location).expanduser().resolve()
            resolved.parent.mkdir(parents=True, exist_ok=True)
            is_new_file = not resolved.exists() or resolved.stat().st_size == 0
            location = str(resolved)
        self.location = location
        self.clock = clock
        self.stale_grace_seconds = stale_grace_seconds
        self._pruned_once = False
        self.lock = threading.RLock()
        self.connection = sqlite3.connect(location, check_same_thread=False)
        if is_new_file:
            self.connection.execute("PRAGMA auto_vacuum = INCREMENTAL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS live_cache (namespace TEXT NOT NULL, key TEXT NOT NULL, "
            "value BLOB NOT NULL, expires_at REAL, updated_at REAL NOT NULL, PRIMARY KEY(namespace,key))"
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_live_cache_expires "
            "ON live_cache(expires_at) WHERE expires_at IS NOT NULL"
        )
        self.connection.commit()

    def _maybe_prune_stale_locked(self, now: float) -> None:
        """Opportunistically purge long-expired rows once per session on write (never on read)."""
        if self._pruned_once or self.stale_grace_seconds is None:
            return
        self._pruned_once = True
        cutoff = now - self.stale_grace_seconds
        cur = self.connection.execute(
            "DELETE FROM live_cache WHERE expires_at IS NOT NULL AND expires_at <= ?",
            (cutoff,),
        )
        if cur.rowcount and cur.rowcount > 0:
            auto_vac = self.connection.execute("PRAGMA auto_vacuum").fetchone()
            if auto_vac and auto_vac[0] == 2:
                self.connection.execute("PRAGMA incremental_vacuum(256)")

    def prune_expired(
        self, *, grace_seconds: float = 0.0, vacuum: bool = False
    ) -> int:
        """Delete rows expired for at least `grace_seconds` (`0.0` removes all currently expired rows)."""
        if (
            type(grace_seconds) not in (int, float)
            or not math.isfinite(grace_seconds)
            or grace_seconds < 0
        ):
            raise ValueError("grace_seconds must be a nonnegative finite number")
        cutoff = self.clock() - grace_seconds
        with self.lock:
            with self.connection:
                cur = self.connection.execute(
                    "DELETE FROM live_cache WHERE expires_at IS NOT NULL AND expires_at <= ?",
                    (cutoff,),
                )
                removed = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
            if vacuum:
                self.connection.execute("VACUUM")
        return removed

    def compact(
        self,
        *,
        prune_expired: bool = False,
        grace_seconds: float = 0.0,
        vacuum: bool = True,
    ) -> dict[str, int]:
        """Losslessly compress legacy uncompressed `http_body` rows in place and optionally VACUUM."""
        removed = (
            self.prune_expired(grace_seconds=grace_seconds, vacuum=False)
            if prune_expired
            else 0
        )
        compressed_rows = 0
        saved_bytes = 0
        with self.lock:
            keys = [
                r[0]
                for r in self.connection.execute(
                    "SELECT key FROM live_cache WHERE namespace='http_body'"
                ).fetchall()
            ]
            batch_updates: list[tuple[bytes, str]] = []
            for key in keys:
                row = self.connection.execute(
                    "SELECT value FROM live_cache WHERE namespace='http_body' AND key=?",
                    (key,),
                ).fetchone()
                if row is None:
                    continue
                old_blob = bytes(row[0])
                if old_blob.startswith((_HTTP_BODY_ZLIB_V1, _HTTP_BODY_RAW_ESCAPED)):
                    continue
                new_blob = encode_http_body(old_blob)
                if new_blob != old_blob:
                    batch_updates.append((new_blob, key))
                    compressed_rows += 1
                    saved_bytes += len(old_blob) - len(new_blob)
                if len(batch_updates) >= 100:
                    with self.connection:
                        self.connection.executemany(
                            "UPDATE live_cache SET value=? WHERE namespace='http_body' AND key=?",
                            batch_updates,
                        )
                    batch_updates.clear()
            if batch_updates:
                with self.connection:
                    self.connection.executemany(
                        "UPDATE live_cache SET value=? WHERE namespace='http_body' AND key=?",
                        batch_updates,
                    )
            if vacuum:
                self.connection.execute("VACUUM")
        return {
            "pruned_rows": removed,
            "compressed_http_bodies": compressed_rows,
            "payload_bytes_saved": saved_bytes,
        }

    def get(
        self, namespace: str, key: str, *, include_expired: bool = False
    ) -> Optional[bytes]:
        with self.lock:
            row = self.connection.execute(
                "SELECT value, expires_at FROM live_cache WHERE namespace=? AND key=?",
                (namespace, key),
            ).fetchone()
        if row is None or (
            not include_expired and row[1] is not None and row[1] <= self.clock()
        ):
            return None
        return bytes(row[0])

    def put(
        self, namespace: str, key: str, value: bytes, ttl: Optional[float] = None
    ) -> None:
        now = self.clock()
        with self.lock, self.connection:
            self._maybe_prune_stale_locked(now)
            self.connection.execute(
                "INSERT INTO live_cache VALUES(?,?,?,?,?) ON CONFLICT(namespace,key) DO UPDATE SET "
                "value=excluded.value, expires_at=excluded.expires_at, updated_at=excluded.updated_at",
                (namespace, key, value, None if ttl is None else now + ttl, now),
            )

    def get_json(self, namespace: str, key: str) -> Any:
        raw = self.get(namespace, key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (ValueError, UnicodeError):
            raise LiveParseError(
                f"Invalid cached JSON in namespace {namespace}"
            ) from None

    def put_json_many(self, entries) -> None:
        now = self.clock()
        rows = [
            (
                namespace,
                key,
                json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(
                    "utf-8"
                ),
                None if ttl is None else now + ttl,
                now,
            )
            for namespace, key, value, ttl in entries
        ]
        with self.lock, self.connection:
            self._maybe_prune_stale_locked(now)
            self.connection.executemany(
                "INSERT INTO live_cache VALUES(?,?,?,?,?) ON CONFLICT(namespace,key) DO UPDATE SET "
                "value=excluded.value, expires_at=excluded.expires_at, updated_at=excluded.updated_at",
                rows,
            )

    def put_json(
        self, namespace: str, key: str, value: Any, ttl: Optional[float] = None
    ) -> None:
        self.put(
            namespace,
            key,
            json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            ),
            ttl,
        )

    def values(self, namespace: str) -> list[Any]:
        with self.lock:
            rows = self.connection.execute(
                "SELECT value FROM live_cache WHERE namespace=? ORDER BY updated_at,key",
                (namespace,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def delete(self, namespace: str, key: str) -> None:
        with self.lock, self.connection:
            self.connection.execute(
                "DELETE FROM live_cache WHERE namespace=? AND key=?", (namespace, key)
            )

    def close(self) -> None:
        with self.lock:
            self.connection.close()


class CachedHTTPClient:
    def __init__(
        self,
        store: LiveStore,
        *,
        api_key: Optional[str] = None,
        mailto: Optional[str] = None,
        timeout: float = 20,
        ttl: float = 86400,
        max_retries: int = 2,
        transport: Callable[
            [str, Mapping[str, str], float], HTTPResponse
        ] = urllib_transport,
        slot: Callable[[str], ContextManager] = request_slot,
        sleeper: Callable[[float], None] = time.sleep,
        response_observer: Optional[Callable[[HTTPResponse, dict], None]] = None,
    ):
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or timeout <= 0
            or type(ttl) not in (int, float)
            or not math.isfinite(ttl)
            or ttl <= 0
            or type(max_retries) is not int
            or max_retries < 0
        ):
            raise ValueError(
                "HTTP timeout/TTL must be positive and retries nonnegative"
            )
        self.store = store
        self.api_key = api_key
        self.mailto = mailto
        self.timeout = timeout
        self.ttl = ttl
        self.max_retries = max_retries
        self.transport = transport
        self.slot = slot
        self.sleeper = sleeper
        self.response_observer = response_observer

    def cached_response(
        self,
        url: str,
        *,
        include_expired: bool = False,
        expected_sha256: Optional[str] = None,
    ) -> Optional[tuple[HTTPResponse, dict]]:
        """Read cache bytes for audit without refreshing, rewriting or network access."""

        def read(key):
            metadata = self.store.get("http_meta", key, include_expired=include_expired)
            raw_body = self.store.get("http_body", key, include_expired=include_expired)
            if metadata is None or raw_body is None:
                return None
            body = decode_http_body(raw_body)
            try:
                metadata = json.loads(metadata)
                response = HTTPResponse(
                    metadata["status"], body, metadata["headers"], metadata["url"]
                )
            except (ValueError, UnicodeError, KeyError, TypeError) as exc:
                raise LiveParseError("Invalid cached HTTP metadata") from exc
            if (
                expected_sha256 is not None
                and hashlib.sha256(body).hexdigest() != expected_sha256
            ):
                return None
            return response, metadata

        direct_key = self._key(url)
        direct = read(direct_key)
        if direct is not None or not include_expired:
            return direct
        # Provenance stores final URLs, but redirects are cached under request URLs.
        # Read metadata only; load body bytes only for matching final URLs.
        with self.store.lock:
            rows = self.store.connection.execute(
                "SELECT key,value FROM live_cache WHERE namespace='http_meta'"
            ).fetchall()
        for key, raw in rows:
            if key == direct_key:
                continue
            try:
                metadata = json.loads(raw)
            except (ValueError, UnicodeError):
                continue
            if isinstance(metadata, dict) and metadata.get("url") == url:
                candidate = read(key)
                if candidate is not None:
                    return candidate
        return None

    def _observe(
        self,
        response: HTTPResponse,
        *,
        request_url: str,
        fetched_at: float,
        cache_hit: bool,
        attempt: Optional[int],
    ) -> None:
        if self.response_observer is not None:
            self.response_observer(
                response,
                {
                    "request_url": request_url,
                    "response_url": response.url,
                    "fetched_at": fetched_at,
                    "cache_hit": cache_hit,
                    "attempt": attempt,
                },
            )

    @staticmethod
    def url(base: str, params: Optional[Mapping[str, object]] = None) -> str:
        values = sorted(
            (key, str(value))
            for key, value in (params or {}).items()
            if value is not None
        )
        return base + ("?" + urlencode(values) if values else "")

    @staticmethod
    def _key(url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()

    def evict(self, base: str, params: Optional[Mapping[str, object]] = None) -> None:
        key = self._key(self.url(base, params))
        self.store.delete("http_meta", key)
        self.store.delete("http_body", key)

    def cap_cache_lifetime(self, base: str, seconds: float) -> None:
        """Bound an explicit no-content response by its original acquisition time."""
        key = self._key(base)
        metadata = self.store.get_json("http_meta", key)
        if metadata is None:
            return
        deadline = metadata["fetched_at"] + seconds
        with self.store.lock, self.store.connection:
            self.store.connection.executemany(
                "UPDATE live_cache SET expires_at=CASE WHEN expires_at IS NULL OR expires_at>? "
                "THEN ? ELSE expires_at END WHERE namespace=? AND key=?",
                [
                    (deadline, deadline, namespace, key)
                    for namespace in ("http_meta", "http_body")
                ],
            )

    def get(
        self, base: str, params: Optional[Mapping[str, object]] = None
    ) -> HTTPResponse:
        url = self.url(base, params)
        host = urlsplit(url).hostname or "unknown source"
        key = self._key(url)
        metadata = self.store.get_json("http_meta", key)
        raw_body = self.store.get("http_body", key)
        if metadata is not None and raw_body is not None:
            body = decode_http_body(raw_body)
            response = HTTPResponse(
                metadata["status"], body, metadata["headers"], metadata["url"]
            )
            self._observe(
                response,
                request_url=url,
                fetched_at=metadata["fetched_at"],
                cache_hit=True,
                attempt=None,
            )
            return response
        headers = {
            "User-Agent": "CiteLode/0.1"
            + (f" (mailto:{self.mailto})" if self.mailto else "")
        }
        if host == "api.openalex.org" and self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        for attempt in range(self.max_retries + 1):
            try:
                with self.slot(url):
                    response = self.transport(url, headers, self.timeout)
            except (URLError, OSError, TimeoutError):
                if attempt == self.max_retries:
                    raise LiveRequestError(host) from None
                self.sleeper(2**attempt)
                continue
            safe_headers = {
                key.lower(): value
                for key, value in response.headers.items()
                if key.lower()
                in ("content-type", "etag", "last-modified", "retry-after")
            }
            response = HTTPResponse(
                response.status, response.body, safe_headers, response.url
            )
            fetched_at = self.store.clock()
            # Capture each actual response before a retry, cache eviction or overwrite.
            # Observer errors must propagate rather than trigger another HTTP request.
            self._observe(
                response,
                request_url=url,
                fetched_at=fetched_at,
                cache_hit=False,
                attempt=attempt,
            )
            if response.status in (200, 404, 410):
                ttl = self.ttl if response.status == 200 else min(self.ttl, 600)
                self.store.put("http_body", key, encode_http_body(response.body), ttl)
                self.store.put_json(
                    "http_meta",
                    key,
                    {
                        "status": response.status,
                        "headers": safe_headers,
                        "url": response.url,
                        "fetched_at": fetched_at,
                    },
                    ttl,
                )
                return response
            wait = self._retry_after(safe_headers.get("retry-after"))
            if (
                response.status not in (429, 500, 502, 503, 504)
                or attempt == self.max_retries
            ):
                raise LiveRequestError(host, response.status, wait)
            delay = wait if wait is not None else 2**attempt
            if delay > 10:
                # Do not retry before a long provider-requested cooldown ends.
                raise LiveRequestError(host, response.status, wait)
            self.sleeper(max(0, delay))
        raise AssertionError("unreachable retry state")

    @staticmethod
    def _retry_after(value: Optional[str]) -> Optional[float]:
        if value is None:
            return None
        try:
            delay = float(value)
            return max(0.0, delay) if math.isfinite(delay) else None
        except ValueError:
            try:
                instant = parsedate_to_datetime(value)
                if instant.tzinfo is None:
                    instant = instant.replace(tzinfo=timezone.utc)
                return max(0.0, (instant - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                return None

    def get_json(
        self, base: str, params: Optional[Mapping[str, object]] = None
    ) -> Optional[dict]:
        response = self.get(base, params)
        if response.status in (404, 410):
            return None
        try:
            value = json.loads(response.body)
            if not isinstance(value, dict):
                raise ValueError
            return value
        except (ValueError, UnicodeError):
            self.evict(base, params)
            raise LiveParseError(
                "Invalid JSON response from " + (urlsplit(base).hostname or "source")
            ) from None

    def provenance(
        self, base: str, params: Optional[Mapping[str, object]] = None
    ) -> dict:
        key = self._key(self.url(base, params))
        metadata = self.store.get_json("http_meta", key)
        raw_body = self.store.get("http_body", key)
        if metadata is None or raw_body is None:
            return {}
        body = decode_http_body(raw_body)
        return {
            "source_url": metadata["url"],
            "http_status": metadata["status"],
            "fetched_at": metadata["fetched_at"],
            "sha256": hashlib.sha256(body).hexdigest(),
        }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect or losslessly compact a CiteLode LiveBackend SQLite cache."
    )
    parser.add_argument(
        "cache_path",
        nargs="?",
        default="data/cache/live.sqlite3",
        help="Path to SQLite cache (default: data/cache/live.sqlite3).",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Losslessly zlib-compress uncompressed http_body blobs in place and VACUUM.",
    )
    parser.add_argument(
        "--prune-expired",
        action="store_true",
        help="Also delete expired cache rows older than --grace-seconds.",
    )
    parser.add_argument(
        "--grace-seconds",
        type=float,
        default=0.0,
        help="Minimum seconds past expires_at before --prune-expired removes a row (default: 0).",
    )
    args = parser.parse_args(argv)
    target = Path(args.cache_path).expanduser().resolve()
    if not target.exists():
        parser.error(f"Cache file not found: {target}")
    before_bytes = target.stat().st_size
    if not args.compact and not args.prune_expired:
        conn = sqlite3.connect(target.as_uri() + "?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT CASE WHEN namespace LIKE 'sources:%' THEN 'sources:*' ELSE namespace END AS ns, "
                "COUNT(*), COALESCE(SUM(LENGTH(value)), 0) FROM live_cache GROUP BY ns ORDER BY 3 DESC"
            ).fetchall()
        finally:
            conn.close()
        print(
            json.dumps(
                {
                    "cache_path": str(target),
                    "file_bytes": before_bytes,
                    "namespaces": [
                        {"namespace": ns, "rows": cnt, "stored_bytes": sz}
                        for ns, cnt, sz in rows
                    ],
                },
                indent=2,
            )
        )
        return 0

    store = LiveStore(target, stale_grace_seconds=None)
    try:
        stats = store.compact(
            prune_expired=args.prune_expired,
            grace_seconds=args.grace_seconds,
            vacuum=True,
        )
    finally:
        store.close()
    after_bytes = target.stat().st_size
    print(
        json.dumps(
            {
                "cache_path": str(target),
                "before_file_bytes": before_bytes,
                "after_file_bytes": after_bytes,
                "file_bytes_reclaimed": before_bytes - after_bytes,
                **stats,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
