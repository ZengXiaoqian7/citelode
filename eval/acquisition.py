"""Keyed read-only cache access and a single-process, no-retry HTTP budget."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from src.backends.live_http import HTTPResponse, decode_http_body, request_slot


class ReadOnlyCache:
    def __init__(self, path):
        self.connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        self.native_provenance = {}
        self.response_metadata = {}
        self._http_index = None
        self.connection.execute("PRAGMA query_only=ON")
        self.connection.execute("PRAGMA cache_size=-4096")

    def close(self):
        self.paper.cache_clear()
        self.document.cache_clear()
        self.native.cache_clear()
        self.connection.close()

    def get(self, namespace, key):
        row = self.connection.execute(
            "SELECT value FROM live_cache WHERE namespace=? AND key=?", (namespace, key)
        ).fetchone()
        if not row:
            return None
        raw = bytes(row[0])
        return decode_http_body(raw) if namespace == "http_body" else raw

    def json(self, namespace, key):
        raw = self.get(namespace, key)
        return json.loads(raw) if raw else None

    @lru_cache(maxsize=512)
    def paper(self, identifier):
        alias = self.json("aliases", identifier.lower()) or identifier
        return self.json("papers", alias)

    def _html_bytes_for_document(self, doc):
        source_url = doc.get("source_url")
        expected_sha = doc.get("sha256")
        if isinstance(source_url, str) and source_url:
            resp = self.response(source_url)
            if resp and (
                not expected_sha or hashlib.sha256(resp.body).hexdigest() == expected_sha
            ):
                return resp.body
        if not isinstance(expected_sha, str) or not expected_sha:
            return None
        for key, value in self.connection.execute(
            "SELECT key, value FROM live_cache WHERE namespace='http_meta'"
        ):
            info = json.loads(value)
            if isinstance(source_url, str) and source_url and info.get("url") != source_url:
                continue
            body = self.get("http_body", key)
            if body and hashlib.sha256(body).hexdigest() == expected_sha:
                return body
        return None

    @lru_cache(maxsize=128)
    def document(self, identifier):
        doc = self.json("documents", identifier + "|")
        if not doc or doc.get("normalization_version") != "citelode-html-v1":
            return doc
        body = self._html_bytes_for_document(doc)
        if not body:
            return doc
        from src.backends.live_backend import NORMALIZATION_VERSION, normalize_arxiv_html

        try:
            passages, normalized = normalize_arxiv_html(body, doc.get("paper_id") or identifier)
        except Exception:
            return doc
        old = doc.get("passages") or []
        if (
            doc.get("normalized_text") is not None
            and normalized == doc.get("normalized_text")
            and len(old) == len(passages)
            and all(
                raw.get("text") == item.text and raw.get("char_offset") == item.char_offset
                for raw, item in zip(old, passages)
            )
        ):
            return {
                **doc,
                "normalization_version": NORMALIZATION_VERSION,
                "passages": [
                    {**raw, "section_title": item.section_title}
                    for raw, item in zip(old, passages)
                ],
            }
        return {
            **doc,
            "normalization_version": NORMALIZATION_VERSION,
            "normalized_text": normalized,
            "passages": [item.to_dict() for item in passages],
        }

    def provenance(self, namespace, key):
        raw = self.get(namespace, key)
        row = self.connection.execute(
            "SELECT updated_at FROM live_cache WHERE namespace=? AND key=?", (namespace, key)
        ).fetchone()
        return {
            "namespace": namespace,
            "key": key,
            "source_updated_at": row[0] if row else None,
            "sha256": hashlib.sha256(raw).hexdigest() if raw else None,
            "cache_reuse": True,
        }

    @staticmethod
    def _signature(url):
        parts = urlsplit(url)
        params = parse_qs(parts.query)
        per_page = int(params.pop("per_page", ["1"])[0])
        for key in ("select", "mailto", "corpus"):
            params.pop(key, None)
        return (
            parts.netloc,
            parts.path,
            tuple(sorted((k, tuple(v)) for k, v in params.items())),
        ), per_page

    def response(self, url):
        key = hashlib.sha256(url.encode()).hexdigest()
        meta = self.json("http_meta", key)
        if not meta:
            # Only small HTTP metadata is indexed; bodies remain key reads, never bulk-loaded.
            signature, required = self._signature(url)
            if self._http_index is None:
                self._http_index = {}
                for candidate_key, value in self.connection.execute(
                    "SELECT key,value FROM live_cache WHERE namespace='http_meta'"
                ):
                    info = json.loads(value)
                    if info.get("status") != 200:
                        continue
                    sig, capacity = self._signature(info["url"])
                    self._http_index.setdefault(sig, []).append((capacity, candidate_key, info))
            choices = [c for c in self._http_index.get(signature, []) if c[0] >= required]
            if choices:
                _, key, meta = min(choices, key=lambda c: (c[0], c[1]))
        raw = self.get("http_body", key) if meta else None
        if meta and raw:
            self.response_metadata[url] = {**meta, "source_key": key}
            return HTTPResponse(meta["status"], raw, meta["headers"], meta["url"])
        return None

    @lru_cache(maxsize=64)
    def native(self, identifier):
        # Source provenance gives exact response keys; never load all HTTP bodies.
        cursor = self.connection.execute(
            "SELECT value FROM live_cache WHERE namespace=?", ("sources:" + identifier,)
        )
        for (value,) in cursor:
            source = json.loads(value)
            url = source.get("source_url") or ""
            if urlsplit(url).hostname != "api.openalex.org":
                continue
            response = self.response(url)
            if response and response.status == 200:
                data = json.loads(response.body)
                for work in data.get("results", []) if "results" in data else [data]:
                    if work.get("id", "").rsplit("/", 1)[-1] == identifier.removeprefix("oa:") and (
                        "keywords" in work or "topics" in work
                    ):
                        self.native_provenance[identifier] = {
                            "url": url,
                            "fetched_at": source.get("fetched_at"),
                            "sha256": hashlib.sha256(response.body).hexdigest(),
                            "cache_reuse": True,
                        }
                        return work
        return None


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def wire_transport(url, headers, timeout):
    try:
        response = build_opener(NoRedirect()).open(Request(url, headers=headers), timeout=timeout)
    except HTTPError as exc:
        response = exc
    with response:
        body = response.read(20 * 1024 * 1024 + 1)
        if len(body) > 20 * 1024 * 1024:
            raise ValueError("response exceeds 20 MiB")
        return HTTPResponse(response.code, body, dict(response.headers), response.geturl())


class HTTPBudget:
    def __init__(self, limit, *, transport=None, slot=None, mailto=None):
        if type(limit) is not int or limit < 0:
            raise ValueError("HTTP limit must be nonnegative")
        self.limit = limit
        self.attempts = 0
        self.records = []
        self.transport = transport or wire_transport
        self.slot = slot or request_slot
        contact = mailto if mailto is not None else os.environ.get("CITELODE_OPENALEX_MAILTO", "")
        self.user_agent = "CiteLode/0.1" + (f" (mailto:{contact})" if contact else "")

    def __call__(self, url, headers, timeout):
        headers = {k: v for k, v in headers.items() if k.lower() != "user-agent"}
        headers["User-Agent"] = self.user_agent
        # Redirect hops and failed transports consume attempts; automatic retry is absent.
        for _ in range(6):
            if self.attempts >= self.limit:
                raise RuntimeError("HTTP attempt budget exhausted")
            self.attempts += 1
            entry = {"attempt": self.attempts, "host": urlsplit(url).hostname, "status": None}
            self.records.append(entry)
            try:
                with self.slot(url):
                    response = self.transport(url, headers, timeout)
            except Exception as exc:
                entry["error"] = type(exc).__name__
                raise RuntimeError("HTTP transport failed") from None
            entry["status"] = response.status
            if response.status not in (301, 302, 303, 307, 308):
                return response
            destination = urljoin(
                url, next((v for k, v in response.headers.items() if k.lower() == "location"), "")
            )
            if urlsplit(destination).scheme != "https":
                raise ValueError("redirect must use HTTPS")
            if urlsplit(destination).netloc != urlsplit(url).netloc:
                headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
            url = destination
        raise RuntimeError("too many redirects")
