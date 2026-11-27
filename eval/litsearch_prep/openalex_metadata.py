"""Exact external-ID crosswalk and resumable OpenAlex counts, without model calls."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, build_opener

from eval.litsearch_prep.acl_metadata import index_acl_targets, load_acl_snapshot, normalize_acl_id
from eval.litsearch_prep.s2ag_metadata import (
    MetadataError,
    MetadataResponse,
    _NoRedirect,
    json_text,
    retry_delay,
)
from src.backends.live_backend import arxiv_identifier

ENDPOINT = "https://api.openalex.org/works"
FIELDS = "id,doi,ids,display_name,cited_by_count,publication_year,locations"
SOURCE_URL = "https://help.openalex.org/data/works/attributes/"
LICENSE_URL = "https://openalex.org/transparency"


class TruncatedBatchError(MetadataError):
    """A list page omits records; absence cannot yet be interpreted as not found."""


def doi_id(value):
    if not isinstance(value, str):
        return None
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", "", value.strip(), flags=re.I)
    return value.lower() if re.fullmatch(r"10\.[0-9]{4,9}/\S+", value) else None


def arxiv_id(value):
    if not isinstance(value, str):
        return None
    parsed = arxiv_identifier(value)
    return parsed[0] if parsed else None


def acl_id(value):
    try:
        return normalize_acl_id(value) if isinstance(value, str) else None
    except ValueError:
        return None


def lookup_plan(preparation_dir, acl_source_dir=None, *, include_acl_url=False):
    # Lazy import keeps the existing S2AG CLI independent of this optional provider.
    from eval.litsearch_prep.enrich_litsearch import _rows, preparation_scope

    preparation, source, ids, base_scope = preparation_scope(preparation_dir)
    rows = list(_rows(preparation / "metadata_requests.jsonl"))
    if any(not isinstance(row["externalids"], dict) for row in rows):
        raise MetadataError("External IDs must be an object")
    acl_records, acl_origin = {}, None
    if acl_source_dir is not None:
        snapshot = load_acl_snapshot(acl_source_dir)
        targets = set()
        for row in rows:
            raw = row["externalids"].get("acl")
            if raw:
                try:
                    targets.add(normalize_acl_id(raw))
                except ValueError:
                    pass
        acl_records, acl_stats = index_acl_targets(acl_source_dir, targets)
        for ambiguous in acl_stats["ambiguous_acl_ids"]:
            acl_records.pop(ambiguous, None)
        acl_origin = {
            "revision": snapshot["revision"],
            "archive_sha256": snapshot["archive_sha256"],
        }
    plans, routes, digest = [], Counter(), hashlib.sha256()
    for row in rows:
        external = row["externalids"]
        if not isinstance(external, dict):
            raise MetadataError("External IDs must be an object")
        doi = doi_id(external.get("doi"))
        extra_doi = None
        if not doi and external.get("acl") and acl_records:
            try:
                record = acl_records.get(normalize_acl_id(external["acl"]))
                if record:
                    extra_doi = doi_id(record.get("doi"))
            except ValueError:
                pass
        mag = external.get("mag")
        mag = mag if isinstance(mag, str) and re.fullmatch(r"[1-9][0-9]*", mag) else None
        arxiv = arxiv_id(external.get("arxiv"))
        if not arxiv and doi and doi.startswith("10.48550/arxiv."):
            arxiv = arxiv_id(doi[len("10.48550/arxiv.") :])
        lookups = [
            [kind, value]
            for kind, value in [("doi", doi or extra_doi), ("mag", mag), ("arxiv", arxiv)]
            if value
        ]
        if include_acl_url:
            aid = acl_id(external.get("acl"))
            if aid:
                lookups.append(["acl", aid])
        item = {
            "corpus_id": row["corpusid"],
            "lookups": lookups,
            "input_doi": doi,
            "input_mag": mag,
            "input_arxiv": arxiv,
            "acl_derived_doi": extra_doi,
        }
        digest.update((json_text(item) + "\n").encode("utf-8"))
        plans.append(item)
        routes[lookups[0][0] if lookups else "no_supported_identifier"] += 1
    scope = {
        k: base_scope[k] for k in ("dataset_revision", "ordered_corpus_ids_sha256", "paper_count")
    }
    scope.update(
        schema_version="1.0",
        provider="openalex",
        endpoint=ENDPOINT,
        fields=FIELDS,
        policy="exact_external_id_v2_acl_url" if include_acl_url else "exact_external_id_v1",
        lookup_plan_sha256=digest.hexdigest(),
        acl_source=acl_origin,
    )
    return preparation, source, plans, scope, dict(routes)


def work_identity(record):
    if not isinstance(record, dict) or not re.fullmatch(
        r"https://openalex\.org/W[1-9][0-9]*", record.get("id") or ""
    ):
        raise MetadataError("Invalid OpenAlex work object")
    ids = record.get("ids") or {}
    if not isinstance(ids, dict):
        raise MetadataError("Invalid OpenAlex identifiers")
    dois, arxivs, mags, acl_ids, source_urls = set(), set(), set(), set(), set()
    mag = ids.get("mag")
    mag = str(mag) if type(mag) in (str, int) and re.fullmatch(r"[1-9][0-9]*", str(mag)) else None
    if mag:
        mags.add(mag)
    for value in (record.get("doi"), ids.get("doi")):
        if doi_id(value):
            dois.add(doi_id(value))
    for value in [ids.get("arxiv")]:
        if arxiv_id(value):
            arxivs.add(arxiv_id(value))
    locations = record.get("locations") or []
    if not isinstance(locations, list) or any(not isinstance(x, dict) for x in locations):
        raise MetadataError("Invalid OpenAlex locations")
    for location in locations:
        identifier = location.get("id")
        if isinstance(identifier, str) and re.fullmatch(r"mag:[1-9][0-9]*", identifier):
            mags.add(identifier[4:])
        for name in ("doi", "landing_page_url", "pdf_url"):
            value = location.get(name)
            if (
                name != "doi"
                and isinstance(value, str)
                and value.startswith(("https://", "http://"))
            ):
                source_urls.add(value)
            if doi_id(value):
                dois.add(doi_id(value))
            if arxiv_id(value):
                arxivs.add(arxiv_id(value))
            if isinstance(value, str) and urlparse(value).hostname in (
                "aclanthology.org",
                "www.aclanthology.org",
                "aclweb.org",
                "www.aclweb.org",
            ):
                aid = acl_id(value)
                if aid:
                    acl_ids.add(aid)
    for doi in dois:
        if doi.startswith("10.48550/arxiv.") and arxiv_id(doi[len("10.48550/arxiv.") :]):
            arxivs.add(arxiv_id(doi[len("10.48550/arxiv.") :]))
    count = record.get("cited_by_count")
    title = record.get("display_name")
    return {
        "work_id": record["id"],
        "dois": sorted(dois),
        "arxivs": sorted(arxivs),
        "mag": mag,
        "mags": sorted(mags),
        "acl_ids": sorted(acl_ids),
        "source_urls": sorted(source_urls),
        "citation_count": count if type(count) is int and count >= 0 else None,
        "title": title if isinstance(title, str) and title.strip() else None,
    }


def parse_response(kind, values, response):
    if response.status == 404 and len(values) == 1:
        return {values[0]: {"status": "not_found"}}
    data = json.loads(response.body)
    if not isinstance(data, dict):
        raise MetadataError("Invalid OpenAlex response object")
    if "results" in data:
        records, meta = data["results"], data.get("meta", {})
        if (
            isinstance(records, list)
            and isinstance(meta, dict)
            and type(meta.get("count")) is int
            and meta["count"] > len(records)
        ):
            raise TruncatedBatchError("OpenAlex response is truncated")
        if (
            not isinstance(records, list)
            or not isinstance(meta, dict)
            or type(meta.get("count")) is not int
            or meta["count"] != len(records)
        ):
            raise MetadataError("OpenAlex response is truncated or has invalid metadata")
    elif len(values) == 1:
        records = [data]
    else:
        raise MetadataError("Expected an OpenAlex batch result")
    matches = defaultdict(list)
    for record in records:
        item = work_identity(record)
        supported = (
            item["dois"]
            if kind == "doi"
            else item["arxivs"]
            if kind == "arxiv"
            else item["acl_ids"]
            if kind == "acl"
            else [item["work_id"]]
            if kind == "work"
            else item["source_urls"]
            if kind == "url"
            else item["mags"]
        )
        found = set(values).intersection(supported)
        if not found:
            raise MetadataError("OpenAlex returned a work without requested ID evidence")
        for value in found:
            matches[value].append(item)
    result = {}
    for value in values:
        items = matches[value]
        if not items:
            result[value] = {"status": "not_found"}
        elif len(items) != 1:
            result[value] = {
                "status": "ambiguous",
                "candidate_work_ids": [x["work_id"] for x in items],
            }
        else:
            result[value] = {
                **items[0],
                "status": "found"
                if items[0]["citation_count"] is not None
                else "missing_citation_count",
            }
    return result


def get_records(kind, values, headers, timeout, *, corpus=None, include_pulled=None):
    singleton = kind == "arxiv" or any("," in x or "|" in x for x in values)
    if singleton and len(values) != 1:
        raise MetadataError("Unsafe identifiers require singleton requests")
    if singleton:
        url = (
            ENDPOINT
            + "/"
            + quote(kind + ":" + values[0], safe="")
            + "?"
            + urlencode({"select": FIELDS})
        )
    else:
        field = (
            "doi"
            if kind == "doi"
            else "locations.landing_page_url"
            if kind in {"acl", "url"}
            else "ids.openalex"
            if kind == "work"
            else "ids.mag"
        )
        query_values = (
            [
                prefix + value + suffix
                for value in values
                for prefix, suffix in (
                    ("https://aclanthology.org/", "/"),
                    ("https://aclanthology.org/", ""),
                    ("http://aclanthology.org/", ""),
                    ("http://www.aclweb.org/anthology/", ""),
                    ("https://www.aclweb.org/anthology/", ""),
                    ("https://aclweb.org/anthology/", ""),
                )
            ]
            if kind == "acl"
            else values
        )
        if len(query_values) > 100:
            raise MetadataError("At most 100 OR values per request")
        url = (
            ENDPOINT
            + "?"
            + urlencode(
                {"filter": field + ":" + "|".join(query_values), "per_page": 100, "select": FIELDS}
            )
        )
    if corpus is not None:
        if corpus not in {"core", "all", "expansion"}:
            raise MetadataError("Unsupported explicit OpenAlex corpus")
        url += "&" + urlencode({"corpus": corpus})
    if include_pulled is not None:
        if type(include_pulled) is not bool:
            raise MetadataError("include_pulled must be a boolean")
        url += "&" + urlencode({"include_pulled": str(include_pulled).lower()})
    return get_response(url, headers, timeout)


def get_response(url, headers, timeout):
    """Read one bounded public response without following authenticated redirects."""
    request = Request(url, headers=headers)
    try:
        try:
            response = build_opener(_NoRedirect()).open(request, timeout=timeout)
        except HTTPError as exc:
            response = exc
        with response:
            body = response.read(16 * 1024 * 1024 + 1)
            if len(body) > 16 * 1024 * 1024:
                raise MetadataError("OpenAlex response exceeds 16 MiB")
            return MetadataResponse(response.code, body, response.headers.get("Retry-After"))
    except (OSError, URLError, TimeoutError, HTTPException) as exc:
        raise MetadataError("OpenAlex transport failure") from exc


class OpenAlexStore:
    """One compressed response per request, shared by exact-ID lookup observations."""

    def __init__(self, path, *, scope, readonly=False):
        self.path = Path(path).resolve()
        if not readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = (
            sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
            if readonly
            else sqlite3.connect(self.path)
        )
        self.connection.row_factory = sqlite3.Row
        try:
            tables = {
                r[0]
                for r in self.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if not tables and not readonly:
                self.connection.executescript("""
                    CREATE TABLE openalex_config (scope TEXT NOT NULL);
                    CREATE TABLE responses (response_id INTEGER PRIMARY KEY,
                        fetched_at TEXT NOT NULL, request_json TEXT NOT NULL,
                        http_status INTEGER NOT NULL, response_sha256 TEXT NOT NULL,
                        response_gzip BLOB NOT NULL, error TEXT);
                    CREATE TABLE lookups (kind TEXT NOT NULL, value TEXT NOT NULL,
                        result_json TEXT NOT NULL, response_id INTEGER NOT NULL,
                        PRIMARY KEY(kind,value));
                    CREATE TABLE control (name TEXT PRIMARY KEY,value TEXT NOT NULL);
                """)
                self.connection.execute(
                    "INSERT INTO openalex_config VALUES (?)", (json_text(scope),)
                )
                self.connection.commit()
            elif tables != {"openalex_config", "responses", "lookups", "control"}:
                raise MetadataError("Not a CiteLode OpenAlex cache")
            configs = self.connection.execute("SELECT scope FROM openalex_config").fetchall()
            if len(configs) != 1 or json.loads(configs[0][0]) != scope:
                raise MetadataError("OpenAlex cache belongs to a different lookup plan/revision")
        except BaseException:
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()

    def control(self, key, value=None):
        if value is not None:
            with self.connection:
                self.connection.execute(
                    "INSERT OR REPLACE INTO control VALUES (?,?)", (key, str(value))
                )
        row = self.connection.execute("SELECT value FROM control WHERE name=?", (key,)).fetchone()
        return row[0] if row else None

    def raw_results(self):
        return {
            (r["kind"], r["value"]): {
                **json.loads(r["result_json"]),
                "response_id": r["response_id"],
                "response_sha256": r["response_sha256"],
                "fetched_at": r["fetched_at"],
            }
            for r in self.connection.execute(
                "SELECT l.*,r.response_sha256,r.fetched_at "
                "FROM lookups l JOIN responses r USING(response_id)"
            )
        }

    def results(self):
        results = self.raw_results()
        # Old lookup JSON lacks the MAG locations already present in its source.
        # Derive that evidence in memory; preserve the original cache and response.
        legacy = {}
        for item in results.values():
            if not item.get("work_id") or "mags" in item:
                continue
            rid = item["response_id"]
            if rid not in legacy:
                raw = self.connection.execute(
                    "SELECT response_gzip FROM responses WHERE response_id=?", (rid,)
                ).fetchone()[0]
                data = json.loads(gzip.decompress(raw))
                legacy[rid] = {r["id"]: work_identity(r) for r in data.get("results", [data])}
            identity = legacy[rid].get(item["work_id"])
            if not identity:
                raise MetadataError("Cached work is absent from its raw response")
            item["mags"], item["acl_ids"] = identity["mags"], identity["acl_ids"]
        return results

    def parse(self, kind, values, response):
        return parse_response(kind, values, response)

    def record(self, kind, values, response, now, error=None):
        results = {}
        if response.status in (200, 404) and error is None:
            try:
                results = self.parse(kind, values, response)
            except TruncatedBatchError:
                error = "truncated_batch_response"
            except (ValueError, TypeError, KeyError):
                error = "invalid_batch_response"
        with self.connection:
            cursor = self.connection.execute(
                "INSERT INTO responses (fetched_at,request_json,http_status,"
                "response_sha256,response_gzip,error) VALUES (?,?,?,?,?,?)",
                (
                    datetime.fromtimestamp(now, timezone.utc).isoformat(),
                    json_text({"kind": kind, "values": values}),
                    response.status,
                    hashlib.sha256(response.body).hexdigest(),
                    gzip.compress(response.body, mtime=0),
                    error,
                ),
            )
            for value, result in results.items():
                self.connection.execute(
                    "INSERT INTO lookups VALUES (?,?,?,?)",
                    (kind, value, json_text(result), cursor.lastrowid),
                )
            if response.status == 429:
                delay = retry_delay(response.retry_after, now)
                self.connection.execute(
                    "INSERT OR REPLACE INTO control VALUES ('retry_not_before',?)",
                    (str(now + (delay if delay is not None else 60)),),
                )
        return error


def identity_conflicts(plan, item):
    """Explain incompatible observed identifiers without treating absence as conflict."""
    conflicts = []
    observed = {
        "doi": item["dois"],
        "mag": item.get("mags", [item["mag"]] if item["mag"] else []),
        "arxiv": item["arxivs"],
    }
    for kind, values in observed.items():
        expected = plan["input_" + kind]
        if expected and values and expected not in values:
            conflicts.append({"kind": kind, "input": expected, "observed": list(values)})
    derived = plan.get("verified_derived_work_ids", [])
    if derived and item["work_id"] not in derived:
        conflicts.append(
            {
                "kind": "derived_sources",
                "input": derived,
                "observed": [item["work_id"]],
                "reason": "candidate_disagrees_with_exact_derived_source",
            }
        )
    return (
        conflicts
        + item.get("location_identity_conflicts", [])
        + plan.get("derived_identity_conflicts", [])
    )


def observations(plans, results, location_results=None):
    output, work_members = {}, defaultdict(list)
    for plan in plans:
        pid = plan["corpus_id"]
        item = {
            "status": "no_supported_identifier",
            "citation_count": None,
            "title": None,
            "mapped_corpus_id": pid,
        }
        for kind, value in plan["lookups"]:
            found = results.get((kind, value))
            location = (location_results or {}).get((kind, value))
            if (
                (found is None or found["status"] == "not_found")
                and location
                and location["status"] == "found"
                and location.get("work_record", {}).get("status") == "found"
            ):
                found = {**location["work_record"], "location_match": True}
            if found is None:
                item = {
                    **item,
                    "status": "not_requested",
                    "next_lookup": {"kind": kind, "value": value},
                }
                break
            item = {**item, **found, "match_kind": kind, "match_value": value}
            if item["status"] == "not_found":
                continue
            if item["status"] == "found":
                item = with_location_evidence(plan, item, location_results or {})
                item["identity_conflicts"] = identity_conflicts(plan, item)
                if item["identity_conflicts"]:
                    item["status"] = "identifier_conflict_requires_review"
                else:
                    work_members[item["work_id"]].append(pid)
            break
        output[pid] = item
    for members in work_members.values():
        if len(members) > 1:
            evidence = [
                {
                    "paper_id": f"s2:{pid}",
                    **{
                        key: output[pid].get(key)
                        for key in (
                            "match_kind",
                            "match_value",
                            "title",
                            "dois",
                            "arxivs",
                            "citation_count",
                        )
                    },
                }
                for pid in sorted(members)
            ]
            for pid in members:
                output[pid]["status"] = "shared_work_requires_review"
                output[pid]["shared_work_evidence"] = evidence
    return output


def with_location_evidence(plan, item, locations):
    """Only exact source records pointing to this work can add identifier evidence."""
    item = dict(item)
    evidence, conflicts = [], []
    for kind, field in (("mag", "mags"), ("arxiv", "arxivs")):
        value = plan["input_" + kind]
        location = locations.get((kind, value)) if value else None
        if location is None:
            continue
        evidence.append({k: v for k, v in location.items() if k != "work_record"})
        if location["status"] == "found":
            if location["work_id"] == item["work_id"]:
                item[field] = sorted(set(item.get(field, [])) | {value})
            else:
                conflicts.append(
                    {
                        "kind": kind,
                        "input": value,
                        "observed": [item["work_id"]],
                        "location_work_id": location["work_id"],
                        "reason": "exact_location_points_to_different_work",
                    }
                )
        elif location["status"] == "ambiguous":
            conflicts.append(
                {
                    "kind": kind,
                    "input": value,
                    "observed": location["candidate_work_ids"],
                    "reason": "ambiguous_exact_location",
                }
            )
    if evidence:
        item["location_evidence"] = evidence
    if conflicts:
        item["location_identity_conflicts"] = conflicts
    return item


def seed_cache(source_path, source_scope, target, plans):
    """Reinterpret old raw responses into a new, empty plan-bound cache."""
    if Path(source_path).resolve() == target.path:
        raise MetadataError("Seed source and destination must differ")
    if target.connection.execute("SELECT COUNT(*) FROM responses").fetchone()[0]:
        raise MetadataError("Seed destination must be empty")
    allowed = {(kind, value) for plan in plans for kind, value in plan["lookups"]}
    with OpenAlexStore(source_path, scope=source_scope, readonly=True) as source:
        rows = source.connection.execute("SELECT * FROM responses ORDER BY response_id").fetchall()
        for row in rows:
            request = json.loads(row["request_json"])
            if any((request["kind"], value) not in allowed for value in request["values"]):
                raise MetadataError("Seed response is outside the destination lookup plan")
        for row in rows:
            request = json.loads(row["request_json"])
            body = gzip.decompress(row["response_gzip"])
            if hashlib.sha256(body).hexdigest() != row["response_sha256"]:
                raise MetadataError("Seed raw response fingerprint differs")
            error = target.record(
                request["kind"],
                request["values"],
                MetadataResponse(row["http_status"], body),
                datetime.fromisoformat(row["fetched_at"]).timestamp(),
                error=row["error"],
            )
            if error and not row["error"]:
                raise MetadataError("Seed raw response cannot be validated by current parser")
        for key in ("retry_not_before", "last_request_started"):
            value = source.control(key)
            if value is not None:
                target.control(key, value)
    return {"responses_reused": len(rows), "network_requests": 0, "source_cache_preserved": True}


def fetch_lookups(
    store,
    plans,
    *,
    api_key=None,
    batch_size=100,
    max_requests=1,
    interval=1.1,
    timeout=30.0,
    transport_retries=0,
    lookup_kinds=None,
    split_truncated_batches=False,
    transport=get_records,
    clock=time.time,
    sleeper=time.sleep,
    progress=None,
    batch_limits=None,
    observation_mapper=observations,
):
    if (
        type(batch_size) is not int
        or not 1 <= batch_size <= 100
        or type(max_requests) is not int
        or max_requests < 0
    ):
        raise MetadataError("Use batch_size 1..100 and max_requests >= 0 (0 explicitly means all)")
    if not math.isfinite(interval) or interval < 1.1 or not math.isfinite(timeout) or timeout <= 0:
        raise MetadataError("Use interval >= 1.1 and positive timeout")
    if type(transport_retries) is not int or not 0 <= transport_retries <= 5:
        raise MetadataError("transport_retries must be between zero and five")
    selected_kinds = ("doi", "mag", "arxiv", "acl") if lookup_kinds is None else tuple(lookup_kinds)
    if (
        not selected_kinds
        or len(set(selected_kinds)) != len(selected_kinds)
        or set(selected_kinds) - {"doi", "mag", "arxiv", "acl", "work", "url", "dblp"}
    ):
        raise MetadataError("Select nonduplicate supported lookup kinds")
    limits = {"arxiv": 1, "acl": 16}
    if batch_limits is not None:
        if any(
            k not in {"doi", "mag", "arxiv", "acl", "work", "url", "dblp"}
            or type(v) is not int
            or not 1 <= v <= 100
            for k, v in batch_limits.items()
        ):
            raise MetadataError("Invalid internal per-kind batch limits")
        limits.update(batch_limits)
    cached, requested, status = store.results(), 0, "budget_exhausted"
    failure_type = None
    failures = consecutive_failures = 0
    active_batch_size, batch_splits = batch_size, 0
    headers = {"User-Agent": "CiteLode-course-project/0.1"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    not_before = float(store.control("retry_not_before") or 0)
    if clock() < not_before:
        status = "cooldown_active"
    else:
        try:
            while not max_requests or requested < max_requests:
                pending = defaultdict(dict)
                for plan in plans:
                    for kind, value in plan["lookups"]:
                        result = cached.get((kind, value))
                        if result is None:
                            pending[kind][value] = None
                            break
                        if result["status"] != "not_found":
                            break
                if not pending:
                    status = "lookups_exhausted"
                    break
                eligible = [
                    k
                    for k in ("doi", "mag", "work", "url", "arxiv", "acl", "dblp")
                    if pending[k] and k in selected_kinds
                ]
                if not eligible:
                    status = "selected_routes_exhausted"
                    break
                kind = eligible[0]
                values = list(pending[kind])[:active_batch_size]
                values = values[: limits.get(kind, 100)]
                if any("," in x or "|" in x for x in values):
                    values = values[:1]
                last = store.control("last_request_started")
                if last is not None:
                    sleeper(max(0, interval - (clock() - float(last))))
                store.control("last_request_started", clock())
                requested += 1
                try:
                    response = transport(kind, values, headers, timeout)
                except MetadataError as exc:
                    cause = exc.__cause__ or exc
                    failure_type = type(getattr(cause, "reason", cause)).__name__
                    failures += 1
                    consecutive_failures += 1
                    store.record(
                        kind,
                        values,
                        MetadataResponse(0, b""),
                        clock(),
                        error="transport_error:" + failure_type,
                    )
                    status = "transport_error"
                    if (
                        failure_type
                        in {
                            "SSLEOFError",
                            "TimeoutError",
                            "ConnectionResetError",
                            "RemoteDisconnected",
                            "ConnectionAbortedError",
                            "IncompleteRead",
                            "DBLPTransportError",
                        }
                        and consecutive_failures <= transport_retries
                        and (not max_requests or requested < max_requests)
                    ):
                        sleeper(2**consecutive_failures)
                        continue
                    break
                consecutive_failures = 0
                error = store.record(kind, values, response, clock())
                if error or response.status not in (200, 404):
                    status = error or f"http_{response.status}"
                    if (
                        error == "truncated_batch_response"
                        and split_truncated_batches
                        and len(values) > 1
                        and (not max_requests or requested < max_requests)
                    ):
                        active_batch_size = max(1, len(values) // 2)
                        batch_splits += 1
                        continue
                    break
                cached = store.results()
                active_batch_size = batch_size
                status = "budget_exhausted"
                if progress:
                    progress(requested, len(cached))
        except KeyboardInterrupt:
            status = "interrupted"
    paper_observations = observation_mapper(plans, cached)
    counts = dict(Counter(x["status"] for x in paper_observations.values()))
    complete = counts.get("found", 0) == len(plans)
    return {
        "status": "complete" if complete else status,
        "requests_sent": requested,
        "cached_lookups": len(cached),
        "total_papers": len(plans),
        "all_counts_resolved": complete,
        "observation_statuses": counts,
        "retry_not_before_epoch": store.control("retry_not_before"),
        "transport_failure_type": failure_type,
        "transport_failures": failures,
        "transport_failures_recovered": failures > 0 and consecutive_failures == 0,
        "selected_lookup_kinds": list(selected_kinds),
        "truncated_batch_splits": batch_splits,
        "request_policy": {
            "batch_size": batch_size,
            "max_requests": max_requests,
            "interval_seconds": interval,
            "timeout_seconds": timeout,
            "transport_retries": transport_retries,
            "split_truncated_batches": bool(split_truncated_batches),
        },
    }
