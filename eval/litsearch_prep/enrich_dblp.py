"""Fetch exact original DBLP keys to recover identifiers, never citation counts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urlparse

from eval.litsearch_prep.enrich_litsearch import _rows, preparation_scope
from eval.litsearch_prep.openalex_locations import phase_report, target_observations, target_plan
from eval.litsearch_prep.openalex_metadata import (
    OpenAlexStore,
    TruncatedBatchError,
    arxiv_id,
    doi_id,
    fetch_lookups,
    get_response,
)
from eval.litsearch_prep.s2ag_metadata import MetadataError, MetadataResponse, json_text

ENDPOINT = "https://sparql.dblp.org/sparql"
PREFIX = "https://dblp.org/rdf/schema#"
PROPERTIES = {"doi", "documentPage", "primaryDocumentPage", "title"}
ELIGIBLE = {"not_requested", "no_supported_identifier", "not_found"}


class DBLPTransportError(ConnectionError):
    """The native TLS client failed before receiving an HTTP response."""


def identifier_plan(preparation_dir, baseline_dir):
    preparation, source, ids, scope = preparation_scope(preparation_dir)
    base = Path(baseline_dir).resolve()
    report = json.loads((base / "report.json").read_text(encoding="utf-8"))
    keys = ("dataset_revision", "paper_count", "ordered_corpus_ids_sha256")
    if any(report.get("scope", {}).get(k) != scope[k] for k in keys):
        raise MetadataError("DBLP baseline differs from preparation scope")
    eligible = {
        row["paper_id"]
        for row in _rows(base / "unresolved.jsonl")
        if set(row["reasons"]) & ELIGIBLE
    }
    targets, total = [], 0
    for i, row in enumerate(_rows(preparation / "corpus_records.jsonl")):
        if i >= len(ids) or row["paper_id"] != f"s2:{ids[i]}":
            raise MetadataError("DBLP source corpus membership/order differs")
        total += 1
        key = (row.get("externalids") or {}).get("dblp")
        if row["paper_id"] not in eligible or not key:
            continue
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_./:-]+", key):
            raise MetadataError("Unsafe original DBLP record key")
        targets.append({"paper_id": row["paper_id"], "dblp_key": key})
    if total != len(ids):
        raise MetadataError("Incomplete DBLP source corpus")
    digest = hashlib.sha256("".join(json_text(r) + "\n" for r in targets).encode()).hexdigest()
    db_scope = {
        "provider": "dblp",
        "schema_version": "1.0",
        "policy": "exact_original_dblp_v1",
        "endpoint": ENDPOINT,
        "properties": sorted(PROPERTIES),
        "corpus_scope": {k: scope[k] for k in keys},
        "baseline_metadata_revision": report["metadata_revision"],
        "targets_sha256": digest,
    }
    return preparation, source, targets, db_scope


def parse_dblp(values, response):
    data = json.loads(response.body)
    rows = data.get("results", {}).get("bindings") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise MetadataError("Expected a DBLP SPARQL bindings response")
    total = (data.get("meta") or {}).get("result-size-total")
    if type(total) is int and total > len(rows):
        raise TruncatedBatchError("DBLP bindings are truncated")
    if type(total) is int and total != len(rows):
        raise MetadataError("DBLP result metadata differs from bindings")
    found = defaultdict(lambda: defaultdict(set))
    for row in rows:
        pub, prop, value = (row.get(k, {}) for k in ("pub", "property", "value"))
        key = pub.get("value", "").removeprefix("https://dblp.org/rec/")
        name = prop.get("value", "").removeprefix(PREFIX)
        if (
            pub.get("type") != "uri"
            or pub.get("value") != "https://dblp.org/rec/" + key
            or key not in values
            or prop.get("type") != "uri"
            or prop.get("value") != PREFIX + name
            or name not in PROPERTIES
            or value.get("type") not in {"uri", "literal"}
            or not isinstance(value.get("value"), str)
        ):
            raise MetadataError("DBLP response lacks exact requested record/property evidence")
        found[key][name].add(value["value"])
    output = {}
    for key in values:
        if key not in found:
            output[key] = {"status": "not_found", "record_key": key}
            continue
        record = found[key]
        pages = record["documentPage"] | record["primaryDocumentPage"] | record["doi"]
        dois = sorted({doi_id(v) for v in pages if doi_id(v)})
        arxivs = sorted({arxiv_id(v) for v in pages if arxiv_id(v)})
        urls = sorted(
            {
                v
                for v in pages
                if urlparse(v).scheme in {"https", "http"}
                and not doi_id(v)
                and not arxiv_id(v)
                and not any(c in v for c in ",|")
            }
        )
        output[key] = {
            "status": "found",
            "record_key": key,
            "dois": dois,
            "arxivs": arxivs,
            "urls": urls,
            "titles": sorted(record["title"]),
        }
    return output


class DBLPStore(OpenAlexStore):
    def results(self):
        return self.raw_results()

    def parse(self, kind, values, response):
        if kind != "dblp":
            raise MetadataError("DBLP cache only accepts original record keys")
        return parse_dblp(values, response)


def get_dblp_records(kind, values, headers, timeout):
    if (
        kind != "dblp"
        or not 1 <= len(values) <= 100
        or any(not re.fullmatch(r"[A-Za-z0-9_./:-]+", key) for key in values)
    ):
        raise MetadataError("Unsafe or excessive DBLP record keys")
    query = (
        "PREFIX dblp: <"
        + PREFIX
        + "> SELECT ?pub ?property ?value WHERE { VALUES ?pub { "
        + " ".join("<https://dblp.org/rec/" + key + ">" for key in values)
        + " } VALUES ?property { "
        + " ".join("dblp:" + key for key in sorted(PROPERTIES))
        + " } ?pub ?property ?value . }"
    )
    url = ENDPOINT + "?" + urlencode({"query": query, "format": "json"})
    if sys.platform != "win32":
        return get_response(
            url,
            {
                "User-Agent": "CiteLode-course-project/0.1",
                "Accept": "application/sparql-results+json",
            },
            timeout,
        )
    with tempfile.TemporaryDirectory(prefix="citelode_dblp_") as folder:
        path = Path(folder) / "response.json"
        try:
            reply = subprocess.run(
                [
                    "pwsh",
                    "-NoProfile",
                    "-NonInteractive",
                    "-File",
                    str(Path(__file__).with_name("fetch_dblp_windows.ps1")),
                    "-Uri",
                    url,
                    "-OutputPath",
                    str(path),
                    "-TimeoutSec",
                    str(max(1, int(timeout))),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout + 15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            meta = json.loads(reply.stdout)
            if "transport_error" in meta:
                raise DBLPTransportError("DBLP Windows transport failed")
            if reply.returncode:
                raise OSError("DBLP Windows helper failed")
            return MetadataResponse(meta["status"], path.read_bytes(), meta.get("retry_after"))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise MetadataError("DBLP transport failure") from exc


def prepare_dblp(
    preparation_dir,
    baseline_dir,
    cache_path,
    *,
    operation="audit",
    max_requests=1,
    batch_size=100,
    output_root="data/staging/litsearch_dblp",
    **options,
):
    preparation, source, targets, scope = identifier_plan(preparation_dir, baseline_dir)
    if operation not in {"audit", "fetch"}:
        raise MetadataError("Select fetch or audit")
    now = datetime.now(timezone.utc)
    directory = (
        Path(output_root)
        / source["revision"]
        / f"{operation}_{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
    ).resolve()
    path = Path(cache_path).resolve()
    protected = [preparation, Path(source["raw_dir"]).resolve(), Path(baseline_dir).resolve()]
    if any(
        p.is_relative_to(base) for p in (path, directory) for base in protected
    ) or path.is_relative_to(directory):
        raise MetadataError("DBLP cache/output must be outside existing source inputs")
    report = {
        "schema_version": "1.0",
        "operation": operation,
        "scope": scope,
        "cache_path": str(path),
        "directory": str(directory),
        "target_papers": len(targets),
        "unique_keys": len({t["dblp_key"] for t in targets}),
        "ready_for_bench": False,
    }
    with DBLPStore(path, scope=scope, readonly=operation == "audit") as store:
        if operation == "fetch":
            report["fetch"] = phase_report(
                "dblp_identifiers",
                fetch_lookups(
                    store,
                    target_plan(("dblp", t["dblp_key"]) for t in targets),
                    max_requests=max_requests,
                    batch_size=batch_size,
                    lookup_kinds=("dblp",),
                    observation_mapper=target_observations,
                    transport=options.pop("transport", get_dblp_records),
                    **options,
                ),
            )
        mapped = store.results()
    directory.mkdir(parents=True, exist_ok=False)
    records = []
    for target in targets:
        result = mapped.get(("dblp", target["dblp_key"]))
        records.append({**target, "observed": result or {"status": "not_requested"}})
    (directory / "identifiers.jsonl").write_text(
        "".join(json_text(r) + "\n" for r in records), encoding="utf-8"
    )
    report["observed_keys"] = len(mapped)
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("fetch", "audit"))
    for option in ("preparation-dir", "baseline-dir", "cache-path"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--output-root", default="data/staging/litsearch_dblp", type=Path)
    parser.add_argument("--max-requests", default=1, type=int)
    parser.add_argument("--batch-size", default=100, type=int)
    parser.add_argument("--timeout", default=45, type=float)
    parser.add_argument("--transport-retries", default=0, type=int)
    parser.add_argument("--split-truncated-batches", action="store_true")
    try:
        report = prepare_dblp(
            **vars(parser.parse_args(argv)),
            progress=lambda n, c: print(json_text({"request": n, "cached_keys": c}), flush=True),
        )
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        print(f"DBLP preparation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json_text(report))
    return (
        0
        if report["operation"] == "audit" or report["observed_keys"] == report["unique_keys"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
