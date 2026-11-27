"""Exact MAG/arXiv source-location crosswalks and their OpenAlex work counts."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

from eval.litsearch_prep.openalex_metadata import (
    OpenAlexStore,
    TruncatedBatchError,
    fetch_lookups,
    get_records,
    get_response,
    lookup_plan,
    observations,
    parse_response,
)
from eval.litsearch_prep.s2ag_metadata import MetadataError, json_text

LOCATION_ENDPOINT = "https://api.openalex.org/locations"
LOCATION_FIELDS = "id,work_id,native_id,native_id_namespace,title"


def native_identifier(kind, value):
    if kind == "mag":
        return "mag", value
    if kind == "arxiv":
        return "pmh", "oai:arXiv.org:" + value
    raise MetadataError("Only MAG and arXiv source locations are supported")


def location_scope(work_scope):
    return {
        "schema_version": "1.0",
        "policy": "exact_native_location_v1",
        "endpoint": LOCATION_ENDPOINT,
        "fields": LOCATION_FIELDS,
        "work_scope": work_scope,
    }


def parse_locations(kind, values, response):
    if response.status == 404 and len(values) == 1:
        return {values[0]: {"status": "not_found"}}
    data = json.loads(response.body)
    if not isinstance(data, dict):
        raise MetadataError("Invalid location response")
    records, meta = data.get("results"), data.get("meta")
    if (
        isinstance(records, list)
        and isinstance(meta, dict)
        and type(meta.get("count")) is int
        and meta["count"] > len(records)
    ):
        raise TruncatedBatchError("Location response is truncated")
    if (
        not isinstance(records, list)
        or not isinstance(meta, dict)
        or type(meta.get("count")) is not int
        or meta["count"] != len(records)
    ):
        raise MetadataError("Invalid location response metadata")
    namespace = native_identifier(kind, "")[0]
    expected = {native_identifier(kind, v)[1]: v for v in values}
    matched = defaultdict(list)
    for record in records:
        if not isinstance(record, dict):
            raise MetadataError("Invalid location row")
        native = record.get("native_id")
        work_id = record.get("work_id")
        if (
            native not in expected
            or record.get("native_id_namespace") != namespace
            or record.get("id") != namespace + ":" + native
            or not isinstance(work_id, str)
            or not work_id.startswith("https://openalex.org/W")
            or not work_id.removeprefix("https://openalex.org/W").isdigit()
            or int(work_id.removeprefix("https://openalex.org/W")) < 1
        ):
            raise MetadataError("Location lacks exact requested native-ID/work evidence")
        matched[expected[native]].append(
            {
                "location_id": record["id"],
                "native_id": native,
                "native_id_namespace": namespace,
                "work_id": work_id,
                "location_title": record.get("title"),
            }
        )
    output = {}
    for value in values:
        rows = matched[value]
        if not rows:
            output[value] = {"status": "not_found"}
        elif len(rows) > 1:
            output[value] = {
                "status": "ambiguous",
                "candidate_work_ids": sorted({r["work_id"] for r in rows}),
            }
        else:
            output[value] = {"status": "found", **rows[0]}
    return output


def get_location_records(kind, values, headers, timeout):
    if kind == "work":
        return get_records(kind, values, headers, timeout)
    if not 1 <= len(values) <= 100 or any("," in v or "|" in v for v in values):
        raise MetadataError("Unsafe or excessive native location identifiers")
    namespace = native_identifier(kind, "")[0]
    url = (
        LOCATION_ENDPOINT
        + "?"
        + urlencode(
            {
                "filter": "native_id_namespace:"
                + namespace
                + ",native_id:"
                + "|".join(native_identifier(kind, v)[1] for v in values),
                "per_page": 100,
                "select": LOCATION_FIELDS,
            }
        )
    )
    return get_response(url, headers, timeout)


class LocationStore(OpenAlexStore):
    """Separate plan-bound cache; original work responses remain untouched."""

    def results(self):
        return self.raw_results()

    def parse(self, kind, values, response):
        return (parse_response if kind == "work" else parse_locations)(kind, values, response)


def read_location_results(path, work_scope, plans, base_results, *, base_cache_path):
    if path is None:
        return {}
    with LocationStore(path, scope=location_scope(work_scope), readonly=True) as store:
        cached = store.results()
    allowed = {
        (kind, p["input_" + kind]) for p in plans for kind in ("mag", "arxiv") if p["input_" + kind]
    }
    locations = {key: item for key, item in cached.items() if key[0] != "work"}
    if set(locations) - allowed:
        raise MetadataError("Location cache contains identifiers outside the corpus scope")
    mapped_works = {r["work_id"] for r in locations.values() if r["status"] == "found"}
    if any(
        kind != "work" or value not in mapped_works
        for kind, value in cached
        if (kind, value) not in locations
    ):
        raise MetadataError("Work cache entries require an exact native location")
    by_work = work_records(base_results, Path(base_cache_path).resolve())
    for (kind, _), item in cached.items():
        if kind == "work" and item["status"] == "found":
            previous = by_work.get(item["work_id"])
            if previous is None or item["fetched_at"] > previous["fetched_at"]:
                by_work[item["work_id"]] = {
                    **item,
                    "work_response_cache": str(Path(path).resolve()),
                }
    for key, item in locations.items():
        item["location_response_cache"] = str(Path(path).resolve())
        item["lookup_kind"], item["lookup_value"] = key
        if item["status"] == "found" and item["work_id"] in by_work:
            item["work_record"] = by_work[item["work_id"]]
    return locations


def work_records(results, origin):
    output = {}
    for key in sorted(results):
        item = results[key]
        if item["status"] != "found" or item.get("citation_count") is None:
            continue
        previous = output.get(item["work_id"])
        if previous is None or item["fetched_at"] > previous["fetched_at"]:
            output[item["work_id"]] = {
                **item,
                "work_response_cache": item.get("work_response_cache", str(origin)),
            }
    return output


def target_plan(pairs):
    return [
        {"corpus_id": kind + ":" + value, "lookups": [[kind, value]]}
        for kind, value in sorted(set(pairs))
    ]


def target_observations(plans, results):
    return {
        p["corpus_id"]: results.get(tuple(p["lookups"][0]), {"status": "not_requested"})
        for p in plans
    }


def prepare_locations(
    preparation_dir,
    cache_path,
    locations_cache_path,
    *,
    acl_source_dir=None,
    include_acl_url=False,
    operation="audit",
    output_root="data/staging/litsearch_openalex_locations",
    api_key=None,
    batch_size=100,
    max_requests=1,
    interval=1.1,
    timeout=45,
    transport_retries=0,
    split_truncated_batches=False,
    transport=get_location_records,
    progress=None,
    stages=("native", "work"),
    **fetch_options,
):
    if operation not in {"fetch", "audit"}:
        raise MetadataError("Select fetch or audit")
    if type(max_requests) is not int or max_requests < 1:
        raise MetadataError("Location fetch requires a positive bounded request budget")
    if not stages or len(set(stages)) != len(stages) or set(stages) - {"native", "work"}:
        raise MetadataError("Select nonduplicate native/work stages")
    preparation, source, plans, scope, _ = lookup_plan(
        preparation_dir, acl_source_dir, include_acl_url=include_acl_url
    )
    base_path, path = Path(cache_path).resolve(), Path(locations_cache_path).resolve()
    now = datetime.now(timezone.utc)
    directory = (
        Path(output_root)
        / source["revision"]
        / f"{operation}_{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
    ).resolve()
    protected = [preparation, Path(source["raw_dir"]).resolve()]
    if acl_source_dir:
        protected.append(Path(acl_source_dir).resolve())
    if base_path == path or any(x.is_relative_to(p) for x in (path, directory) for p in protected):
        raise MetadataError("Caches/output must be separate and outside source inputs")
    if path.is_relative_to(directory) or base_path.is_relative_to(directory):
        raise MetadataError("Caches must be outside the run output")
    with OpenAlexStore(base_path, scope=scope, readonly=True) as store:
        base_results = store.results()
        base_controls = {
            key: store.control(key) for key in ("retry_not_before", "last_request_started")
        }
    baseline = observations(plans, base_results)
    targets = target_plan(
        (kind, p["input_" + kind])
        for p in plans
        if baseline[p["corpus_id"]]["status"] != "found"
        for kind in ("mag", "arxiv")
        if p["input_" + kind]
    )
    phases = []
    if operation == "fetch":
        with LocationStore(path, scope=location_scope(scope)) as store:
            for key, value in base_controls.items():
                if value is not None and float(value) > float(store.control(key) or 0):
                    store.control(key, value)
            options = dict(
                api_key=api_key,
                batch_size=batch_size,
                interval=interval,
                timeout=timeout,
                transport_retries=transport_retries,
                split_truncated_batches=split_truncated_batches,
                transport=transport,
                observation_mapper=target_observations,
                **fetch_options,
            )
            first = None
            if "native" in stages:
                first = fetch_lookups(
                    store,
                    targets,
                    max_requests=max_requests,
                    lookup_kinds=("mag", "arxiv"),
                    batch_limits={"arxiv": 100},
                    progress=progress,
                    **options,
                )
                phases.append(phase_report("native_locations", first))
            remaining = max_requests - (first["requests_sent"] if first else 0)
            if (
                "work" in stages
                and remaining > 0
                and (
                    first is None
                    or first["status"]
                    in {
                        "complete",
                        "lookups_exhausted",
                        "budget_exhausted",
                        "selected_routes_exhausted",
                    }
                )
            ):
                cached = store.results()
                known = work_records(base_results, base_path)
                work_targets = target_plan(
                    ("work", r["work_id"])
                    for (kind, _), r in cached.items()
                    if kind != "work" and r["status"] == "found" and r["work_id"] not in known
                )
                second = fetch_lookups(
                    store,
                    work_targets,
                    max_requests=remaining,
                    lookup_kinds=("work",),
                    progress=progress,
                    **options,
                )
                phases.append(phase_report("work_counts", second))
    locations = read_location_results(path, scope, plans, base_results, base_cache_path=base_path)
    effective = observations(plans, base_results, locations)
    directory.mkdir(parents=True, exist_ok=False)
    reviewed = 0
    with (directory / "crosswalk_changes.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as stream:
        for plan in plans:
            pid = plan["corpus_id"]
            if effective[pid] != baseline[pid]:
                stream.write(
                    json_text(
                        {
                            "paper_id": f"s2:{pid}",
                            "before_status": baseline[pid]["status"],
                            "observed": effective[pid],
                        }
                    )
                    + "\n"
                )
                reviewed += 1
    report = {
        "schema_version": "1.0",
        "operation": operation,
        "directory": str(directory),
        "scope": location_scope(scope),
        "cache_path": str(base_path),
        "locations_cache_path": str(path),
        "phases": phases,
        "requests_sent": sum(p["requests_sent"] for p in phases),
        "request_budget": max_requests,
        "requested_stages": list(stages),
        "target_native_ids": len(targets),
        "cached_native_ids": len(locations),
        "baseline_statuses": dict(Counter(r["status"] for r in baseline.values())),
        "observation_statuses": dict(Counter(r["status"] for r in effective.values())),
        "changed_records": reviewed,
        "ready_for_bench": False,
        "note": (
            "Exact source locations only; preserve all s2 identities/references. "
            "No labels, vectors or mixed-provider counts."
        ),
    }
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def phase_report(name, result):
    result = dict(result)
    result["all_targets_found"] = result.pop("all_counts_resolved")
    result["total_targets"] = result.pop("total_papers")
    return {"phase": name, **result}


def main(argv=None):
    from eval.litsearch_prep.enrich_openalex import read_api_key

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("fetch", "audit"))
    for option in ("preparation-dir", "cache-path", "locations-cache-path"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--acl-source-dir", type=Path)
    parser.add_argument("--include-acl-url", action="store_true")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument(
        "--output-root", default="data/staging/litsearch_openalex_locations", type=Path
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--max-requests", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--interval", type=float, default=1.1)
    parser.add_argument("--transport-retries", type=int, default=0)
    parser.add_argument("--split-truncated-batches", action="store_true")
    parser.add_argument(
        "--stages", choices=("native", "work"), nargs="+", default=("native", "work")
    )
    args = vars(parser.parse_args(argv))
    try:
        key_file = args.pop("api_key_file")
        report = prepare_locations(
            **args,
            api_key=read_api_key(key_file) if args["operation"] == "fetch" else None,
            progress=lambda n, count: print(
                json_text({"phase_request": n, "cached_lookups": count}), flush=True
            ),
        )
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        print(f"Location preparation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json_text(report))
    return (
        0
        if args["operation"] == "audit"
        or all(p["status"] in {"complete", "lookups_exhausted"} for p in report["phases"])
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
