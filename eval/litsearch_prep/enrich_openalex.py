"""Plan or fetch OpenAlex metadata for the complete, unchanged LitSearch corpus."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from eval.litsearch_prep.openalex_metadata import (
    LICENSE_URL,
    OpenAlexStore,
    fetch_lookups,
    lookup_plan,
    observations,
    seed_cache,
)
from eval.litsearch_prep.s2ag_metadata import MetadataError, json_text


def read_api_key(path, environ=None):
    """An explicit local token file avoids terminal paste/echo and history."""
    if path is None:
        return (os.environ if environ is None else environ).get("OPENALEX_API_KEY")
    try:
        text = Path(path).read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError) as exc:
        raise MetadataError("Cannot read OpenAlex API key file") from exc
    if (
        not text
        or any(c.isspace() for c in text)
        or text.startswith("OPENALEX_API_KEY=")
        or len(text) > 4096
    ):
        raise MetadataError("Key file must contain one raw token, without a variable assignment")
    return text


def prepare_openalex(
    preparation_dir,
    *,
    operation="plan",
    cache_path=None,
    output_root="data/staging/litsearch_openalex",
    acl_source_dir=None,
    include_acl_url=False,
    seed_cache_path=None,
    locations_cache_path=None,
    **options,
):
    preparation, source, plans, scope, routes = lookup_plan(
        preparation_dir, acl_source_dir, include_acl_url=include_acl_url
    )
    if operation not in ("plan", "fetch", "seed", "audit"):
        raise MetadataError("Operation must be plan, fetch, seed or audit")
    if locations_cache_path is not None and operation != "audit":
        raise MetadataError("Use the location CLI for fetch; this option only augments audit")
    now = datetime.now(timezone.utc)
    directory = (
        Path(output_root)
        / source["revision"]
        / f"{operation}_{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
    ).resolve()
    protected = [preparation, Path(source["raw_dir"]).resolve()]
    if acl_source_dir:
        protected.append(Path(acl_source_dir).resolve())
    if any(directory.is_relative_to(x) for x in protected):
        raise MetadataError("Output must be outside source/preparation directories")
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": "1.0",
        "operation": operation,
        "directory": str(directory),
        "preparation_dir": str(preparation),
        "scope": scope,
        "first_lookup_routes": routes,
        "ready_for_bench": False,
        "provider": "openalex",
        "count_scope": "openalex_graph_global_work",
        "license": "CC0",
        "source_license_url": LICENSE_URL,
        "note": (
            "Routes describe identifier availability, not API coverage. "
            "Preserve s2 IDs/references; "
            "exact matches only, no title search or mixed-provider counts."
        ),
    }
    if operation in ("fetch", "seed", "audit"):
        if cache_path is None:
            raise MetadataError("fetch/seed/audit requires --cache-path")
        path = Path(cache_path).resolve()
        if any(path.is_relative_to(x) for x in protected) or path.is_relative_to(directory):
            raise MetadataError("Cache must be outside source/preparation/output directories")
        with OpenAlexStore(path, scope=scope, readonly=operation == "audit") as store:
            if operation == "seed":
                if seed_cache_path is None:
                    raise MetadataError("seed requires --seed-cache-path")
                legacy_scope = lookup_plan(preparation_dir, acl_source_dir)[3]
                report.update(seed_cache(seed_cache_path, legacy_scope, store, plans))
            elif operation == "audit":
                from eval.litsearch_prep.enrich_litsearch import _rows
                from eval.litsearch_prep.openalex_locations import read_location_results

                base_results = store.results()
                locations = read_location_results(
                    locations_cache_path, scope, plans, base_results, base_cache_path=path
                )
                mapped = observations(plans, base_results, locations)
                report["locations_cache_path"] = (
                    str(Path(locations_cache_path).resolve()) if locations_cache_path else None
                )
                counts = dict(Counter(item["status"] for item in mapped.values()))
                selected = {
                    pid
                    for pid, item in mapped.items()
                    if item["status"] != "found"
                    and (item["status"] != "not_requested" or item.get("response_id"))
                }
                originals = {}
                corpus_rows = 0
                for index, row in enumerate(_rows(preparation / "corpus_records.jsonl")):
                    if (
                        index >= len(plans)
                        or row.get("paper_id") != f"s2:{plans[index]['corpus_id']}"
                    ):
                        raise MetadataError("Audit corpus order differs from the lookup scope")
                    corpus_rows += 1
                    pid = plans[index]["corpus_id"]
                    if pid in selected:
                        originals[pid] = {
                            key: row.get(key) for key in ("title", "year", "externalids")
                        }
                if corpus_rows != len(plans):
                    raise MetadataError("Audit corpus membership differs from the lookup scope")
                review_count = 0
                with (directory / "crosswalk_review.jsonl").open(
                    "w", encoding="utf-8", newline="\n"
                ) as stream:
                    for plan in plans:
                        item = mapped[plan["corpus_id"]]
                        if (
                            item["status"] == "found"
                            or item["status"] == "not_requested"
                            and not item.get("response_id")
                        ):
                            continue
                        record = {
                            "paper_id": f"s2:{plan['corpus_id']}",
                            "input_identifiers": {
                                key: plan[key] for key in ("input_doi", "input_mag", "input_arxiv")
                            },
                            "observed": item,
                            "original": originals[plan["corpus_id"]],
                        }
                        stream.write(json_text(record) + "\n")
                        review_count += 1
                report.update(
                    observation_statuses=counts, review_records=review_count, network_requests=0
                )
                report["conflict_fields"] = dict(
                    Counter(
                        conflict["kind"]
                        for item in mapped.values()
                        for conflict in item.get("identity_conflicts", [])
                    )
                )
                report["shared_work_groups"] = len(
                    {
                        item["work_id"]
                        for item in mapped.values()
                        if item["status"] == "shared_work_requires_review"
                    }
                )
            else:
                report.update(fetch_lookups(store, plans, **options))
        report["cache_path"] = str(path)
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("plan", "fetch", "seed", "audit"))
    parser.add_argument("--preparation-dir", required=True, type=Path)
    parser.add_argument("--acl-source-dir", type=Path)
    parser.add_argument("--include-acl-url", action="store_true")
    parser.add_argument("--seed-cache-path", type=Path)
    parser.add_argument("--cache-path", type=Path)
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--locations-cache-path", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("data/staging/litsearch_openalex"))
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--max-requests", type=int, default=1)
    parser.add_argument("--interval", type=float, default=1.1)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--transport-retries", type=int, default=0)
    parser.add_argument("--lookup-kinds", choices=("doi", "mag", "arxiv", "acl"), nargs="+")
    parser.add_argument("--split-truncated-batches", action="store_true")
    args = vars(parser.parse_args(argv))
    try:
        key_path = args.pop("api_key_file")
        key = read_api_key(key_path) if args["operation"] == "fetch" else None
        report = prepare_openalex(
            **args,
            api_key=key,
            progress=lambda n, count: print(
                json_text({"request": n, "cached_lookups": count}), flush=True
            ),
        )
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        print(f"OpenAlex preparation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json_text(report))
    return (
        0
        if report["operation"] in ("plan", "seed", "audit") or report["all_counts_resolved"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
