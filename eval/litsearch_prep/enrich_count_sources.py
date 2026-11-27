"""Explicit OpenAlex all-corpus queries plus exact DBLP-derived identifiers."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from eval.litsearch_prep.enrich_dblp import DBLPStore, identifier_plan
from eval.litsearch_prep.enrich_litsearch import _rows
from eval.litsearch_prep.openalex_locations import (
    LocationStore,
    location_scope,
    phase_report,
    read_location_results,
    target_observations,
    target_plan,
)
from eval.litsearch_prep.openalex_metadata import (
    OpenAlexStore,
    fetch_lookups,
    get_records,
    lookup_plan,
    observations,
)
from eval.litsearch_prep.s2ag_metadata import MetadataError, json_text
from src.backends.bench_data import clean_text

API_VIEW = {"corpus": "all", "include_pulled": True}


def combine_results(base, additional, base_path, additional_path):
    """No raw responses are copied; response IDs always retain their cache origin."""
    output = {
        key: {**item, "work_response_cache": str(Path(base_path).resolve())}
        for key, item in base.items()
    }
    extra = {
        key: {**item, "work_response_cache": str(Path(additional_path).resolve())}
        for key, item in additional.items()
    }
    output.update(extra)
    by_work = defaultdict(list)
    for key, item in extra.items():
        if item["status"] == "found":
            by_work[item["work_id"]].append((key, item))
    for key, item in list(output.items()):
        if item["status"] != "found" or item["work_id"] not in by_work:
            continue
        item = dict(item)
        proof = []
        for (kind, value), other in by_work[item["work_id"]]:
            for field in ("dois", "mags", "arxivs", "acl_ids", "source_urls"):
                item[field] = sorted(set(item.get(field, [])) | set(other.get(field, [])))
            proof.append(
                {
                    "kind": kind,
                    "value": value,
                    "work_id": other["work_id"],
                    **{
                        k: other.get(k)
                        for k in (
                            "response_id",
                            "response_sha256",
                            "fetched_at",
                            "work_response_cache",
                        )
                    },
                    "api_view": API_VIEW,
                }
            )
        item["additional_identifier_evidence"] = proof
        output[key] = item
    return output


def augmented_plans(plans, targets, dblp, combined, active_ids=None):
    target_by_id = {int(row["paper_id"][3:]): row for row in targets}
    augmented = []
    for plan in plans:
        if active_ids is not None and plan["corpus_id"] not in active_ids:
            augmented.append(dict(plan))
            continue
        item = dict(plan)
        routes, proofs = [], []
        target = target_by_id.get(plan["corpus_id"])
        key = target["dblp_key"] if target else None
        record = dblp.get(("dblp", key)) if key else None
        if record and record["status"] == "found":
            expected_title = clean_text(target.get("original_title") or "").casefold().rstrip(".")
            title_agrees = bool(expected_title) and expected_title in {
                clean_text(t).casefold().rstrip(".") for t in record["titles"]
            }
            if title_agrees:
                for doi in record["dois"]:
                    routes.append(["doi", doi])
                for arxiv in record["arxivs"]:
                    routes.append(["doi", "10.48550/arxiv." + arxiv])
                routes.extend(["url", url] for url in record["urls"])
            proofs.append(
                {
                    "record_key": key,
                    "title_agrees": title_agrees,
                    **{
                        k: record.get(k)
                        for k in (
                            "dois",
                            "arxivs",
                            "urls",
                            "titles",
                            "response_id",
                            "response_sha256",
                            "fetched_at",
                        )
                    },
                }
            )
        # The native ACL ID already belongs to the frozen original lookup plan.
        # Query its exact canonical page; the returned work must repeat that URL.
        for kind, value in plan["lookups"]:
            if kind == "acl":
                routes.append(["url", "https://aclanthology.org/" + value + "/"])
        original_dois = [pair for pair in plan["lookups"] if pair[0] == "doi"]
        remaining = [pair for pair in plan["lookups"] if pair[0] != "doi"]
        all_routes = original_dois + routes + remaining
        item["lookups"] = [list(pair) for pair in dict.fromkeys(tuple(p) for p in all_routes)]
        if proofs:
            item["derived_identifier_evidence"] = proofs
        found = {
            combined[tuple(pair)]["work_id"]
            for pair in routes
            if tuple(pair) in combined and combined[tuple(pair)]["status"] == "found"
        }
        ambiguous = [
            pair
            for pair in routes
            if tuple(pair) in combined and combined[tuple(pair)]["status"] == "ambiguous"
        ]
        if len(found) > 1 or ambiguous:
            item["derived_identity_conflicts"] = [
                {
                    "kind": "derived_sources",
                    "input": routes,
                    "observed": sorted(found),
                    "ambiguous_routes": ambiguous,
                    "reason": "exact_sources_disagree_on_work",
                }
            ]
        if found:
            item["verified_derived_work_ids"] = sorted(found)
        augmented.append(item)
    return augmented


def count_context(
    preparation_dir,
    baseline_dir,
    cache_path,
    dblp_cache_path,
    locations_cache_path=None,
    acl_source_dir=None,
    include_acl_url=False,
):
    preparation, source, plans, native_scope, _ = lookup_plan(
        preparation_dir, acl_source_dir, include_acl_url=include_acl_url
    )
    _, _, targets, dblp_scope = identifier_plan(preparation, baseline_dir)
    baseline_report = json.loads((Path(baseline_dir) / "report.json").read_text(encoding="utf-8"))
    if baseline_report.get("papers_file") not in {"papers.jsonl", "papers.incomplete.jsonl"}:
        raise MetadataError("Use the complete fixed baseline metadata file")
    target_index = {row["paper_id"]: row for row in targets}
    total = 0
    for index, row in enumerate(_rows(Path(baseline_dir) / baseline_report["papers_file"])):
        if index >= len(plans) or row["paper_id"] != f"s2:{plans[index]['corpus_id']}":
            raise MetadataError("Baseline metadata order differs from native corpus scope")
        total += 1
        if row["paper_id"] in target_index:
            target_index[row["paper_id"]]["original_title"] = row.get("title")
    if total != len(plans):
        raise MetadataError("Incomplete baseline metadata")
    with OpenAlexStore(cache_path, scope=native_scope, readonly=True) as store:
        base = store.results()
        controls = {k: store.control(k) for k in ("retry_not_before", "last_request_started")}
    with DBLPStore(dblp_cache_path, scope=dblp_scope, readonly=True) as store:
        dblp = store.results()
    if set(dblp) - {("dblp", row["dblp_key"]) for row in targets}:
        raise MetadataError("DBLP cache contains keys outside the original target cohort")
    native_locations = {}
    if locations_cache_path:
        with LocationStore(
            locations_cache_path, scope=location_scope(native_scope), readonly=True
        ) as store:
            native_locations = store.results()
            for key in controls:
                value = store.control(key)
                if value is not None and float(value) > float(controls[key] or 0):
                    controls[key] = value
    locations = read_location_results(
        locations_cache_path, native_scope, plans, base, base_cache_path=cache_path
    )
    baseline = observations(plans, base, locations)
    scope = {
        "schema_version": "1.0",
        "policy": "exact_all_view_dblp_pages_v1",
        "provider": "openalex",
        "api_view": API_VIEW,
        "native_scope": native_scope,
        "dblp_scope": dblp_scope,
    }
    return {
        "preparation": preparation,
        "source": source,
        "plans": plans,
        "native_scope": native_scope,
        "base": base,
        "dblp": dblp,
        "targets": targets,
        "baseline": baseline,
        "native_locations": native_locations,
        "scope": scope,
        "controls": controls,
    }


def effective_observations(
    context, extra, cache_path, enrichment_cache_path, locations_cache_path, dblp_cache_path
):
    combined = combine_results(context["base"], extra, cache_path, enrichment_cache_path)
    active = {pid for pid, item in context["baseline"].items() if item["status"] != "found"}
    plans = augmented_plans(context["plans"], context["targets"], context["dblp"], combined, active)
    locations = read_location_results(
        locations_cache_path, context["native_scope"], plans, combined, base_cache_path=cache_path
    )
    mapped = observations(plans, combined, locations)
    for plan in plans:
        if "derived_identifier_evidence" in plan:
            mapped[plan["corpus_id"]]["derived_identifier_evidence"] = [
                {**proof, "cache_path": str(Path(dblp_cache_path).resolve())}
                for proof in plan["derived_identifier_evidence"]
            ]
    return mapped, plans


def candidate_pairs(context):
    pairs = set()
    active = {pid for pid, item in context["baseline"].items() if item["status"] != "found"}
    plans = augmented_plans(
        context["plans"], context["targets"], context["dblp"], context["base"], active
    )
    for plan in plans:
        if context["baseline"][plan["corpus_id"]]["status"] == "found":
            continue
        for kind, value in plan["lookups"]:
            old = context["base"].get((kind, value))
            if kind in {"doi", "mag", "url"} and (old is None or old["status"] == "not_found"):
                pairs.add((kind, value))
    pairs.update(
        ("work", value)
        for (kind, value), item in context["native_locations"].items()
        if kind == "work" and item["status"] == "not_found"
    )
    return pairs


def read_count_observations(
    preparation_dir,
    baseline_dir,
    cache_path,
    dblp_cache_path,
    enrichment_cache_path,
    *,
    locations_cache_path=None,
    acl_source_dir=None,
    include_acl_url=False,
):
    context = count_context(
        preparation_dir,
        baseline_dir,
        cache_path,
        dblp_cache_path,
        locations_cache_path,
        acl_source_dir,
        include_acl_url,
    )
    with OpenAlexStore(enrichment_cache_path, scope=context["scope"], readonly=True) as store:
        extra = store.results()
    if set(extra) - candidate_pairs(context):
        raise MetadataError(
            "Count enrichment cache has observations outside verified source routes"
        )
    mapped, _ = effective_observations(
        context, extra, cache_path, enrichment_cache_path, locations_cache_path, dblp_cache_path
    )
    return mapped, {
        "scope": context["scope"],
        "cache_path": str(Path(enrichment_cache_path).resolve()),
        "dblp_cache_path": str(Path(dblp_cache_path).resolve()),
        "baseline_dir": str(Path(baseline_dir).resolve()),
        "lookups": len(extra),
    }


def prepare_counts(
    preparation_dir,
    baseline_dir,
    cache_path,
    dblp_cache_path,
    enrichment_cache_path,
    *,
    operation="audit",
    locations_cache_path=None,
    acl_source_dir=None,
    include_acl_url=False,
    output_root="data/staging/litsearch_count_enrichment",
    max_requests=1,
    batch_size=100,
    **options,
):
    if operation not in {"fetch", "audit"}:
        raise MetadataError("Select fetch or audit")
    if type(max_requests) is not int or max_requests < 1:
        raise MetadataError("Use a positive bounded request budget")
    context = count_context(
        preparation_dir,
        baseline_dir,
        cache_path,
        dblp_cache_path,
        locations_cache_path,
        acl_source_dir,
        include_acl_url,
    )
    path = Path(enrichment_cache_path).resolve()
    now = datetime.now(timezone.utc)
    directory = (
        Path(output_root)
        / context["source"]["revision"]
        / f"{operation}_{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
    ).resolve()
    protected = [
        context["preparation"],
        Path(context["source"]["raw_dir"]).resolve(),
        Path(baseline_dir).resolve(),
    ]
    existing = [Path(p).resolve() for p in (cache_path, dblp_cache_path, locations_cache_path) if p]
    if path in existing or any(
        p.is_relative_to(base) for p in (path, directory) for base in protected
    ):
        raise MetadataError("Enrichment cache/output must be separate from existing inputs")
    if any(p.is_relative_to(directory) for p in [path, *existing]):
        raise MetadataError("Cache files must stay outside run output")
    pairs = candidate_pairs(context)
    fetch = None
    with OpenAlexStore(path, scope=context["scope"], readonly=operation == "audit") as store:
        if operation == "fetch":
            for key, value in context["controls"].items():
                if value is not None and float(value) > float(store.control(key) or 0):
                    store.control(key, value)
            fetch = phase_report(
                "openalex_all_view",
                fetch_lookups(
                    store,
                    target_plan(pairs),
                    max_requests=max_requests,
                    batch_size=batch_size,
                    lookup_kinds=("doi", "mag", "work", "url"),
                    observation_mapper=target_observations,
                    transport=options.pop("transport", partial(get_records, **API_VIEW)),
                    **options,
                ),
            )
        extra = store.results()
    if set(extra) - pairs:
        raise MetadataError("Count cache routes differ from original and DBLP source records")
    mapped, plans = effective_observations(
        context, extra, cache_path, path, locations_cache_path, dblp_cache_path
    )
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "crosswalk_changes.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as stream:
        for pid, item in mapped.items():
            before = context["baseline"][pid]
            if item != before:
                stream.write(
                    json_text(
                        {
                            "paper_id": f"s2:{pid}",
                            "before_status": before["status"],
                            "observed": item,
                        }
                    )
                    + "\n"
                )
    derived_digest = hashlib.sha256(
        "".join(json_text(p) + "\n" for p in plans).encode()
    ).hexdigest()
    report = {
        "schema_version": "1.0",
        "operation": operation,
        "directory": str(directory),
        "scope": context["scope"],
        "cache_path": str(path),
        "fetch": fetch,
        "candidate_lookups": len(pairs),
        "cached_lookups": len(extra),
        "dblp_observed_keys": len(context["dblp"]),
        "derived_plan_sha256": derived_digest,
        "baseline_statuses": dict(Counter(r["status"] for r in context["baseline"].values())),
        "observation_statuses": dict(Counter(r["status"] for r in mapped.values())),
        "ready_for_bench": False,
        "note": (
            "Same OpenAlex count provider; "
            "original members/IDs/references and unknown nulls preserved."
        ),
    }
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv=None):
    from eval.litsearch_prep.enrich_openalex import read_api_key

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("fetch", "audit"))
    for option in (
        "preparation-dir",
        "baseline-dir",
        "cache-path",
        "dblp-cache-path",
        "enrichment-cache-path",
    ):
        parser.add_argument("--" + option, required=True, type=Path)
    for option in ("locations-cache-path", "acl-source-dir", "api-key-file"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--include-acl-url", action="store_true")
    parser.add_argument("--max-requests", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--transport-retries", type=int, default=0)
    parser.add_argument("--split-truncated-batches", action="store_true")
    parser.add_argument(
        "--output-root", default="data/staging/litsearch_count_enrichment", type=Path
    )
    args = vars(parser.parse_args(argv))
    try:
        key_file = args.pop("api_key_file")
        report = prepare_counts(
            **args,
            api_key=read_api_key(key_file) if args["operation"] == "fetch" else None,
            progress=lambda n, c: print(json_text({"request": n, "cached_lookups": c}), flush=True),
        )
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        print(f"Count enrichment failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json_text(report))
    return (
        0
        if report["operation"] == "audit" or report["cached_lookups"] == report["candidate_lookups"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
