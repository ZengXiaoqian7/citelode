"""Fetch or merge sourced graph metadata for a local LitSearch preparation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from eval.litsearch_prep.acl_metadata import normalize_acl_id
from eval.litsearch_prep.match_acl_titles import load_title_overlay
from eval.litsearch_prep.s2ag_metadata import (
    ENDPOINT,
    FIELDS,
    LICENSE_URL,
    SOURCE_URL,
    MetadataError,
    MetadataStore,
    fetch_batches,
    json_text,
    utc_now,
)


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise MetadataError("Expected a JSONL object")
                yield value


def _write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def preparation_scope(directory):
    directory = Path(directory).resolve()
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    revision = report.get("revision")
    if (
        report.get("dataset") != "litsearch"
        or report.get("input_integrity_ok") is not True
        or not isinstance(revision, str)
        or not re.fullmatch(r"[0-9a-f]{40,64}", revision)
    ):
        raise MetadataError("Use a valid, integrity-checked LitSearch preparation")
    ids, seen, digest = [], set(), hashlib.sha256()
    for row in _rows(directory / "metadata_requests.jsonl"):
        if set(row) != {"paper_id", "corpusid", "externalids", "needed_fields"}:
            raise MetadataError(
                "Metadata requests contain unexpected fields; labels are not lookup inputs"
            )
        pid = row["corpusid"]
        if type(pid) is not int or pid < 0 or row["paper_id"] != f"s2:{pid}" or pid in seen:
            raise MetadataError("Invalid or duplicate metadata request ID")
        seen.add(pid)
        ids.append(pid)
        digest.update(f"{pid}\n".encode("ascii"))
    if not ids or len(ids) != report["corpus"]["rows"]:
        raise MetadataError("Metadata requests differ from the complete preparation scope")
    scope = {
        "schema_version": "1.0",
        "dataset_revision": revision,
        "ordered_corpus_ids_sha256": digest.hexdigest(),
        "paper_count": len(ids),
        "endpoint": ENDPOINT,
        "fields": FIELDS,
    }
    return directory, report, ids, scope


def _output_directory(root, revision, operation, preparation, raw_dir):
    root = Path(root).resolve()
    if root.is_relative_to(preparation) or root.is_relative_to(Path(raw_dir).resolve()):
        raise MetadataError("Output must be outside the raw snapshot and existing preparation")
    now = datetime.now(timezone.utc)
    directory = (
        root / revision / f"{operation}_{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
    ).resolve()
    if directory.is_relative_to(preparation) or directory.is_relative_to(Path(raw_dir).resolve()):
        raise MetadataError("Output must be outside the raw snapshot and existing preparation")
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def fetch_metadata(
    preparation_dir,
    cache_path,
    *,
    output_root="data/staging/litsearch_metadata",
    api_key=None,
    batch_size=500,
    max_batches=1,
    interval=1.1,
    timeout=30.0,
    progress=None,
    **client_options,
):
    preparation, source, ids, scope = preparation_scope(preparation_dir)
    cache_path = Path(cache_path).resolve()
    if (
        cache_path.is_relative_to(preparation)
        or cache_path == Path(source["raw_dir"]).resolve()
        or cache_path.is_relative_to(Path(source["raw_dir"]).resolve())
    ):
        raise MetadataError("Cache must be outside raw data and preparation directories")
    directory = _output_directory(
        output_root, source["revision"], "fetch", preparation, source["raw_dir"]
    )
    started = utc_now()
    with MetadataStore(cache_path, scope=scope) as store:
        result = fetch_batches(
            store,
            ids,
            api_key=api_key,
            batch_size=batch_size,
            max_batches=max_batches,
            interval=interval,
            timeout=timeout,
            progress=progress,
            **client_options,
        )
    report = {
        "schema_version": "1.0",
        "operation": "fetch",
        "directory": str(directory),
        "preparation_dir": str(preparation),
        "cache_path": str(cache_path),
        "scope": scope,
        "started_at_utc": started,
        "finished_at_utc": utc_now(),
        "authenticated": bool(api_key),
        "options": {
            "batch_size": batch_size,
            "max_batches": max_batches,
            "interval_seconds": interval,
            "timeout_seconds": timeout,
        },
        "source_url": SOURCE_URL,
        "source_license_url": LICENSE_URL,
        "snapshot_note": (
            "Live S2AG observations frozen at capture times; not 2024 citation counts."
        ),
        **result,
    }
    _write_json(directory / "report.json", report)
    return report


def merge_metadata(
    preparation_dir,
    cache_path,
    *,
    output_root="data/staging/litsearch_enriched",
    acl_titles_dir=None,
    provider="s2ag",
    acl_source_dir=None,
    include_acl_url=False,
    s2orc_titles_dir=None,
    locations_cache_path=None,
    source_overlays_dir=None,
    count_enrichment_cache_path=None,
    dblp_cache_path=None,
    count_baseline_dir=None,
):
    preparation, source, ids, scope = preparation_scope(preparation_dir)
    if provider not in {"s2ag", "openalex"}:
        raise MetadataError("Select exactly one metadata provider: s2ag or openalex")
    overlay_report, title_updates = (
        (None, {}) if acl_titles_dir is None else load_title_overlay(acl_titles_dir, scope)
    )
    s2orc_report, s2orc_updates = None, {}
    source_overlay_report, source_title_updates = None, {}
    if source_overlays_dir is not None:
        from eval.litsearch_prep.prepare_source_overlays import load_source_overlay

        source_overlay_report, source_title_updates = load_source_overlay(
            source_overlays_dir, scope, "titles"
        )
    if s2orc_titles_dir is not None:
        from eval.litsearch_prep.match_s2orc_titles import load_s2orc_title_overlay

        s2orc_report, s2orc_updates = load_s2orc_title_overlay(s2orc_titles_dir, scope)
        if set(title_updates).intersection(s2orc_updates):
            raise MetadataError("Title overlays overlap; recover only residual S2ORC blanks")
        if s2orc_report.get("acl_title_overlay_sha256") != (
            overlay_report["title_updates_sha256"] if overlay_report else None
        ):
            raise MetadataError("S2ORC residual title overlay requires the same ACL overlay")
    if set(source_title_updates).intersection(set(title_updates) | set(s2orc_updates)):
        raise MetadataError("External source titles must be residual to existing overlays")
    directory = _output_directory(
        output_root, source["revision"], "merge", preparation, source["raw_dir"]
    )
    if acl_source_dir is not None and directory.is_relative_to(Path(acl_source_dir).resolve()):
        raise MetadataError("Output must be outside the ACL source snapshot")
    source_url, license_url = SOURCE_URL, LICENSE_URL
    count_enrichment = None
    if provider == "openalex":
        from eval.litsearch_prep.openalex_metadata import (
            LICENSE_URL as OA_LICENSE,
        )
        from eval.litsearch_prep.openalex_metadata import (
            SOURCE_URL as OA_SOURCE,
        )
        from eval.litsearch_prep.openalex_metadata import (
            OpenAlexStore,
            lookup_plan,
        )
        from eval.litsearch_prep.openalex_metadata import (
            observations as map_observations,
        )

        _, _, plans, scope, _ = lookup_plan(
            preparation, acl_source_dir, include_acl_url=include_acl_url
        )
        if any(
            p is not None
            for p in (count_enrichment_cache_path, dblp_cache_path, count_baseline_dir)
        ):
            from eval.litsearch_prep.enrich_count_sources import read_count_observations

            if not all(
                p is not None
                for p in (count_enrichment_cache_path, dblp_cache_path, count_baseline_dir)
            ):
                raise MetadataError(
                    "Count enrichment requires cache, DBLP cache and fixed baseline"
                )
            observations, count_enrichment = read_count_observations(
                preparation,
                count_baseline_dir,
                cache_path,
                dblp_cache_path,
                count_enrichment_cache_path,
                locations_cache_path=locations_cache_path,
                acl_source_dir=acl_source_dir,
                include_acl_url=include_acl_url,
            )
        else:
            with OpenAlexStore(cache_path, scope=scope, readonly=True) as store:
                from eval.litsearch_prep.openalex_locations import read_location_results

                base_results = store.results()
                locations = read_location_results(
                    locations_cache_path, scope, plans, base_results, base_cache_path=cache_path
                )
                observations = map_observations(plans, base_results, locations)
        source_url, license_url = OA_SOURCE, OA_LICENSE
    else:
        if (
            acl_source_dir is not None
            or include_acl_url
            or locations_cache_path is not None
            or any(
                p is not None
                for p in (count_enrichment_cache_path, dblp_cache_path, count_baseline_dir)
            )
        ):
            raise MetadataError("ACL mapping options only apply to the OpenAlex provider")
        with MetadataStore(cache_path, scope=scope, readonly=True) as store:
            observations = store.observations()
    counts, seen, retrieval_times = Counter(), set(), set()
    metadata_digest = hashlib.sha256()
    path = directory / "papers.incomplete.jsonl"
    with (
        path.open("w", encoding="utf-8", newline="\n") as papers,
        (directory / "metadata_provenance.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as provenance,
        (directory / "unresolved.jsonl").open("w", encoding="utf-8", newline="\n") as unresolved,
    ):
        for index, row in enumerate(_rows(preparation / "corpus_records.jsonl")):
            if index >= len(ids) or row.get("paper_id") != f"s2:{ids[index]}":
                raise MetadataError(
                    "Corpus order or membership differs from metadata request scope"
                )
            pid = ids[index]
            seen.add(pid)
            item = observations.get(pid)
            valid = item is not None and item["status"] == "found"
            count = item["citation_count"] if valid else None
            identity_key = "resolved_corpus_id" if provider == "s2ag" else "mapped_corpus_id"
            if valid and (type(count) is not int or count < 0 or item[identity_key] != pid):
                raise MetadataError("Cached global count or resolved identity is invalid")
            title = row.get("title")
            abstract = row.get("abstract")
            if (
                title is not None
                and not isinstance(title, str)
                or abstract is not None
                and not isinstance(abstract, str)
            ):
                raise MetadataError("Corpus text must be strings or explicit nulls")
            title_source = "litsearch_original"
            title_update = title_updates.get(row["paper_id"])
            if title_update is not None:
                source_acl_id = normalize_acl_id((row.get("externalids") or {}).get("acl"))
                if (
                    title != title_update["original_title"]
                    or (title or "").strip()
                    or source_acl_id != title_update["acl_id"]
                ):
                    raise MetadataError(
                        "ACL overlay does not match the original blank title/ACL ID"
                    )
                title = title_update["title"]
                title_source = "acl_exact_id"
                counts["acl_titles_filled"] += 1
            s2orc_update = s2orc_updates.get(row["paper_id"])
            if s2orc_update is not None:
                if (
                    title != s2orc_update["original_title"]
                    or (title or "").strip()
                    or row.get("document_source") != s2orc_update["document_source"]
                ):
                    raise MetadataError("S2ORC overlay does not match the original blank/locator")
                title = s2orc_update["title"]
                title_source = "s2orc_title_annotation"
                counts["s2orc_titles_filled"] += 1
            source_update = source_title_updates.get(row["paper_id"])
            if source_update:
                if (
                    (title or "").strip()
                    or row.get("title") != source_update["original_title"]
                    or row.get("externalids") != source_update["original_externalids"]
                ):
                    raise MetadataError("External title differs from original blank/identifiers")
                title = source_update["title"]
                title_source = "external_exact_source"
                counts["source_titles_filled"] += 1
            if not (title or "").strip():
                title = item["title"] if valid and item["title"] else title
                title_source = (
                    provider + "_fill_missing" if (title or "").strip() else "unavailable"
                )
            reasons = []
            if not valid:
                reasons.append(item["status"] if item is not None else "not_requested")
            if not (title or "").strip():
                reasons.append("title_unavailable")
            if reasons:
                counts["unresolved_papers"] += 1
                unresolved.write(
                    json_text({"paper_id": row["paper_id"], "reasons": reasons}) + "\n"
                )
            if title_source == provider + "_fill_missing":
                counts["titles_filled"] += 1
            elif title_source in {
                "acl_exact_id",
                "s2orc_title_annotation",
                "external_exact_source",
            }:
                counts["titles_filled"] += 1
            references = row.get("references")
            if not isinstance(references, list) or any(
                not isinstance(value, str) or not re.fullmatch(r"s2:\d+", value)
                for value in references
            ):
                raise MetadataError("Expected original namespaced LitSearch references")
            paper = {
                "paper_id": row["paper_id"],
                "title": title or "",
                "abstract": abstract or "",
                "references": references,
                "cited_by_count": count,
            }
            if row.get("year") is not None:
                paper["year"] = row["year"]
            papers.write(json_text(paper) + "\n")
            counts["papers"] += 1
            counts["citation_counts_filled"] += valid
            if valid and count == 0:
                counts["genuine_zero_citation_counts"] += 1
            detail = {
                "paper_id": row["paper_id"],
                "title_source": title_source,
                "citation_count_scope": (
                    (
                        "semantic_scholar_graph_global"
                        if provider == "s2ag"
                        else "openalex_graph_global_work"
                    )
                    if valid
                    else None
                ),
                "metadata_status": item["status"] if item is not None else "not_requested",
                "response_id": item.get("response_id") if item else None,
                "response_position": item.get("response_position") if item else None,
                "response_sha256": item.get("response_sha256") if item else None,
                "retrieved_at_utc": item.get("fetched_at") if item else None,
                "resolved_corpus_id": item.get("resolved_corpus_id") if item else None,
            }
            if provider == "openalex" and item:
                detail["openalex_crosswalk"] = {
                    key: item.get(key)
                    for key in (
                        "work_id",
                        "match_kind",
                        "match_value",
                        "mapped_corpus_id",
                        "dois",
                        "mag",
                        "mags",
                        "acl_ids",
                        "identity_conflicts",
                        "shared_work_evidence",
                        "next_lookup",
                        "arxivs",
                        "location_match",
                        "location_evidence",
                        "location_identity_conflicts",
                        "work_response_cache",
                        "additional_identifier_evidence",
                        "derived_identifier_evidence",
                    )
                }
            if title_source == "external_exact_source":
                detail["external_title_evidence"] = source_title_updates[row["paper_id"]][
                    "evidence"
                ]
            if title_update is not None:
                detail["acl_title_source"] = {
                    key: title_update[key]
                    for key in (
                        "acl_id",
                        "source_url",
                        "source_revision",
                        "source_archive_sha256",
                        "source_path",
                        "source_element",
                    )
                }
            if s2orc_update is not None:
                detail["s2orc_title_source"] = {
                    "source_revision": s2orc_report["source_revision"],
                    "overlay_sha256": s2orc_report["title_updates_sha256"],
                    "document_source": s2orc_update["document_source"],
                    "raw_title_spans": s2orc_update["raw_title_spans"],
                }
            provenance_line = json_text(detail) + "\n"
            provenance.write(provenance_line)
            metadata_digest.update(provenance_line.encode("utf-8"))
            if item and item.get("fetched_at"):
                retrieval_times.add(item["fetched_at"])
    if len(seen) != len(ids):
        raise MetadataError("Corpus file is incomplete; official membership cannot be reduced")
    if counts["source_titles_filled"] != len(source_title_updates):
        raise MetadataError("External title overlay contains unconsumed corpus IDs")
    if counts["acl_titles_filled"] != len(title_updates):
        raise MetadataError("ACL overlay contains out-of-corpus IDs")
    if counts["s2orc_titles_filled"] != len(s2orc_updates):
        raise MetadataError("S2ORC overlay contains out-of-corpus IDs")
    complete = not counts["unresolved_papers"]
    if complete:
        path = path.rename(directory / "papers.jsonl")
    report = {
        "schema_version": "1.0",
        "operation": "merge",
        "directory": str(directory),
        "preparation_dir": str(preparation),
        "cache_path": str(Path(cache_path).resolve()),
        "scope": scope,
        "finished_at_utc": utc_now(),
        "metadata_complete": complete,
        "metadata_revision": metadata_digest.hexdigest(),
        "ready_for_bench": False,
        "counts": dict(counts),
        "papers_file": path.name,
        "provider": provider,
        "count_enrichment": count_enrichment,
        "locations_cache_path": str(Path(locations_cache_path).resolve())
        if locations_cache_path
        else None,
        "source_title_overlay": None
        if source_overlay_report is None
        else {
            "directory": str(Path(source_overlays_dir).resolve()),
            "sha256": source_overlay_report["title_updates.jsonl_sha256"],
        },
        "source_url": source_url,
        "source_license_url": license_url,
        "retrieval_window_utc": {
            "first": min(retrieval_times) if retrieval_times else None,
            "last": max(retrieval_times) if retrieval_times else None,
        },
        "title_policy": (
            "preserve nonempty official text; "
            "fill residual titles from explicit ACL then same-CorpusID S2ORC overlays; "
            "then exact external source overlays; use provider observations last"
        ),
        "acl_title_overlay": None
        if overlay_report is None
        else {
            "directory": str(Path(acl_titles_dir).resolve()),
            "source_revision": overlay_report["source_revision"],
            "title_updates_sha256": overlay_report["title_updates_sha256"],
        },
        "s2orc_title_overlay": None
        if s2orc_report is None
        else {
            "directory": str(Path(s2orc_titles_dir).resolve()),
            "title_updates_sha256": s2orc_report["title_updates_sha256"],
            "source_revision": s2orc_report["source_revision"],
        },
        "reference_policy": (
            "preserve the observed LitSearch outgoing lists; not a complete global graph"
        ),
        "evaluation_inputs": {
            name: str(preparation / name)
            for name in ["queries.jsonl", "judgments.jsonl", "query_origins.jsonl"]
        },
        "readiness_blockers": ([] if complete else ["unresolved_metadata"])
        + ["encoder_and_vectors_not_prepared", "dev_test_split_not_frozen"]
        + (
            ["dataset_license_not_declared_in_card"]
            if not source.get("dataset_license_in_card")
            else []
        ),
        "note": (
            "No vectors or manifest created; "
            "this operation neither reads labels nor modifies source inputs."
        ),
    }
    _write_json(directory / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    for operation in ("fetch", "merge"):
        subparser = subparsers.add_parser(operation)
        subparser.add_argument("--preparation-dir", required=True, type=Path)
        subparser.add_argument("--cache-path", required=True, type=Path)
        subparser.add_argument("--output-root", type=Path)
        if operation == "fetch":
            subparser.add_argument("--batch-size", type=int, default=500)
            subparser.add_argument("--max-batches", type=int, default=1)
            subparser.add_argument("--interval", type=float, default=1.1)
            subparser.add_argument("--timeout", type=float, default=30.0)
        else:
            subparser.add_argument("--acl-titles-dir", type=Path)
            subparser.add_argument("--provider", choices=("s2ag", "openalex"), default="s2ag")
            subparser.add_argument("--acl-source-dir", type=Path)
            subparser.add_argument("--include-acl-url", action="store_true")
            subparser.add_argument("--s2orc-titles-dir", type=Path)
            subparser.add_argument("--locations-cache-path", type=Path)
            subparser.add_argument("--source-overlays-dir", type=Path)
            subparser.add_argument("--count-enrichment-cache-path", type=Path)
            subparser.add_argument("--dblp-cache-path", type=Path)
            subparser.add_argument("--count-baseline-dir", type=Path)
    args = vars(parser.parse_args(argv))
    operation = args.pop("operation")
    if args["output_root"] is None:
        args.pop("output_root")
    try:
        if operation == "fetch":

            def progress(batch, statuses):
                print(json_text({"batch": batch, "observation_statuses": statuses}), flush=True)

            result = fetch_metadata(
                **args, api_key=os.environ.get("SEMANTIC_SCHOLAR_API_KEY"), progress=progress
            )
            success = result["status"] == "complete"
        else:
            result = merge_metadata(**args)
            success = result["metadata_complete"]
    except (MetadataError, OSError, ValueError, sqlite3.Error) as exc:
        print(
            f"LitSearch metadata {operation} failed: {type(exc).__name__}: {exc}", file=sys.stderr
        )
        return 2
    print(json_text(result))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
