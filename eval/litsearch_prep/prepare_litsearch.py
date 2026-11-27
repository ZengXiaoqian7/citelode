"""Inspect local LitSearch shards and stage label-separated inputs, without models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.backends.bench_data import normalized_document

SOURCE_URL = "https://huggingface.co/datasets/princeton-nlp/LitSearch"
CONFIG_COLUMNS = {
    "query": {"query_set", "query", "specificity", "quality", "corpusids"},
    "corpus_clean": {"corpusid", "title", "abstract", "citations", "full_paper"},
    "corpus_s2orc": {"corpusid", "externalids", "content", "year"},
}
QUERY_TYPES = {
    "inline_acl": "inline",
    "inline_nonacl": "inline",
    "manual_acl": "author",
    "manual_iclr": "author",
}


class PreparationError(ValueError):
    """Raw inputs cannot be interpreted under the declared local snapshot."""


def _parquet():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise PreparationError("Install pyarrow or datasets in the active environment") from exc
    return pq


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _corpusid(value):
    if type(value) is not int or value < 0:
        raise PreparationError("Corpus IDs must be nonnegative integers")
    return value


def _ids(values):
    if not isinstance(values, list):
        raise PreparationError("Expected an explicit list of corpus IDs")
    return [_corpusid(value) for value in values]


def _year(value):
    if value is None:
        return None
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value != int(value)
        or not 1 <= value <= 9999
    ):
        raise PreparationError("Invalid S2ORC publication year")
    return int(value)


def _rows(raw_dir, paths, columns=None, batch_size=1024):
    for path in paths:
        offset = 0
        with _parquet().ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(columns=columns, batch_size=batch_size):
                for row in batch.to_pylist():
                    yield path.relative_to(raw_dir).as_posix(), offset, row
                    offset += 1


def _inventory(raw_dir, revision, hash_files_per_config, sample_seed):
    tree_path = raw_dir / ".cache/huggingface/trees" / f"{revision}.json"
    tree = json.loads(tree_path.read_text(encoding="utf-8")) if tree_path.is_file() else {}
    declared_files = tree.get("files", {})
    groups, inventory, errors = {}, [], []
    for config, required in CONFIG_COLUMNS.items():
        paths = sorted((raw_dir / config).glob("*.parquet"))
        if not paths:
            raise PreparationError(f"No local Parquet files for {config}")
        # File-name sampling has no need to read or hash other shards.
        sampled = set(
            random.Random(f"{sample_seed}:{config}").sample(
                paths, min(hash_files_per_config, len(paths))
            )
        )
        groups[config] = paths
        expected_paths = {
            name
            for name in declared_files
            if name.startswith(config + "/") and name.endswith(".parquet")
        }
        actual_paths = {path.relative_to(raw_dir).as_posix() for path in paths}
        if expected_paths and actual_paths != expected_paths:
            errors.append(f"{config}: downloaded shard list differs from cached Hub tree")
        for path in paths:
            if not path.resolve().is_relative_to(raw_dir):
                raise PreparationError("Raw shard points outside the snapshot directory")
            relative = path.relative_to(raw_dir).as_posix()
            info = path.stat()
            declared = declared_files.get(relative, {})
            metadata_path = raw_dir / ".cache/huggingface/download" / (relative + ".metadata")
            metadata = (
                metadata_path.read_text(encoding="utf-8").splitlines()
                if metadata_path.is_file()
                else []
            )
            download_revision = metadata[0] if metadata else None
            if download_revision is not None and download_revision != revision:
                errors.append(f"{relative}: download metadata revision differs")
            with _parquet().ParquetFile(path) as parquet:
                fields = set(parquet.schema_arrow.names)
                if not required <= fields:
                    raise PreparationError(
                        f"{relative}: required fields missing: {sorted(required - fields)}"
                    )
                rows = parquet.metadata.num_rows
                schema = {field.name: str(field.type) for field in parquet.schema_arrow}
            declared_hash = declared.get("lfs_sha256")
            declared_size = declared.get("size")
            if declared_size is not None and info.st_size != declared_size:
                errors.append(f"{relative}: size differs from cached Hub tree")
            local_hash = _sha256(path) if path in sampled else None
            if local_hash is not None and declared_hash is not None and local_hash != declared_hash:
                errors.append(f"{relative}: sampled SHA256 differs from cached Hub tree")
            inventory.append(
                {
                    "path": relative,
                    "bytes": info.st_size,
                    "mtime_ns": info.st_mtime_ns,
                    "rows": rows,
                    "schema": schema,
                    "download_revision": download_revision,
                    "declared_sha256": declared_hash,
                    "declared_checksum_source": "local_huggingface_tree_cache"
                    if declared_hash
                    else None,
                    "locally_computed_sha256": local_hash,
                    "hash_status": "not_sampled"
                    if local_hash is None
                    else (
                        "matched_cached_declaration"
                        if declared_hash == local_hash
                        else ("mismatch" if declared_hash else "sampled_without_expected_hash")
                    ),
                }
            )
    return groups, inventory, errors


def _metadata(raw_dir, paths, errors):
    records, licenses, statuses, external_ids = {}, Counter(), Counter(), Counter()
    count = 0
    columns = ["corpusid", "externalids", "year", "content.source.oainfo"]
    for source, row_index, row in _rows(raw_dir, paths, columns):
        count += 1
        pid = _corpusid(row["corpusid"])
        if pid in records:
            errors.append(f"Duplicate S2ORC corpusid: {pid}")
            continue
        ids = row.get("externalids") or {}
        if not isinstance(ids, dict) or any(
            v is not None and not isinstance(v, str) for v in ids.values()
        ):
            raise PreparationError("Invalid S2ORC external IDs")
        oa = ((row.get("content") or {}).get("source") or {}).get("oainfo") or {}
        licenses[oa.get("license") or "<missing>"] += 1
        statuses[oa.get("status") or "<missing>"] += 1
        external_ids.update(key for key, value in ids.items() if value)
        records[pid] = {
            "externalids": ids,
            "year": _year(row.get("year")),
            "document_source": {"path": source, "row_index": row_index},
        }
    return records, {
        "rows": count,
        "unique_ids": len(records),
        "document_license_values": dict(sorted(licenses.items())),
        "open_access_status_values": dict(sorted(statuses.items())),
        "external_id_coverage": dict(sorted(external_ids.items())),
    }


def _corpus(raw_dir, paths, metadata, directory, errors):
    seen, blank_titles, references = set(), set(), set()
    stats = Counter()
    with (
        (directory / "corpus_records.jsonl").open("w", encoding="utf-8", newline="\n") as corpus,
        (directory / "metadata_requests.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as requests,
    ):
        for source, row_index, row in _rows(
            raw_dir, paths, ["corpusid", "title", "abstract", "citations"]
        ):
            pid = _corpusid(row["corpusid"])
            stats["rows"] += 1
            if pid in seen:
                errors.append(f"Duplicate clean corpusid: {pid}")
            seen.add(pid)
            for field in ("title", "abstract"):
                if row[field] is not None and not isinstance(row[field], str):
                    raise PreparationError(f"Invalid clean corpus {field}")
            title, abstract = row["title"], row["abstract"]
            missing_title = not bool((title or "").strip())
            missing_abstract = not bool((abstract or "").strip())
            if missing_title:
                blank_titles.add(pid)
            stats["blank_titles"] += missing_title
            stats["blank_abstracts"] += missing_abstract
            stats["blank_title_and_abstract"] += missing_title and missing_abstract
            cites = sorted(set(_ids(row["citations"])))
            references.update(cites)
            stats["outgoing_edges"] += len(cites)
            extra = metadata.get(pid, {})
            # This is an intermediate record, deliberately not a PaperNode bundle.
            corpus.write(
                _json(
                    {
                        "paper_id": f"s2:{pid}",
                        "title": title,
                        "abstract": abstract,
                        "references": [f"s2:{value}" for value in cites],
                        "cited_by_count": None,
                        **extra,
                        "clean_source": {"path": source, "row_index": row_index},
                    }
                )
                + "\n"
            )
            requests.write(
                _json(
                    {
                        "paper_id": f"s2:{pid}",
                        "corpusid": pid,
                        "externalids": extra.get("externalids", {}),
                        "needed_fields": ["cited_by_count"] + (["title"] if missing_title else []),
                    }
                )
                + "\n"
            )
    missing = seen - metadata.keys()
    extra = metadata.keys() - seen
    if missing or extra:
        errors.append(f"Clean/S2ORC IDs differ: {len(missing)} missing, {len(extra)} extra")
    return (
        seen,
        blank_titles,
        {
            **stats,
            "unique_ids": len(seen),
            "s2orc_ids_missing": len(missing),
            "s2orc_ids_extra": len(extra),
            "unique_reference_ids": len(references),
            "external_reference_ids": len(references - seen),
            "global_citation_counts_available": 0,
            "reference_scope": "observed_dataset_references_not_certified_global_complete",
        },
    )


def _queries(raw_dir, paths, revision, corpus_ids, blank_titles, directory, errors):
    stats, sets, qualities, specificities = Counter(), Counter(), Counter(), Counter()
    texts, gold_ids = set(), set()
    with (
        (directory / "queries.jsonl").open("w", encoding="utf-8", newline="\n") as queries,
        (directory / "judgments.jsonl").open("w", encoding="utf-8", newline="\n") as judgments,
        (directory / "query_origins.jsonl").open("w", encoding="utf-8", newline="\n") as origins,
    ):
        for source, row_index, row in _rows(raw_dir, paths):
            text, query_set = row["query"], row["query_set"]
            if not isinstance(text, str) or not text.strip() or query_set not in QUERY_TYPES:
                raise PreparationError("Empty query or unsupported LitSearch query_set")
            if type(row["specificity"]) is not int or type(row["quality"]) is not int:
                raise PreparationError("Invalid query quality/specificity annotations")
            # Preserve row order and official positives; no quality filtering or split selection.
            query_id = f"litsearch-{stats['rows']:04d}"
            relevant = sorted(set(_ids(row["corpusids"])))
            stats["rows"] += 1
            stats["duplicate_query_texts"] += text in texts
            stats["empty_positive_lists"] += not relevant
            stats["surrounding_whitespace_normalized"] += text != text.strip()
            texts.add(text)
            gold_ids.update(relevant)
            sets[query_set] += 1
            qualities[row["quality"]] += 1
            specificities[row["specificity"]] += 1
            queries.write(
                _json(
                    {
                        "query_id": query_id,
                        "query": text.strip(),
                        "search_queries": [text.strip()],
                        "conditions": [text.strip()],
                        "query_type": QUERY_TYPES[query_set],
                    }
                )
                + "\n"
            )
            judgments.write(
                _json(
                    {
                        "query_id": query_id,
                        "relevant_ids": [f"s2:{pid}" for pid in relevant],
                        "label_source": {
                            "kind": "official_unspecified",
                            "reference": SOURCE_URL + "/tree/" + revision + "/query",
                            "revision": revision,
                            "binarization": (
                                "official corpusids are positive; unlisted papers remain unjudged"
                            ),
                        },
                    }
                )
                + "\n"
            )
            origins.write(
                _json(
                    {
                        "query_id": query_id,
                        "query_set": query_set,
                        "specificity": row["specificity"],
                        "quality": row["quality"],
                        "source_path": source,
                        "source_row_index": row_index,
                    }
                )
                + "\n"
            )
    missing = gold_ids - corpus_ids
    if missing:
        errors.append(f"Official relevant IDs missing from corpus: {sorted(missing)}")
    return {
        **stats,
        "sets": dict(sets),
        "quality": dict(sorted(qualities.items())),
        "specificity": dict(sorted(specificities.items())),
        "unique_relevant_ids": len(gold_ids),
        "missing_relevant_ids": sorted(missing),
        "relevant_ids_with_blank_titles": sorted(gold_ids & blank_titles),
        "split": "unassigned_full_pool",
    }


def _body_samples(raw_dir, paths, sample_size, sample_seed):
    if not sample_size:
        return []
    path = random.Random(f"{sample_seed}:body").choice(paths)
    results = []
    with _parquet().ParquetFile(path) as parquet:
        rows = next(parquet.iter_batches(batch_size=sample_size), None)
        for index, row in enumerate(rows.to_pylist() if rows is not None else []):
            pid = f"s2:{_corpusid(row['corpusid'])}"
            item = {
                "paper_id": pid,
                "source_path": path.relative_to(raw_dir).as_posix(),
                "source_row_index": index,
            }
            try:
                document = normalized_document(pid, {"paper_id": pid, "s2orc": row})
                text = document["normalized_text"]
                item.update(
                    {
                        "normalized_characters": len(text),
                        "passages": len(document["passages"]),
                        "offsets_valid": all(
                            text[p["char_offset"] : p["char_offset"] + len(p["text"])] == p["text"]
                            for p in document["passages"]
                        ),
                        "error": None,
                    }
                )
            except (ValueError, TypeError, KeyError) as exc:
                item.update({"offsets_valid": False, "error": f"{type(exc).__name__}: {exc}"})
            results.append(item)
    return results


def prepare_litsearch(
    raw_dir,
    *,
    revision,
    output_root="data/staging/litsearch",
    hash_files_per_config=1,
    body_sample_size=3,
    sample_seed=42,
):
    """Return an audit/staging report; readiness is distinct from input integrity."""
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        raise PreparationError("Specify a pinned full dataset revision")
    if type(hash_files_per_config) is not int or hash_files_per_config < 0:
        raise PreparationError("hash_files_per_config must be nonnegative")
    if type(body_sample_size) is not int or not 0 <= body_sample_size <= 100:
        raise PreparationError("body_sample_size must be between zero and 100")
    raw_dir, output_root = Path(raw_dir).resolve(), Path(output_root).resolve()
    if output_root.is_relative_to(raw_dir):
        raise PreparationError("Staging output must be outside the raw snapshot")
    groups, inventory, errors = _inventory(raw_dir, revision, hash_files_per_config, sample_seed)
    now = datetime.now(timezone.utc)
    directory = output_root / revision / f"prep_{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
    directory.mkdir(parents=True, exist_ok=False)
    metadata, s2orc_stats = _metadata(raw_dir, groups["corpus_s2orc"], errors)
    corpus_ids, blank_titles, corpus_stats = _corpus(
        raw_dir, groups["corpus_clean"], metadata, directory, errors
    )
    query_stats = _queries(
        raw_dir, groups["query"], revision, corpus_ids, blank_titles, directory, errors
    )
    samples = _body_samples(raw_dir, groups["corpus_s2orc"], body_sample_size, sample_seed)
    readme_path = raw_dir / "README.md"
    card = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
    frontmatter = (
        card.split("---", 2)[1] if card.startswith("---") and card.count("---") >= 2 else ""
    )
    license_match = re.search(r"^license:\s*(\S.*?)\s*$", frontmatter, re.MULTILINE)
    license_value = license_match[1] if license_match else None
    for item in inventory:
        stat = (raw_dir / item["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (item["bytes"], item["mtime_ns"]):
            errors.append(f"{item['path']}: input changed during preparation")
    blockers = [
        "global_citation_counts_missing",
        "encoder_and_vectors_not_prepared",
        "dev_test_split_not_frozen",
    ]
    if blank_titles:
        blockers.append("blank_titles_rejected_by_current_bench_loader")
    if not license_value:
        blockers.append("dataset_license_not_declared_in_card")
    if any(item["error"] is not None or not item["offsets_valid"] for item in samples):
        blockers.append("sampled_body_normalization_failed")
    if errors:
        blockers.append("input_integrity_errors")
    report = {
        "schema_version": "1.0",
        "dataset": "litsearch",
        "revision": revision,
        "source_url": SOURCE_URL,
        "raw_dir": str(raw_dir),
        "directory": str(directory),
        "prepared_at_utc": now.isoformat(),
        "input_integrity_ok": not errors,
        "integrity_errors": errors,
        "ready_for_bench": False,
        "readiness_blockers": blockers,
        "verification": {
            "hash_policy": "stratified_file_sample",
            "sample_seed": sample_seed,
            "hash_files_per_config": hash_files_per_config,
            "files_hashed": sum(item["locally_computed_sha256"] is not None for item in inventory),
            "parquet_file_count": len(inventory),
            "note": (
                "Cached checksums are declarations; unsampled files were not locally rehashed. "
                "IDs and references use projected columns across all rows."
            ),
        },
        "inventory": inventory,
        "corpus": corpus_stats,
        "s2orc": s2orc_stats,
        "queries": query_stats,
        "dataset_license_in_card": license_value,
        "license_note": (
            "Per-document OA metadata does not establish a dataset-wide license "
            "or redistribution permission."
        ),
        "body_sample_policy": (
            "first N records in one seeded S2ORC shard; not a corpus-wide text validation"
        ),
        "body_samples": samples,
        "outputs": {
            path.name: {"bytes": path.stat().st_size} for path in sorted(directory.glob("*.jsonl"))
        },
        "output_scope": (
            "Intermediate records and unassigned query/label pool only; "
            "no processed manifest, copied full texts, vectors, or model execution."
        ),
    }
    _write_json(directory / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data/staging/litsearch"))
    parser.add_argument("--hash-files-per-config", type=int, default=1)
    parser.add_argument("--body-sample-size", type=int, default=3)
    parser.add_argument("--sample-seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        report = prepare_litsearch(**vars(args))
    except (PreparationError, OSError, ValueError) as exc:
        print(f"LitSearch preparation failed: {exc}", file=sys.stderr)
        return 2
    print(
        _json(
            {
                key: report[key]
                for key in (
                    "directory",
                    "input_integrity_ok",
                    "ready_for_bench",
                    "readiness_blockers",
                )
            }
        )
    )
    return 0 if report["input_integrity_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
