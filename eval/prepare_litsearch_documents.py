"""Check or export local S2ORC bodies without models, network, or label inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import uuid
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

from eval.acl_metadata import normalize_acl_id
from eval.enrich_litsearch import preparation_scope
from eval.match_acl_titles import load_title_overlay
from eval.prepare_litsearch import PreparationError, _parquet, _rows
from src.backends.bench_data import BenchDataError, _spans, clean_text, normalized_document

ANNOTATIONS = ("title", "abstract", "bibentry", "sectionheader", "paragraph")


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _write_report(directory, report):
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _snapshot(source):
    """Bind to the existing inventory; do not rehash multi-GB input files."""
    raw = Path(source["raw_dir"]).resolve()
    inventory = {}
    for item in source["inventory"]:
        name = item["path"]
        if not name.startswith("corpus_s2orc/"):
            continue
        path = (raw / name).resolve()
        if (
            not path.is_relative_to(raw)
            or not re.fullmatch(r"corpus_s2orc/[^/]+\.parquet", name)
            or name in inventory
        ):
            raise PreparationError("Invalid or duplicate S2ORC inventory path")
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (item["bytes"], item["mtime_ns"]):
            raise PreparationError(f"S2ORC input changed since preparation: {name}")
        with _parquet().ParquetFile(path) as parquet:
            if parquet.metadata.num_rows != item["rows"]:
                raise PreparationError(f"S2ORC row count changed: {name}")
        inventory[name] = item
    actual = {p.relative_to(raw).as_posix() for p in (raw / "corpus_s2orc").glob("*.parquet")}
    if not inventory or actual != set(inventory):
        raise PreparationError("S2ORC shard list differs from the preparation")
    return raw, inventory


def _members(preparation, ids, inventory, updates):
    locators, seen, blanks = {}, set(), {}
    with (preparation / "corpus_records.jsonl").open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if index >= len(ids) or row.get("paper_id") != f"s2:{ids[index]}":
                raise PreparationError("Corpus order differs from the complete preparation")
            pid = row["paper_id"]
            title = row.get("title")
            if title is not None and not isinstance(title, str):
                raise PreparationError("Invalid original title")
            if not (title or "").strip():
                blanks[pid] = row.get("externalids") or {}
            if pid in updates:
                update = updates[pid]
                if (
                    title != update["original_title"]
                    or (title or "").strip()
                    or normalize_acl_id((row.get("externalids") or {}).get("acl"))
                    != update["acl_id"]
                ):
                    raise PreparationError("ACL title overlay differs from original blank/ACL ID")
            locator = row.get("document_source")
            if not isinstance(locator, dict) or set(locator) != {"path", "row_index"}:
                raise PreparationError("Missing or invalid document source locator")
            name, offset = locator["path"], locator["row_index"]
            if (
                not isinstance(name, str)
                or name not in inventory
                or type(offset) is not int
                or not 0 <= offset < inventory[name]["rows"]
            ):
                raise PreparationError("Document locator points outside the frozen S2ORC snapshot")
            key = (name, offset)
            if key in locators or pid in seen:
                raise PreparationError("Duplicate document locator or paper ID")
            locators[key] = pid
            seen.add(pid)
    if len(seen) != len(ids) or len(seen) != sum(x["rows"] for x in inventory.values()):
        raise PreparationError("Document scope differs from full-corpus membership")
    if not set(updates) <= seen:
        raise PreparationError("Title overlay contains out-of-corpus IDs")
    return locators, {pid: ids for pid, ids in blanks.items() if pid not in updates}


def _document(pid, source):
    """Project only raw fields used by the backend; normalization stays there."""
    content = source.get("content")
    if not isinstance(content, dict):
        raise PreparationError(f"Missing S2ORC content object: {pid}")
    annotations = content.get("annotations", {})
    return {
        "paper_id": pid,
        "s2orc": {
            "content": {
                "text": content.get("text"),
                "annotations": (
                    {name: annotations[name] for name in ANNOTATIONS if name in annotations}
                    if isinstance(annotations, dict)
                    else annotations
                ),
            }
        },
    }


def _title_review(pid, record, externalids, name, offset):
    content = record.get("content") or {}
    candidates, error = [], None
    try:
        text = content.get("text") or ""
        for span in _spans(content.get("annotations") or {}, "title", text):
            title = clean_text(text[span["start"] : span["end"]])
            if title and title not in candidates:
                candidates.append(title)
    except (BenchDataError, AttributeError, TypeError) as exc:
        error = str(exc)
    # These are review evidence, not an automatically applied title overlay.
    return {
        "paper_id": pid,
        "externalids": externalids,
        "document_source": {"path": name, "row_index": offset},
        "raw_title_candidates": candidates,
        "title_annotation_error": error,
        "applied": False,
    }


def prepare_documents(
    preparation_dir,
    *,
    operation="check",
    output_root="data/staging/litsearch_documents",
    acl_titles_dir=None,
    progress=None,
):
    """Stream the full corpus once; check writes only reports, export adds one JSONL."""
    if operation not in {"check", "export"}:
        raise PreparationError("Operation must be check or export")
    preparation, source, ids, scope = preparation_scope(preparation_dir)
    raw, inventory = _snapshot(source)
    overlay, updates = (
        (None, {}) if acl_titles_dir is None else load_title_overlay(acl_titles_dir, scope)
    )
    locators, blank_titles = _members(preparation, ids, inventory, updates)
    output_root = Path(output_root).resolve()
    if output_root.is_relative_to(raw) or output_root.is_relative_to(preparation):
        raise PreparationError("Output must be outside raw data and the existing preparation")
    if acl_titles_dir is not None and output_root.is_relative_to(Path(acl_titles_dir).resolve()):
        raise PreparationError("Output must be outside the existing title overlay")
    now = datetime.now(timezone.utc)
    directory = (
        output_root
        / source["revision"]
        / f"{operation}_{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
    ).resolve()
    protected = [raw, preparation]
    if acl_titles_dir is not None:
        protected.append(Path(acl_titles_dir).resolve())
    if any(directory.is_relative_to(path) for path in protected):
        raise PreparationError("Output must be outside raw data and existing preparations/overlays")
    directory.mkdir(parents=True, exist_ok=False)
    counts, errors, per_shard = Counter(), Counter(), {}
    seen = set()
    digest, order_digest = hashlib.sha256(), hashlib.sha256()
    path = directory / "documents.incomplete.jsonl"
    document_bytes = 0
    with ExitStack() as stack:
        issues = stack.enter_context((directory / "body_issues.jsonl").open("w", encoding="utf-8"))
        review = stack.enter_context((directory / "title_review.jsonl").open("w", encoding="utf-8"))
        documents = stack.enter_context(path.open("wb")) if operation == "export" else None
        for name in sorted(inventory):
            shard = Counter()
            for relative, offset, record in _rows(
                raw,
                [raw / name],
                columns=["corpusid", "content.text"]
                + [f"content.annotations.{x}" for x in ANNOTATIONS],
                batch_size=32,
            ):
                corpusid = record.get("corpusid")
                pid = f"s2:{corpusid}"
                if (
                    type(corpusid) is not int
                    or corpusid < 0
                    or locators.get((relative, offset)) != pid
                    or pid in seen
                ):
                    raise PreparationError(f"Document ID/locator mismatch: {relative}:{offset}")
                seen.add(pid)
                order_digest.update(f"{corpusid}\n".encode("ascii"))
                counts["records"] += 1
                shard["records"] += 1
                if pid in blank_titles:
                    item = _title_review(pid, record, blank_titles[pid], relative, offset)
                    review.write(_json(item) + "\n")
                    counts["title_review_records"] += 1
                    counts["title_review_with_candidates"] += bool(item["raw_title_candidates"])
                try:
                    row = _document(pid, record)
                    normalized = normalized_document(pid, row)
                    text, passages = normalized["normalized_text"], normalized["passages"]
                    if any(
                        text[p["char_offset"] : p["char_offset"] + len(p["text"])] != p["text"]
                        or p["paper_id"] != pid
                        for p in passages
                    ):
                        raise BenchDataError("Normalized Unicode offsets do not match passage text")
                    status = "fulltext" if passages else "empty_body"
                    counts["passages"] += len(passages)
                    counts["normalized_characters"] += len(text)
                except (BenchDataError, PreparationError) as exc:
                    status = "normalization_error"
                    errors[str(exc)] += 1
                    issues.write(
                        _json(
                            {
                                "paper_id": pid,
                                "source": {"path": relative, "row_index": offset},
                                "error": str(exc),
                            }
                        )
                        + "\n"
                    )
                    # Preserve the malformed source as evidence; never silently drop it.
                    row = {"paper_id": pid, "s2orc": {"content": record.get("content")}}
                counts[status] += 1
                shard[status] += 1
                if documents is not None:
                    line = (_json(row) + "\n").encode("utf-8")
                    documents.write(line)
                    digest.update(line)
                    document_bytes += len(line)
                if progress is not None and counts["records"] % 1024 == 0:
                    issues.flush()
                    review.flush()
                    progress(counts["records"], len(ids))
            per_shard[name] = dict(shard)
    if len(seen) != len(ids):
        raise PreparationError("S2ORC records do not cover the complete preparation")
    _snapshot(source)  # Cheap size/mtime guards also detect changes during the stream.
    complete = not counts["normalization_error"]
    if operation == "export" and complete:
        path = path.rename(directory / "documents.jsonl")
    blockers = [
        "merged_global_metadata_not_validated",
        "encoder_and_vectors_not_prepared",
        "dev_test_split_not_frozen",
    ]
    if blank_titles:
        blockers.append("blank_titles_after_optional_acl_overlay")
    if not source.get("dataset_license_in_card"):
        blockers.append("dataset_license_not_declared_in_card")
    if not complete:
        blockers.append("body_normalization_errors")
    if operation == "check":
        blockers.append("documents_not_exported")
    report = {
        "schema_version": "1.0",
        "dataset": "litsearch",
        "operation": operation,
        "directory": str(directory),
        "preparation_dir": str(preparation),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": scope,
        "input_integrity_ok": True,
        "body_validation_complete": True,
        "bodies_valid": complete,
        "ready_for_bench": False,
        "counts": {
            name: counts[name]
            for name in (
                "records",
                "fulltext",
                "empty_body",
                "normalization_error",
                "passages",
                "normalized_characters",
            )
        },
        "normalization_errors": dict(errors),
        "per_shard": per_shard,
        "source_inventory": list(inventory.values()),
        "verification": {
            "raw_files_rehashed": 0,
            "policy": "reuse_preparation_checksums_and_size_mtime_guards",
            "body_coverage": "all_records_all_normalized_passage_offsets",
        },
        "ordered_document_ids_sha256": order_digest.hexdigest(),
        "documents": None
        if operation == "check"
        else {
            "path": path.name,
            "bytes": document_bytes,
            "sha256": digest.hexdigest(),
            "hash_policy": "streamed_once_while_writing",
            "complete": complete,
        },
        "blank_titles_after_optional_overlay": len(blank_titles),
        "title_review": {
            "path": "title_review.jsonl",
            "records": counts["title_review_records"],
            "with_raw_title_candidates": counts["title_review_with_candidates"],
            "automatically_applied": 0,
        },
        "acl_title_overlay": None
        if overlay is None
        else {
            "directory": str(Path(acl_titles_dir).resolve()),
            "title_updates_sha256": overlay["title_updates_sha256"],
            "source_revision": overlay["source_revision"],
        },
        "readiness_blockers": blockers,
        "note": (
            "Empty bodies retain backend abstract fallback. Parse errors stay errors. "
            "No labels, models, counts, vectors, or processed manifest are consumed/generated. "
            "Documents follow source shard order and are bound by paper_id; "
            "vector order must separately follow final papers.jsonl."
        ),
    }
    _write_report(directory, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("check", "export"))
    parser.add_argument("--preparation-dir", required=True, type=Path)
    parser.add_argument("--acl-titles-dir", type=Path)
    parser.add_argument("--output-root", default="data/staging/litsearch_documents", type=Path)
    args = vars(parser.parse_args(argv))
    try:

        def progress(done, total):
            print(f"bodies {done}/{total}", file=sys.stderr, flush=True)

        report = prepare_documents(**args, progress=progress)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Document preparation failed: {exc}", file=sys.stderr)
        return 2
    print(
        _json(
            {
                name: report[name]
                for name in (
                    "directory",
                    "operation",
                    "counts",
                    "bodies_valid",
                    "readiness_blockers",
                )
            }
        )
    )
    return 0 if report["bodies_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
