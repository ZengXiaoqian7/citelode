"""Match missing LitSearch titles by exact ACL IDs and emit a small overlay."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from eval.litsearch_prep.acl_metadata import (
    LICENSE_POLICY,
    REPOSITORY,
    ACLMetadataError,
    fetch_acl_snapshot,
    index_acl_targets,
    load_acl_snapshot,
    normalize_acl_id,
)


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ACLMetadataError("Expected a corpus JSONL object")
                yield row


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _scope_and_targets(preparation):
    report = json.loads((preparation / "report.json").read_text(encoding="utf-8"))
    if (
        report.get("dataset") != "litsearch"
        or report.get("input_integrity_ok") is not True
        or not re.fullmatch(r"[0-9a-f]{40,64}", report.get("revision", ""))
    ):
        raise ACLMetadataError("Use an integrity-checked, pinned LitSearch preparation")
    targets, ids, digest = {}, set(), hashlib.sha256()
    for row in _rows(preparation / "corpus_records.jsonl"):
        pid = row.get("paper_id")
        if not isinstance(pid, str) or not re.fullmatch(r"s2:\d+", pid) or pid in ids:
            raise ACLMetadataError("Invalid or duplicate corpus paper_id")
        ids.add(pid)
        digest.update((pid[3:] + "\n").encode("ascii"))
        title = row.get("title")
        if "title" not in row or title is not None and not isinstance(title, str):
            raise ACLMetadataError("Original title must be a string or explicit null")
        if not (title or "").strip():
            external = row.get("externalids") or {}
            if not isinstance(external, dict):
                raise ACLMetadataError("External identifiers must be an object")
            aid = external.get("acl")
            reason = "missing_acl_id"
            normalized = None
            if aid:
                try:
                    normalized = normalize_acl_id(aid)
                    reason = None
                except ACLMetadataError:
                    reason = "invalid_acl_id"
            targets[pid] = {
                "original_title": title,
                "acl_id": normalized,
                "raw_acl_id": aid,
                "doi": external.get("doi"),
                "reason": reason,
            }
    if len(ids) != report["corpus"]["rows"]:
        raise ACLMetadataError("Corpus membership differs from preparation report")
    scope = {
        "dataset_revision": report["revision"],
        "paper_count": len(ids),
        "ordered_corpus_ids_sha256": digest.hexdigest(),
    }
    return report, scope, targets


def _doi(value):
    if not value:
        return None
    if not isinstance(value, str):
        raise ACLMetadataError("DOI must be a string")
    return re.sub(
        r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", "", value.strip(), flags=re.I
    ).casefold()


def match_acl_titles(
    preparation_dir, acl_source_dir, *, output_root="data/staging/litsearch_acl_titles"
):
    preparation, source_dir = Path(preparation_dir).resolve(), Path(acl_source_dir).resolve()
    report, scope, targets = _scope_and_targets(preparation)
    snapshot = load_acl_snapshot(source_dir)
    root = Path(output_root).resolve()
    if any(
        root.is_relative_to(path)
        for path in (preparation, source_dir, Path(report["raw_dir"]).resolve())
    ):
        raise ACLMetadataError("Title output must be outside raw inputs and existing preparation")
    index, source_stats = index_acl_targets(
        source_dir, [v["acl_id"] for v in targets.values() if v["acl_id"]]
    )
    ambiguous = set(source_stats["ambiguous_acl_ids"])
    now = datetime.now(timezone.utc)
    directory = (
        root / scope["dataset_revision"] / f"acl_{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    counts, digest = Counter(), hashlib.sha256()
    with (
        (directory / "title_updates.jsonl").open("w", encoding="utf-8", newline="\n") as updates,
        (directory / "unresolved_titles.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as unresolved,
    ):
        for pid, target in targets.items():
            aid = target["acl_id"]
            record = index.get(aid)
            reason = target["reason"]
            if reason is None:
                if aid in ambiguous:
                    reason = "ambiguous_acl_record"
                elif record is None:
                    reason = "acl_id_not_found"
                elif not record["title"]:
                    reason = "acl_title_empty"
                elif (
                    _doi(target["doi"])
                    and _doi(record["doi"])
                    and _doi(target["doi"]) != _doi(record["doi"])
                ):
                    reason = "doi_conflict_requires_review"
            if reason:
                counts[reason] += 1
                unresolved.write(
                    _json(
                        {
                            "paper_id": pid,
                            "acl_id": aid,
                            "raw_acl_id": target["raw_acl_id"],
                            "reason": reason,
                            "input_doi": target["doi"],
                            "source_doi": record["doi"] if record else None,
                        }
                    )
                    + "\n"
                )
                continue
            value = {
                "paper_id": pid,
                "acl_id": aid,
                "original_title": target["original_title"],
                "title": record["title"],
                "source_path": record["source_path"],
                "source_element": record["source_element"],
                "source_doi": record["doi"],
                "source_url": f"https://aclanthology.org/{aid}/",
                "source_revision": snapshot["revision"],
                "source_archive_sha256": snapshot["archive_sha256"],
            }
            line = _json(value) + "\n"
            updates.write(line)
            digest.update(line.encode("utf-8"))
            counts["matched"] += 1
    matched = counts["matched"]
    result = {
        "schema_version": "1.0",
        "operation": "acl_title_match",
        "directory": str(directory),
        "preparation_dir": str(preparation),
        "input_scope": scope,
        "created_at_utc": now.isoformat(),
        "source_repository": REPOSITORY,
        "source_revision": snapshot["revision"],
        "source_archive_sha256": snapshot["archive_sha256"],
        "source_directory": str(source_dir),
        "source_license_policy_url": LICENSE_POLICY,
        "counts": {
            "total_papers": scope["paper_count"],
            "original_blank_titles": len(targets),
            "original_nonempty_titles_unchanged": scope["paper_count"] - len(targets),
            "titles_matched": matched,
            "unresolved_blank_titles": len(targets) - matched,
            "blank_titles_after_overlay": len(targets) - matched,
        },
        "unresolved_reasons": {key: value for key, value in counts.items() if key != "matched"},
        "source_scan": source_stats,
        "title_updates_sha256": digest.hexdigest(),
        "ready_for_bench": False,
        "title_policy": "exact ACL IDs; fill only original blanks; DOI conflicts stay unresolved",
        "note": (
            "No corpus copies, labels, citation counts, vectors, or processed manifest written. "
            "Overlay is applied explicitly during offline merge."
        ),
    }
    (directory / "report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def load_title_overlay(directory, scope):
    directory = Path(directory).resolve()
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    expected = {
        key: scope[key] for key in ("dataset_revision", "paper_count", "ordered_corpus_ids_sha256")
    }
    if report.get("operation") != "acl_title_match" or report.get("input_scope") != expected:
        raise ACLMetadataError("ACL overlay belongs to another dataset revision or ordered ID set")
    values, digest = {}, hashlib.sha256()
    with (directory / "title_updates.jsonl").open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            expected_fields = {
                "paper_id",
                "acl_id",
                "original_title",
                "title",
                "source_path",
                "source_element",
                "source_doi",
                "source_url",
                "source_revision",
                "source_archive_sha256",
            }
            if not isinstance(row, dict) or set(row) != expected_fields:
                raise ACLMetadataError("ACL overlay contains missing or unexpected fields")
            pid, title = row.get("paper_id"), row.get("title")
            if (
                not isinstance(pid, str)
                or not re.fullmatch(r"s2:\d+", pid)
                or pid in values
                or not isinstance(title, str)
                or not title.strip()
            ):
                raise ACLMetadataError("Invalid or duplicate title overlay row")
            if row.get("original_title") is not None and (
                not isinstance(row["original_title"], str) or row["original_title"].strip()
            ):
                raise ACLMetadataError("ACL overlay may only replace originally blank titles")
            if row.get("source_revision") != report.get("source_revision") or row.get(
                "source_archive_sha256"
            ) != report.get("source_archive_sha256"):
                raise ACLMetadataError("ACL overlay row has inconsistent source provenance")
            normalize_acl_id(row.get("acl_id"))
            values[pid] = row
    if (
        digest.hexdigest() != report.get("title_updates_sha256")
        or len(values) != report["counts"]["titles_matched"]
    ):
        raise ACLMetadataError("ACL title overlay differs from its recorded fingerprint/count")
    return report, values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--revision", required=True)
    fetch.add_argument("--raw-root", default="data/raw/acl_anthology", type=Path)
    match = commands.add_parser("match")
    match.add_argument("--preparation-dir", required=True, type=Path)
    match.add_argument("--acl-source-dir", required=True, type=Path)
    match.add_argument("--output-root", default="data/staging/litsearch_acl_titles", type=Path)
    args = vars(parser.parse_args(argv))
    operation = args.pop("operation")
    try:
        result = fetch_acl_snapshot(**args) if operation == "fetch" else match_acl_titles(**args)
    except (ACLMetadataError, OSError, ValueError, tarfile.TarError) as exc:
        print(f"ACL title {operation} failed: {exc}", file=sys.stderr)
        return 2
    print(_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
