"""Recover residual blank titles from exact CorpusID-bound raw S2ORC spans."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from eval.litsearch_prep.enrich_litsearch import _rows, preparation_scope
from eval.litsearch_prep.match_acl_titles import load_title_overlay
from eval.litsearch_prep.prepare_litsearch import _parquet
from eval.litsearch_prep.prepare_litsearch_documents import _members, _snapshot
from eval.litsearch_prep.s2ag_metadata import MetadataError, json_text
from src.backends.bench_data import BenchDataError, _spans, clean_text


def match_s2orc_titles(
    preparation_dir, *, acl_titles_dir=None, output_root="data/staging/litsearch_s2orc_titles"
):
    preparation, source, ids, scope = preparation_scope(preparation_dir)
    scope = {
        key: scope[key] for key in ("dataset_revision", "paper_count", "ordered_corpus_ids_sha256")
    }
    raw, inventory = _snapshot(source)
    acl_report, acl_updates = (
        (None, {}) if acl_titles_dir is None else load_title_overlay(acl_titles_dir, scope)
    )
    locators, blanks = _members(preparation, ids, inventory, acl_updates)
    originals = {
        row["paper_id"]: row["title"]
        for row in _rows(preparation / "corpus_records.jsonl")
        if row["paper_id"] in blanks
    }
    targets = defaultdict(dict)
    for (name, offset), pid in locators.items():
        if pid in blanks:
            targets[name][offset] = pid
    now = datetime.now(timezone.utc)
    directory = (
        Path(output_root)
        / source["revision"]
        / f"s2orc_{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
    ).resolve()
    protected = [raw, preparation]
    if acl_titles_dir:
        protected.append(Path(acl_titles_dir).resolve())
    if any(directory.is_relative_to(p) for p in protected):
        raise MetadataError("Output must be outside source/preparation/overlay directories")
    directory.mkdir(parents=True, exist_ok=False)
    digest, reasons, matched, scanned = hashlib.sha256(), Counter(), 0, 0
    with (
        (directory / "title_updates.jsonl").open("wb") as output,
        (directory / "unresolved_titles.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as unresolved,
    ):
        for name in sorted(targets):
            with _parquet().ParquetFile(raw / name) as parquet:
                start = 0
                for group in range(parquet.metadata.num_row_groups):
                    end = start + parquet.metadata.row_group(group).num_rows
                    selected = {
                        offset: pid
                        for offset, pid in targets[name].items()
                        if start <= offset < end
                    }
                    if selected:
                        table = parquet.read_row_group(
                            group, columns=["corpusid", "content.text", "content.annotations.title"]
                        )
                        for offset, pid in sorted(selected.items()):
                            scanned += 1
                            row = table.slice(offset - start, 1).to_pylist()[0]
                            if (
                                type(row.get("corpusid")) is not int
                                or pid != f"s2:{row['corpusid']}"
                            ):
                                raise MetadataError(
                                    "Raw S2ORC CorpusID differs from its source locator"
                                )
                            spans, title, reason = [], None, None
                            try:
                                content = row.get("content") or {}
                                text = content.get("text") or ""
                                if not isinstance(text, str):
                                    raise BenchDataError("Invalid raw S2ORC text")
                                for span in _spans(content.get("annotations") or {}, "title", text):
                                    spans.append(
                                        {
                                            "start": span["start"],
                                            "end": span["end"],
                                            "text": text[span["start"] : span["end"]],
                                        }
                                    )
                                titles = {
                                    clean_text(s["text"]) for s in spans if clean_text(s["text"])
                                }
                                if len(titles) == 1:
                                    title = next(iter(titles))
                                else:
                                    reason = (
                                        "missing_title_annotation"
                                        if not titles
                                        else "multiple_distinct_title_annotations"
                                    )
                            except (BenchDataError, AttributeError, TypeError):
                                reason = "invalid_title_annotation"
                            locator = {"path": name, "row_index": offset}
                            if reason:
                                reasons[reason] += 1
                                unresolved.write(
                                    json_text(
                                        {
                                            "paper_id": pid,
                                            "reason": reason,
                                            "document_source": locator,
                                        }
                                    )
                                    + "\n"
                                )
                            else:
                                update = {
                                    "paper_id": pid,
                                    "original_title": originals[pid],
                                    "title": title,
                                    "document_source": locator,
                                    "raw_title_spans": spans,
                                }
                                line = (json_text(update) + "\n").encode("utf-8")
                                output.write(line)
                                digest.update(line)
                                matched += 1
                    start = end
    if scanned != len(blanks):
        raise MetadataError("Residual blank-title scope was not fully inspected")
    _snapshot(source)
    report = {
        "schema_version": "1.0",
        "kind": "s2orc_title_overlay",
        "scope": scope,
        "directory": str(directory),
        "preparation_dir": str(preparation),
        "source_url": source["source_url"],
        "source_revision": source["revision"],
        "source_inventory": list(inventory.values()),
        "counts": {
            "residual_blank_titles": len(blanks),
            "titles_matched": matched,
            "unresolved_titles": len(blanks) - matched,
        },
        "unresolved_reasons": dict(reasons),
        "title_updates_sha256": digest.hexdigest(),
        "acl_title_overlay_sha256": acl_report["title_updates_sha256"] if acl_report else None,
        "ready_for_bench": False,
        "policy": (
            "same CorpusID; unique normalized raw title; "
            "fill only original blanks; no labels or models"
        ),
        "verification": {
            "raw_files_rehashed": 0,
            "raw_scope": "size_mtime_rows_and_exact_CorpusID_locators",
            "body_scope": "targeted_title_columns_only",
        },
    }
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def load_s2orc_title_overlay(directory, scope):
    directory = Path(directory).resolve()
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if (
        report.get("schema_version") != "1.0"
        or report.get("kind") != "s2orc_title_overlay"
        or any(
            report.get("scope", {}).get(key) != scope[key]
            for key in ("dataset_revision", "paper_count", "ordered_corpus_ids_sha256")
        )
    ):
        raise MetadataError("S2ORC title overlay belongs to a different preparation scope")
    if report.get("source_revision") != scope["dataset_revision"]:
        raise MetadataError("S2ORC title source revision differs")
    values, digest = {}, hashlib.sha256()
    with (directory / "title_updates.jsonl").open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {
                "paper_id",
                "original_title",
                "title",
                "document_source",
                "raw_title_spans",
            }:
                raise MetadataError("Unexpected S2ORC title overlay fields")
            pid = row["paper_id"]
            original = row["original_title"]
            if (
                not isinstance(pid, str)
                or not re.fullmatch(r"s2:\d+", pid)
                or pid in values
                or original is not None
                and (not isinstance(original, str) or original.strip())
            ):
                raise MetadataError(
                    "S2ORC overlay must contain unique IDs and originally blank titles"
                )
            locator = row["document_source"]
            if (
                not isinstance(locator, dict)
                or set(locator) != {"path", "row_index"}
                or not isinstance(locator["path"], str)
                or not re.fullmatch(r"corpus_s2orc/[^/]+\.parquet", locator["path"])
                or type(locator["row_index"]) is not int
                or locator["row_index"] < 0
            ):
                raise MetadataError("Invalid S2ORC source locator")
            spans = row["raw_title_spans"]
            if not isinstance(spans, list) or not spans:
                raise MetadataError("Missing raw title evidence")
            for span in spans:
                if (
                    not isinstance(span, dict)
                    or set(span) != {"start", "end", "text"}
                    or type(span["start"]) is not int
                    or type(span["end"]) is not int
                    or not 0 <= span["start"] < span["end"]
                    or not isinstance(span["text"], str)
                    or len(span["text"]) != span["end"] - span["start"]
                ):
                    raise MetadataError("Invalid S2ORC title-span evidence")
            titles = {clean_text(s["text"]) for s in spans if clean_text(s["text"])}
            if not isinstance(row["title"], str) or titles != {row["title"]} or not row["title"]:
                raise MetadataError("S2ORC overlay does not have one unique source title")
            values[pid] = row
    if (
        digest.hexdigest() != report.get("title_updates_sha256")
        or len(values) != report["counts"]["titles_matched"]
    ):
        raise MetadataError("S2ORC title overlay fingerprint/count differs")
    return report, values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation-dir", type=Path, required=True)
    parser.add_argument("--acl-titles-dir", type=Path)
    parser.add_argument(
        "--output-root", type=Path, default=Path("data/staging/litsearch_s2orc_titles")
    )
    try:
        report = match_s2orc_titles(**vars(parser.parse_args(argv)))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"S2ORC title recovery failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json_text({key: report[key] for key in ("directory", "counts", "unresolved_reasons")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
