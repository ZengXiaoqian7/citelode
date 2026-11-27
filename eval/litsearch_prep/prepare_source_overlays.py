"""Prepare exact external titles and same-version body replacements, offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import uuid
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

from bs4 import BeautifulSoup

from eval.litsearch_prep.acl_metadata import _text, collection_records, normalize_acl_id
from eval.litsearch_prep.enrich_litsearch import _rows, preparation_scope
from eval.litsearch_prep.openalex_metadata import arxiv_id, doi_id
from eval.litsearch_prep.prepare_litsearch import _parquet
from eval.litsearch_prep.prepare_litsearch_documents import _document, _snapshot
from eval.litsearch_prep.s2ag_metadata import MetadataError, json_text
from src.backends.bench_data import BenchDataError, clean_text, normalized_document
from src.backends.live_backend import arxiv_identifier, normalize_arxiv_html

SCOPE_KEYS = ("dataset_revision", "paper_count", "ordered_corpus_ids_sha256")


def title_key(title):
    return clean_text(title).casefold().rstrip(".")


def usable_title(value):
    return (
        isinstance(value, str)
        and bool(value.strip())
        and not doi_id(value)
        and not value.strip().startswith(("http://", "https://"))
        and title_key(value) not in {"not found", "no content available", "unknown"}
    )


def read_response(source):
    root = Path(source["directory"]).resolve()
    name = source["path"]
    if (
        source.get("status") != 200
        or not isinstance(name, str)
        or Path(name).name != name
        or name in {".", ".."}
    ):
        raise MetadataError("Use successful, bounded source response files")
    url = urlparse(source["url"])
    if (
        url.scheme != "https"
        or url.username
        or url.password
        or url.hostname
        not in {"arxiv.org", "api.crossref.org", "sparql.dblp.org", "raw.githubusercontent.com"}
    ):
        raise MetadataError("Unsupported source response origin")
    if url.hostname == "raw.githubusercontent.com" and not re.fullmatch(
        r"/acl-org/acl-anthology/[0-9a-f]{40}/data/xml/[^/]+\.xml", url.path
    ):
        raise MetadataError("ACL historical source must use a pinned official XML revision")
    path = (root / name).resolve()
    if path.parent != root or not 0 < source.get("bytes", 0) <= 16 * 1024 * 1024:
        raise MetadataError("Source response is outside its bounded snapshot")
    if path.stat().st_size != source["bytes"]:
        raise MetadataError("Small source response size differs")
    body = path.read_bytes()
    if len(body) != source["bytes"] or hashlib.sha256(body).hexdigest() != source["sha256"]:
        raise MetadataError("Small source response fingerprint differs")
    return body


def source_records(directories):
    sources, problems = [], []
    for directory in directories:
        root = Path(directory).resolve()
        records = json.loads((root / "responses.json").read_text(encoding="utf-8-sig"))
        if not isinstance(records, list):
            raise MetadataError("Source manifest must be a list")
        for record in records:
            if record.get("status") != 200:
                problems.append({k: record.get(k) for k in ("url", "status", "error_type")})
                continue
            source = {
                k: record[k]
                for k in ("url", "status", "path", "bytes", "sha256", "retrieved_at_utc")
            }
            source["directory"] = str(root)
            body = read_response(source)
            sources.append((source, body))
    return sources, problems


def extract_titles(source, body):
    url = urlparse(source["url"])
    values = []
    if url.hostname == "arxiv.org" and url.path.startswith("/abs/"):
        requested = arxiv_identifier(source["url"])
        soup = BeautifulSoup(body, "html.parser")
        ids = soup.find_all("meta", attrs={"name": "citation_arxiv_id"})
        titles = soup.find_all("meta", attrs={"name": "citation_title"})
        if (
            requested is None
            or len(ids) != 1
            or len(titles) != 1
            or arxiv_id(ids[0].get("content")) != requested[0]
        ):
            raise MetadataError("arXiv metadata lacks exact article-ID/title evidence")
        values.append(("arxiv", requested[0], titles[0].get("content")))
    elif url.hostname == "sparql.dblp.org" and url.path == "/sparql":
        data = json.loads(body)
        rows = data.get("results", {}).get("bindings")
        if not isinstance(rows, list):
            raise MetadataError("Invalid DBLP SPARQL result")
        for row in rows:
            pub, title = row.get("pub", {}), row.get("title", {})
            prefix = "https://dblp.org/rec/"
            if (
                pub.get("type") != "uri"
                or not pub.get("value", "").startswith(prefix)
                or title.get("type") != "literal"
            ):
                raise MetadataError("DBLP result lacks exact record URI/title")
            key = pub["value"][len(prefix) :]
            if not key or any(c.isspace() for c in key):
                raise MetadataError("Invalid DBLP record key")
            values.append(("dblp", key, title.get("value")))
    elif url.hostname == "api.crossref.org" and url.path.startswith("/works/"):
        requested = doi_id(unquote(url.path[len("/works/") :]))
        data = json.loads(body)
        message = data.get("message", {})
        if not requested or doi_id(message.get("DOI")) != requested:
            raise MetadataError("Crossref DOI differs from requested identifier")
        titles = message.get("title")
        if not isinstance(titles, list) or len(titles) != 1:
            raise MetadataError("Crossref title is missing or ambiguous")
        values.append(("doi", requested, titles[0]))
    elif url.hostname == "raw.githubusercontent.com":
        collection = url.path.rsplit("/", 1)[-1].removesuffix(".xml")
        if b"<!DOCTYPE" in body or b"<!ENTITY" in body:
            raise MetadataError("DTD/entity declarations are not accepted in source XML")
        try:
            root = ET.fromstring(body)
        except ET.ParseError as exc:
            raise MetadataError("Malformed historical ACL XML") from exc
        if (
            root.tag == "volume"
            and root.get("id") == collection
            and re.fullmatch(r"[A-Z]\d{2}", collection)
        ):
            for paper in root.findall("paper"):
                number = paper.get("id", "")
                if not re.fullmatch(r"\d{4}", number):
                    raise MetadataError("Invalid full legacy ACL paper number")
                title = _text(paper.find("title"))
                if usable_title(title):
                    values.append(("acl", normalize_acl_id(collection + "-" + number), title))
        else:
            for record in collection_records(body, collection):
                if usable_title(record["title"]):
                    values.append(("acl", record["acl_id"], record["title"]))
    for kind, value, title in values:
        if not usable_title(title):
            raise MetadataError("Identifier or placeholder is not a source title")
        yield {"kind": kind, "value": value, "title": clean_text(title), "response": source}


def original_identifiers(row):
    external = row.get("externalids") or {}
    doi = doi_id(external.get("doi"))
    aid = arxiv_id(external.get("arxiv"))
    if not aid and doi and doi.startswith("10.48550/arxiv."):
        aid = arxiv_id(doi[len("10.48550/arxiv.") :])
    acl = external.get("acl")
    acl = normalize_acl_id(acl) if acl else None
    return {("doi", doi), ("arxiv", aid), ("dblp", external.get("dblp")), ("acl", acl)} - {
        ("doi", None),
        ("arxiv", None),
        ("dblp", None),
        ("acl", None),
    }


def verified_title(update):
    row = {"externalids": update["original_externalids"]}
    allowed = original_identifiers(row)
    evidence = update.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        raise MetadataError("External title requires exact source evidence")
    for item in evidence:
        if (item["kind"], item["value"]) not in allowed:
            raise MetadataError("Title evidence is outside original identifiers")
        parsed = list(extract_titles(item["response"], read_response(item["response"])))
        if item not in parsed:
            raise MetadataError("Title evidence differs from raw source response")
    if {title_key(item["title"]) for item in evidence} != {title_key(update["title"])}:
        raise MetadataError("Conflicting exact source titles")


def verified_body(source, pid, original_title, pdf_url):
    version = arxiv_identifier(pdf_url)
    url = urlparse(source["url"])
    if (
        not version
        or not version[1]
        or url.hostname != "arxiv.org"
        or url.path != "/html/" + "".join(version)
    ):
        raise MetadataError("Body replacement must use the exact original arXiv version")
    body = read_response(source)
    soup = BeautifulSoup(body, "html.parser")
    title = soup.select_one("article.ltx_document h1")
    links = {a.get("href") for a in soup.find_all("a", href=True)}
    if (
        title is None
        or title_key(title.get_text(" ", strip=True)) != title_key(original_title)
        or not {"/abs/" + "".join(version), "https://arxiv.org/abs/" + "".join(version)} & links
    ):
        raise MetadataError("HTML article title/version evidence differs from original paper")
    passages, text = normalize_arxiv_html(body, pid)
    document = {
        "paper_id": pid,
        "body_text": [{"section": p.section_title, "text": p.text} for p in passages],
    }
    normalized = normalized_document(pid, document)
    if normalized["normalized_text"] != text:
        raise MetadataError("Live and Bench body normalization differ")
    return document


def validate_original_body(update, record, locator):
    content = record.get("content") or {}
    source = content.get("source") or {}
    text = content.get("text")
    if (
        locator != update["document_source"]
        or not isinstance(text, str)
        or update["source_pdf_url"] not in (source.get("pdfurls") or [])
        or source.get("pdfsha") != update["source_pdfsha"]
        or hashlib.sha256(text.encode("utf-8")).hexdigest() != update["source_text_sha256"]
    ):
        raise MetadataError("Replacement differs from original body source/version/locator")
    try:
        normalized_document(update["paper_id"], _document(update["paper_id"], record))
    except BenchDataError as exc:
        if str(exc) != update["original_error"]:
            raise MetadataError("Original body error differs from reviewed source") from exc
    else:
        raise MetadataError("Do not replace a body that passes original validation")


def load_source_overlay(directory, scope, kind):
    if kind not in {"titles", "documents"}:
        raise MetadataError("Select title or document overlay")
    root = Path(directory).resolve()
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    if (
        report.get("kind") != "exact_external_source_overlay"
        or report.get("schema_version") != "1.0"
        or any(report.get("scope", {}).get(k) != scope[k] for k in SCOPE_KEYS)
    ):
        raise MetadataError("External source overlay belongs to a different preparation scope")
    filename = "title_updates.jsonl" if kind == "titles" else "document_updates.jsonl"
    updates, digest = {}, hashlib.sha256()
    with (root / filename).open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            expected = (
                {"paper_id", "original_title", "original_externalids", "title", "evidence"}
                if kind == "titles"
                else {
                    "paper_id",
                    "original_title",
                    "document_source",
                    "source_pdf_url",
                    "source_pdfsha",
                    "source_text_sha256",
                    "original_error",
                    "document",
                    "response",
                }
            )
            if (
                not isinstance(row, dict)
                or set(row) != expected
                or not isinstance(row["paper_id"], str)
                or not re.fullmatch(r"s2:\d+", row["paper_id"])
                or row["paper_id"] in updates
            ):
                raise MetadataError("Unexpected or duplicate external overlay fields")
            if kind == "titles":
                if (
                    row["original_title"] is not None
                    and (
                        not isinstance(row["original_title"], str) or row["original_title"].strip()
                    )
                    or not usable_title(row["title"])
                ):
                    raise MetadataError("External overlay only fills original blank titles")
                verified_title(row)
            elif row["document"] != verified_body(
                row["response"], row["paper_id"], row["original_title"], row["source_pdf_url"]
            ):
                raise MetadataError("Document projection differs from verified HTML")
            updates[row["paper_id"]] = row
    if digest.hexdigest() != report[filename + "_sha256"] or len(updates) != report["counts"][kind]:
        raise MetadataError("External overlay fingerprint/count differs")
    return report, updates


def prepare_source_overlays(
    preparation_dir,
    baseline_merge_dir,
    source_dirs,
    *,
    replace_body=(),
    output_root="data/staging/litsearch_source_overlays",
):
    preparation, source, ids, scope = preparation_scope(preparation_dir)
    scope = {k: scope[k] for k in SCOPE_KEYS}
    baseline = Path(baseline_merge_dir).resolve()
    previous = json.loads((baseline / "report.json").read_text(encoding="utf-8"))
    if any(previous.get("scope", {}).get(k) != scope[k] for k in SCOPE_KEYS):
        raise MetadataError("Baseline metadata differs from preparation scope")
    if previous.get("papers_file") not in {"papers.jsonl", "papers.incomplete.jsonl"}:
        raise MetadataError("Invalid baseline papers file")
    blanks, total = set(), 0
    for index, row in enumerate(_rows(baseline / previous["papers_file"])):
        if index >= len(ids) or row["paper_id"] != f"s2:{ids[index]}":
            raise MetadataError("Baseline metadata membership/order differs")
        total += 1
        if not (row.get("title") or "").strip():
            blanks.add(row["paper_id"])
    if total != len(ids) or len(set(replace_body)) != len(replace_body):
        raise MetadataError("Incomplete baseline or duplicate body targets")
    wanted = blanks | set(replace_body)
    originals = {
        r["paper_id"]: r
        for r in _rows(preparation / "corpus_records.jsonl")
        if r["paper_id"] in wanted
    }
    if set(originals) != wanted:
        raise MetadataError("External overlay targets are outside the original corpus")
    sources, problems = source_records(source_dirs)
    title_index = defaultdict(list)
    for descriptor, body in sources:
        try:
            for item in extract_titles(descriptor, body):
                title_index[item["kind"], item["value"]].append(item)
        except (ValueError, KeyError, TypeError) as exc:
            problems.append({"url": descriptor["url"], "error": str(exc)})
    updates, unresolved = [], []
    priority = {"arxiv": 0, "dblp": 1, "doi": 2, "acl": 3}
    for pid in sorted(blanks):
        original = originals[pid]
        if (original.get("title") or "").strip():
            raise MetadataError("Residual title target is not originally blank")
        evidence = [
            item for key in sorted(original_identifiers(original)) for item in title_index[key]
        ]
        if not evidence or len({title_key(item["title"]) for item in evidence}) != 1:
            unresolved.append(
                {"paper_id": pid, "reason": "missing_or_conflicting_exact_source_title"}
            )
            continue
        chosen = min(evidence, key=lambda item: (priority[item["kind"]], item["response"]["url"]))
        updates.append(
            {
                "paper_id": pid,
                "original_title": original["title"],
                "original_externalids": original["externalids"],
                "title": chosen["title"],
                "evidence": evidence,
            }
        )
    raw, inventory = _snapshot(source)
    targets = defaultdict(dict)
    for pid in replace_body:
        locator = originals[pid]["document_source"]
        if locator["path"] not in inventory:
            raise MetadataError("Body target is outside the source inventory")
        targets[locator["path"]][locator["row_index"]] = pid
    documents = []
    for name in sorted(targets):
        with _parquet().ParquetFile(raw / name) as parquet:
            start = 0
            for group in range(parquet.metadata.num_row_groups):
                end = start + parquet.metadata.row_group(group).num_rows
                selected = {i: pid for i, pid in targets[name].items() if start <= i < end}
                if selected:
                    table = parquet.read_row_group(group, columns=["corpusid", "content"])
                    for offset, pid in selected.items():
                        record = table.slice(offset - start, 1).to_pylist()[0]
                        if record["corpusid"] != int(pid[3:]):
                            raise MetadataError("Body source CorpusID differs from locator")
                        content = record["content"]
                        pdfs = {
                            url
                            for url in (content.get("source") or {}).get("pdfurls", [])
                            if arxiv_identifier(url) and arxiv_identifier(url)[1]
                        }
                        versions = {arxiv_identifier(url) for url in pdfs}
                        if len(versions) != 1:
                            raise MetadataError(
                                "A unique explicit original arXiv body version is required"
                            )
                        pdf_url = sorted(pdfs)[0]
                        base = next(iter(versions))[0]
                        if ("arxiv", base) not in original_identifiers(originals[pid]):
                            raise MetadataError(
                                "PDF source differs from original paper identifiers"
                            )
                        matching = [
                            s
                            for s, _ in sources
                            if s["url"] == "https://arxiv.org/html/" + "".join(next(iter(versions)))
                        ]
                        if len(matching) != 1:
                            raise MetadataError(
                                "Provide one snapshot of the exact original HTML version"
                            )
                        try:
                            normalized_document(pid, _document(pid, record))
                        except BenchDataError as exc:
                            original_error = str(exc)
                        else:
                            raise MetadataError("Body target passes validation; do not replace it")
                        update = {
                            "paper_id": pid,
                            "original_title": originals[pid]["title"],
                            "document_source": originals[pid]["document_source"],
                            "source_pdf_url": pdf_url,
                            "source_pdfsha": content["source"].get("pdfsha"),
                            "source_text_sha256": hashlib.sha256(
                                content["text"].encode("utf-8")
                            ).hexdigest(),
                            "original_error": original_error,
                            "response": matching[0],
                            "document": verified_body(
                                matching[0], pid, originals[pid]["title"], pdf_url
                            ),
                        }
                        documents.append(update)
                start = end
    if len(documents) != len(replace_body):
        raise MetadataError("Not all exact body targets were inspected")
    _snapshot(source)
    now = datetime.now(timezone.utc)
    directory = (
        Path(output_root)
        / source["revision"]
        / f"overlay_{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:10]}"
    ).resolve()
    protected = [preparation, raw, baseline, *(Path(p).resolve() for p in source_dirs)]
    if any(directory.is_relative_to(p) for p in protected):
        raise MetadataError("Overlay output must be outside all existing source inputs")
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": "1.0",
        "kind": "exact_external_source_overlay",
        "scope": scope,
        "directory": str(directory),
        "baseline_metadata_revision": previous["metadata_revision"],
        "source_directories": [str(Path(p).resolve()) for p in source_dirs],
        "counts": {
            "residual_blank_titles": len(blanks),
            "titles": len(updates),
            "unresolved_titles": len(unresolved),
            "documents": len(documents),
        },
        "raw_files_rehashed": 0,
        "ready_for_bench": False,
        "policy": (
            "Exact original source IDs; title consensus; "
            "version-pinned HTML body replacement; no counts or labels."
        ),
    }
    for filename, records in (
        ("title_updates.jsonl", updates),
        ("document_updates.jsonl", documents),
    ):
        digest = hashlib.sha256()
        with (directory / filename).open("wb") as stream:
            for item in records:
                line = (json_text(item) + "\n").encode("utf-8")
                stream.write(line)
                digest.update(line)
        report[filename + "_sha256"] = digest.hexdigest()
    (directory / "unresolved_titles.jsonl").write_text(
        "".join(json_text(r) + "\n" for r in unresolved), encoding="utf-8"
    )
    (directory / "source_problems.json").write_text(
        json.dumps(problems, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation-dir", required=True, type=Path)
    parser.add_argument("--baseline-merge-dir", required=True, type=Path)
    parser.add_argument("--source-dirs", required=True, nargs="+", type=Path)
    parser.add_argument("--replace-body", nargs="+", default=())
    parser.add_argument(
        "--output-root", default="data/staging/litsearch_source_overlays", type=Path
    )
    try:
        report = prepare_source_overlays(**vars(parser.parse_args(argv)))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"External source preparation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
