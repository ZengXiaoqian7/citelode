"""Local benchmark validation and S2ORC normalization; no network or model calls."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

from src.backends.bench_index import BenchDataError
from src.contracts import PassageSourceScope, SectionPassage


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, UnicodeError, ValueError) as exc:
        raise BenchDataError(f"Cannot read JSON artifact: {path}") from exc


def jsonl_records(path: Path):
    try:
        with path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (UnicodeError, ValueError) as exc:
                    raise BenchDataError(f"Invalid JSONL at {path}:{offset}") from exc
                if not isinstance(row, dict):
                    raise BenchDataError(f"Expected object at {path}:{offset}")
                yield offset, len(line), row, hashlib.sha256(line).hexdigest()
    except OSError as exc:
        raise BenchDataError(f"Cannot read JSONL artifact: {path}") from exc


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        raise BenchDataError("Passage text must be a string")
    return " ".join(unicodedata.normalize("NFC", text).split())


def _spans(annotations: dict, name: str, text: str) -> list[dict]:
    value = annotations.get(name)
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise BenchDataError(f"Invalid S2ORC {name} annotations") from exc
    if not isinstance(value, list):
        raise BenchDataError(f"S2ORC {name} annotations must be a list")
    result = []
    for span in value:
        if not isinstance(span, dict):
            raise BenchDataError(f"Invalid S2ORC {name} character range")
        # Some official S2ORC records serialize offsets as decimal strings.
        # Copy rather than mutate the source, and keep rejecting floats/bools.
        span = dict(span)
        for bound in ("start", "end"):
            coordinate = span.get(bound)
            if isinstance(coordinate, str) and re.fullmatch(r"[0-9]{1,16}", coordinate):
                span[bound] = int(coordinate)
        if (
            type(span.get("start")) is not int
            or type(span.get("end")) is not int
            or not 0 <= span["start"] < span["end"] <= len(text)
        ):
            raise BenchDataError(f"Invalid S2ORC {name} character range")
        result.append(span)
    return sorted(result, key=lambda item: (item["start"], item["end"]))


def _s2orc_sections(record: dict) -> list[tuple[str, str]]:
    content = record.get("content")
    if not isinstance(content, dict):
        raise BenchDataError("Expected S2ORC content.text and content.annotations")
    text = content.get("text")
    if text is None or text == "":
        return []
    if not isinstance(text, str) or not isinstance(
        content.get("annotations", {}), dict
    ):
        raise BenchDataError("Malformed S2ORC text/annotations")
    annotations = content.get("annotations", {})
    headings = _spans(annotations, "sectionheader", text)
    excluded = sorted(
        [
            (s["start"], s["end"])
            for name in ("title", "abstract", "bibentry", "sectionheader")
            for s in _spans(annotations, name, text)
        ]
    )
    paragraphs = _spans(annotations, "paragraph", text)
    # Official LitSearch records can repeat exactly the same annotation range.
    # Collapse those identical spans, while retaining errors for distinct overlaps.
    ranges = (
        sorted({(s["start"], s["end"]) for s in paragraphs})
        if paragraphs
        else [(0, len(text))]
    )
    result = []
    last_end = -1
    for start, end in ranges:
        if start < last_end:
            raise BenchDataError("Overlapping S2ORC paragraphs")
        last_end = end
        # Remove metadata/bibliography spans without joining text across a removed gap.
        pieces = [(start, end)]
        for left, right in excluded:
            pieces = [
                (a, b)
                for a0, b0 in pieces
                for a, b in ((a0, min(b0, left)), (max(a0, right), b0))
                if a < b
            ]
        for left, right in pieces:
            section = next(
                (
                    text[h["start"] : h["end"]]
                    for h in reversed(headings)
                    if h["end"] <= left
                ),
                "Body",
            )
            if re.search(r"\b(references|bibliography)\b", clean_text(section), re.I):
                continue
            for paragraph in re.split(r"\n\s*\n", text[left:right]):
                if paragraph.strip():
                    result.append((section, paragraph))
    return result


def normalized_document(paper_id: str, row: dict) -> dict:
    fields = set(row) - {"paper_id"}
    if fields == {"s2orc"} and isinstance(row["s2orc"], dict):
        sections = _s2orc_sections(row["s2orc"])
    elif fields == {"body_text"} and isinstance(row["body_text"], list):
        sections = []
        for item in row["body_text"]:
            if not isinstance(item, dict) or not isinstance(
                item.get("section", ""), str
            ):
                raise BenchDataError("Malformed S2ORC body_text paragraph")
            text = item.get("text")
            if not isinstance(text, str):
                raise BenchDataError("Malformed S2ORC body_text text")
            if not re.search(
                r"\b(references|bibliography)\b", item.get("section", ""), re.I
            ):
                sections.append((item.get("section") or "Body", text))
    elif fields == {"full_text"} and isinstance(row["full_text"], str):
        sections = [("Body", part) for part in re.split(r"\n\s*\n", row["full_text"])]
    else:
        raise BenchDataError(
            "Unsupported document record; expected s2orc/body_text/full_text"
        )
    passages, chunks = [], []
    length = 0
    for section, raw in sections:
        text = clean_text(raw)
        if not text:
            continue
        if chunks:
            length += 2
        passages.append(
            SectionPassage(
                paper_id,
                clean_text(section) or "Body",
                text,
                PassageSourceScope.FULLTEXT,
                len(passages),
                length,
            )
        )
        chunks.append(text)
        length += len(text)
    return {
        "normalized_text": "\n\n".join(chunks),
        "passages": [p.to_dict() for p in passages],
    }


class DocumentStore:
    """Keep byte offsets rather than retaining a multi-GB corpus of bodies in RAM."""

    def __init__(self, path: Path | None, paper_ids: set[str]):
        self.path = path
        self.offsets = {}
        if path is not None:
            for offset, length, row, digest in jsonl_records(path):
                pid = row.get("paper_id")
                if (
                    not isinstance(pid, str)
                    or pid not in paper_ids
                    or pid in self.offsets
                ):
                    raise BenchDataError("Unknown or duplicate document paper_id")
                if set(row) - {"paper_id"} not in (
                    {"s2orc"},
                    {"body_text"},
                    {"full_text"},
                ):
                    raise BenchDataError(
                        "Unknown document fields (labels are not tool data)"
                    )
                self.offsets[pid] = (offset, length, digest)

    def get(self, paper_id: str) -> dict | None:
        if paper_id not in self.offsets:
            return None
        offset, length, digest = self.offsets[paper_id]
        try:
            with self.path.open("rb") as stream:
                stream.seek(offset)
                raw = stream.read(length)
            row = json.loads(raw)
        except (OSError, UnicodeError, ValueError) as exc:
            raise BenchDataError("Cannot read frozen document") from exc
        if hashlib.sha256(raw).hexdigest() != digest:
            raise BenchDataError("Frozen document changed after initialization")
        if row.get("paper_id") != paper_id:
            raise BenchDataError("Frozen document ID changed after initialization")
        result = normalized_document(paper_id, row)
        result["source_sha256"] = hashlib.sha256(raw).hexdigest()
        result["source_paper_id"] = paper_id
        return result


def litsearch_record(row: dict, metadata: dict) -> dict:
    """Adapt a corpus_clean row with separately sourced global graph metadata.

    This takes corpus records only. The query config and its gold corpusids must
    stay in evaluation. Body records are prepared separately from corpus_s2orc.
    """
    if type(row.get("corpusid")) is not int or row["corpusid"] < 0:
        raise BenchDataError("LitSearch corpusid must be a nonnegative integer")
    citations = row.get("citations")
    if not isinstance(citations, list) or any(
        type(v) is not int or v < 0 for v in citations
    ):
        raise BenchDataError("LitSearch citations must be outgoing integer corpus IDs")
    result = dict(metadata)
    result.update(
        paper_id=f"s2:{row['corpusid']}",
        title=row.get("title"),
        abstract=row.get("abstract"),
        references=sorted({f"s2:{v}" for v in citations}),
    )
    if type(result.get("cited_by_count")) is not int or result["cited_by_count"] < 0:
        raise BenchDataError(
            "Global cited_by_count must be supplied, not inferred as zero"
        )
    return result


def doris_record(abstract_id: str, row: dict, metadata: dict) -> dict:
    """Adapt a DORIS Corpus entry; annotations/masked abstracts are not copied."""
    if not isinstance(abstract_id, str) or not abstract_id.strip():
        raise BenchDataError("DORIS abstract ID must be explicit")
    result = dict(metadata)
    result.update(
        paper_id="doris:" + abstract_id,
        title=row.get("title"),
        abstract=row.get("original_abstract"),
    )
    if (
        "references" not in result
        or type(result.get("cited_by_count")) is not int
        or result["cited_by_count"] < 0
    ):
        raise BenchDataError(
            "DORIS requires sourced references and global cited_by_count"
        )
    return result


def doris_pools(query_rows: list[dict]) -> list[dict]:
    """Extract only membership from official Query rows; query_id is the list index."""
    result = []
    for query_id, row in enumerate(query_rows):
        pool = row.get("candidate_pool")
        if (
            not isinstance(pool, list)
            or not pool
            or any(not isinstance(v, str) or not v for v in pool)
        ):
            raise BenchDataError(
                "DORIS candidate_pool must contain official abstract IDs"
            )
        if len(set(pool)) != len(pool):
            raise BenchDataError("Duplicate DORIS candidate pool member")
        result.append(
            {"query_id": str(query_id), "paper_ids": ["doris:" + v for v in pool]}
        )
    return result
