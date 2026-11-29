"""Synchronous OpenAlex/arXiv backend with persistent observations and aliases.

Only OpenAlex-backed records enter the graph: the current PaperNode contract
cannot represent an unknown global citation count. Unindexed arXiv metadata is
retained as provenance and reported explicitly, never turned into a zero count.
HTML retrieval supports native arXiv and ar5iv; arbitrary publisher pages/PDFs
are outside this parser's supported source scope.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import unicodedata
from copy import deepcopy
from datetime import date
from pathlib import Path
from typing import Any, Callable, ContextManager, Mapping, Optional, Sequence
from urllib.parse import quote, unquote, urlsplit
from xml.etree import ElementTree as ET

from bs4 import BeautifulSoup

from src.backends.live_http import (
    AmbiguousPaperError,
    CachedHTTPClient,
    HTTPResponse,
    LiveBackendError,
    LiveMetadataUnavailableError,
    LiveParseError,
    LiveRequestError,
    LiveStore,
    request_slot,
    urllib_transport,
)
from src.contracts import (
    CorpusBackend,
    PagedResult,
    PaperNode,
    PassageSourceScope,
    SectionPassage,
    extract_code_urls,
    merge_paper_nodes,
)

OPENALEX = "https://api.openalex.org/works"
ARXIV_API = "https://export.arxiv.org/api/query"
NORMALIZATION_VERSION = "citelode-html-v2"
# v1 documents carry identical normalized text/offsets but flat (last-seen) headings;
# they are upgraded in memory from the cached HTML bytes when available.
_LEGACY_HTML_NORMALIZATIONS = frozenset({"citelode-html-v1"})
# Root-level OpenAlex work fields actually read by `parse_openalex_work` / `_work`.
# `relevance_score` is search-only and is never requested via `select=`.
OPENALEX_WORK_SELECT = ",".join(
    (
        "id",
        "doi",
        "display_name",
        "title",
        "publication_year",
        "publication_date",
        "authorships",
        "primary_location",
        "locations",
        "best_oa_location",
        "ids",
        "type",
        "cited_by_count",
        "referenced_works",
        "abstract_inverted_index",
        "updated_date",
    )
)
_ARXIV = re.compile(
    r"^(?:arxiv:)?(?P<base>\d{4}\.\d{4,5}|[a-z][a-z.\-]*/\d{7})(?P<version>v[1-9]\d*)?$",
    re.I,
)
_OA = re.compile(r"^(?:oa:)?(W\d+)$", re.I)
_DOI = re.compile(r"^10\.\d{4,9}/\S+$", re.I)
_ATOM = {
    "a": "http://www.w3.org/2005/Atom",
    "s": "http://arxiv.org/schemas/atom",
    "o": "http://a9.com/-/spec/opensearch/1.1/",
}


def _text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def arxiv_identifier(value: str) -> Optional[tuple[str, str]]:
    clean = unquote(value.strip())
    if clean.startswith(("http://", "https://")):
        parsed = urlsplit(clean)
        if parsed.hostname not in (
            "arxiv.org",
            "www.arxiv.org",
            "export.arxiv.org",
            "ar5iv.labs.arxiv.org",
            "ar5iv.org",
        ):
            return None
        clean = re.sub(r"^/(?:abs|pdf|html)/", "", parsed.path).removesuffix(".pdf")
    matched = _ARXIV.fullmatch(clean)
    if not matched:
        return None
    return matched["base"].lower(), (matched["version"] or "").lower()


def _identifier(value: str) -> tuple[str, str]:
    clean = unquote(value.strip())
    arxiv = arxiv_identifier(clean)
    if arxiv:
        return "arxiv", arxiv[0]
    parsed = urlsplit(clean)
    if parsed.hostname in ("openalex.org", "api.openalex.org"):
        clean = parsed.path.rstrip("/").split("/")[-1]
    matched = _OA.fullmatch(clean)
    if matched:
        return "oa", matched[1].upper()
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", "", clean, flags=re.I)
    if _DOI.fullmatch(doi):
        return "doi", doi.lower()
    return "title", _text(clean)


def _alias_key(value: str) -> str:
    kind, normalized = _identifier(value)
    return f"{kind}:{normalized}".casefold()


def _title_key(value: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def _coalesce_same_work_title_matches(nodes: Sequence[PaperNode]) -> Optional[PaperNode]:
    """Coalesce preprint/proceedings records of one specific work when safe; else None."""
    if len(nodes) < 2:
        return nodes[0] if nodes else None
    tokens = _title_key(nodes[0].title).split()
    if len(tokens) < 4:
        return None
    non_arxiv_dois = {
        node.doi.casefold()
        for node in nodes
        if node.doi and not node.doi.casefold().startswith("10.48550/arxiv.")
    }
    if len(non_arxiv_dois) > 1:
        return None
    surnames = [
        {
            parts[-1]
            for author in node.authors
            if (parts := re.findall(r"[a-z0-9]+", author.casefold()))
        }
        for node in nodes
    ]
    years = [node.year for node in nodes if node.year is not None]
    if years and max(years) - min(years) > 2:
        return None
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if surnames[i] and surnames[j] and not (surnames[i] & surnames[j]):
                return None
    ordered = sorted(
        nodes,
        key=lambda n: (
            -(1 if n.doi and not n.doi.casefold().startswith("10.48550/arxiv.") else 0),
            -n.cited_by_count,
            n.paper_id,
        ),
    )
    merged = ordered[0]
    for extra in ordered[1:]:
        merged = merge_paper_nodes(merged, extra)
    return merged


def _inputs(values: Sequence[str]) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise ValueError("identifiers must be a sequence, not a string")
    values = list(values)
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("identifiers must contain nonempty strings")
    return values


def _limit_and_date(limit: int, date_to: Optional[str]) -> None:
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    if date_to is not None:
        if not isinstance(date_to, str) or len(date_to) != 10:
            raise ValueError("date_to must be YYYY-MM-DD")
        date.fromisoformat(date_to)


class _HTMLUnavailableError(LiveBackendError):
    """A recognized provider page explicitly reports that HTML content is unavailable."""


class _IncompleteAbstractError(LiveParseError):
    """Valid token positions leave gaps, so the text is unsafe as verbatim evidence."""


def reconstruct_abstract(index: Optional[dict]) -> str:
    if index is None:
        return ""
    if not isinstance(index, dict):
        raise LiveParseError("Invalid abstract inverted index")
    positions: dict[int, str] = {}
    for token, offsets in index.items():
        if not isinstance(token, str) or not isinstance(offsets, list):
            raise LiveParseError("Invalid abstract inverted index")
        for offset in offsets:
            if (
                type(offset) is not int
                or offset < 0
                or (offset in positions and positions[offset] != token)
            ):
                raise LiveParseError("Invalid abstract token positions")
            positions[offset] = token
    if positions and max(positions) + 1 != len(positions):
        raise _IncompleteAbstractError("Abstract index has missing token positions")
    return _text(" ".join(token for _, token in sorted(positions.items())))


def _merged_openalex_aliases(metadata: dict) -> dict[str, list[str]]:
    redirects = {}
    entries = metadata.get("merged_ids", [])
    if not isinstance(entries, list):
        raise LiveParseError("Invalid OpenAlex merged ID metadata")
    for entry in entries:
        if not isinstance(entry, dict):
            raise LiveParseError("Invalid OpenAlex merged ID metadata")
        pair = []
        for field in ("id", "merge_into_id"):
            value = entry.get(field)
            if not isinstance(value, str) or _identifier(value)[0] != "oa":
                raise LiveParseError("Invalid OpenAlex merged work ID")
            pair.append("oa:" + _identifier(value)[1])
        if pair[0] in redirects and redirects[pair[0]] != pair[1]:
            raise LiveParseError("Conflicting OpenAlex merged IDs")
        redirects[pair[0]] = pair[1]
    by_target: dict[str, list[str]] = {}
    for old in redirects:
        target, seen = old, set()
        while target in redirects:
            if target in seen:
                raise LiveParseError("Cycle in OpenAlex merged IDs")
            seen.add(target)
            target = redirects[target]
        by_target.setdefault(target, []).append(old)
    return by_target


def parse_openalex_work(raw: dict) -> PaperNode:
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
        raise LiveParseError("OpenAlex work lacks a valid ID")
    kind, identifier = _identifier(raw["id"])
    count = raw.get("cited_by_count")
    references = raw.get("referenced_works")
    if kind != "oa" or type(count) is not int or count < 0:
        raise LiveParseError("OpenAlex work lacks a known nonnegative citation count")
    if not isinstance(references, list) or any(
        not isinstance(ref, str) or _identifier(ref)[0] != "oa" for ref in references
    ):
        raise LiveParseError("OpenAlex work lacks an explicit referenced_works list")
    title = raw.get("display_name") or raw.get("title") or ""
    if not isinstance(title, str):
        raise LiveParseError("OpenAlex title must be text")
    for field in ("ids", "primary_location", "best_oa_location"):
        if raw.get(field) is not None and not isinstance(raw[field], dict):
            raise LiveParseError(f"Invalid OpenAlex {field}")
    if raw.get("locations") is not None and not isinstance(raw["locations"], list):
        raise LiveParseError("Invalid OpenAlex locations")
    authorships = raw.get("authorships") or []
    if not isinstance(authorships, list):
        raise LiveParseError("Invalid OpenAlex authorships")
    authors = [
        item["author"]["display_name"]
        for item in authorships
        if isinstance(item, dict)
        and isinstance(item.get("author"), dict)
        and isinstance(item["author"].get("display_name"), str)
    ]
    aliases = []
    locations = [
        *(raw.get("locations") or []),
        raw.get("primary_location"),
        raw.get("best_oa_location"),
    ]
    for location in locations:
        if isinstance(location, dict):
            for field in ("landing_page_url", "pdf_url"):
                value = location.get(field)
                arxiv = arxiv_identifier(value) if isinstance(value, str) else None
                if arxiv:
                    aliases.append("arxiv:" + arxiv[0])
    doi = raw.get("doi") or (raw.get("ids") or {}).get("doi")
    if doi is not None:
        if not isinstance(doi, str):
            raise LiveParseError("Invalid OpenAlex DOI")
        doi_kind, normalized = _identifier(doi)
        if doi_kind != "doi":
            raise LiveParseError("Invalid OpenAlex DOI")
        doi = normalized
        if doi.startswith("10.48550/arxiv."):
            arxiv = arxiv_identifier(doi.split("10.48550/arxiv.", 1)[1])
            if arxiv:
                aliases.append("arxiv:" + arxiv[0])
    publication_date = raw.get("publication_date")
    if publication_date is not None:
        try:
            date.fromisoformat(publication_date)
        except (TypeError, ValueError):
            raise LiveParseError("Invalid OpenAlex publication date") from None
    source = (raw.get("primary_location") or {}).get("source") or {}
    year = raw.get("publication_year")
    if not isinstance(source, dict) or (year is not None and type(year) is not int):
        raise LiveParseError("Invalid OpenAlex source or publication year")
    relevance = raw.get("relevance_score")
    if relevance is None:
        relevance = 0.0
    if type(relevance) not in (int, float) or not math.isfinite(relevance):
        raise LiveParseError("Invalid OpenAlex relevance score")
    try:
        abstract = reconstruct_abstract(raw.get("abstract_inverted_index"))
    except _IncompleteAbstractError:
        # A missing abstract must not discard otherwise valid citation metadata.
        # Do not join across absent positions and manufacture a verbatim phrase.
        abstract = ""
    return PaperNode(
        paper_id="oa:" + identifier,
        title=_text(title),
        authors=authors,
        year=year,
        pub_date=publication_date,
        venue=source.get("display_name") or "",
        doi=doi,
        abstract=abstract,
        cited_by_count=count,
        references=sorted({"oa:" + _identifier(ref)[1] for ref in references}),
        aliases=sorted(set(aliases)),
        raw_score=float(relevance),
        work_type=raw.get("type") if isinstance(raw.get("type"), str) else "",
    )


def parse_arxiv_feed(body: bytes) -> tuple[list[dict], Optional[int]]:
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        raise LiveParseError("Invalid arXiv Atom response") from None
    if root.tag != "{" + _ATOM["a"] + "}feed":
        raise LiveParseError("Expected an arXiv Atom feed")
    total_text = root.findtext("o:totalResults", namespaces=_ATOM)
    try:
        total = int(total_text) if total_text is not None else None
        if total is not None and total < 0:
            raise ValueError
    except ValueError:
        raise LiveParseError("Invalid arXiv result count") from None
    entries = []
    for entry in root.findall("a:entry", _ATOM):
        identifier = arxiv_identifier(entry.findtext("a:id", "", _ATOM))
        if identifier is None:
            raise LiveParseError("arXiv entry has no recognized article ID")
        published = entry.findtext("a:published", "", _ATOM)[:10]
        try:
            date.fromisoformat(published)
        except ValueError:
            raise LiveParseError("Invalid arXiv publication date") from None
        entries.append(
            {
                "id": identifier[0],
                "version": identifier[1],
                "title": _text(entry.findtext("a:title", "", _ATOM)),
                "abstract": _text(entry.findtext("a:summary", "", _ATOM)),
                "authors": [
                    _text(author.findtext("a:name", "", _ATOM))
                    for author in entry.findall("a:author", _ATOM)
                ],
                "published": published,
                "updated": entry.findtext("a:updated", "", _ATOM),
                "doi": entry.findtext("s:doi", "", _ATOM),
            }
        )
    return entries, total


def normalize_arxiv_html(
    body: bytes, paper_id: str
) -> tuple[list[SectionPassage], str]:
    soup = BeautifulSoup(body, "html.parser")
    article = soup.select_one("article.ltx_document")
    if article is None:
        raise LiveParseError("HTML does not contain an article body")
    if (
        soup.title is not None
        and _text(soup.title.get_text()).casefold() == "no content available"
        and not article.get_text(strip=True)
        and not article.find()
    ):
        raise _HTMLUnavailableError(
            "Provider explicitly reports no HTML content available"
        )
    for element in article.select(
        "script,style,nav,footer,.ltx_bibliography,.ltx_abstract,[hidden],[aria-hidden='true']"
    ):
        element.decompose()
    for formula in article.find_all("math"):
        annotation = formula.find("annotation", attrs={"encoding": "application/x-tex"})
        replacement = (
            annotation.get_text(" ", strip=True)
            if annotation
            else formula.get("alttext") or formula.get_text(" ", strip=True)
        )
        formula.replace_with(" " + replacement + " ")
    for image in article.find_all("img"):
        image.replace_with(" " + (image.get("alt") or "") + " ")
    # Hierarchical heading stack: "2 Related Work > 2.1 KV Cache Eviction" so that
    # downstream retrieval preserves every ancestor section, not only the last heading.
    heading_stack: list[tuple[int, str]] = []
    heading = "Body"
    passages = []
    texts = []
    offset = 0
    block_tags = {"p", "li", "figcaption", "caption", "tr"}
    for element in article.find_all(
        ["h2", "h3", "h4", "h5", "h6", *sorted(block_tags)]
    ):
        if element.name.startswith("h"):
            title = _text(element.get_text(" ", strip=True))
            if title:
                level = int(element.name[1])
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                heading = " > ".join(text for _, text in heading_stack)
            continue
        if any(
            parent.name in block_tags
            for parent in element.parents
            if parent is not article
        ):
            continue
        if element.name == "tr":
            cells = [
                _text(cell.get_text(" ", strip=True))
                for cell in element.find_all(["th", "td"], recursive=False)
            ]
            text = " | ".join(c for c in cells if c) or _text(
                element.get_text(" ", strip=True)
            )
        else:
            text = _text(element.get_text(" ", strip=True))
        if not text:
            continue
        if texts:
            offset += 2
        passages.append(
            SectionPassage(
                paper_id,
                heading,
                text,
                PassageSourceScope.FULLTEXT,
                len(passages),
                offset,
            )
        )
        texts.append(text)
        offset += len(text)
    if not passages:
        raise LiveParseError("Article HTML contains no supported body passages")
    return passages, "\n\n".join(texts)


class LiveBackend(CorpusBackend):
    skip_zero_citation_foundations = True
    # Store access is serialized by LiveStore.lock and request pacing is
    # thread-safe, so independent acquisition calls may overlap in flight.
    thread_safe_acquisition = True

    def __init__(
        self,
        cache_path: str | Path = "data/cache/live.sqlite3",
        mailto: Optional[str] = None,
        api_key: Optional[str] = None,
        *,
        cache_ttl_seconds: float = 86400,
        timeout: float = 20,
        max_retries: int = 2,
        max_pages: int = 100,
        include_arxiv_search: bool = True,
        transport: Callable[
            [str, Mapping[str, str], float], HTTPResponse
        ] = urllib_transport,
        slot: Callable[[str], ContextManager] = request_slot,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        openalex_select: bool = True,
    ) -> None:
        if (
            type(max_pages) is not int
            or max_pages <= 0
            or type(include_arxiv_search) is not bool
            or type(openalex_select) is not bool
        ):
            raise ValueError(
                "max_pages must be positive; include_arxiv_search and openalex_select boolean"
            )
        self.store = LiveStore(cache_path, clock)
        self.http = CachedHTTPClient(
            self.store,
            api_key=api_key,
            mailto=mailto,
            timeout=timeout,
            ttl=cache_ttl_seconds,
            max_retries=max_retries,
            transport=transport,
            slot=slot,
            sleeper=sleeper,
        )
        self.ttl = cache_ttl_seconds
        self.max_pages = max_pages
        self.include_arxiv_search = include_arxiv_search
        # `select=` trims OpenAlex payloads for work/batch/citing lookups. Cache keys are
        # URL-based, so offline replays of pre-`select` caches pass `openalex_select=False`.
        self.openalex_select = openalex_select
        self._upgraded_documents: dict[tuple[str, str], dict] = {}

    def close(self) -> None:
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _canonical(self, identifier: str) -> str:
        current = identifier
        seen = set()
        while current not in seen:
            seen.add(current)
            target = self.store.get_json("aliases", _alias_key(current))
            if target is None or target == current:
                return current
            current = target
        raise LiveParseError("Alias cycle in persistent cache")

    def _cached(self, identifier: str) -> Optional[PaperNode]:
        canonical = self._canonical(identifier)
        value = self.store.get_json("papers", canonical)
        if value is None:
            return None
        node = PaperNode(**value)
        node.code_urls = sorted(
            set(node.code_urls) | set(self.store.get_json("code_urls", canonical) or [])
        )
        for alias in [*node.aliases, *([node.doi] if node.doi else [])]:
            target = self.store.get_json("aliases", _alias_key(alias))
            if target is not None and self._canonical(target) != canonical:
                return self._save(node, identifier)
        return node

    def _save(self, node: PaperNode, *identifiers: str) -> PaperNode:
        node = deepcopy(node)
        original_id = node.paper_id
        canonical = self._canonical(original_id)
        identities = [*node.aliases, *identifiers, *([node.doi] if node.doi else [])]
        targets = []
        for identity in identities:
            if _identifier(identity)[0] == "title":
                continue
            target = self.store.get_json("aliases", _alias_key(identity))
            if target is not None:
                targets.append(self._canonical(target))
        # Keep a previously chosen canonical ID; a shared typed identity may also
        # repair legacy caches that once assigned the same arXiv ID twice.
        if canonical == original_id:
            canonical = next(
                (target for target in targets if target != original_id), canonical
            )
        absorbed = {original_id, *targets} - {canonical}
        known_aliases = set()
        overlay_present = False

        def attach(other):
            nonlocal node
            other = deepcopy(other)
            if other.paper_id != canonical:
                other.aliases = sorted(set(other.aliases) | {other.paper_id})
                other.paper_id = canonical
            node = merge_paper_nodes(node, other)

        if node.paper_id != canonical:
            node.aliases = sorted(set(node.aliases) | {node.paper_id})
            node.paper_id = canonical
        for target in sorted({canonical, *absorbed}):
            known_aliases.update(self.store.get_json("known_aliases", target) or [])
            if absorbed:
                previous = self.store.get_json("papers", target)
                if previous is not None:
                    old_node = PaperNode(**previous)
                    old_node.code_urls = sorted(
                        set(old_node.code_urls)
                        | set(self.store.get_json("code_urls", target) or [])
                    )
                    attach(old_node)
            overlay = self.store.get_json("merges", target)
            if overlay is not None:
                attach(PaperNode(**overlay))
                overlay_present = True
        known_aliases.update(absorbed)
        for identifier in identifiers:
            kind, value = _identifier(identifier)
            if kind in ("oa", "arxiv") and kind + ":" + value != canonical:
                known_aliases.add(kind + ":" + value)
        node.aliases = sorted((set(node.aliases) | known_aliases) - {canonical})
        node.references = sorted(set(node.references))
        aliases = [canonical, *node.aliases, *identifiers]
        if node.doi:
            aliases.append(node.doi)
        entries = [
            ("papers", canonical, node.to_dict(), self.ttl),
            ("known_aliases", canonical, node.aliases, None),
            *[("aliases", _alias_key(alias), canonical, None) for alias in aliases],
        ]
        if absorbed or overlay_present:
            entries.append(("merges", canonical, node.to_dict(), None))
        self.store.put_json_many(entries)
        return deepcopy(node)

    def _coalesce_nodes(self, nodes):
        nodes = list(nodes)
        for node in nodes:
            self._cached(node.paper_id)
        return list(
            {
                current.paper_id: current
                for node in nodes
                if (current := self._cached(node.paper_id)) is not None
            }.values()
        )

    def _source(
        self,
        paper_id: str,
        url: str,
        kind: str,
        *,
        version: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> None:
        provenance = self.http.provenance(url)
        record = {
            **provenance,
            "attempted_at": self.store.clock(),
            "source_url": provenance.get("source_url", url),
            "kind": kind,
            "document_version": version,
            "reason": reason,
        }
        key = hashlib.sha256((url + "\n" + str(reason)).encode("utf-8")).hexdigest()
        self.store.put_json("sources:" + paper_id, key, record)

    def get_source_records(self, paper_id: str) -> list[dict]:
        canonical = self._canonical(paper_id)
        node = self._cached(canonical)
        identifiers = {
            canonical,
            *(self.store.get_json("known_aliases", canonical) or []),
            *(node.aliases if node else []),
        }
        records = {}
        for identifier in identifiers:
            for record in self.store.values("sources:" + identifier):
                records[json.dumps(record, sort_keys=True)] = record
        return [records[key] for key in sorted(records)]

    def _work(self, raw: dict, source_url: str, *identifiers: str) -> PaperNode:
        try:
            node = self._save(parse_openalex_work(raw), *identifiers)
        except LiveParseError:
            self.http.evict(source_url)
            raise
        self._source(
            node.paper_id,
            source_url,
            "openalex_metadata",
            version=raw.get("updated_date"),
            reason=(
                "abstract_not_reconstructable; text_withheld"
                if raw.get("abstract_inverted_index") and not node.abstract
                else None
            ),
        )
        return node

    def _selected(self, params: Mapping[str, str]) -> dict:
        """Add the OpenAlex `select=` field list when enabled (work/batch/citing lookups)."""
        values = dict(params)
        if self.openalex_select:
            values["select"] = OPENALEX_WORK_SELECT
        return values

    def _list_query(self, params: Mapping[str, str], limit: int) -> dict:
        return dict(params, corpus="all", per_page=min(limit, 100), cursor="*")

    def _single(self, endpoint: str, *identifiers: str) -> Optional[PaperNode]:
        base = OPENALEX + "/" + quote(endpoint, safe=":/")
        params = self._selected({})
        raw = self.http.get_json(base, params or None)
        url = self.http.url(base, params)
        return self._work(raw, url, *identifiers) if raw is not None else None

    def _list(self, params: Mapping[str, str], limit: int) -> PagedResult[PaperNode]:
        if limit == 0:
            return PagedResult(
                [], truncated=True, source_note="requested_limit=0; not fetched"
            )
        query = self._list_query(params, limit)
        nodes: dict[str, PaperNode] = {}
        raw_seen = 0
        total = None
        notes = []
        seen_cursors = set()
        complete = False
        for _ in range(self.max_pages):
            cursor = query["cursor"]
            if cursor in seen_cursors:
                raise LiveParseError("OpenAlex repeated a pagination cursor")
            seen_cursors.add(cursor)
            raw = self.http.get_json(OPENALEX, query)
            if (
                raw is None
                or not isinstance(raw.get("results"), list)
                or not isinstance(raw.get("meta"), dict)
            ):
                raise LiveParseError("Invalid OpenAlex list response")
            total = raw["meta"].get("count")
            if type(total) is not int or total < 0:
                raise LiveParseError("OpenAlex list lacks a nonnegative result count")
            source_url = self.http.url(OPENALEX, query)
            try:
                merged_aliases = _merged_openalex_aliases(raw["meta"])
            except LiveParseError:
                self.http.evict(source_url)
                raise
            for record in raw["results"]:
                raw_id = record.get("id") if isinstance(record, dict) else None
                identity = (
                    "oa:" + _identifier(raw_id)[1] if isinstance(raw_id, str) else ""
                )
                node = self._work(record, source_url, *merged_aliases.get(identity, []))
                nodes[node.paper_id] = node
            raw_seen += len(raw["results"])
            next_cursor = raw["meta"].get("next_cursor")
            if raw_seen >= total:
                complete = True
                break
            if not next_cursor:
                notes.append(
                    "upstream result count exceeds the returned scope without a continuation cursor"
                )
                break
            if len(nodes) >= limit:
                break
            if not self.http.api_key:
                notes.append("cursor_requires_api_key; only first cursor page observed")
                break
            query["cursor"] = next_cursor
        else:
            notes.append("max_pages observation budget reached")
        items = self._coalesce_nodes(nodes.values())
        truncated = not complete or len(items) > limit
        if truncated:
            notes.insert(
                0, f"openalex_observation={len(items)}/{total}; requested_limit={limit}"
            )
        estimate = (
            len(items) if complete else (total if len(items) == raw_seen else None)
        )
        return PagedResult(
            items[:limit],
            truncated=truncated,
            total_estimate=estimate,
            source_note="; ".join(notes)
            or "openalex_complete_for_query; local provider scope",
        )

    def _arxiv(
        self, params: Mapping[str, object]
    ) -> tuple[list[dict], Optional[int], str]:
        response = self.http.get(ARXIV_API, params)
        if response.status != 200:
            raise LiveRequestError("export.arxiv.org", response.status)
        try:
            entries, total = parse_arxiv_feed(response.body)
        except LiveParseError:
            self.http.evict(ARXIV_API, params)
            raise
        url = self.http.url(ARXIV_API, params)
        for entry in entries:
            self._source(
                "arxiv:" + entry["id"],
                url,
                "arxiv_metadata",
                version=entry["version"] or None,
            )
        return entries, total, url

    def _attach_arxiv(self, node: PaperNode, entry: dict) -> PaperNode:
        node = deepcopy(node)
        identifier = "arxiv:" + entry["id"]
        node.aliases = sorted(set(node.aliases) | {identifier})
        if not node.abstract:
            node.abstract = entry["abstract"]
        if node.pub_date is None or entry["published"] < node.pub_date:
            node.pub_date = entry["published"]
            node.year = int(entry["published"][:4])
        node.code_urls = sorted(
            set(node.code_urls) | set(extract_code_urls(entry["abstract"]))
        )
        saved = self._save(node, identifier)
        for record in self.store.values("sources:" + identifier):
            key = hashlib.sha256(
                json.dumps(record, sort_keys=True).encode("utf-8")
            ).hexdigest()
            self.store.put_json("sources:" + saved.paper_id, key, record)
        return saved

    def _resolve(self, identifier: str) -> Optional[PaperNode]:
        cached = self._cached(identifier)
        if cached is not None:
            return cached
        canonical = self._canonical(identifier)
        kind, value = _identifier(canonical)
        if kind == "oa":
            return self._single(value, identifier)
        if kind == "doi":
            return self._single("doi:" + value, identifier)
        if kind == "arxiv":
            node = self._single("arxiv:" + value, identifier)
            if node is not None:
                return node
            entries, _, _ = self._arxiv({"id_list": value, "max_results": 1})
            if not entries:
                return None
            raise LiveMetadataUnavailableError(
                f"arxiv:{value} exists, but OpenAlex graph metadata is unavailable; citation count is unknown"
            )
        if re.match(r"^(?:s2|doris):", identifier, re.I):
            raise LiveMetadataUnavailableError(
                "LiveBackend cannot resolve this namespace without a registered alias"
            )
        page = self._list(
            self._selected(
                {"search.title.exact": '"' + value.replace('"', " ") + '"'}
            ),
            100,
        )
        matches = {
            node.paper_id: node
            for node in page.items
            if _title_key(node.title) == _title_key(value)
        }
        if len(matches) > 1:
            coalesced = _coalesce_same_work_title_matches(list(matches.values()))
            if coalesced is not None:
                for other_id in sorted(set(matches) - {coalesced.paper_id}):
                    coalesced.aliases = sorted(
                        (set(coalesced.aliases) | {other_id}) - {coalesced.paper_id}
                    )
                self.register_alias_merge(coalesced.paper_id, coalesced)
                return self._save(coalesced, identifier)
            raise AmbiguousPaperError(
                "Exact title matches multiple works; use an identifier"
            )
        if page.truncated:
            raise LiveMetadataUnavailableError(
                "Title lookup is incomplete; use a DOI or arXiv/OpenAlex ID"
            )
        if not matches:
            return None
        return self._save(next(iter(matches.values())), identifier)

    def _cached_for_arxiv_entry(self, entry: Mapping[str, Any]) -> Optional[PaperNode]:
        node = self._cached("arxiv:" + entry["id"])
        if node is not None:
            return node
        raw_doi = entry.get("doi")
        if isinstance(raw_doi, str) and raw_doi.strip():
            kind, norm_doi = _identifier(raw_doi)
            if kind == "doi":
                by_doi = self._cached(norm_doi)
                if by_doi is not None:
                    return by_doi
        return self._cached("10.48550/arxiv." + entry["id"].lower())

    def _warm_arxiv_entries_batch(self, entries: Sequence[Mapping[str, Any]]) -> bool:
        """Batch-warm >=2 uncached arXiv search hits via landing URLs and DOIs before `_single`.

        Returns `True` when all batch filter queries completed without truncation, allowing
        callers to skip redundant per-entry `/works/arxiv:...` 404 requests for brand-new
        unindexed preprints.
        """
        uncached = [e for e in entries if self._cached_for_arxiv_entry(e) is None]
        if len(uncached) < 2:
            return False
        complete = True
        landing_urls = list(
            dict.fromkeys(
                url
                for e in uncached
                for url in (
                    "https://arxiv.org/abs/" + e["id"],
                    "http://arxiv.org/abs/" + e["id"],
                )
            )
        )
        for start in range(0, len(landing_urls), 100):
            chunk = landing_urls[start : start + 100]
            page = self._list(
                self._selected({"filter": "locations.landing_page_url:" + "|".join(chunk)}),
                len(chunk),
            )
            if page.truncated:
                complete = False

        still_uncached = [e for e in uncached if self._cached_for_arxiv_entry(e) is None]
        if not still_uncached:
            return True
        doi_values: list[str] = []
        for e in still_uncached:
            raw_doi = e.get("doi")
            if isinstance(raw_doi, str) and raw_doi.strip():
                kind, norm_doi = _identifier(raw_doi)
                if kind == "doi":
                    doi_values.append(norm_doi)
            doi_values.append("10.48550/arxiv." + e["id"].lower())
        unique_dois = list(dict.fromkeys(doi_values))
        for start in range(0, len(unique_dois), 100):
            chunk = unique_dois[start : start + 100]
            page = self._list(self._selected({"filter": "doi:" + "|".join(chunk)}), len(chunk))
            if page.truncated:
                complete = False
        return complete

    def resolve_papers(self, identifiers: Sequence[str]) -> dict[str, PaperNode]:
        originals = _inputs(identifiers)
        uncached_oa = [
            raw
            for raw in originals
            if self._cached(raw) is None and _identifier(self._canonical(raw))[0] == "oa"
        ]
        prefetched_oa: dict[str, PaperNode] = {}
        prefetched_oa_inputs: set[str] = set()
        if len({_identifier(self._canonical(raw))[1] for raw in uncached_oa}) >= 2:
            prefetched_oa = self.get_papers_batch(uncached_oa)
            prefetched_oa_inputs = set(uncached_oa)
        result = {}
        for original in originals:
            if original in prefetched_oa_inputs:
                node = prefetched_oa.get(original)
            else:
                node = self._resolve(original)
            if node is not None:
                result[original] = node
        return result

    def get_papers_batch(self, paper_ids: Sequence[str]) -> dict[str, PaperNode]:
        originals = _inputs(paper_ids)
        missing = sorted(
            {
                _identifier(self._canonical(raw))[1]
                for raw in originals
                if self._cached(raw) is None
                and _identifier(self._canonical(raw))[0] == "oa"
            }
        )
        completely_observed = set()
        for start in range(0, len(missing), 100):
            chunk = missing[start : start + 100]
            params = self._selected({"filter": "ids.openalex:" + "|".join(chunk)})
            url = self.http.url(OPENALEX, self._list_query(params, len(chunk)))
            page = self._list(params, len(chunk))
            absent = [value for value in chunk if self._cached("oa:" + value) is None]
            provenance = self.http.provenance(url)
            if (
                not page.truncated
                and absent
                and self.store.clock() - provenance.get("fetched_at", 0) >= 600
            ):
                # An old cached list must not conceal a newly available record.
                self.http.evict(url)
                page = self._list(params, len(chunk))
            expected = {self._canonical("oa:" + value) for value in chunk}
            if any(node.paper_id not in expected for node in page.items):
                self.http.evict(url)
                raise LiveParseError("ID-filter response contains an unrequested work")
            if not page.truncated:
                completely_observed.update(chunk)
                for value in chunk:
                    if self._cached("oa:" + value) is None:
                        self._source(
                            "oa:" + value,
                            url,
                            "openalex_id_lookup",
                            reason="not_returned_by_complete_id_filter",
                        )
        result = {}
        for original in originals:
            node = self._cached(original)
            kind, value = _identifier(self._canonical(original))
            if node is None and not (kind == "oa" and value in completely_observed):
                node = self._resolve(original)
            if node is not None:
                result[original] = node
        return result

    def search_papers(
        self, query: str, limit: int = 50, date_to: Optional[str] = None
    ) -> PagedResult[PaperNode]:
        _limit_and_date(limit, date_to)
        if not isinstance(query, str):
            raise ValueError("query must be text")
        if not query.strip():
            return PagedResult([], total_estimate=0, source_note="empty_query")
        if limit == 0:
            return PagedResult(
                [], truncated=True, source_note="requested_limit=0; not fetched"
            )
        notes = []
        failures = []
        pages = []
        params = {"search": query}
        if date_to:
            params["filter"] = "to_publication_date:" + date_to
        try:
            page = self._list(params, limit)
            pages.append(page.items)
            if page.truncated:
                notes.append(page.source_note)
        except LiveBackendError as error:
            failures.append(error)
            notes.append("openalex_search_failed: " + str(error))
        if self.include_arxiv_search and (date_to is None or date_to >= "1991-01-01"):
            terms = re.findall(r"[\w.\-]+", query)
            expression = " AND ".join('all:"' + term + '"' for term in terms)
            if date_to:
                expression += (
                    " AND submittedDate:[199101010000 TO "
                    + date_to.replace("-", "")
                    + "2359]"
                )
            try:
                entries, total, _ = self._arxiv(
                    {
                        "search_query": expression,
                        "start": 0,
                        "max_results": min(limit, 15),
                        "sortBy": "relevance",
                    }
                )
                batch_complete = self._warm_arxiv_entries_batch(entries)
                arxiv_nodes = []
                for entry in entries:
                    node = self._cached_for_arxiv_entry(entry)
                    if node is None and not batch_complete:
                        node = self._single("arxiv:" + entry["id"])
                    if node is None:
                        notes.append("arxiv_graph_metadata_unavailable:" + entry["id"])
                        continue
                    arxiv_nodes.append(self._attach_arxiv(node, entry))
                pages.append(arxiv_nodes)
                if total is None or total > len(entries):
                    notes.append(
                        f"arxiv_observation={len(entries)}/{total if total is not None else '?'}"
                    )
            except LiveBackendError as error:
                failures.append(error)
                notes.append("arxiv_search_failed: " + str(error))
        nodes = {}
        scores: dict[str, float] = {}
        for page in pages:
            for rank, node in enumerate(self._coalesce_nodes(page), 1):
                if date_to and node.pub_date and node.pub_date > date_to:
                    continue
                nodes[node.paper_id] = node
                scores[node.paper_id] = scores.get(node.paper_id, 0.0) + 1 / (60 + rank)
        if not nodes and failures:
            raise failures[0]
        if not nodes and any(
            note.startswith("arxiv_graph_metadata_unavailable") for note in notes
        ):
            raise LiveMetadataUnavailableError(
                "Search found arXiv entries but no representable graph metadata"
            )
        ranked = sorted(
            nodes.values(), key=lambda node: (-scores[node.paper_id], node.paper_id)
        )
        if len(ranked) > limit:
            notes.append(
                f"federated_output_limit={limit}/{len(ranked)} observed canonical candidates"
            )
        result = deepcopy(ranked[:limit])
        for node in result:
            node.raw_score = scores[node.paper_id]
        return PagedResult(
            result,
            truncated=bool(notes),
            total_estimate=None if notes else len(ranked),
            source_note="live_openalex_arxiv_rrf; "
            + (
                "; ".join(notes) if notes else "complete within observed provider scope"
            ),
        )

    def get_citing_papers(
        self, paper_ids: Sequence[str], limit: int = 100, date_to: Optional[str] = None
    ) -> PagedResult[PaperNode]:
        _limit_and_date(limit, date_to)
        originals = _inputs(paper_ids)
        if not originals:
            return PagedResult([], total_estimate=0, source_note="empty_targets")
        if limit == 0:
            return PagedResult(
                [], truncated=True, source_note="requested_limit=0; not fetched"
            )
        targets = set()
        for original in originals:
            canonical = self._canonical(original)
            kind, value = _identifier(canonical)
            if kind != "oa":
                node = self._resolve(original)
                if node is None:
                    raise LiveMetadataUnavailableError(
                        "Citation target could not be resolved"
                    )
                canonical = node.paper_id
                kind, value = _identifier(canonical)
            if kind != "oa":
                raise LiveMetadataUnavailableError(
                    "Citation target has no OpenAlex graph identifier"
                )
            targets.add(value)
            cached = self._cached(canonical)
            for alias in cached.aliases if cached else []:
                alias_kind, alias_id = _identifier(alias)
                if alias_kind == "oa":
                    targets.add(alias_id)
        targets = sorted(targets)
        pages = []
        for start in range(0, len(targets), 100):
            filters = ["cites:" + "|".join(targets[start : start + 100])]
            if date_to:
                filters.append("to_publication_date:" + date_to)
            pages.append(
                self._list(
                    self._selected(
                        {
                            "filter": ",".join(filters),
                            "sort": "cited_by_count:desc,publication_date:desc",
                        }
                    ),
                    limit,
                )
            )
        merged = {
            node.paper_id: node
            for node in self._coalesce_nodes(
                node for page in pages for node in page.items
            )
            if not date_to or not node.pub_date or node.pub_date <= date_to
        }
        ranked = sorted(
            merged.values(), key=lambda node: (-node.cited_by_count, node.paper_id)
        )
        truncated = any(page.truncated for page in pages) or len(ranked) > limit
        estimate = (
            len(ranked)
            if not truncated
            else (pages[0].total_estimate if len(pages) == 1 else None)
        )
        notes = [page.source_note for page in pages if page.truncated]
        if len(pages) > 1 and truncated:
            notes.append(
                "chunked_union_total_unknown; overlapping citation counts are not added"
            )
        if len(ranked) > limit:
            notes.append(
                f"union_output_limit={limit}/{len(ranked)} observed canonical candidates"
            )
        return PagedResult(
            deepcopy(ranked[:limit]),
            truncated=truncated,
            total_estimate=estimate,
            source_note="live_citing_union; "
            + (
                "; ".join(notes) if notes else "complete within observed provider scope"
            ),
        )

    def register_alias_merge(self, canonical_id: str, merged_node: PaperNode) -> None:
        if canonical_id != merged_node.paper_id:
            raise ValueError("merged_node.paper_id must equal canonical_id")
        if self._canonical(canonical_id) != canonical_id:
            raise ValueError("canonical_id has already been absorbed into another work")
        existing = self._cached(canonical_id)
        node = (
            merge_paper_nodes(existing, merged_node)
            if existing is not None
            else deepcopy(merged_node)
        )
        aliases = [canonical_id, *node.aliases, *([node.doi] if node.doi else [])]
        self.store.put_json_many(
            [
                ("merges", canonical_id, node.to_dict(), None),
                ("papers", canonical_id, node.to_dict(), self.ttl),
                ("known_aliases", canonical_id, node.aliases, None),
                *[
                    ("aliases", _alias_key(alias), canonical_id, None)
                    for alias in aliases
                ],
            ]
        )

    def _document_key(self, paper_id: str) -> str:
        version = arxiv_identifier(paper_id)
        return self._canonical(paper_id) + "|" + (version[1] if version else "")

    def get_document_record(self, paper_id: str) -> Optional[dict]:
        return self.store.get_json("documents", self._document_key(paper_id))

    def get_paper_passages(self, paper_id: str) -> PagedResult[SectionPassage]:
        _inputs([paper_id])
        node = self._resolve(paper_id)
        if node is None:
            raise LiveMetadataUnavailableError(
                "Paper metadata unavailable for passage lookup"
            )
        key = self._document_key(paper_id)
        cached = self.store.get_json("documents", key)
        if cached is not None:
            return self._passage_result(self._upgrade_legacy_document(key, cached))
        requested = arxiv_identifier(paper_id)
        arxiv_ids = sorted(
            {
                parsed[0]
                for alias in (paper_id, *node.aliases)
                if (parsed := arxiv_identifier(alias))
            }
        )
        failures = []
        attempts = []
        for arxiv_id in arxiv_ids:
            version = requested[1] if requested and requested[0] == arxiv_id else ""
            urls = [("https://arxiv.org/html/" + arxiv_id + version, version or None)]
            if not version:
                urls.append(
                    (
                        "https://ar5iv.labs.arxiv.org/html/" + arxiv_id,
                        "ar5iv_single_version_unverified",
                    )
                )
            for url, version_label in urls:
                try:
                    response = self.http.get(url)
                    if response.status in (404, 410):
                        self._source(
                            node.paper_id,
                            url,
                            "fulltext_attempt",
                            version=version_label,
                            reason="not_available",
                        )
                        attempts.append("html_not_available:" + urlsplit(url).netloc)
                        continue
                    resp_path = urlsplit(response.url).path
                    if re.match(r"^/(?:abs|pdf|format|src)/", resp_path):
                        raise _HTMLUnavailableError(
                            "Provider redirected HTML request to non-HTML landing page"
                        )
                    if b"ltx_document" not in response.body and re.search(
                        rb"HTML is not available for (?:this|the) source",
                        response.body,
                        re.I,
                    ):
                        raise _HTMLUnavailableError(
                            "Provider explicitly reports HTML unavailable for source"
                        )
                    passages, normalized = normalize_arxiv_html(
                        response.body, node.paper_id
                    )
                    observed = arxiv_identifier(response.url)
                    if version and (observed is None or observed[1] != version):
                        raise LiveParseError(
                            "Requested HTML revision was not confirmed by the final URL"
                        )
                    if observed and observed[1]:
                        version_label = observed[1]
                    self._source(
                        node.paper_id, url, "fulltext_html", version=version_label
                    )
                    record = {
                        **self.http.provenance(url),
                        "paper_id": node.paper_id,
                        "document_version": version_label,
                        "normalization_version": NORMALIZATION_VERSION,
                        "normalized_text": normalized,
                        "passages": [item.to_dict() for item in passages],
                        "source_note": "fulltext; " + "; ".join(attempts),
                    }
                    self.store.put_json("documents", key, record, self.ttl)
                    links = [
                        link.get("href", "")
                        for link in BeautifulSoup(response.body, "html.parser").select(
                            "article a[href]"
                        )
                    ]
                    code_urls = (
                        set(node.code_urls)
                        | set(extract_code_urls(" ".join(links)))
                        | set(extract_code_urls(normalized))
                    )
                    if code_urls:
                        self.store.put_json(
                            "code_urls", node.paper_id, sorted(code_urls)
                        )
                    return self._passage_result(record)
                except _HTMLUnavailableError:
                    self._source(
                        node.paper_id,
                        url,
                        "fulltext_attempt",
                        version=version_label,
                        reason="explicit_no_html_content",
                    )
                    self.http.cap_cache_lifetime(url, 600)
                    attempts.append(
                        "html_explicitly_unavailable:" + urlsplit(url).netloc
                    )
                except LiveBackendError as error:
                    failures.append(error)
                    self._source(
                        node.paper_id,
                        url,
                        "fulltext_attempt",
                        version=version_label,
                        reason=type(error).__name__,
                    )
                    attempts.append("html_failed:" + type(error).__name__)
                    if isinstance(error, LiveParseError):
                        self.http.evict(url)
        if failures:
            raise failures[0]
        reason = "; ".join(attempts) if arxiv_ids else "no_supported_arxiv_html_source"
        abstract = _text(node.abstract)
        if not abstract and any(
            source.get("reason") == "abstract_not_reconstructable; text_withheld"
            for source in self.get_source_records(node.paper_id)
        ):
            reason += "; openalex_abstract_withheld_incomplete"
        passages = (
            [
                SectionPassage(
                    node.paper_id,
                    "Abstract",
                    abstract,
                    PassageSourceScope.ABSTRACT_FALLBACK,
                )
            ]
            if abstract
            else []
        )
        record = {
            "paper_id": node.paper_id,
            "source_url": None,
            "document_version": "metadata_snapshot",
            "normalization_version": "citelode-abstract-v1",
            "normalized_text": abstract,
            "sha256": hashlib.sha256(abstract.encode("utf-8")).hexdigest(),
            "passages": [item.to_dict() for item in passages],
            "source_note": ("abstract_fallback" if abstract else "no_text_available")
            + "; "
            + reason,
        }
        self.store.put_json("documents", key, record, min(self.ttl, 600))
        return self._passage_result(record)

    def _upgrade_legacy_document(self, key: str, record: dict) -> dict:
        """
        Re-derive hierarchical section titles for documents normalized by a legacy HTML
        parser, using only the cached HTML bytes (no network). The upgrade is accepted only
        if the normalized text and every passage text/offset are byte-identical, so offset
        validation is unaffected; otherwise the cached record is returned unchanged.
        """
        if record.get("normalization_version") not in _LEGACY_HTML_NORMALIZATIONS:
            return record
        source_url = record.get("source_url")
        digest = record.get("sha256")
        if not isinstance(source_url, str) or not isinstance(digest, str):
            return record
        memo_key = (key, digest)
        if memo_key in self._upgraded_documents:
            return self._upgraded_documents[memo_key]
        upgraded = record
        try:
            hit = self.http.cached_response(
                source_url, include_expired=True, expected_sha256=digest
            )
            if hit is not None:
                passages, normalized = normalize_arxiv_html(
                    hit[0].body, record["paper_id"]
                )
                old = record.get("passages") or []
                if normalized == record.get("normalized_text") and len(old) == len(
                    passages
                ) and all(
                    raw.get("text") == item.text
                    and raw.get("char_offset") == item.char_offset
                    for raw, item in zip(old, passages)
                ):
                    upgraded = dict(
                        record,
                        normalization_version=NORMALIZATION_VERSION,
                        passages=[
                            dict(raw, section_title=item.section_title)
                            for raw, item in zip(old, passages)
                        ],
                    )
        except LiveBackendError:
            upgraded = record
        self._upgraded_documents[memo_key] = upgraded
        return upgraded

    @staticmethod
    def _passage_result(record: dict) -> PagedResult[SectionPassage]:
        items = []
        for raw in record["passages"]:
            values = dict(raw, source_scope=PassageSourceScope(raw["source_scope"]))
            passage = SectionPassage(**values)
            if (
                record["normalized_text"][
                    passage.char_offset : passage.char_offset + len(passage.text)
                ]
                != passage.text
            ):
                raise LiveParseError(
                    "Cached passage offset does not match normalized document"
                )
            items.append(passage)
        return PagedResult(
            items, total_estimate=len(items), source_note=record["source_note"]
        )
