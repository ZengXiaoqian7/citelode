"""
Frozen Core Data Contracts & CorpusBackend Protocol (`src/contracts.py`).

Core invariants across `LiveBackend`, `SnapshotBackend`, and `FixtureBackend`:
1. Canonical ID Namespace:
   - Prefixed IDs: `oa:W...`, `s2:...`, `arxiv:...`.
   - Deduplication in Tool 1 NEVER mints synthetic IDs. It keeps the highest-priority
     graph ID (`oa` > `s2` > `arxiv`), appends secondary IDs into `PaperNode.aliases`,
     and calls `backend.register_alias_merge(canonical_id, merged_node)`.
2. Passage Normalization Single Ownership:
   - Native arXiv / `ar5iv` HTML (`citelode-html-v2` hierarchical section paths) and
     abstract fallback happen inside `CorpusBackend.get_paper_passages`, returning clean
     `SectionPassage` items with explicit `source_scope`.
3. Explicit Pagination & Truncation Metadata:
   - Search and citation queries return `PagedResult[T]` recording `truncated`,
     `fetched_count`, and `total_estimate` rather than hiding partial views.
4. Honest Lexical Evidence Status & Zero-Text Isolation:
   - `EvidenceStatus` distinguishes `MATCH_FOUND` (`HIT`), `NO_MATCH_IN_FULLTEXT`
     (`FT_MISS`), and `ABSTRACT_ONLY_NO_MATCH` (`ABS_MISS`) on searchable papers, while
     papers with neither fulltext nor abstract (or per-paper backend errors) are strictly
     isolated into `unavailable_papers` (`NO_TEXT`).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, Generic, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")

# Priority order when merging duplicate records of the same work (lower index = higher priority)
ID_NAMESPACE_PRIORITY: Tuple[str, ...] = ("oa:", "s2:", "doris:", "arxiv:")

CODE_URL_PATTERN = re.compile(
    r"https?://(?:www\.)?(?:github\.com|huggingface\.co)/[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+"
)


def choose_canonical_id(id_a: str, id_b: str) -> Tuple[str, str]:
    """Return `(canonical_id, secondary_alias_id)` without ever inventing synthetic IDs."""
    def _rank(pid: str) -> int:
        for idx, prefix in enumerate(ID_NAMESPACE_PRIORITY):
            if pid.startswith(prefix):
                return idx
        return len(ID_NAMESPACE_PRIORITY)

    if _rank(id_a) <= _rank(id_b):
        return id_a, id_b
    return id_b, id_a


def extract_code_urls(text: str) -> List[str]:
    """Passively extract GitHub / HuggingFace repository URLs from abstract or body text."""
    if not text:
        return []
    seen = dict.fromkeys(m.rstrip(".,;:)") for m in CODE_URL_PATTERN.findall(text))
    return list(seen.keys())


_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", re.IGNORECASE)
_BARE_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)


def _extract_clean_doi(value: Optional[str]) -> Optional[str]:
    raw = (value or "").strip()
    if not raw:
        return None
    cleaned = _DOI_PREFIX_RE.sub("", raw).strip()
    return cleaned if _BARE_DOI_RE.match(cleaned) else None


def build_paper_url(
    paper_id: str,
    aliases: Sequence[str] = (),
    doi: Optional[str] = None,
    explicit_url: Optional[str] = None,
) -> str:
    """Construct a clean canonical URL for downstream native Agent deep-reading handoff."""
    if explicit_url:
        return explicit_url
    all_ids = [paper_id, *aliases]
    for pid in all_ids:
        if pid.startswith("arxiv:"):
            aid = pid.split("arxiv:", 1)[1]
            return f"https://arxiv.org/abs/{aid}"
    clean_doi = _extract_clean_doi(doi)
    if clean_doi:
        return f"https://doi.org/{clean_doi}"
    for pid in all_ids:
        pid_doi = _extract_clean_doi(pid)
        if pid_doi:
            return f"https://doi.org/{pid_doi}"
    for pid in all_ids:
        if pid.startswith("oa:"):
            return f"https://openalex.org/{pid.split('oa:', 1)[1]}"
        if pid.startswith("s2:"):
            return f"https://api.semanticscholar.org/CorpusID:{pid.split('s2:', 1)[1]}"
    return ""


class PassageSourceScope(str, Enum):
    FULLTEXT = "fulltext"
    ABSTRACT_FALLBACK = "abstract_fallback"


class EvidenceStatus(str, Enum):
    MATCH_FOUND = "match_found"
    NO_MATCH_IN_FULLTEXT = "no_match_in_fulltext"
    ABSTRACT_ONLY_NO_MATCH = "abstract_only_no_match"


@dataclass
class PaperNode:
    paper_id: str
    title: str
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    pub_date: Optional[str] = None
    venue: str = ""
    abstract: str = ""
    cited_by_count: int = 0
    # Outgoing reference IDs (includes external/dangling IDs not present as full nodes)
    references: List[str] = field(default_factory=list)
    aliases: List[str] = field(default_factory=list)
    doi: Optional[str] = None
    paper_url: str = ""
    code_urls: List[str] = field(default_factory=list)
    raw_score: float = 0.0
    work_type: str = ""

    def __post_init__(self) -> None:
        if not self.paper_url:
            self.paper_url = build_paper_url(self.paper_id, self.aliases, self.doi)
        if not self.code_urls and self.abstract:
            self.code_urls = extract_code_urls(self.abstract)

    def to_dict(self) -> dict:
        return asdict(self)


def compact_paper_ref(node: PaperNode) -> str:
    """Compact deep-reading handoff, with the canonical URL as a lossless fallback."""
    url = node.paper_url or build_paper_url(node.paper_id, node.aliases, node.doi)
    if url.startswith("https://arxiv.org/abs/"):
        return "arxiv:" + url.split("/abs/", 1)[1]
    if url.startswith("https://doi.org/"):
        return "doi:" + url.split("doi.org/", 1)[1]
    return url


def merge_paper_nodes(node_a: PaperNode, node_b: PaperNode) -> PaperNode:
    """
    Deterministically merge two duplicate records of the same scholarly work
    without minting synthetic IDs, preserving all aliases, references, and URLs.
    """
    if node_a.paper_id == node_b.paper_id:
        canonical_id = node_a.paper_id
        primary, secondary = node_a, node_b
        extra_ids: List[str] = []
    else:
        canonical_id, sec_id = choose_canonical_id(node_a.paper_id, node_b.paper_id)
        primary, secondary = (
            (node_a, node_b) if canonical_id == node_a.paper_id else (node_b, node_a)
        )
        extra_ids = [sec_id]

    merged_aliases = list(
        dict.fromkeys(
            aid
            for aid in [*extra_ids, *primary.aliases, *secondary.aliases]
            if aid and aid != canonical_id
        )
    )
    merged_refs = list(dict.fromkeys([*primary.references, *secondary.references]))
    merged_codes = list(dict.fromkeys([*primary.code_urls, *secondary.code_urls]))
    doi = primary.doi or secondary.doi
    abstract = (
        primary.abstract
        if len(primary.abstract) >= len(secondary.abstract)
        else secondary.abstract
    )
    authors = primary.authors if primary.authors else secondary.authors
    year = primary.year or secondary.year
    pub_date = primary.pub_date or secondary.pub_date
    venue = primary.venue or secondary.venue

    return PaperNode(
        paper_id=canonical_id,
        title=primary.title or secondary.title,
        authors=list(authors),
        year=year,
        pub_date=pub_date,
        venue=venue,
        abstract=abstract,
        cited_by_count=max(primary.cited_by_count, secondary.cited_by_count),
        references=merged_refs,
        aliases=merged_aliases,
        doi=doi,
        paper_url=build_paper_url(canonical_id, merged_aliases, doi),
        code_urls=merged_codes,
        raw_score=max(primary.raw_score, secondary.raw_score),
        work_type=primary.work_type or secondary.work_type,
    )


@dataclass
class SectionPassage:
    paper_id: str
    section_title: str
    text: str
    source_scope: PassageSourceScope
    passage_index: int = 0
    char_offset: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source_scope"] = self.source_scope.value
        return d


@dataclass
class PagedResult(Generic[T]):
    items: List[T]
    truncated: bool = False
    fetched_count: int = 0
    total_estimate: Optional[int] = None
    next_cursor: Optional[str] = None
    source_note: str = ""

    def __post_init__(self) -> None:
        if self.fetched_count == 0 and self.items:
            self.fetched_count = len(self.items)


@dataclass
class EvidenceSnippet:
    section_title: str
    text: str
    score: float


@dataclass
class ConditionEvidenceResult:
    paper_id: str
    paper_title: str
    paper_url: str
    condition: str
    status: EvidenceStatus
    source_scope: PassageSourceScope
    snippets: List[EvidenceSnippet] = field(default_factory=list)


class CorpusBackend(ABC):
    """
    Unified data access contract shared across LiveBackend, SnapshotBackend, and FixtureBackend.

    `thread_safe_acquisition`: when True, the acquisition methods below (`get_citing_papers`,
    `get_papers_batch`, `get_paper_passages`, `resolve_papers`) may be invoked concurrently
    from multiple threads. Backends default to False, in which case callers must serialize
    acquisition. Read-only local backends gain nothing from concurrency; the flag exists for
    network-bound backends whose round trips dominate wall-clock time.
    """

    thread_safe_acquisition: bool = False

    @abstractmethod
    def search_papers(
        self,
        query: str,
        limit: int = 50,
        date_to: Optional[str] = None,
    ) -> PagedResult[PaperNode]:
        """Search candidate papers (OpenAlex/arXiv in LiveBackend; SQLite FTS5 in SnapshotBackend)."""

    @abstractmethod
    def resolve_papers(self, identifiers: Sequence[str]) -> Dict[str, PaperNode]:
        """
        Resolve arbitrary identifiers (`oa:W...`, `arxiv:...`, bare arXiv ID, DOI, or exact title)
        to canonical `PaperNode` objects. Returns `{input_identifier: PaperNode}` for resolved items.
        """

    @abstractmethod
    def get_papers_batch(self, paper_ids: Sequence[str]) -> Dict[str, PaperNode]:
        """
        Fetch paper metadata (or stub nodes with `cited_by_count` for external dangling IDs)
        by canonical or registered alias IDs.
        """

    @abstractmethod
    def get_citing_papers(
        self,
        paper_ids: Sequence[str],
        limit: int = 100,
        date_to: Optional[str] = None,
    ) -> PagedResult[PaperNode]:
        """
        Fetch papers citing ANY of `paper_ids` (`cites:W_1|...|W_k`).
        Must explicitly report `truncated=True` when underlying results exceed `limit`.
        """

    @abstractmethod
    def get_paper_passages(self, paper_id: str) -> PagedResult[SectionPassage]:
        """
        Return cleaned, section-segmented passages for `paper_id`.
        Falls back gracefully to a single `ABSTRACT_FALLBACK` passage when full text is unavailable.
        """

    @abstractmethod
    def register_alias_merge(self, canonical_id: str, merged_node: PaperNode) -> None:
        """
        Persist alias mappings and unioned references/URLs when Tool 1 merges duplicate versions,
        guaranteeing subsequent `expand_by_coupling` / `locate_evidence` calls recognize all IDs.
        """
