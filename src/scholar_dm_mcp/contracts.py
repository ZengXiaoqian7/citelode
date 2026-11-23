"""Contract v0.1 declarations, without runtime validation or algorithm implementations.

Normative field semantics and error rules are documented in docs/contracts.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, Literal, Protocol, TypeVar

T = TypeVar("T")
SourceScope = Literal["fulltext", "abstract_fallback"]
EdgeKind = Literal["citation", "coupling", "semantic"]
DegreeSource = Literal["global_cited_by_count", "observed_local", "unknown"]


class EvidenceStatus(str, Enum):
    MATCH_FOUND = "MATCH_FOUND"
    NO_MATCH_IN_FULLTEXT = "NO_MATCH_IN_FULLTEXT"
    ABSTRACT_ONLY_NO_MATCH = "ABSTRACT_ONLY_NO_MATCH"


@dataclass(slots=True)
class SourceRecord:
    """A source-specific identity/version retained after merging work identities."""

    record_id: str
    source: str
    source_id: str
    url: str | None = None
    document_version: str | None = None
    retrieved_at_utc: str | None = None


@dataclass(slots=True)
class PaperNode:
    """Canonical work identity; reference-only external nodes may lack metadata."""

    paper_id: str
    title: str | None = None
    year: int | None = None
    abstract: str | None = None
    authors: list[str] = field(default_factory=list)
    doi: str | None = None
    aliases: list[str] = field(default_factory=list)
    referenced_ids: list[str] = field(default_factory=list)
    cited_by_count: int | None = None
    references_complete: bool | None = None
    paper_url: str | None = None
    code_urls: list[str] = field(default_factory=list)
    source_records: list[SourceRecord] = field(default_factory=list)
    is_external: bool = False


@dataclass(slots=True)
class BackendIssue:
    """Structured partial failures; unavailable data must never imply negative evidence."""

    code: str
    operation: str
    message: str
    paper_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PaperResolution:
    input_identifier: str
    status: Literal["resolved", "not_found", "ambiguous"]
    paper_id: str | None = None
    candidate_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PagedResult(Generic[T]):
    """fetched_count is the emitted item count for this page, not a running total."""

    items: list[T]
    truncated: bool
    fetched_count: int
    total_estimate: int | None = None
    next_cursor: str | None = None
    snapshot_id: str | None = None
    issues: list[BackendIssue] = field(default_factory=list)


@dataclass(slots=True)
class SectionPassage:
    """Offsets count Python str characters in the versioned normalized document."""

    passage_id: str
    section_title: str
    text: str
    char_offset: int
    source_scope: SourceScope
    source_record_id: str
    source_url: str | None = None
    document_version: str | None = None


@dataclass(slots=True)
class EvidenceSnippet:
    passage_id: str
    section_title: str
    text: str
    char_start: int
    char_end: int
    source_scope: SourceScope
    source_record_id: str
    source_url: str | None = None
    document_version: str | None = None
    is_related_work: bool = False
    ranking_score: float | None = None


@dataclass(slots=True)
class EvidenceResult:
    paper_id: str
    condition: str
    status: EvidenceStatus
    source_scope: SourceScope
    snippets: list[EvidenceSnippet] = field(default_factory=list)
    paper_url: str | None = None


@dataclass(slots=True)
class GraphEdge:
    """Citation direction is citing -> cited; derived edges retain supporting IDs."""

    source_id: str
    target_id: str
    kind: EdgeKind
    weight: float
    supporting_ids: list[str] = field(default_factory=list)
    degree_source: DegreeSource = "unknown"


@dataclass(slots=True)
class PageObservation:
    operation: str
    source: str
    truncated: bool
    fetched_count: int
    total_estimate: int | None = None
    next_cursor: str | None = None
    snapshot_id: str | None = None


@dataclass(slots=True)
class TraceEvent:
    """One completed tool call, including partial/error outcomes, per JSONL line."""

    schema_version: str
    run_id: str
    session_id: str
    sequence: int
    timestamp_utc: str
    tool_name: str
    inputs: dict[str, Any]
    outcome: Literal["ok", "partial", "error"]
    elapsed_ms: float
    tool_payload_chars: int
    tool_payload_tokens: int | None
    token_count_method: str | None
    nodes: list[PaperNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    cluster_labels: dict[str, list[str]] = field(default_factory=dict)
    pages: list[PageObservation] = field(default_factory=list)
    issues: list[BackendIssue] = field(default_factory=list)
    ranking_snapshot_id: str | None = None


class CorpusBackend(Protocol):
    """Six async methods shared by Fixture, Bench and Live implementations."""

    async def search_papers(
        self, query: str, *, limit: int = 20, cursor: str | None = None
    ) -> PagedResult[PaperNode]: ...

    async def resolve_papers(
        self, identifiers: Sequence[str], *, limit: int = 100, cursor: str | None = None
    ) -> PagedResult[PaperResolution]: ...

    async def get_papers_batch(
        self, paper_ids: Sequence[str], *, limit: int = 100, cursor: str | None = None
    ) -> PagedResult[PaperNode]: ...

    async def get_citing_papers(
        self, paper_ids: Sequence[str], *, limit: int = 100, cursor: str | None = None
    ) -> PagedResult[PaperNode]: ...

    async def get_paper_passages(self, paper_id: str) -> list[SectionPassage]: ...

    async def register_alias_merge(self, canonical_id: str, aliases: Sequence[str]) -> None: ...
