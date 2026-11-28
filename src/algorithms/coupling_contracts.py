"""Track A coupling result contract consumed by Track B's dynamic MCP adapter.

This module defines data and a callable interface, not a coupling implementation.
Return the result object itself to MCP; to_dict() is only for evaluation exports.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence

from src.contracts import CorpusBackend, PaperNode
from src.trace_logger import TraceEdgeSnapshot, TraceNodeSnapshot

# How a candidate is linked to the seed set.
#   cites_seed               the candidate cites at least one seed
#   cited_by_seed            the candidate is in a seed's reference list
#   cites_and_cited_by_seed  both of the above (possible across several seeds)
#   coupling_only            no direct citation link; reached through shared foundations
#   unspecified              legacy default for callers that do not compute relations
CANDIDATE_RELATIONS = (
    "cites_seed",
    "cited_by_seed",
    "cites_and_cited_by_seed",
    "coupling_only",
    "unspecified",
)
DIRECT_RELATIONS = frozenset({"cites_seed", "cited_by_seed", "cites_and_cited_by_seed"})


def _nonnegative_integer(value: Any, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _string_list(values: Any, name: str, *, allow_blank: bool = False) -> None:
    if not isinstance(values, list) or any(
        not isinstance(value, str) or (not allow_blank and not value.strip())
        for value in values
    ):
        raise ValueError(f"{name} must contain nonempty strings")


@dataclass
class CouplingCandidate:
    """A canonical paper, its propagation score and supporting reference identities.

    relation / flags / shared_foundation_titles / sibling_ids are optional
    annotations with backward-compatible defaults:
      flags: e.g. "survey" (OpenAlex review type or survey-like title), "sibling_group"
        (this record represents near-identical sibling records, see sibling_ids).
      shared_foundation_titles: human-readable titles of the shared references,
        rarest first, for agent-facing text.
      sibling_ids: canonical IDs folded into this representative because their
        reference lists are near-identical (e.g. chapters of one book).
    """

    node: PaperNode
    score: float
    shared_reference_ids: List[str] = field(default_factory=list)
    relation: str = "unspecified"
    flags: List[str] = field(default_factory=list)
    shared_foundation_titles: List[str] = field(default_factory=list)
    sibling_ids: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.node, PaperNode) or not self.node.paper_id:
            raise ValueError("candidate must contain a canonical PaperNode")
        if type(self.score) not in (int, float) or not math.isfinite(self.score) or self.score < 0:
            raise ValueError("candidate score must be finite and nonnegative")
        if not isinstance(self.shared_reference_ids, list) or any(
            not isinstance(identifier, str) or not identifier.strip()
            for identifier in self.shared_reference_ids
        ):
            raise ValueError("shared_reference_ids must contain nonempty ID strings")
        if self.relation not in CANDIDATE_RELATIONS:
            raise ValueError(
                "relation must be one of " + ", ".join(CANDIDATE_RELATIONS)
            )
        _string_list(self.flags, "flags")
        _string_list(self.shared_foundation_titles, "shared_foundation_titles")
        _string_list(self.sibling_ids, "sibling_ids")
        if self.node.paper_id in self.sibling_ids:
            raise ValueError("sibling_ids must not contain the representative itself")


@dataclass
class CouplingExpansionResult:
    """Structured expansion output, with exactly the attributes the MCP adapter reads.

    truncated concerns incomplete source observations; remaining_count concerns known
    recommendations outside the current output page. Keep those two facts separate.
    truncation_notes may also carry purely informational notes (e.g. degree lower
    bounds); those never set truncated on their own. backend_calls counts the
    backend method invocations made while building the (possibly cached) ranking.
    """

    formatted_text: str
    items: List[CouplingCandidate] = field(default_factory=list)
    truncated: bool = False
    truncation_notes: List[str] = field(default_factory=list)
    trace_nodes: List[TraceNodeSnapshot] = field(default_factory=list)
    trace_edges: List[TraceEdgeSnapshot] = field(default_factory=list)
    offset: int = 0
    limit: int = 12
    remaining_count: Optional[int] = None
    ranking_snapshot_id: Optional[str] = None
    backend_calls: Optional[int] = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.formatted_text, str) or not self.formatted_text.strip():
            raise ValueError("formatted_text must describe the result, including empty results")
        if not isinstance(self.items, list) or any(
            not isinstance(item, CouplingCandidate) for item in self.items
        ):
            raise ValueError("items must contain CouplingCandidate objects")
        for item in self.items:
            item.validate()
        ids = [item.node.paper_id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("recommendations must not repeat a canonical paper_id")
        _nonnegative_integer(self.offset, "offset")
        _nonnegative_integer(self.limit, "limit")
        if self.limit == 0 or len(self.items) > self.limit:
            raise ValueError("limit must be positive and cover the returned items")
        if self.remaining_count is not None:
            _nonnegative_integer(self.remaining_count, "remaining_count")
        if self.backend_calls is not None:
            _nonnegative_integer(self.backend_calls, "backend_calls")
        if type(self.truncated) is not bool:
            raise ValueError("truncated must be boolean")
        if not isinstance(self.truncation_notes, list) or any(
            not isinstance(note, str) or not note.strip() for note in self.truncation_notes
        ):
            raise ValueError("truncation_notes must contain nonempty explanations")
        if self.truncated and not self.truncation_notes:
            raise ValueError("incomplete source observations need a truncation explanation")
        for name, expected in (
            ("trace_nodes", TraceNodeSnapshot),
            ("trace_edges", TraceEdgeSnapshot),
        ):
            values = getattr(self, name)
            if not isinstance(values, list) or any(
                not isinstance(value, expected) for value in values
            ):
                raise ValueError(f"{name} must contain {expected.__name__} objects")
        if self.ranking_snapshot_id is not None and (
            not isinstance(self.ranking_snapshot_id, str) or not self.ranking_snapshot_id.strip()
        ):
            raise ValueError("ranking_snapshot_id must be nonempty when provided")
        if self.offset > 0 and self.ranking_snapshot_id is None:
            raise ValueError("offset pagination requires an identified fixed ranking snapshot")

    def to_dict(self) -> Dict[str, Any]:
        """Export evaluation data; do not pass this dictionary to the current MCP adapter."""
        self.validate()
        return asdict(self)


class CouplingExpansionCallable(Protocol):
    """Signature for src.algorithms.coupling_ppr.expand_by_coupling.

    The real implementation additionally accepts keyword-only
    ``relation_filter`` ("all" | "coupling_only") and ``options``.
    """

    def __call__(
        self,
        backend: CorpusBackend,
        seeds: Sequence[str],
        exclude_ids: Optional[Sequence[str]] = None,
        limit: int = 12,
        offset: int = 0,
    ) -> CouplingExpansionResult: ...
