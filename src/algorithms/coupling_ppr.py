"""Bounded citation acquisition, weighted bibliographic coupling and seed-wise PPR.

The MCP entry point keeps the frozen five-argument interface and adds optional
keyword-only ``relation_filter`` / ``options``. CouplingExpander also accepts
explicit options for deterministic ablations, without reading env or TOML inside
the algorithm. Snapshot caches contain copies of observations, not backend
objects; the default cache expires with its owning backend.

Production defaults (see CouplingOptions) are tuned for interactive use:
Salton-normalized coupling, hub-reference pruning, sibling-record collapse,
survey down-weighting, a 45 s acquisition budget, and metadata lookups only for
references shared by at least two observed papers (the only references whose
global degree enters an edge weight).
"""

from __future__ import annotations

import math
import re
import threading
import time
import uuid
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import unquote
from weakref import ReferenceType, ref

from src.algorithms.coupling_contracts import CouplingCandidate, CouplingExpansionResult
from src.algorithms.search_cluster import one_sentence_summary
from src.backends.live_http import LiveRequestError
from src.contracts import (
    CorpusBackend,
    PagedResult,
    PaperNode,
    compact_paper_ref,
    merge_paper_nodes,
)
from src.trace_logger import TraceEdgeSnapshot, TraceNodeSnapshot


class RankingSnapshotError(ValueError):
    """A continuation page has no live matching ranking; restart at offset zero."""


class PPRConvergenceError(RuntimeError):
    """The numerical iteration did not reach its declared tolerance."""


RELATION_FILTERS = ("all", "coupling_only")
NORMALIZATIONS = ("none", "salton")

_SURVEY_TITLE_RE = re.compile(
    r"\b(?:surveys?|reviews?|overviews?|tutorials?)\b"
    r"|\ba comprehensive\b|\bsystematic literature\b",
    re.IGNORECASE,
)

_RELATION_TEXT = {
    "coupling_only": "shares foundations with the seeds, no direct citation link",
    "cites_seed": "cites a seed",
    "cited_by_seed": "cited by a seed (in a seed's reference list)",
    "cites_and_cited_by_seed": "cites and is cited by the seeds",
    "unspecified": "linked through the local citation graph",
}


def _integer(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _real(value: float, name: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+")
_LOCAL_OA_RE = re.compile(
    r"^(?:https?://(?:api\.)?openalex\.org/|oa:)?(W[A-Za-z0-9_]+)$", re.IGNORECASE
)
_LOCAL_ARXIV_RE = re.compile(
    r"^(?:https?://(?:www\.|export\.|ar5iv\.labs\.)?arxiv\.org/(?:abs|pdf|html)/|"
    r"https?://ar5iv\.org/html/|arxiv:|10\.48550/arxiv\.)?"
    r"(\d{4}\.\d{4,5}|[a-z][a-z.\-]*/\d{7})(?:v\d+)?(?:\.pdf)?$",
    re.IGNORECASE,
)
_LOCAL_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", re.IGNORECASE)
_LOCAL_BARE_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)


def normalized_title(title: str) -> str:
    """Casefold, keep alphanumerics only, collapse whitespace."""
    return " ".join(_NON_ALNUM_RE.sub(" ", (title or "").casefold()).split())


def _local_identity_keys(value: str, *, include_title: bool = True) -> set[str]:
    """Derive normalized local lookup keys (ID, OA, DOI, versionless arXiv, title) with zero I/O."""
    clean = unquote((value or "").strip()).strip()
    if not clean:
        return set()
    keys = {f"raw:{clean.casefold()}"}
    m_oa = _LOCAL_OA_RE.match(clean)
    if m_oa:
        keys.add(f"oa:{m_oa.group(1).casefold()}")
    doi_cand = _LOCAL_DOI_PREFIX_RE.sub("", clean).strip()
    is_doi = bool(_LOCAL_BARE_DOI_RE.match(doi_cand))
    if is_doi:
        low_doi = doi_cand.casefold()
        keys.add(f"doi:{low_doi}")
        if low_doi.startswith("10.48550/arxiv."):
            m_ax_doi = _LOCAL_ARXIV_RE.match(low_doi)
            if m_ax_doi:
                keys.add(f"arxiv:{m_ax_doi.group(1).casefold()}")
    m_ax = _LOCAL_ARXIV_RE.match(clean)
    if m_ax:
        base_ax = m_ax.group(1).casefold()
        keys.add(f"arxiv:{base_ax}")
        keys.add(f"doi:10.48550/arxiv.{base_ax}")
    if (
        include_title
        and not m_oa
        and not m_ax
        and not is_doi
        and not re.match(r"^(?:oa|s2|doris|arxiv|doi):", clean, re.IGNORECASE)
    ):
        nt = normalized_title(clean)
        if nt:
            keys.add(f"title:{nt}")
    return keys


def _collapse_lower_bound_notes(notes: Sequence[str]) -> list[str]:
    """Fold multiple `degree_source=observed_local_lower_bound:` lines into one summary line."""
    lb_indices = [
        idx for idx, n in enumerate(notes) if "degree_source=observed_local_lower_bound:" in n
    ]
    if len(lb_indices) <= 1:
        return list(notes)
    ref_ids: list[str] = []
    for idx in lb_indices:
        after = notes[idx].split("degree_source=observed_local_lower_bound:", 1)[1].strip()
        ref_id = after.split("=", 1)[0].strip()
        if ref_id and ref_id not in ref_ids:
            ref_ids.append(ref_id)
    summary = (
        f"degree_source=observed_local_lower_bound: used local citation lower bounds for "
        f"{len(ref_ids) or len(lb_indices)} unresolved references; global citation count unavailable"
    )
    first_pos = lb_indices[0]
    lb_set = set(lb_indices)
    collapsed: list[str] = []
    for idx, note in enumerate(notes):
        if idx == first_pos:
            collapsed.append(summary)
        elif idx not in lb_set:
            collapsed.append(note)
    return collapsed


def _jaccard(left: set, right: set) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def is_duplicate_of_seed(candidate: PaperNode, seed: PaperNode) -> bool:
    """Same work under another record ID.

    Either an identical normalized title that is specific enough (>= 4 tokens, so short
    generic titles such as "Count sketch" never match on their own), or reference-set
    Jaccard >= 0.9 over >= 5 references together with title-token Jaccard >= 0.8.
    """
    title, seed_title = normalized_title(candidate.title), normalized_title(seed.title)
    if title and title == seed_title and len(title.split()) >= 4:
        return True
    refs, seed_refs = set(candidate.references), set(seed.references)
    return (
        min(len(refs), len(seed_refs)) >= 5
        and _jaccard(refs, seed_refs) >= 0.9
        and _jaccard(set(title.split()), set(seed_title.split())) >= 0.8
    )


def is_survey_title(title: str) -> bool:
    """Heuristic survey/review/overview/tutorial detector used for down-weighting."""
    return bool(_SURVEY_TITLE_RE.search(title or ""))


@dataclass(frozen=True)
class CouplingOptions:
    """Explicit algorithm settings; instances are hashable ranking-cache keys.

    Acquisition (demo-friendly defaults; one citing query per foundation):
      bridge_reference_limit=10  lowest-degree seed references ("foundations")
          whose citing papers are fetched; was 15.
      citing_limit=40  citing papers requested per query; was 100. Together these
          bound a cold expansion to ~1 + 10 citing queries and 2-3 metadata batches.
      time_budget_s=45  wall-clock acquisition budget. Once exceeded, no further
          foundations (nor the shared-reference degree lookup) are fetched; the
          partial ranking is returned with exactly one truncation note. None disables.
      acquisition_workers=6  maximum concurrent citing/degree acquisition tasks.
          Only honored when the backend declares `thread_safe_acquisition` (the
          live network backend does); otherwise acquisition degenerates to exact
          serial order. Independent foundation citing queries overlap their network
          round trips instead of accumulating serially; results are always merged
          in deterministic plan order, so output is identical across worker counts.
    Graph weighting:
      degree_penalty  w(r)=1/log(e+global_degree(r)) (False: w=1).
      normalization="salton"  coupling-channel weight between u and v is divided by
          sqrt(max(1, |R(u)|)*max(1, |R(v)|)); the citation channel uses
          the same pair denominator. "none" reproduces the raw sum of w(r).
      hub_ref_max_candidates=150  a reference cited by more observed papers than
          this is skipped when building coupling pairs (one note). It sits well above
          citing_limit so that foundations themselves are never pruned. None disables.
    Ranking presentation:
      survey_penalty=0.5  score multiplier for OpenAlex reviews or survey-like titles;
          1.0 flags without penalising.
      collapse_sibling_chapters=True  candidates whose reference sets have Jaccard
          >= sibling_jaccard (0.9) over >= sibling_min_references (8) references and
          explicit chapter/book evidence and the same known non-arXiv venue are folded into the
          best-scoring representative (flag "sibling_group").
      min_coupling_share=0.0  pure score order. Nonzero values opt into a
          coupling-only share floor for ranking prefixes; not used by default.
      group_page_by_relation=True  each output page lists coupling-only candidates
          before the other (direct-neighbour) candidates in text only; structured
          items retain ranking order, and displayed numbers keep their score positions.
    """

    bridge_reference_limit: int = 10
    exclude_above_cited_by_count: int = 10000
    citing_limit: int = 40
    degree_penalty: bool = True
    aggregation: str = "sqrt_sum_squared"
    continuation_probability: float = 0.75
    tolerance: float = 1e-12
    max_iterations: int = 300
    normalization: str = "salton"
    hub_ref_max_candidates: Optional[int] = 150
    collapse_sibling_chapters: bool = True
    sibling_min_references: int = 8
    sibling_jaccard: float = 0.9
    survey_penalty: float = 0.5
    time_budget_s: Optional[float] = 45.0
    max_shared_degree_lookups: Optional[int] = 300
    prioritize_shared_foundations: bool = True
    group_page_by_relation: bool = True
    min_coupling_share: float = 0.0
    acquisition_workers: int = 6

    def __post_init__(self) -> None:
        _integer(self.bridge_reference_limit, "bridge_reference_limit")
        _integer(self.exclude_above_cited_by_count, "exclude_above_cited_by_count")
        _integer(self.citing_limit, "citing_limit", 1)
        _integer(self.max_iterations, "max_iterations", 1)
        for name in (
            "degree_penalty",
            "collapse_sibling_chapters",
            "prioritize_shared_foundations",
            "group_page_by_relation",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.aggregation not in ("sum", "sqrt_sum_squared"):
            raise ValueError("aggregation must be sum or sqrt_sum_squared")
        _real(self.continuation_probability, "continuation_probability")
        if not 0 <= self.continuation_probability < 1:
            raise ValueError("continuation_probability must be in [0, 1)")
        _real(self.tolerance, "tolerance")
        if self.tolerance <= 0:
            raise ValueError("tolerance must be positive")
        if self.normalization not in NORMALIZATIONS:
            raise ValueError("normalization must be none or salton")
        if self.hub_ref_max_candidates is not None:
            _integer(self.hub_ref_max_candidates, "hub_ref_max_candidates", 2)
        if self.max_shared_degree_lookups is not None:
            _integer(self.max_shared_degree_lookups, "max_shared_degree_lookups", 1)
        _integer(self.sibling_min_references, "sibling_min_references", 1)
        _integer(self.acquisition_workers, "acquisition_workers", 1)
        _real(self.sibling_jaccard, "sibling_jaccard")
        if not 0 < self.sibling_jaccard <= 1:
            raise ValueError("sibling_jaccard must be in (0, 1]")
        _real(self.survey_penalty, "survey_penalty")
        if not 0 < self.survey_penalty <= 1:
            raise ValueError("survey_penalty must be in (0, 1]")
        _real(self.min_coupling_share, "min_coupling_share")
        if not 0 <= self.min_coupling_share <= 1:
            raise ValueError("min_coupling_share must be in [0, 1]")
        if self.time_budget_s is not None:
            _real(self.time_budget_s, "time_budget_s")
            if self.time_budget_s <= 0:
                raise ValueError("time_budget_s must be positive")


@dataclass
class CouplingGraph:
    adjacency: dict[str, dict[str, float]]
    trace_edges: list[TraceEdgeSnapshot]
    shared_references: dict[tuple[str, str], tuple[str, ...]]
    degree_notes: list[str]
    pruned_hub_references: list[str] = field(default_factory=list)


def _known_degree(value: object) -> bool:
    # A real zero is valid. Missing/invalid metadata is never silently zero-filled.
    return type(value) is int and value >= 0


def build_coupling_graph(
    papers: Mapping[str, PaperNode],
    reference_degrees: Optional[Mapping[str, Optional[int]]] = None,
    *,
    degree_penalty: bool = True,
    normalization: str = "salton",
    hub_ref_max_candidates: Optional[int] = None,
    include_direct_citations: bool = True,
) -> CouplingGraph:
    """Build a symmetric graph over observed canonical papers.

    A directed observed citation contributes w(ref) to the undirected pair
    unless ``include_direct_citations=False`` (pure-coupling diagnostic ablation).
    Both channels use the same Salton pair scale (empty reference lists count as 1).
    Bibliographic coupling contributes sum(w(ref)) over shared reference IDs,
    divided by sqrt(|R(u)|*|R(v)|) when normalization="salton".
    These channels add; w(r)=1/log(e+global_degree(r)), or 1 in the ablation.
    Unresolved external references still contribute coupling. Their degree uses
    the observed local incoming count as a lower bound, with an explicit note.
    References cited by more than hub_ref_max_candidates papers are skipped for
    coupling pairs (listed in pruned_hub_references).
    """
    if type(degree_penalty) is not bool:
        raise ValueError("degree_penalty must be boolean")
    if type(include_direct_citations) is not bool:
        raise ValueError("include_direct_citations must be boolean")
    if normalization not in NORMALIZATIONS:
        raise ValueError("normalization must be none or salton")
    if hub_ref_max_candidates is not None:
        _integer(hub_ref_max_candidates, "hub_ref_max_candidates", 2)
    for key, paper in papers.items():
        if not isinstance(paper, PaperNode) or key != paper.paper_id or not key:
            raise ValueError("papers must be keyed by their canonical paper_id")
    refs = {key: set(paper.references) - {key} for key, paper in papers.items()}
    observed = Counter(ref for values in refs.values() for ref in values)
    degrees = {key: paper.cited_by_count for key, paper in papers.items()}
    degrees.update(reference_degrees or {})
    degree_notes: dict[str, str] = {}
    weights: dict[str, float] = {}

    def weight(reference: str) -> float:
        if reference not in weights:
            if not degree_penalty:
                weights[reference] = 1.0
            else:
                degree = degrees.get(reference)
                if not _known_degree(degree):
                    degree = observed[reference]
                    degree_notes[reference] = (
                        f"degree_source=observed_local_lower_bound: {reference}={degree}; "
                        "global citation count unavailable"
                    )
                weights[reference] = 1.0 / math.log(math.e + degree)
        return weights[reference]

    adjacency: dict[str, dict[str, float]] = {key: {} for key in sorted(papers)}
    trace_edges: list[TraceEdgeSnapshot] = []

    def connect(source: str, target: str, value: float) -> None:
        adjacency[source][target] = math.fsum(
            (adjacency[source].get(target, 0.0), value)
        )
        adjacency[target][source] = adjacency[source][target]

    if include_direct_citations:
        for source in sorted(papers):
            for target in sorted(refs[source] & papers.keys()):
                value = weight(target)
                if normalization == "salton":
                    value /= math.sqrt(max(1, len(refs[source])) * max(1, len(refs[target])))
                connect(source, target, value)
                trace_edges.append(TraceEdgeSnapshot(source, target, "cites", value))

    inverted: dict[str, list[str]] = defaultdict(list)
    for paper_id in sorted(refs):
        for reference in sorted(refs[paper_id]):
            inverted[reference].append(paper_id)
    shared: dict[tuple[str, str], list[str]] = defaultdict(list)
    pruned: list[str] = []
    for reference in sorted(inverted):
        holders = inverted[reference]
        if hub_ref_max_candidates is not None and len(holders) > hub_ref_max_candidates:
            pruned.append(reference)
            continue
        for pair in combinations(holders, 2):
            shared[pair].append(reference)
    for (source, target), references in sorted(shared.items()):
        value = math.fsum(weight(reference) for reference in references)
        if normalization == "salton":
            value /= math.sqrt(len(refs[source]) * len(refs[target]))
        connect(source, target, value)
        # shared_via is one illustrative ID; the structured pair map keeps all IDs.
        trace_edges.append(
            TraceEdgeSnapshot(source, target, "bib_coupling", value, references[0])
        )
    return CouplingGraph(
        adjacency,
        trace_edges,
        {pair: tuple(values) for pair, values in shared.items()},
        [degree_notes[key] for key in sorted(degree_notes)],
        pruned,
    )


def _normalize_transition_rows(
    adjacency: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """Validate weights once and build row-stochastic transition dictionaries."""
    rows: dict[str, dict[str, float]] = {}
    for source in sorted(adjacency):
        row = {}
        for target, value in sorted(adjacency[source].items()):
            _real(value, "edge weight")
            if target not in adjacency or value < 0:
                raise ValueError(
                    "graph edges need known endpoints and nonnegative weights"
                )
            if value > 0:
                row[target] = float(value)
        total = math.fsum(row.values())
        if not math.isfinite(total):
            raise ValueError("graph row weight must be finite")
        rows[source] = {target: value / total for target, value in row.items()}
    return rows


def _solve_ppr_on_rows(
    rows: Mapping[str, Mapping[str, float]],
    seed: str,
    *,
    continuation_probability: float,
    tolerance: float,
    max_iterations: int,
) -> dict[str, float]:
    """Solve p=(1-c)e_seed+c*P^T*p on pre-normalized transition rows."""
    if seed not in rows:
        raise ValueError("seed must occur in the graph")
    dangling = [node for node, row in rows.items() if not row]
    probability = {node: float(node == seed) for node in rows}
    c = continuation_probability
    for _ in range(max_iterations):
        updated = {node: 0.0 for node in rows}
        updated[seed] = (1.0 - c) + c * math.fsum(probability[node] for node in dangling)
        for source, row in rows.items():
            mass = c * probability[source]
            for target, transition in row.items():
                updated[target] += mass * transition
        residual = math.fsum(abs(updated[node] - probability[node]) for node in rows)
        probability = updated
        if residual <= tolerance:
            total = math.fsum(probability.values())
            return {node: value / total for node, value in probability.items()}
    raise PPRConvergenceError(f"PPR did not converge in {max_iterations} iterations")


def personalized_pagerank(
    adjacency: Mapping[str, Mapping[str, float]],
    seed: str,
    *,
    continuation_probability: float = 0.75,
    tolerance: float = 1e-12,
    max_iterations: int = 300,
) -> dict[str, float]:
    """Solve p=(1-c)e_seed+c*P^T*p; dangling mass also returns to the seed."""
    _real(continuation_probability, "continuation_probability")
    _real(tolerance, "tolerance")
    _integer(max_iterations, "max_iterations", 1)
    if not 0 <= continuation_probability < 1 or tolerance <= 0:
        raise ValueError(
            "PPR needs continuation_probability in [0, 1) and positive tolerance"
        )
    if seed not in adjacency:
        raise ValueError("seed must occur in the graph")
    rows = _normalize_transition_rows(adjacency)
    return _solve_ppr_on_rows(
        rows,
        seed,
        continuation_probability=continuation_probability,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )


def aggregate_ppr_scores(
    vectors: Sequence[Mapping[str, float]], method: str = "sqrt_sum_squared"
) -> dict[str, float]:
    """Aggregate scores without thresholds or normalization into probabilities."""
    if method not in ("sum", "sqrt_sum_squared"):
        raise ValueError("unknown PPR aggregation")
    for vector in vectors:
        for value in vector.values():
            _real(value, "PPR score")
            if value < 0:
                raise ValueError("PPR scores must be nonnegative")
    nodes = sorted(set().union(*(vector.keys() for vector in vectors)))
    if method == "sum":
        return {
            node: math.fsum(vector.get(node, 0.0) for vector in vectors)
            for node in nodes
        }
    return {
        node: math.fsum(math.sqrt(vector.get(node, 0.0)) for vector in vectors) ** 2
        for node in nodes
    }


class _CountingBackend:
    """Delegates the three acquisition calls and counts each invocation."""

    def __init__(self, backend: CorpusBackend) -> None:
        self.backend = backend
        self.counts: Counter[str] = Counter()
        self.batch_ids = 0
        self._lock = threading.Lock()

    @property
    def thread_safe_acquisition(self) -> bool:
        return bool(getattr(self.backend, "thread_safe_acquisition", False))

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def resolve_papers(self, identifiers: Sequence[str]) -> dict[str, PaperNode]:
        with self._lock:
            self.counts["resolve"] += 1
        return self.backend.resolve_papers(identifiers)

    def get_papers_batch(self, paper_ids: Sequence[str]) -> dict[str, PaperNode]:
        with self._lock:
            self.counts["batch"] += 1
            self.batch_ids += len(paper_ids)
        return self.backend.get_papers_batch(paper_ids)

    def get_citing_papers(
        self, paper_ids: Sequence[str], limit: int
    ) -> PagedResult[PaperNode]:
        with self._lock:
            self.counts["citing"] += 1
        return self.backend.get_citing_papers(paper_ids, limit=limit)


def _run_acquisition_waves(
    plan: Sequence[tuple[str, Callable[[], Any]]],
    workers: int,
    over_budget: Callable[[], bool],
) -> tuple[dict[str, Any], dict[str, Exception]]:
    """Execute acquisition callables in deterministic plan order with bounded concurrency.

    Returns ``(results, errors)`` keyed by plan key. Submission order is always the
    plan order; a further task is submitted only while fewer than ``workers`` tasks
    are in flight, no error has been recorded, and ``over_budget()`` is false
    (the first task is always submitted, mirroring the unconditional seed query).
    In-flight tasks always run to completion. With ``workers <= 1`` this degenerates
    to the exact legacy serial semantics: stop at the first error or budget breach.
    Callers process ``results`` in plan order, so merged output is independent of
    completion order and identical across worker counts.
    """
    results: dict[str, Any] = {}
    errors: dict[str, Exception] = {}
    if workers <= 1 or len(plan) <= 1:
        for idx, (key, fn) in enumerate(plan):
            if idx and (errors or over_budget()):
                break
            try:
                results[key] = fn()
            except Exception as exc:
                errors[key] = exc
        return results, errors

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="citelode-acq") as pool:
        in_flight: dict[Any, str] = {}
        next_pos = 0

        def try_submit() -> None:
            nonlocal next_pos
            while (
                next_pos < len(plan)
                and len(in_flight) < workers
                and not errors
                and (next_pos == 0 or not over_budget())
            ):
                key, fn = plan[next_pos]
                in_flight[pool.submit(fn)] = key
                next_pos += 1

        try_submit()
        while in_flight:
            done, _pending = wait(tuple(in_flight), return_when=FIRST_COMPLETED)
            for future in done:
                key = in_flight.pop(future)
                try:
                    results[key] = future.result()
                except Exception as exc:
                    errors[key] = exc
            try_submit()
    return results, errors


@dataclass
class _Corpus:
    seeds: tuple[str, ...]
    papers: dict[str, PaperNode]
    degrees: dict[str, Optional[int]]
    foundations: tuple[str, ...]
    notes: list[str]  # genuine source truncation (fetched < available, budget)
    info_notes: list[str] = field(default_factory=list)  # informational only
    seed_citers: set[str] = field(default_factory=set)
    titles: dict[str, str] = field(default_factory=dict)


def _collect_corpus(
    backend: _CountingBackend,
    seeds: tuple[str, ...],
    options: CouplingOptions,
    clock: Callable[[], float] = time.monotonic,
) -> _Corpus:
    started = clock()
    metadata: dict[str, PaperNode] = {}
    aliases: dict[str, str] = {}
    candidate_ids: set[str] = set()
    seed_citers: set[str] = set()
    notes: list[str] = []
    info_notes: list[str] = []

    def over_budget() -> bool:
        return (
            options.time_budget_s is not None
            and clock() - started >= options.time_budget_s
        )

    def accept(records: Mapping[str, PaperNode], *, candidates: bool) -> None:
        for raw, record in records.items():
            if not isinstance(record, PaperNode) or not record.paper_id:
                raise ValueError("backend returned invalid paper metadata")
            cid = record.paper_id
            metadata[cid] = (
                merge_paper_nodes(metadata[cid], record)
                if cid in metadata
                else deepcopy(record)
            )
            for alias in (raw, cid, *record.aliases):
                if alias in aliases and aliases[alias] != cid:
                    raise ValueError(
                        f"backend returned inconsistent canonical IDs for {alias}"
                    )
                aliases[alias] = cid
            if candidates:
                candidate_ids.add(cid)

    resolved = backend.resolve_papers(seeds)
    missing = [seed for seed in seeds if seed not in resolved]
    if missing:
        raise ValueError("Unresolved seed identifiers: " + ", ".join(missing))
    accept(resolved, candidates=True)
    canonical_seeds = tuple(sorted({resolved[seed].paper_id for seed in seeds}))
    seed_references = sorted(
        {ref for seed in canonical_seeds for ref in metadata[seed].references if ref}
    )
    if seed_references:
        accept(backend.get_papers_batch(seed_references), candidates=True)
    canonical_references = sorted(
        {aliases.get(ref, ref) for ref in seed_references} - set(canonical_seeds)
    )
    local_degrees = Counter(
        reference
        for seed in canonical_seeds
        for reference in {aliases.get(ref, ref) for ref in metadata[seed].references}
    )
    eligible: list[tuple[int, int, str]] = []
    skipped_unresolved = 0
    skipped_zero_degree = 0
    skip_zero = getattr(backend.backend, "skip_zero_citation_foundations", False)
    for reference in canonical_references:
        if reference not in metadata and getattr(
            backend.backend, "citing_requires_resolved_targets", False
        ):
            skipped_unresolved += 1
            continue
        degree = metadata[reference].cited_by_count if reference in metadata else None
        if skip_zero and _known_degree(degree) and degree == 0:
            skipped_zero_degree += 1
            continue
        if not _known_degree(degree):
            degree = local_degrees[reference]
            info_notes.append(
                f"bridge degree_source=observed_local_lower_bound: {reference}={degree}"
            )
        if degree <= options.exclude_above_cited_by_count:
            seed_support = local_degrees[reference] if options.prioritize_shared_foundations else 1
            eligible.append((-seed_support, degree, reference))
    if skipped_unresolved:
        info_notes.append(
            f"unresolved citation targets not expanded: {skipped_unresolved}; "
            "reference IDs retained for coupling"
        )
    if skipped_zero_degree:
        info_notes.append(
            f"zero-citation references not expanded: {skipped_zero_degree}; "
            "reference IDs retained for coupling"
        )
    eligible.sort()
    foundations = tuple(
        reference for _, _, reference in eligible[: options.bridge_reference_limit]
    )
    if len(eligible) > options.bridge_reference_limit:
        notes.append(
            f"bridge_reference_limit: expanded {len(foundations)}/{len(eligible)} "
            "eligible references"
        )

    def process_citing_page(page: PagedResult[PaperNode], label: str) -> list[str]:
        if (
            page.truncated
            or page.next_cursor
            or (
                page.total_estimate is not None
                and page.total_estimate > len(page.items)
            )
        ):
            total = page.total_estimate if page.total_estimate is not None else "?"
            notes.append(
                f"{label}: fetched {len(page.items)}/{total}; "
                f"{page.source_note or 'upstream observation incomplete'}"
            )
        accepted = []
        for node in page.items:
            accept({node.paper_id: node}, candidates=True)
            accepted.append(node.paper_id)
        return accepted

    # Query foundations separately: a busy reference must not consume another
    # foundation's entire union page and hide its low-citation peers. Independent
    # citing queries run in bounded-concurrency waves when the backend is thread-safe
    # (network round trips overlap); merging happens here in deterministic plan order,
    # so the observed corpus is identical across worker counts.
    workers = (
        min(options.acquisition_workers, 1 + len(foundations))
        if getattr(backend, "thread_safe_acquisition", False)
        else 1
    )
    citing_plan: list[tuple[str, Callable[[], Any]]] = [
        (
            "seed_citations",
            lambda: backend.get_citing_papers(canonical_seeds, limit=options.citing_limit),
        )
    ]
    citing_plan.extend(
        (
            f"bridge_citations[{reference}]",
            lambda reference=reference: backend.get_citing_papers(
                (reference,), limit=options.citing_limit
            ),
        )
        for reference in foundations
    )
    citing_results, citing_errors = _run_acquisition_waves(citing_plan, workers, over_budget)

    expanded = 0
    budget_hit = False
    live_interrupted: Optional[LiveRequestError] = None
    for key, _fn in citing_plan:
        if key in citing_errors:
            exc = citing_errors[key]
            if not isinstance(exc, LiveRequestError):
                raise exc
            if live_interrupted is None:
                live_interrupted = exc
            continue
        if key not in citing_results:
            # Never submitted. Submission is in plan order, so unsubmitted tasks form
            # a suffix; absent any recorded error the wave was stopped by the budget.
            if live_interrupted is None:
                budget_hit = True
            continue
        accepted = process_citing_page(citing_results[key], key)
        if key == "seed_citations":
            seed_citers.update(accepted)
        else:
            expanded += 1

    # Cost control: a reference's global degree only matters when it becomes a
    # coupling edge, i.e. when >= 2 observed papers cite it (and it is not a
    # pruned hub). Everything else is never looked up.
    reference_counts: Counter[str] = Counter()
    for cid in candidate_ids:
        reference_counts.update(
            {aliases.get(ref, ref) for ref in metadata[cid].references if ref} - {cid}
        )
    hub_cap = options.hub_ref_max_candidates
    needed = sorted(
        (
            reference
            for reference, count in reference_counts.items()
            if count >= 2
            and (hub_cap is None or count <= hub_cap)
            and reference not in aliases
        ),
        key=lambda ref: (-reference_counts[ref], ref),
    )
    cap_lookup = options.max_shared_degree_lookups
    capped_needed = needed[:cap_lookup] if cap_lookup is not None else needed
    capped_dropped = len(needed) - len(capped_needed)
    skipped_lookup = 0
    if needed:
        if live_interrupted is not None:
            skipped_lookup = len(needed)
        elif budget_hit or over_budget():
            budget_hit = True
            skipped_lookup = len(needed)
        else:
            chunks = [
                capped_needed[start_idx : start_idx + 100]
                for start_idx in range(0, len(capped_needed), 100)
            ]
            degree_plan: list[tuple[str, Callable[[], Any]]] = [
                (
                    f"degree_chunk[{chunk_idx}]",
                    lambda chunk=chunk: backend.get_papers_batch(chunk),
                )
                for chunk_idx, chunk in enumerate(chunks)
            ]
            degree_results, degree_errors = _run_acquisition_waves(
                degree_plan, workers, over_budget
            )
            fetched_items = 0
            for (key, _fn), chunk in zip(degree_plan, chunks):
                if key in degree_errors:
                    exc = degree_errors[key]
                    if not isinstance(exc, LiveRequestError):
                        raise exc
                    if live_interrupted is None:
                        live_interrupted = exc
                    continue
                if key not in degree_results:
                    if live_interrupted is None:
                        budget_hit = True
                    continue
                accept(degree_results[key], candidates=False)
                fetched_items += len(chunk)
            incomplete = len(capped_needed) - fetched_items
            if incomplete <= 0 and capped_dropped:
                info_notes.append(
                    f"max_shared_degree_lookups={cap_lookup}: skipped degree lookup "
                    f"for {capped_dropped} low-multiplicity shared references"
                )
            if incomplete > 0 or capped_dropped:
                if live_interrupted is not None or budget_hit:
                    skipped_lookup = incomplete + capped_dropped
    if live_interrupted is not None:
        message = (
            f"live_request_interrupted ({live_interrupted}): expanded "
            f"{expanded}/{len(foundations)} foundations; partial ranking from observed subgraph "
            "(tip: set CITELODE_OPENALEX_MAILTO or OPENALEX_API_KEY for higher rate limits)"
        )
        if skipped_lookup:
            message += f"; skipped degree lookup for {skipped_lookup} shared references"
        notes.append(message)
    elif budget_hit:
        message = (
            f"time_budget_s={options.time_budget_s:g} exceeded: expanded "
            f"{expanded}/{len(foundations)} foundations; partial ranking"
        )
        if skipped_lookup:
            message += f"; skipped degree lookup for {skipped_lookup} shared references"
        notes.append(message)

    papers = {}
    for cid in sorted(candidate_ids):
        paper = deepcopy(metadata[cid])
        paper.references = sorted(
            {aliases.get(ref, ref) for ref in paper.references if ref} - {cid}
        )
        papers[cid] = paper
    degrees = {cid: paper.cited_by_count for cid, paper in metadata.items()}
    titles = {
        cid: paper.title for cid, paper in metadata.items() if paper.title.strip()
    }
    return _Corpus(
        canonical_seeds,
        papers,
        degrees,
        foundations,
        notes,
        info_notes,
        {aliases.get(cid, cid) for cid in seed_citers},
        titles,
    )


def _identifiers(
    values: Sequence[str], name: str, *, allow_empty: bool
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of identifiers, not a string")
    try:
        raw = list(values)
    except TypeError:
        raise ValueError(f"{name} must be a sequence of identifiers") from None
    if any(not isinstance(value, str) or not value.strip() for value in raw):
        raise ValueError(f"{name} must contain nonempty identifier strings")
    normalized = tuple(sorted({value.strip() for value in raw}))
    if not normalized and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    return normalized


@dataclass
class _Ranking:
    snapshot_id: str
    created_at: float
    seeds: tuple[str, ...]
    items: list[CouplingCandidate]
    nodes: list[TraceNodeSnapshot]
    edges: list[TraceEdgeSnapshot]
    notes: list[str]  # genuine truncation first, then informational notes
    truncated: bool = False
    backend_calls: int = 0
    relation_filter: str = "all"


class _SnapshotCache:
    def __init__(
        self,
        ttl_seconds: float = 900,
        max_snapshots: int = 32,
        clock: Callable[[], float] = time.monotonic,
    ):
        _real(ttl_seconds, "ttl_seconds")
        _integer(max_snapshots, "max_snapshots", 1)
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.ttl_seconds = ttl_seconds
        self.max_snapshots = max_snapshots
        self.clock = clock
        self.entries: OrderedDict[tuple, _Ranking] = OrderedDict()
        self.lock = threading.RLock()
        self.serial = 0
        self.namespace = uuid.uuid4().hex


def _relation(cid: str, paper: PaperNode, corpus: _Corpus, seed_refs: set[str]) -> str:
    cites = bool(set(paper.references) & set(corpus.seeds)) or cid in corpus.seed_citers
    cited = cid in seed_refs
    if cites and cited:
        return "cites_and_cited_by_seed"
    if cites:
        return "cites_seed"
    if cited:
        return "cited_by_seed"
    return "coupling_only"


def _collapse_siblings(
    candidates: list[CouplingCandidate], options: CouplingOptions
) -> tuple[list[CouplingCandidate], int]:
    """Fold near-identical reference lists (e.g. chapters of one book) greedily
    into the best-scoring representative; require explicit chapter/book evidence and the
    same known venue and relation. A common preprint server is not a book identity."""
    kept: list[CouplingCandidate] = []
    representatives: list[tuple[CouplingCandidate, frozenset[str], str]] = []
    folded = 0
    for candidate in candidates:
        references = frozenset(candidate.node.references)
        if len(references) < options.sibling_min_references:
            kept.append(candidate)
            continue
        venue = (candidate.node.venue or "").strip().lower()
        chapter = candidate.node.work_type == "book-chapter" or bool(
            re.search(r"\b(?:encyclopedia|handbook)\b", venue, re.I)
        )
        if not venue or "arxiv" in venue or not chapter:
            kept.append(candidate)
            continue
        for representative, rep_refs, rep_venue in representatives:
            if venue != rep_venue or candidate.relation != representative.relation:
                continue
            small, large = sorted((len(references), len(rep_refs)))
            if small < options.sibling_jaccard * large:
                continue
            union = len(references | rep_refs)
            if len(references & rep_refs) >= options.sibling_jaccard * union:
                representative.sibling_ids.append(candidate.node.paper_id)
                if "sibling_group" not in representative.flags:
                    representative.flags.append("sibling_group")
                folded += 1
                break
        else:
            representatives.append((candidate, references, venue))
            kept.append(candidate)
    return kept, folded


def _prioritize_coupling_only(
    candidates: list[CouplingCandidate], share: float
) -> list[CouplingCandidate]:
    """Merge two rank-sorted lists so coupling-only candidates fill at least
    ``share`` of every prefix while any remain; ties otherwise go to the score."""
    if share <= 0:
        return candidates
    coupling = [c for c in candidates if c.relation == "coupling_only"]
    others = [c for c in candidates if c.relation != "coupling_only"]
    merged: list[CouplingCandidate] = []
    i = j = 0
    while i < len(coupling) or j < len(others):
        position = len(merged) + 1
        take_coupling = i < len(coupling) and (
            j >= len(others)
            or i < share * position - 1e-9
            or (-coupling[i].score, coupling[i].node.paper_id)
            <= (-others[j].score, others[j].node.paper_id)
        )
        if take_coupling:
            merged.append(coupling[i])
            i += 1
        else:
            merged.append(others[j])
            j += 1
    return merged


def _make_ranking(
    backend: CorpusBackend,
    seeds: tuple[str, ...],
    excludes: tuple[str, ...],
    options: CouplingOptions,
    snapshot_id: str,
    created_at: float,
    relation_filter: str = "all",
    clock: Callable[[], float] = time.monotonic,
) -> _Ranking:
    counter = _CountingBackend(backend)
    corpus = _collect_corpus(counter, seeds, options, clock)
    graph = build_coupling_graph(
        corpus.papers,
        corpus.degrees,
        degree_penalty=options.degree_penalty,
        normalization=options.normalization,
        hub_ref_max_candidates=options.hub_ref_max_candidates,
    )
    transition_rows = _normalize_transition_rows(graph.adjacency)
    vectors = [
        _solve_ppr_on_rows(
            transition_rows,
            seed,
            continuation_probability=options.continuation_probability,
            tolerance=options.tolerance,
            max_iterations=options.max_iterations,
        )
        for seed in corpus.seeds
    ]
    scores = aggregate_ppr_scores(vectors, options.aggregation)
    # Match exclude_ids strictly locally over corpus.papers (zero network / zero crash risk).
    exclude_keys: set[str] = set()
    for raw_excl in excludes:
        exclude_keys.update(_local_identity_keys(raw_excl, include_title=True))
    blocked = set(excludes) | set(corpus.seeds)
    if exclude_keys:
        for cid, paper in corpus.papers.items():
            paper_keys: set[str] = set()
            for ident in (cid, paper.paper_id, *paper.aliases, *([paper.doi] if paper.doi else [])):
                paper_keys.update(_local_identity_keys(ident, include_title=False))
            nt = normalized_title(paper.title)
            if nt:
                paper_keys.add(f"title:{nt}")
            if paper_keys & exclude_keys:
                blocked.add(cid)
    seed_refs = {
        reference for seed in corpus.seeds for reference in corpus.papers[seed].references
    }

    def rarity(reference: str) -> tuple:
        degree = corpus.degrees.get(reference)
        return (0, degree, reference) if _known_degree(degree) else (1, 0, reference)

    relations: dict[str, str] = {}
    candidates = []
    seed_duplicates = 0
    for cid, paper in corpus.papers.items():
        if cid in corpus.seeds:
            continue
        shared = sorted(set(paper.references) & seed_refs)
        relations[cid] = _relation(cid, paper, corpus, seed_refs)
        if relations[cid] == "coupling_only" and not shared:
            # Reached only through other candidates: no shared foundation to show.
            relations[cid] = "unspecified"
        if cid in blocked or scores[cid] <= 0 or not paper.title.strip():
            continue
        if any(is_duplicate_of_seed(paper, corpus.papers[seed]) for seed in corpus.seeds):
            # Kept in propagation; a second record of a seed is not a recommendation.
            seed_duplicates += 1
            continue
        if relation_filter == "coupling_only" and relations[cid] != "coupling_only":
            continue
        flags = []
        score = scores[cid]
        if paper.work_type == "review" or is_survey_title(paper.title):
            flags.append("survey")
            score *= options.survey_penalty
        titles = [
            corpus.titles.get(reference, reference)
            for reference in sorted(shared, key=rarity)[:3]
        ]
        candidates.append(
            CouplingCandidate(
                paper,
                score,
                shared,
                relation=relations[cid],
                flags=flags,
                shared_foundation_titles=titles,
            )
        )
    candidates.sort(key=lambda item: (-item.score, item.node.paper_id))
    info_notes = _collapse_lower_bound_notes([*corpus.info_notes, *graph.degree_notes])
    if seed_duplicates:
        info_notes.append(f"dropped {seed_duplicates} duplicate record(s) of seeds")
    if graph.pruned_hub_references:
        info_notes.append(
            f"hub_ref_max_candidates={options.hub_ref_max_candidates}: "
            f"{len(graph.pruned_hub_references)} hub references cited by more observed "
            "papers were skipped when building coupling pairs"
        )
    if options.collapse_sibling_chapters:
        candidates, folded = _collapse_siblings(candidates, options)
        if folded:
            info_notes.append(
                f"sibling_collapse: {folded} records with near-identical reference "
                "lists were folded into their best-ranked sibling"
            )
    candidates = _prioritize_coupling_only(candidates, options.min_coupling_share)
    trace_nodes = [
        TraceNodeSnapshot(
            paper_id=cid,
            title=paper.title,
            year=paper.year,
            cited_by_count=paper.cited_by_count,
            role=(
                "seed"
                if cid in corpus.seeds
                else ("bridge" if cid in corpus.foundations else relations[cid])
            ),
            score=scores[cid],
            source_origin="coupling_ppr_local_observation",
        )
        for cid, paper in sorted(corpus.papers.items())
    ]
    truncating = list(dict.fromkeys(corpus.notes))
    informational = [
        note for note in dict.fromkeys(info_notes) if note not in truncating
    ]
    return _Ranking(
        snapshot_id,
        created_at,
        corpus.seeds,
        candidates,
        trace_nodes,
        graph.trace_edges,
        [*truncating, *informational],
        truncated=bool(truncating),
        backend_calls=counter.total,
        relation_filter=relation_filter,
    )


_MAX_TEXT_NOTES = 3


def _summary(abstract: str, limit: int = 220) -> str:
    if not (abstract or "").strip():
        return ""
    sentence = one_sentence_summary(abstract)
    return sentence if len(sentence) <= limit else sentence[: limit - 1].rstrip() + "…"


def _candidate_lines(index: int, item: CouplingCandidate) -> list[str]:
    node = item.node
    line = (
        f"{index}. [{node.paper_id}] {node.title} "
        f"({node.year or 'n.d.'}, cited by {node.cited_by_count}) — "
        f"{_RELATION_TEXT[item.relation]}"
    )
    if item.flags:
        line += f" [{', '.join(item.flags)}]"
    if item.sibling_ids:
        line += (
            f" (+{len(item.sibling_ids)} sibling records sharing the same reference list)"
        )
    line += f" | {compact_paper_ref(node)}"
    lines = [line]
    if item.shared_reference_ids:
        shown = item.shared_foundation_titles[:2] or item.shared_reference_ids[:2]
        extra = len(item.shared_reference_ids) - len(shown)
        lines.append(
            "   Shared foundations: "
            + "; ".join(shown)
            + (f" (+{extra} more)" if extra > 0 else "")
        )
    summary = _summary(node.abstract)
    if summary:
        lines.append("   Summary: " + summary)
    if node.code_urls:
        lines.append("   Code: " + node.code_urls[0])
    return lines


def _page(
    ranking: _Ranking, offset: int, limit: int, options: CouplingOptions
) -> CouplingExpansionResult:
    items = deepcopy(ranking.items[offset : offset + limit])
    ranks = {item.node.paper_id: offset + i for i, item in enumerate(items, 1)}
    remaining = max(0, len(ranking.items) - offset - len(items))
    total = len(ranking.items)
    scope = (
        "coupling-only candidates"
        if ranking.relation_filter == "coupling_only"
        else "candidates"
    )
    lines = [
        "=== expand_by_coupling: papers sharing foundations with the seeds ===",
        f"Seeds: {', '.join(ranking.seeds)}",
        (
            f"Showing {offset + 1}-{offset + len(items)} of {total} {scope}."
            if items
            else f"Showing 0 of {total} {scope} (offset={offset})."
        )
        + f" Backend calls: {ranking.backend_calls}.",
    ]
    if options.group_page_by_relation:
        groups = [
            (
                "## Same foundations, no direct citation link",
                [i for i in items if i.relation == "coupling_only"],
            ),
            (
                "## Direct neighbours of the seeds",
                [i for i in items if i.relation != "coupling_only"],
            ),
        ]
    else:
        groups = [("", items)]
    if options.group_page_by_relation and items:
        lines.append("Grouped by relation; numbers retain score-ranking positions.")
    for header, members in groups:
        if not members:
            continue
        if header:
            lines.append(f"{header} ({len(members)})")
        for item in members:
            lines.extend(_candidate_lines(ranks[item.node.paper_id], item))
    if not items:
        lines.append("No recommendations on this page of the observed graph.")
    shown_notes = ranking.notes[:_MAX_TEXT_NOTES]
    lines.extend("Observation note: " + note for note in shown_notes)
    if len(ranking.notes) > len(shown_notes):
        lines.append(f"(+{len(ranking.notes) - len(shown_notes)} more notes in trace)")
    if remaining:
        follow = f"offset={offset + len(items)}"
        if ranking.relation_filter != "all":
            follow += f", relation_filter={ranking.relation_filter}"
        lines.append(f"More: call expand_by_coupling again with {follow}")
    return CouplingExpansionResult(
        formatted_text="\n".join(lines),
        items=items,
        truncated=ranking.truncated,
        truncation_notes=list(ranking.notes),
        trace_nodes=[replace(n) for n in ranking.nodes],
        trace_edges=[replace(e) for e in ranking.edges],
        offset=offset,
        limit=limit,
        remaining_count=remaining,
        ranking_snapshot_id=ranking.snapshot_id,
        backend_calls=ranking.backend_calls,
    )


def _expand(
    backend: CorpusBackend,
    seeds: Sequence[str],
    exclude_ids: Optional[Sequence[str]],
    limit: int,
    offset: int,
    options: CouplingOptions,
    cache: _SnapshotCache,
    relation_filter: str = "all",
) -> CouplingExpansionResult:
    seed_ids = _identifiers(seeds, "seeds", allow_empty=False)
    excluded = _identifiers(
        exclude_ids if exclude_ids is not None else (), "exclude_ids", allow_empty=True
    )
    _integer(limit, "limit", 1)
    _integer(offset, "offset")
    if relation_filter not in RELATION_FILTERS:
        raise ValueError("relation_filter must be all or coupling_only")
    key = (seed_ids, excluded, options, relation_filter)
    with cache.lock:
        now = cache.clock()
        ranking = cache.entries.get(key)
        if ranking is not None and now - ranking.created_at >= cache.ttl_seconds:
            del cache.entries[key]
            ranking = None
        if ranking is None:
            if offset:
                raise RankingSnapshotError(
                    "Ranking snapshot missing or expired; restart with offset=0"
                )
            cache.serial += 1
            # IDs are process-local identifiers, not persistent dataset identities.
            snapshot_id = f"coupling-{cache.namespace}-{cache.serial}"
            ranking = _make_ranking(
                backend,
                seed_ids,
                excluded,
                options,
                snapshot_id,
                now,
                relation_filter,
                cache.clock,
            )
            ranking.created_at = cache.clock()
            cache.entries[key] = ranking
            while len(cache.entries) > cache.max_snapshots:
                cache.entries.popitem(last=False)
        cache.entries.move_to_end(key)
        return _page(ranking, offset, limit, options)


class CouplingExpander:
    """Explicitly configured algorithm and bounded cache for evaluation callers."""

    def __init__(
        self,
        backend: CorpusBackend,
        options: Optional[CouplingOptions] = None,
        *,
        snapshot_ttl_seconds: float = 900,
        max_snapshots: int = 32,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.backend = backend
        self.options = options if options is not None else CouplingOptions()
        if not isinstance(self.options, CouplingOptions):
            raise ValueError("options must be CouplingOptions")
        self._cache = _SnapshotCache(snapshot_ttl_seconds, max_snapshots, clock)

    def expand(
        self,
        seeds: Sequence[str],
        exclude_ids: Optional[Sequence[str]] = None,
        limit: int = 12,
        offset: int = 0,
        *,
        relation_filter: str = "all",
    ) -> CouplingExpansionResult:
        return _expand(
            self.backend,
            seeds,
            exclude_ids,
            limit,
            offset,
            self.options,
            self._cache,
            relation_filter,
        )


_DEFAULT_CACHES: dict[int, tuple[ReferenceType[CorpusBackend], _SnapshotCache]] = {}
_DEFAULT_CACHE_LOCK = threading.RLock()
_DEFAULT_OPTIONS = CouplingOptions()


def expand_by_coupling(
    backend: CorpusBackend,
    seeds: Sequence[str],
    exclude_ids: Optional[Sequence[str]] = None,
    limit: int = 12,
    offset: int = 0,
    *,
    relation_filter: str = "all",
    options: Optional[CouplingOptions] = None,
) -> CouplingExpansionResult:
    """MCP-compatible entry point; pagination requires the same backend instance.

    relation_filter="coupling_only" keeps only candidates with no direct citation
    link to any seed (the snapshot is keyed by the filter, so paginate with the
    same value). options defaults to the production CouplingOptions().
    """
    if options is None:
        options = _DEFAULT_OPTIONS
    elif not isinstance(options, CouplingOptions):
        raise ValueError("options must be CouplingOptions")
    key = id(backend)
    with _DEFAULT_CACHE_LOCK:
        entry = _DEFAULT_CACHES.get(key)
        if entry is None or entry[0]() is not backend:
            cache = _SnapshotCache()

            def discard(owner: ReferenceType[CorpusBackend]) -> None:
                with _DEFAULT_CACHE_LOCK:
                    current = _DEFAULT_CACHES.get(key)
                    if current is not None and current[0] is owner:
                        del _DEFAULT_CACHES[key]

            _DEFAULT_CACHES[key] = (ref(backend, discard), cache)
        else:
            cache = entry[1]
    return _expand(
        backend, seeds, exclude_ids, limit, offset, options, cache, relation_filter
    )
