"""Bounded citation acquisition, weighted bibliographic coupling and seed-wise PPR.

The MCP entry point uses the frozen five-argument interface. CouplingExpander
also accepts explicit options for deterministic ablations, without reading env
or TOML inside the algorithm. Snapshot caches contain copies of observations,
not backend objects; the default cache expires with its owning backend.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections import Counter, OrderedDict, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Mapping, Optional, Sequence
from weakref import ReferenceType, ref

from src.algorithms.coupling_contracts import CouplingCandidate, CouplingExpansionResult
from src.contracts import CorpusBackend, PaperNode, PagedResult, merge_paper_nodes
from src.trace_logger import TraceEdgeSnapshot, TraceNodeSnapshot


class RankingSnapshotError(ValueError):
    """A continuation page has no live matching ranking; restart at offset zero."""


class PPRConvergenceError(RuntimeError):
    """The numerical iteration did not reach its declared tolerance."""


def _integer(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _real(value: float, name: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


@dataclass(frozen=True)
class CouplingOptions:
    bridge_reference_limit: int = 15
    exclude_above_cited_by_count: int = 10000
    citing_limit: int = 100
    degree_penalty: bool = True
    aggregation: str = "sqrt_sum_squared"
    continuation_probability: float = 0.75
    tolerance: float = 1e-12
    max_iterations: int = 300

    def __post_init__(self) -> None:
        _integer(self.bridge_reference_limit, "bridge_reference_limit")
        _integer(self.exclude_above_cited_by_count, "exclude_above_cited_by_count")
        _integer(self.citing_limit, "citing_limit", 1)
        _integer(self.max_iterations, "max_iterations", 1)
        if type(self.degree_penalty) is not bool:
            raise ValueError("degree_penalty must be boolean")
        if self.aggregation not in ("sum", "sqrt_sum_squared"):
            raise ValueError("aggregation must be sum or sqrt_sum_squared")
        _real(self.continuation_probability, "continuation_probability")
        if not 0 <= self.continuation_probability < 1:
            raise ValueError("continuation_probability must be in [0, 1)")
        _real(self.tolerance, "tolerance")
        if self.tolerance <= 0:
            raise ValueError("tolerance must be positive")


@dataclass
class CouplingGraph:
    adjacency: dict[str, dict[str, float]]
    trace_edges: list[TraceEdgeSnapshot]
    shared_references: dict[tuple[str, str], tuple[str, ...]]
    degree_notes: list[str]


def _known_degree(value: object) -> bool:
    # A real zero is valid. Missing/invalid metadata is never silently zero-filled.
    return type(value) is int and value >= 0


def build_coupling_graph(
    papers: Mapping[str, PaperNode],
    reference_degrees: Optional[Mapping[str, Optional[int]]] = None,
    *,
    degree_penalty: bool = True,
) -> CouplingGraph:
    """Build a symmetric graph over observed canonical papers.

    A directed observed citation contributes w(ref) to the undirected pair.
    Bibliographic coupling contributes sum(w(ref)) over shared reference IDs.
    These channels add; w(r)=1/log(e+global_degree(r)), or 1 in the ablation.
    Unresolved external references still contribute coupling. Their degree uses
    the observed local incoming count as a lower bound, with an explicit note.
    """
    if type(degree_penalty) is not bool:
        raise ValueError("degree_penalty must be boolean")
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

    for source in sorted(papers):
        for target in sorted(refs[source] & papers.keys()):
            value = weight(target)
            connect(source, target, value)
            trace_edges.append(TraceEdgeSnapshot(source, target, "cites", value))

    inverted: dict[str, list[str]] = defaultdict(list)
    for paper_id in sorted(refs):
        for reference in sorted(refs[paper_id]):
            inverted[reference].append(paper_id)
    shared: dict[tuple[str, str], list[str]] = defaultdict(list)
    for reference in sorted(inverted):
        for pair in combinations(inverted[reference], 2):
            shared[pair].append(reference)
    for (source, target), references in sorted(shared.items()):
        value = math.fsum(weight(reference) for reference in references)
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
    )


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
    probability = {node: float(node == seed) for node in rows}
    c = continuation_probability
    for _ in range(max_iterations):
        updated = {node: 0.0 for node in rows}
        updated[seed] = 1.0 - c
        updated[seed] += c * math.fsum(
            probability[node] for node, row in rows.items() if not row
        )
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


@dataclass
class _Corpus:
    seeds: tuple[str, ...]
    papers: dict[str, PaperNode]
    degrees: dict[str, Optional[int]]
    foundations: tuple[str, ...]
    notes: list[str]


def _collect_corpus(
    backend: CorpusBackend, seeds: tuple[str, ...], options: CouplingOptions
) -> _Corpus:
    metadata: dict[str, PaperNode] = {}
    aliases: dict[str, str] = {}
    candidate_ids: set[str] = set()
    notes: list[str] = []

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
    eligible: list[tuple[int, str]] = []
    for reference in canonical_references:
        degree = metadata[reference].cited_by_count if reference in metadata else None
        if not _known_degree(degree):
            degree = local_degrees[reference]
            notes.append(
                f"bridge degree_source=observed_local_lower_bound: {reference}={degree}"
            )
        if degree <= options.exclude_above_cited_by_count:
            eligible.append((degree, reference))
    eligible.sort()
    foundations = tuple(
        reference for _, reference in eligible[: options.bridge_reference_limit]
    )
    if len(eligible) > options.bridge_reference_limit:
        notes.append(
            f"bridge_reference_limit: expanded {len(foundations)}/{len(eligible)} eligible references"
        )

    def accept_citing(targets: Sequence[str], label: str) -> None:
        if not targets:
            return
        page: PagedResult[PaperNode] = backend.get_citing_papers(
            targets, limit=options.citing_limit
        )
        if (
            page.truncated
            or page.next_cursor
            or (
                page.total_estimate is not None
                and page.total_estimate > len(page.items)
            )
        ):
            notes.append(
                f"{label}: fetched {len(page.items)}/{page.total_estimate if page.total_estimate is not None else '?'}; "
                f"{page.source_note or 'upstream observation incomplete'}"
            )
        for node in page.items:
            accept({node.paper_id: node}, candidates=True)

    accept_citing(canonical_seeds, "seed_citations")
    # Query foundations separately: a busy reference must not consume another
    # foundation's entire union page and hide its low-citation peers.
    for reference in foundations:
        accept_citing((reference,), f"bridge_citations[{reference}]")
    all_references = sorted(
        {ref for cid in candidate_ids for ref in metadata[cid].references if ref}
    )
    unresolved = [ref for ref in all_references if ref not in aliases]
    if unresolved:
        accept(backend.get_papers_batch(unresolved), candidates=False)
    papers = {}
    for cid in sorted(candidate_ids):
        paper = deepcopy(metadata[cid])
        paper.references = sorted(
            {aliases.get(ref, ref) for ref in paper.references if ref} - {cid}
        )
        papers[cid] = paper
    degrees = {cid: paper.cited_by_count for cid, paper in metadata.items()}
    return _Corpus(canonical_seeds, papers, degrees, foundations, notes)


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
    notes: list[str]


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


def _make_ranking(
    backend: CorpusBackend,
    seeds: tuple[str, ...],
    excludes: tuple[str, ...],
    options: CouplingOptions,
    snapshot_id: str,
    created_at: float,
) -> _Ranking:
    corpus = _collect_corpus(backend, seeds, options)
    graph = build_coupling_graph(
        corpus.papers, corpus.degrees, degree_penalty=options.degree_penalty
    )
    vectors = [
        personalized_pagerank(
            graph.adjacency,
            seed,
            continuation_probability=options.continuation_probability,
            tolerance=options.tolerance,
            max_iterations=options.max_iterations,
        )
        for seed in corpus.seeds
    ]
    scores = aggregate_ppr_scores(vectors, options.aggregation)
    # Exclude resolution must not enrich or prune the graph used for propagation.
    resolved_excludes = backend.resolve_papers(excludes) if excludes else {}
    blocked = (
        set(excludes)
        | set(corpus.seeds)
        | {node.paper_id for node in resolved_excludes.values()}
    )
    for cid, paper in corpus.papers.items():
        if set(paper.aliases) & set(excludes):
            blocked.add(cid)
    candidates = []
    for cid, paper in corpus.papers.items():
        if cid in blocked or scores[cid] <= 0 or not paper.title.strip():
            continue
        shared = sorted(
            {
                reference
                for seed in corpus.seeds
                for reference in graph.shared_references.get(
                    tuple(sorted((cid, seed))), ()
                )
            }
        )
        candidates.append(CouplingCandidate(paper, scores[cid], shared))
    candidates.sort(key=lambda item: (-item.score, item.node.paper_id))
    trace_nodes = [
        TraceNodeSnapshot(
            paper_id=cid,
            title=paper.title,
            year=paper.year,
            cited_by_count=paper.cited_by_count,
            role=(
                "seed"
                if cid in corpus.seeds
                else ("bridge" if cid in corpus.foundations else "candidate")
            ),
            score=scores[cid],
            source_origin="coupling_ppr_local_observation",
        )
        for cid, paper in sorted(corpus.papers.items())
    ]
    return _Ranking(
        snapshot_id,
        created_at,
        corpus.seeds,
        candidates,
        trace_nodes,
        graph.trace_edges,
        list(dict.fromkeys([*corpus.notes, *graph.degree_notes])),
    )


def _page(
    ranking: _Ranking, offset: int, limit: int, options: CouplingOptions
) -> CouplingExpansionResult:
    items = deepcopy(ranking.items[offset : offset + limit])
    remaining = max(0, len(ranking.items) - offset - len(items))
    lines = [
        "=== Coupling & multi-seed PPR: local observed graph ===",
        f"Seeds: {', '.join(ranking.seeds)}",
        f"Ranking snapshot: {ranking.snapshot_id}",
        f"Aggregation: {options.aggregation}; scores are ranking scores, not probabilities of relevance.",
        f"Showing {len(items)}/{len(ranking.items)} recommendations; offset={offset}; remaining={remaining}.",
    ]
    for index, item in enumerate(items, offset + 1):
        lines.append(
            f"{index}. [{item.node.paper_id}] {item.node.title} ({item.node.year or 'n.d.'}) | score={item.score:.8g}"
        )
        if item.shared_reference_ids:
            examples = item.shared_reference_ids[:3]
            extra = len(item.shared_reference_ids) - len(examples)
            lines.append(
                f"   Shared references with seeds ({len(item.shared_reference_ids)}): "
                + ", ".join(examples)
                + (f"; {extra} additional shared references" if extra else "")
            )
        if item.node.paper_url:
            lines.append("   URL: " + item.node.paper_url)
    if not items:
        lines.append("No recommendations on this page of the observed graph.")
    lines.extend("Observation note: " + note for note in ranking.notes)
    return CouplingExpansionResult(
        formatted_text="\n".join(lines),
        items=items,
        truncated=bool(ranking.notes),
        truncation_notes=list(ranking.notes),
        trace_nodes=deepcopy(ranking.nodes),
        trace_edges=deepcopy(ranking.edges),
        offset=offset,
        limit=limit,
        remaining_count=remaining,
        ranking_snapshot_id=ranking.snapshot_id,
    )


def _expand(
    backend: CorpusBackend,
    seeds: Sequence[str],
    exclude_ids: Optional[Sequence[str]],
    limit: int,
    offset: int,
    options: CouplingOptions,
    cache: _SnapshotCache,
) -> CouplingExpansionResult:
    seed_ids = _identifiers(seeds, "seeds", allow_empty=False)
    excluded = _identifiers(
        exclude_ids if exclude_ids is not None else (), "exclude_ids", allow_empty=True
    )
    _integer(limit, "limit", 1)
    _integer(offset, "offset")
    key = (seed_ids, excluded, options)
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
                backend, seed_ids, excluded, options, snapshot_id, now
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
    ) -> CouplingExpansionResult:
        return _expand(
            self.backend, seeds, exclude_ids, limit, offset, self.options, self._cache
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
) -> CouplingExpansionResult:
    """MCP-compatible entry point; pagination requires the same backend instance."""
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
    return _expand(backend, seeds, exclude_ids, limit, offset, _DEFAULT_OPTIONS, cache)
