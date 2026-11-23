"""
CiteLode Formal MCP Server (`src/servers/ours_mcp.py`).

Exposes ONLY the 3 stateless MCP tools defined in `docs/ARCHITECTURE_AND_PLAN.md`:
1. `search_and_cluster(queries: list[str], top_n_per_cluster: int = 5)`
2. `expand_by_coupling(seeds: list[str], exclude_ids: list[str] = [], limit: int = 12, offset: int = 0)`
3. `locate_evidence(paper_ids: list[str], conditions: list[str])`

Design Red Lines Enforced:
- Stateless tool signatures: NO `graph_id` parameter, NO `token_budget` cap, NO full-paper reader.
- Plugin-mounts Track A's `src.algorithms.coupling_ppr` dynamically when merged, with a
  spec-compliant built-in fallback when running standalone on `track-b`.
- Automatically appends structured `TraceEvent` JSONL lines via `TraceLogger`.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import math
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from src.algorithms.search_cluster import one_sentence_summary, search_and_cluster
from src.algorithms.section_locator import locate_evidence
from src.config import ConfigError, RuntimeSettings, load_settings
from src.contracts import CorpusBackend, PagedResult, PaperNode
from src.servers._runtime import (
    RegisteredTool,
    build_sdk_mcp_server,
    create_backend,
    run_mcp_stdio,
)
from src.trace_logger import TraceEdgeSnapshot, TraceLogger, TraceNodeSnapshot


@dataclass
class _NormalizedCouplingResult:
    formatted_text: str
    truncated: bool = False
    truncation_notes: List[str] = field(default_factory=list)
    trace_nodes: List[TraceNodeSnapshot] = field(default_factory=list)
    trace_edges: List[TraceEdgeSnapshot] = field(default_factory=list)
    status_summary: Dict[str, int] = field(default_factory=dict)


# --- Dynamic Plugin Loader & Spec-Compliant Fallback for Tool 2 ---


def _discover_track_a_coupling_fn() -> Optional[Callable[..., Any]]:
    try:
        mod = importlib.import_module("src.algorithms.coupling_ppr")
    except ModuleNotFoundError:
        return None
    for attr in ("expand_by_coupling", "run_coupling_ppr", "coupling_ppr"):
        fn = getattr(mod, attr, None)
        if callable(fn):
            return fn
    return None


def _call_external_coupling_fn(
    fn: Callable[..., Any],
    backend: CorpusBackend,
    seeds: List[str],
    exclude_ids: List[str],
    limit: int,
    offset: int,
) -> _NormalizedCouplingResult:
    sig = inspect.signature(fn)
    params = list(sig.parameters.keys())
    kwargs: Dict[str, Any] = {}
    args: List[Any] = []

    if params and params[0] in ("backend", "corpus", "corpus_backend"):
        kwargs[params[0]] = backend
    else:
        args.append(backend)

    for key, val in (
        ("seeds", seeds),
        ("seed_ids", seeds),
        ("exclude_ids", exclude_ids),
        ("limit", limit),
        ("offset", offset),
    ):
        if key in sig.parameters:
            kwargs[key] = val

    raw_out = fn(*args, **kwargs)
    if isinstance(raw_out, str):
        return _NormalizedCouplingResult(formatted_text=raw_out)

    truncated = bool(getattr(raw_out, "truncated", False))
    notes = list(getattr(raw_out, "truncation_notes", None) or [])
    if getattr(raw_out, "source_note", None) and truncated and not notes:
        notes.append(str(raw_out.source_note))

    t_nodes = list(getattr(raw_out, "trace_nodes", None) or getattr(raw_out, "nodes", None) or [])
    t_edges = list(getattr(raw_out, "trace_edges", None) or getattr(raw_out, "edges", None) or [])

    items_seq = getattr(raw_out, "items", None)
    if items_seq is None and isinstance(raw_out, (list, tuple)):
        items_seq = raw_out

    eff_off = getattr(raw_out, "offset", offset)
    eff_lim = getattr(raw_out, "limit", limit)
    coupling_summary: Dict[str, int] = {
        "offset": int(eff_off) if isinstance(eff_off, int) and not isinstance(eff_off, bool) else int(offset),
        "limit": int(eff_lim) if isinstance(eff_lim, int) and not isinstance(eff_lim, bool) else int(limit),
    }
    if isinstance(items_seq, (list, tuple)):
        coupling_summary["returned_candidates"] = len(items_seq)
        shared_cands = sum(1 for item in items_seq if getattr(item, "shared_reference_ids", None))
        shared_links = sum(len(getattr(item, "shared_reference_ids", None) or ()) for item in items_seq)
        if shared_cands > 0:
            coupling_summary["shared_ref_candidates"] = shared_cands
        if shared_links > 0:
            coupling_summary["shared_ref_links"] = shared_links

    rem_cnt = getattr(raw_out, "remaining_count", None)
    if isinstance(rem_cnt, int) and not isinstance(rem_cnt, bool) and rem_cnt >= 0:
        coupling_summary["remaining_count"] = rem_cnt
    snap_id = getattr(raw_out, "ranking_snapshot_id", None)
    if isinstance(snap_id, str) and snap_id.strip():
        coupling_summary["has_ranking_snapshot"] = 1

    for text_attr in ("formatted_text", "output_text", "text", "markdown"):
        val = getattr(raw_out, text_attr, None)
        if isinstance(val, str) and val.strip():
            return _NormalizedCouplingResult(
                formatted_text=val,
                truncated=truncated,
                truncation_notes=notes,
                trace_nodes=t_nodes,
                trace_edges=t_edges,
                status_summary=coupling_summary,
            )

    # Adapt `PagedResult` or sequence of scored nodes if Track A returns structured items without formatting
    items = items_seq
    if items is not None:
        lines = [f"=== Coupling & Citation Expansion ({len(items)} candidates, offset={offset}, limit={limit}) ==="]
        converted_nodes: List[TraceNodeSnapshot] = []
        for idx, item in enumerate(items, start=offset + 1):
            pnode = getattr(item, "node", item)
            score = getattr(item, "score", getattr(pnode, "raw_score", 0.0))
            if isinstance(pnode, PaperNode):
                lines.append(
                    f"{idx}. [{pnode.paper_id}] {pnode.title} ({pnode.year or 'n.d.'}, Cited: {pnode.cited_by_count}, Score: {score:.4f})"
                    f"{f' | URL: {pnode.paper_url}' if pnode.paper_url else ''}"
                )
                lines.append(f"   Summary: {one_sentence_summary(pnode.abstract)}")
                converted_nodes.append(
                    TraceNodeSnapshot(
                        paper_id=pnode.paper_id,
                        title=pnode.title,
                        year=pnode.year,
                        cited_by_count=pnode.cited_by_count,
                        role="candidate",
                        score=float(score),
                        source_origin="two_hop_coupling",
                    )
                )
        if notes:
            lines.append(f"Pagination/Truncation Note: {'; '.join(notes)}")
        return _NormalizedCouplingResult(
            formatted_text="\n".join(lines),
            truncated=truncated,
            truncation_notes=notes,
            trace_nodes=t_nodes or converted_nodes,
            trace_edges=t_edges,
            status_summary=coupling_summary,
        )

    return _NormalizedCouplingResult(
        formatted_text=str(raw_out),
        truncated=truncated,
        truncation_notes=notes,
        status_summary=coupling_summary,
    )


def _builtin_coupling_ppr_fallback(
    backend: CorpusBackend,
    seeds: Sequence[str],
    exclude_ids: Sequence[str],
    limit: int = 12,
    offset: int = 0,
    *,
    alpha: float = 0.75,
    niche_foundation_cap: int = 12,
    mega_hub_threshold: int = 10000,
) -> _NormalizedCouplingResult:
    """
    Spec-compliant fallback implementation of Tool 2 (`expand_by_coupling`) used ONLY when
    `src.algorithms.coupling_ppr` is not yet merged onto the current branch:
    1. Degree-filtered two-hop bridge (`s -> r* <- u`) skipping >=10k-citation mega-hubs.
    2. Degree-penalized bipartite/citation weights `1 / ln(e + deg)`.
    3. Per-seed local restart walk (`alpha = 0.75`) WITHOUT blocking `exclude_ids` on the graph.
    4. Parameter-free Power Mean aggregation `S(v) = (sum_{s in S} sqrt(pi_s(v)))^2`.
    5. Output-only filtering of `seeds` and `exclude_ids`, elbow floor, and `(offset, limit)` slicing.
    """
    clean_seeds = [s.strip() for s in (seeds or []) if s and s.strip()]
    if not clean_seeds:
        return _NormalizedCouplingResult(formatted_text="No non-empty seed paper IDs provided.")

    effective_limit = max(1, int(limit))
    effective_offset = max(0, int(offset))

    # Resolve seed nodes (accepting canonical IDs, arXiv IDs, DOIs, or titles)
    seed_batch = backend.get_papers_batch(clean_seeds)
    unresolved = [s for s in clean_seeds if s not in seed_batch]
    if unresolved:
        seed_batch.update(backend.resolve_papers(unresolved))

    seed_nodes: Dict[str, PaperNode] = {}
    for s in clean_seeds:
        if s in seed_batch:
            p = seed_batch[s]
            seed_nodes[p.paper_id] = p

    if not seed_nodes:
        return _NormalizedCouplingResult(
            formatted_text=f"Could not resolve any seed identifiers: {clean_seeds}"
        )

    canonical_seeds = list(seed_nodes.keys())
    known_primary: Dict[str, PaperNode] = dict(seed_nodes)
    dangling_or_ref_meta: Dict[str, PaperNode] = {}
    alias_to_canon: Dict[str, str] = {}

    def _register_known(p: PaperNode, primary: bool = True) -> None:
        if primary:
            known_primary[p.paper_id] = p
        else:
            dangling_or_ref_meta[p.paper_id] = p
        alias_to_canon[p.paper_id] = p.paper_id
        alias_to_canon[p.paper_id.lower()] = p.paper_id
        for al in p.aliases:
            alias_to_canon[al] = p.paper_id
            alias_to_canon[al.lower()] = p.paper_id

    for p in seed_nodes.values():
        _register_known(p, primary=True)

    truncated_any = False
    truncation_notes: List[str] = []

    # 1. Fetch 1-hop outgoing references of seeds + their global citation counts
    seed_out_refs: Counter[str] = Counter()
    for s_node in seed_nodes.values():
        for ref_id in s_node.references:
            seed_out_refs[ref_id] += 1

    ref_batch = backend.get_papers_batch(list(seed_out_refs.keys())) if seed_out_refs else {}
    for ref_id, r_node in ref_batch.items():
        # Distinguish full primary papers (with abstract or non-dangling) from pure external hubs
        if r_node.abstract or r_node.paper_id in known_primary:
            _register_known(r_node, primary=True)
        else:
            _register_known(r_node, primary=False)

    # 2. Fetch 1-hop incoming citing papers of seeds
    citing_1hop: PagedResult[PaperNode] = backend.get_citing_papers(canonical_seeds, limit=100)
    if citing_1hop.truncated:
        truncated_any = True
        truncation_notes.append(
            f"seed_citers: fetched {citing_1hop.fetched_count}/{citing_1hop.total_estimate or '?'}"
        )
    for c_node in citing_1hop.items:
        _register_known(c_node, primary=True)

    # 3. Degree-filtered Two-Hop Niche Bridge: select top 10-15 specific foundations r* (<10k cites)
    #    Exclude seeds themselves (already queried in 1-hop) and separate low-degree niche foundations
    #    from mid-degree foundations so 500+ citation papers never crowd out niche/0-cite peers in union queries.
    seed_canon_set = set(canonical_seeds)
    tier1_niche: List[Tuple[float, str]] = []
    tier2_mid: List[Tuple[float, str]] = []
    for raw_ref, seed_support in seed_out_refs.items():
        canon_ref = alias_to_canon.get(raw_ref, raw_ref)
        if canon_ref in seed_canon_set:
            continue
        r_meta = known_primary.get(canon_ref) or dangling_or_ref_meta.get(canon_ref)
        cites = r_meta.cited_by_count if r_meta else 0
        if cites >= mega_hub_threshold:
            continue
        specificity = seed_support / math.log(math.e + max(0, cites))
        if cites <= 300:
            tier1_niche.append((specificity, canon_ref))
        else:
            tier2_mid.append((specificity, canon_ref))

    tier1_niche.sort(key=lambda x: (-x[0], x[1]))
    tier2_mid.sort(key=lambda x: (-x[0], x[1]))
    tier1_ids = [r_id for _sc, r_id in tier1_niche[:niche_foundation_cap]]
    rem_slots = max(0, niche_foundation_cap - len(tier1_ids))
    tier2_ids = [r_id for _sc, r_id in tier2_mid[:rem_slots]]
    niche_foundations = [*tier1_ids, *tier2_ids]

    niche_batches: List[Tuple[str, List[str]]] = []
    for chunk_idx in range(0, len(tier1_ids), 2):
        niche_batches.append((f"niche_t1_{chunk_idx // 2 + 1}", tier1_ids[chunk_idx : chunk_idx + 2]))
    if tier2_ids:
        niche_batches.append(("niche_tier2", tier2_ids))

    for tier_label, batch_r_ids in niche_batches:
        if not batch_r_ids:
            continue
        citing_2hop = backend.get_citing_papers(batch_r_ids, limit=100)
        if citing_2hop.truncated:
            truncated_any = True
            truncation_notes.append(
                f"two_hop_{tier_label}_citers: fetched {citing_2hop.fetched_count}/{citing_2hop.total_estimate or '?'}"
            )
        for peer_node in citing_2hop.items:
            _register_known(peer_node, primary=True)

    # Also batch-fetch shared external references among discovered primary nodes to weight coupling edges accurately
    all_ref_counts: Counter[str] = Counter()
    for p in known_primary.values():
        for r in p.references:
            cr = alias_to_canon.get(r, r)
            all_ref_counts[cr] += 1
    unknown_shared = [
        r for r, cnt in all_ref_counts.items()
        if cnt >= 2 and r not in known_primary and r not in dangling_or_ref_meta
    ][:100]
    if unknown_shared:
        extra_refs = backend.get_papers_batch(unknown_shared)
        for r_node in extra_refs.values():
            _register_known(r_node, primary=bool(r_node.abstract))

    # 4. Construct Degree-Penalized Undirected Local Graph (including dangling foundations as bridge nodes)
    #    Crucial rule: `exclude_ids` are NOT removed from the graph!
    adj: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    edge_Provenance: Dict[Tuple[str, str], Tuple[str, Optional[str], float]] = {}

    def _node_penalty(nid: str) -> float:
        meta = known_primary.get(nid) or dangling_or_ref_meta.get(nid)
        global_deg = meta.cited_by_count if meta else 0
        local_deg = all_ref_counts.get(nid, 0)
        eff_deg = max(global_deg, local_deg)
        if eff_deg >= 20000:
            return 0.02 / math.log(math.e + eff_deg)
        return 1.0 / math.log(math.e + max(0, eff_deg))

    for p in known_primary.values():
        u = p.paper_id
        for raw_ref in p.references:
            v = alias_to_canon.get(raw_ref, raw_ref)
            if u == v:
                continue
            w = _node_penalty(v)
            if w <= 0.0:
                continue
            adj[u][v] += w
            adj[v][u] += w
            if v in known_primary:
                pair = (min(u, v), max(u, v))
                edge_Provenance[pair] = ("cites", None, w)

    # 5. Run Restart Random Walk (PPR, alpha = 0.75) Independently for Each Seed & Power-Mean Aggregate
    per_seed_pi: Dict[str, Dict[str, float]] = {}
    row_sums: Dict[str, float] = {u: sum(nbrs.values()) for u, nbrs in adj.items()}

    for s_id in canonical_seeds:
        pi: Dict[str, float] = {s_id: 1.0}
        for _it in range(28):
            nxt: Dict[str, float] = defaultdict(float)
            nxt[s_id] += 1.0 - alpha
            for u, mass in pi.items():
                if mass <= 1e-10:
                    continue
                tot_w = row_sums.get(u, 0.0)
                if tot_w <= 1e-12:
                    nxt[s_id] += alpha * mass
                else:
                    scale = alpha * mass / tot_w
                    for v, w in adj[u].items():
                        nxt[v] += scale * w
            pi = dict(nxt)
        per_seed_pi[s_id] = pi

    # Power Mean S(v) = (sum_{s in S} sqrt(pi_s(v)))^2
    # Resolve exclude_ids (and their aliases) strictly for OUTPUT filtering only
    excl_raw = [e.strip() for e in (exclude_ids or []) if e and e.strip()]
    excl_resolved = backend.get_papers_batch(excl_raw) if excl_raw else {}
    excluded_canon: Set[str] = set(canonical_seeds)
    for e in excl_raw:
        excluded_canon.add(alias_to_canon.get(e, alias_to_canon.get(e.lower(), e)))
        if e in excl_resolved:
            excluded_canon.add(excl_resolved[e].paper_id)

    scored_candidates: List[Tuple[float, int, PaperNode, List[str]]] = []
    seed_ref_sets = {
        s_id: {alias_to_canon.get(r, r) for r in seed_nodes[s_id].references}
        for s_id in canonical_seeds
    }

    for cand_id, cand_node in known_primary.items():
        if cand_id in excluded_canon:
            continue
        sqrt_sum = 0.0
        active_seeds = 0
        for s_id in canonical_seeds:
            p_val = per_seed_pi[s_id].get(cand_id, 0.0)
            if p_val > 1e-7:
                sqrt_sum += math.sqrt(p_val)
                active_seeds += 1
        agg_score = sqrt_sum * sqrt_sum
        if agg_score <= 1e-6:
            continue

        # Explain structural connection to seeds (direct citation vs shared niche foundation)
        cand_refs = {alias_to_canon.get(r, r) for r in cand_node.references}
        reasons: List[str] = []
        for s_id in canonical_seeds:
            if s_id in cand_refs:
                reasons.append(f"cites {s_id}")
            elif cand_id in seed_ref_sets[s_id]:
                reasons.append(f"cited by {s_id}")
            else:
                shared_niche = [
                    r for r in (cand_refs & seed_ref_sets[s_id])
                    if r in niche_foundations
                ]
                if shared_niche:
                    reasons.append(f"coupled with {s_id} via {shared_niche[0]}")
        scored_candidates.append((agg_score, active_seeds, cand_node, reasons))

    scored_candidates.sort(
        key=lambda x: (-x[0], -x[1], -x[2].cited_by_count, x[2].paper_id)
    )

    # Mild score floor relative to top candidate to prune ultra-weak hub leakage
    if scored_candidates:
        top_s = scored_candidates[0][0]
        scored_candidates = [x for x in scored_candidates if x[0] >= 0.03 * top_s]

    total_avail = len(scored_candidates)
    sliced = scored_candidates[effective_offset : effective_offset + effective_limit]
    remaining_after_page = max(0, total_avail - (effective_offset + len(sliced)))
    if remaining_after_page > 0:
        truncated_any = True
        truncation_notes.append(
            f"page_slice: showing [{effective_offset}:{effective_offset + len(sliced)}] of {total_avail} coupled candidates"
        )

    # Build Trace Nodes & Edges
    trace_nodes: List[TraceNodeSnapshot] = []
    for s_id in canonical_seeds:
        sn = seed_nodes[s_id]
        trace_nodes.append(
            TraceNodeSnapshot(
                paper_id=s_id,
                title=sn.title,
                year=sn.year,
                cited_by_count=sn.cited_by_count,
                role="seed",
                score=1.0,
                source_origin="seed",
            )
        )

    trace_edges: List[TraceEdgeSnapshot] = []
    for sc, act_s, c_node, reasons in sliced:
        role = "bridge" if act_s >= 2 and len(canonical_seeds) >= 2 else "candidate"
        trace_nodes.append(
            TraceNodeSnapshot(
                paper_id=c_node.paper_id,
                title=c_node.title,
                year=c_node.year,
                cited_by_count=c_node.cited_by_count,
                role=role,
                score=round(sc, 6),
                source_origin="two_hop_coupling",
            )
        )
        cand_refs = {alias_to_canon.get(r, r) for r in c_node.references}
        for s_id in canonical_seeds:
            if s_id in cand_refs:
                trace_edges.append(
                    TraceEdgeSnapshot(source=c_node.paper_id, target=s_id, edge_type="cites", weight=round(sc, 4))
                )
            elif c_node.paper_id in seed_ref_sets[s_id]:
                trace_edges.append(
                    TraceEdgeSnapshot(source=s_id, target=c_node.paper_id, edge_type="cites", weight=round(sc, 4))
                )
            shared_n = sorted(r for r in (cand_refs & seed_ref_sets[s_id]) if r in niche_foundations)
            if shared_n:
                trace_edges.append(
                    TraceEdgeSnapshot(
                        source=s_id,
                        target=c_node.paper_id,
                        edge_type="bib_coupling",
                        weight=round(sc, 4),
                        shared_via=shared_n[0],
                    )
                )

    lines: List[str] = [
        (
            f"=== Degree-Penalized Coupling & Multi-Seed PPR Expansion "
            f"(seeds={canonical_seeds}, showing {len(sliced)}/{total_avail}, offset={effective_offset}) ==="
        )
    ]
    for rank_idx, (sc, act_s, c_node, reasons) in enumerate(sliced, start=effective_offset + 1):
        why_str = "; ".join(reasons[:2]) if reasons else "local citation/coupling walk"
        bridge_tag = f" [Multi-Seed Bridge {act_s}/{len(canonical_seeds)}]" if act_s >= 2 and len(canonical_seeds) >= 2 else ""
        url_str = f" | URL: {c_node.paper_url}" if c_node.paper_url else ""
        lines.append(
            f"{rank_idx}. [{c_node.paper_id}] {c_node.title} ({c_node.year or 'n.d.'}, Cited: {c_node.cited_by_count}, "
            f"PowerMean: {sc:.4f}){bridge_tag}{url_str}"
        )
        lines.append(f"   Linkage: {why_str}")
        lines.append(f"   Summary: {one_sentence_summary(c_node.abstract)}")

    if remaining_after_page > 0:
        lines.append(
            f"... (+{remaining_after_page} additional coupled candidates available; call with offset={effective_offset + len(sliced)}, limit={effective_limit})"
        )
    if truncation_notes:
        lines.append(f"Pagination/Truncation Note: {'; '.join(truncation_notes)}")

    return _NormalizedCouplingResult(
        formatted_text="\n".join(lines),
        truncated=truncated_any,
        truncation_notes=truncation_notes,
        trace_nodes=trace_nodes,
        trace_edges=trace_edges,
        status_summary={
            "returned_candidates": len(sliced),
            "offset": effective_offset,
            "limit": effective_limit,
            "remaining_count": remaining_after_page,
        },
    )


# --- Stateless OursMCPService ---


class OursMCPService:
    """
    Stateless CiteLode MCP tool service binding `search_and_cluster`, `expand_by_coupling`,
    and `locate_evidence` to a `CorpusBackend` and `TraceLogger`.
    """

    def __init__(
        self,
        backend: CorpusBackend,
        backend_name: str = "fixture",
        *,
        enable_section_weights: bool = True,
        trace_logger: Optional[TraceLogger] = None,
        log_dir: Optional[Path] = None,
        session_id: Optional[str] = None,
        coupling_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.backend = backend
        self.backend_name = backend_name
        self.enable_section_weights = enable_section_weights
        self.logger = trace_logger or TraceLogger(
            log_dir=log_dir,
            session_id=session_id,
            backend_name=backend_name,
        )
        self._coupling_fn = coupling_fn if coupling_fn is not None else _discover_track_a_coupling_fn()

    def search_and_cluster(
        self,
        queries: list[str],
        top_n_per_cluster: int = 5,
    ) -> str:
        """
        Multi-query literature retrieval with post-RRF noise pruning, MinHash-LSH + exact
        version-safe deduplication, fixed-seed Louvain lineage clustering, and dual-channel output.
        """
        t0 = time.perf_counter()
        inputs = {"queries": list(queries or []), "top_n_per_cluster": int(top_n_per_cluster)}
        try:
            out = search_and_cluster(
                self.backend,
                queries=queries,
                top_n_per_cluster=top_n_per_cluster,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.logger.log_call(
                tool_name="search_and_cluster",
                inputs=inputs,
                output_text=out.formatted_text,
                elapsed_ms=elapsed_ms,
                truncated=out.truncated,
                truncation_notes=out.truncation_notes,
                nodes=out.trace_nodes,
                edges=out.trace_edges,
                clusters=out.trace_clusters,
                phase="exploration",
            )
            return out.formatted_text
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = f"Error in search_and_cluster: {exc}"
            self.logger.log_call(
                tool_name="search_and_cluster",
                inputs=inputs,
                output_text=err_msg,
                elapsed_ms=elapsed_ms,
                error=str(exc),
                phase="exploration",
            )
            raise

    def expand_by_coupling(
        self,
        seeds: list[str],
        exclude_ids: list[str] = [],
        limit: int = 12,
        offset: int = 0,
    ) -> str:
        """
        Two-hop niche foundation coupling + degree-penalized multi-seed Personalized PageRank
        expansion (`S(v) = (sum sqrt(pi_s(v)))^2`). `exclude_ids` filters output without blocking walks.
        """
        t0 = time.perf_counter()
        safe_seeds = list(seeds or [])
        safe_excl = list(exclude_ids or [])
        inputs = {
            "seeds": safe_seeds,
            "exclude_ids": safe_excl,
            "limit": int(limit),
            "offset": int(offset),
        }
        try:
            if self._coupling_fn is not None:
                norm_res = _call_external_coupling_fn(
                    self._coupling_fn,
                    self.backend,
                    safe_seeds,
                    safe_excl,
                    int(limit),
                    int(offset),
                )
            else:
                norm_res = _builtin_coupling_ppr_fallback(
                    self.backend,
                    safe_seeds,
                    safe_excl,
                    limit=int(limit),
                    offset=int(offset),
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.logger.log_call(
                tool_name="expand_by_coupling",
                inputs=inputs,
                output_text=norm_res.formatted_text,
                elapsed_ms=elapsed_ms,
                truncated=norm_res.truncated,
                truncation_notes=norm_res.truncation_notes,
                nodes=norm_res.trace_nodes,
                edges=norm_res.trace_edges,
                status_summary=norm_res.status_summary,
                phase="exploration",
            )
            return norm_res.formatted_text
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = f"Error in expand_by_coupling: {exc}"
            self.logger.log_call(
                tool_name="expand_by_coupling",
                inputs=inputs,
                output_text=err_msg,
                elapsed_ms=elapsed_ms,
                error=str(exc),
                phase="exploration",
            )
            raise

    def locate_evidence(
        self,
        paper_ids: list[str],
        conditions: list[str],
    ) -> str:
        """
        Horizontally verify conditions across candidate papers, returning 1-2 short snippets
        per `(paper_id, condition)` with honest three-state status (`MATCH_FOUND`,
        `NO_MATCH_IN_FULLTEXT`, `ABSTRACT_ONLY_NO_MATCH`) and `paper_url` for host handoff.
        """
        t0 = time.perf_counter()
        safe_pids = list(paper_ids or [])
        safe_conds = list(conditions or [])
        inputs = {"paper_ids": safe_pids, "conditions": safe_conds}
        try:
            out = locate_evidence(
                self.backend,
                paper_ids=safe_pids,
                conditions=safe_conds,
                enable_section_weights=self.enable_section_weights,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.logger.log_call(
                tool_name="locate_evidence",
                inputs=inputs,
                output_text=out.formatted_text,
                elapsed_ms=elapsed_ms,
                truncated=out.truncated,
                truncation_notes=out.truncation_notes,
                nodes=out.trace_nodes,
                status_summary=out.status_summary,
                error=out.partial_error,
                phase="verification",
            )
            return out.formatted_text
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = f"Error in locate_evidence: {exc}"
            self.logger.log_call(
                tool_name="locate_evidence",
                inputs=inputs,
                output_text=err_msg,
                elapsed_ms=elapsed_ms,
                error=str(exc),
                phase="verification",
            )
            raise

    def registered_tools(self) -> List[RegisteredTool]:
        return [
            RegisteredTool(
                name="search_and_cluster",
                description=(
                    "Search literature across multiple aspect/synonym queries, deduplicate cross-source "
                    "versions, and organize results into top direct hits plus Louvain research clusters."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "queries": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "1-4 search queries covering topic synonyms or distinct sub-aspects.",
                        },
                        "top_n_per_cluster": {
                            "type": "integer",
                            "default": 5,
                            "description": "Max compact directory entries shown per cluster.",
                        },
                    },
                    "required": ["queries"],
                },
                handler=self.search_and_cluster,
            ),
            RegisteredTool(
                name="expand_by_coupling",
                description=(
                    "Expand from seed paper IDs via two-hop niche foundation coupling and degree-penalized "
                    "multi-seed Personalized PageRank (`S(v) = (sum sqrt(pi_s(v)))^2`)."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "seeds": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Canonical or alias paper IDs (`oa:...`, `s2:...`, `arxiv:...`) to expand from.",
                        },
                        "exclude_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "default": [],
                            "description": "Already-seen paper IDs excluded from output without blocking graph walks.",
                        },
                        "limit": {
                            "type": "integer",
                            "default": 12,
                            "description": "Number of coupled candidates to return.",
                        },
                        "offset": {
                            "type": "integer",
                            "default": 0,
                            "description": "Pagination offset into ranked coupled candidates.",
                        },
                    },
                    "required": ["seeds"],
                },
                handler=self.expand_by_coupling,
            ),
            RegisteredTool(
                name="locate_evidence",
                description=(
                    "Horizontally verify technical conditions across candidate papers; returns 1-2 short "
                    "evidence snippets per `(paper_id, condition)` with honest three-state status and `paper_url`."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "paper_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Candidate paper IDs to verify horizontally.",
                        },
                        "conditions": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Specific technical conditions or experimental claims to check.",
                        },
                    },
                    "required": ["paper_ids", "conditions"],
                },
                handler=self.locate_evidence,
            ),
        ]

    def openai_tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters_schema,
                },
            }
            for t in self.registered_tools()
        ]

    def build_sdk_server(self) -> Any:
        return build_sdk_mcp_server(
            server_name="citelode-ours-mcp",
            description="CiteLode low-overhead literature exploration, coupling, and evidence localization MCP tools.",
            tools=self.registered_tools(),
        )


def build_ours_service_from_argv(
    argv: Optional[Sequence[str]] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> Tuple[OursMCPService, RuntimeSettings, Tuple[str, ...]]:
    """
    Resolve CLI + env + TOML via `src.config.load_settings` (defaults < TOML < env < CLI)
    and instantiate `OursMCPService` without re-reading environment variables.
    """
    parser = argparse.ArgumentParser(description="Run CiteLode Formal MCP Server (`ours_mcp`).")
    parser.add_argument("--config", default=None, help="Path to runtime TOML config.")
    parser.add_argument(
        "--group",
        choices=("ours_no_sec_weight", "ours_full"),
        default=None,
        help="Optional experiment group enforcing section weighting policy.",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Backend mode override: fixture | live | bench | litsearch | doris.",
    )
    parser.add_argument(
        "--section-weighting",
        choices=("on", "off"),
        default=None,
        help="Explicit section weighting override ('on' or 'off').",
    )
    parser.add_argument(
        "--no-sec-weight",
        action="store_true",
        default=False,
        help="Shorthand alias for `--section-weighting off`.",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Optional explicit session_id for `trace_<session_id>.jsonl`.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional directory override for trace JSONL logs.",
    )
    parser.add_argument(
        "--query-id",
        default=None,
        help="Optional DORIS-MAE query_id bound to official candidate pool.",
    )
    args = parser.parse_args(argv)

    env_map = os.environ if environ is None else environ
    if args.no_sec_weight and args.section_weighting == "on":
        parser.error("Cannot combine `--no-sec-weight` with `--section-weighting on`.")

    sec_override: Optional[bool]
    if args.no_sec_weight:
        sec_override = False
    elif args.section_weighting is not None:
        sec_override = args.section_weighting == "on"
    else:
        sec_override = None

    try:
        settings = load_settings(
            args.config,
            group=args.group,
            environ=env_map,
            overrides={
                "backend.mode": args.backend,
                "tracing.directory": args.log_dir,
                "evidence.section_weighting": sec_override,
            },
        )
    except ConfigError as exc:
        parser.error(str(exc))

    session_id = args.session_id or (env_map.get("CITELODE_SESSION_ID", "").strip() or None)
    extra_b_kw = {"query_id": args.query_id} if args.query_id else {}
    backend, b_name = create_backend(settings=settings, **extra_b_kw)
    svc_kwargs = (
        settings.group.service_kwargs()
        if settings.group is not None
        else {"enable_section_weights": settings.section_weighting}
    )
    service = OursMCPService(
        backend=backend,
        backend_name=b_name,
        log_dir=settings.log_dir,
        session_id=session_id,
        **svc_kwargs,
    )
    tool_names = (
        settings.group.tool_names(service)
        if settings.group is not None
        else tuple(t.name for t in service.registered_tools())
    )
    return service, settings, tool_names


def main(argv: Optional[Sequence[str]] = None) -> None:
    service, _settings, _tool_names = build_ours_service_from_argv(argv)
    run_mcp_stdio(
        server_name="citelode-ours-mcp",
        description="CiteLode low-overhead literature exploration, coupling, and evidence localization MCP tools.",
        tools=service.registered_tools(),
    )


if __name__ == "__main__":
    main()
