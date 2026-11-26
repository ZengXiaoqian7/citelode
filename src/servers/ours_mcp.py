"""
CiteLode Formal MCP Server (`src/servers/ours_mcp.py`).

Exposes ONLY the 3 stateless MCP tools defined in `docs/ARCHITECTURE_AND_PLAN.md`:
1. `search_and_cluster(queries: list[str], top_n_per_cluster: int = 5)`
2. `expand_by_coupling(seeds, exclude_ids=[], limit=12, offset=0, relation_filter="all")`
3. `locate_evidence(paper_ids: list[str], conditions: list[str])`

Design Red Lines Enforced:
- Stateless tool signatures: NO `graph_id` parameter, NO `token_budget` cap, NO full-paper reader.
- Tool 2 always runs `src.algorithms.coupling_ppr.expand_by_coupling` (no built-in fallback).
- Automatically appends structured `TraceEvent` JSONL lines via `TraceLogger`.
"""

from __future__ import annotations

import argparse
import importlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from src.algorithms.coupling_contracts import CouplingExpansionResult
from src.algorithms.coupling_ppr import RankingSnapshotError
from src.algorithms.search_cluster import search_and_cluster
from src.algorithms.section_locator import locate_evidence
from src.config import ConfigError, RuntimeSettings, load_settings
from src.contracts import CorpusBackend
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


# --- Tool 2 adapter: mount the real coupling algorithm (no built-in fallback) ---


def _load_coupling_fn() -> Callable[..., Any]:
    """Resolve `src.algorithms.coupling_ppr.expand_by_coupling`; fail loudly if unavailable."""
    module = importlib.import_module("src.algorithms.coupling_ppr")
    fn = getattr(module, "expand_by_coupling", None)
    if not callable(fn):
        raise ImportError("src.algorithms.coupling_ppr.expand_by_coupling is not callable")
    return fn


_MAX_TRACE_COUPLING_EDGES = 600


def _bound_trace_edges(
    edges: Sequence[TraceEdgeSnapshot], priority_ids: Set[str]
) -> List[TraceEdgeSnapshot]:
    if len(edges) <= _MAX_TRACE_COUPLING_EDGES:
        return list(edges)
    cites = [e for e in edges if e.edge_type == "cites"]
    coupled = [e for e in edges if e.edge_type != "cites"]
    coupled.sort(
        key=lambda e: (
            -(1 if (e.source in priority_ids or e.target in priority_ids) else 0),
            -e.weight,
            e.source,
            e.target,
        )
    )
    budget = max(50, _MAX_TRACE_COUPLING_EDGES - len(cites))
    return [*cites[:_MAX_TRACE_COUPLING_EDGES], *coupled[:budget]]


def _normalize_coupling_result(
    raw_out: Any, *, offset: int, limit: int, seed_ids: Sequence[str] = ()
) -> _NormalizedCouplingResult:
    """Adapt a `CouplingExpansionResult` into the text, trace and summary the service logs."""
    if not isinstance(raw_out, CouplingExpansionResult):
        raise TypeError(
            "expand_by_coupling must return CouplingExpansionResult, "
            f"got {type(raw_out).__name__}"
        )
    items = list(raw_out.items)
    summary: Dict[str, int] = {
        "offset": int(raw_out.offset),
        "limit": int(raw_out.limit),
        "returned_candidates": len(items),
    }
    shared_cands = sum(1 for item in items if item.shared_reference_ids)
    shared_links = sum(len(item.shared_reference_ids) for item in items)
    if shared_cands:
        summary["shared_ref_candidates"] = shared_cands
    if shared_links:
        summary["shared_ref_links"] = shared_links
    if raw_out.remaining_count is not None:
        summary["remaining_count"] = int(raw_out.remaining_count)
    if raw_out.ranking_snapshot_id:
        summary["has_ranking_snapshot"] = 1
    priority = {*(item.node.paper_id for item in items), *seed_ids}
    return _NormalizedCouplingResult(
        formatted_text=raw_out.formatted_text,
        truncated=bool(raw_out.truncated),
        truncation_notes=list(raw_out.truncation_notes),
        trace_nodes=list(raw_out.trace_nodes),
        trace_edges=_bound_trace_edges(raw_out.trace_edges, priority),
        status_summary=summary,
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
        self._coupling_fn = coupling_fn if coupling_fn is not None else _load_coupling_fn()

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
        relation_filter: str = "all",
    ) -> str:
        """
        Coupling + degree-penalized multi-seed PPR expansion. `exclude_ids` filters output
        without blocking walks; `relation_filter="coupling_only"` keeps non-adjacent papers.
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
        if relation_filter not in ("all", "coupling_only"):
            raise ValueError("relation_filter must be 'all' or 'coupling_only'")
        if relation_filter != "all":
            inputs["relation_filter"] = relation_filter
        try:
            extra: Dict[str, Any] = (
                {"relation_filter": relation_filter} if relation_filter != "all" else {}
            )
            try:
                raw_out = self._coupling_fn(
                    self.backend,
                    safe_seeds,
                    exclude_ids=safe_excl,
                    limit=int(limit),
                    offset=int(offset),
                    **extra,
                )
            except RankingSnapshotError:
                # Stateless MCP recovery: when an Agent alters exclude_ids or relation_filter on
                # a continuation page, prime the ranking snapshot at offset=0 and slice cleanly.
                self._coupling_fn(
                    self.backend,
                    safe_seeds,
                    exclude_ids=safe_excl,
                    limit=int(limit),
                    offset=0,
                    **extra,
                )
                raw_out = self._coupling_fn(
                    self.backend,
                    safe_seeds,
                    exclude_ids=safe_excl,
                    limit=int(limit),
                    offset=int(offset),
                    **extra,
                )
            norm_res = _normalize_coupling_result(
                raw_out, offset=int(offset), limit=int(limit), seed_ids=safe_seeds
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
                    "Start here when exploring an unfamiliar topic. Give 1-4 short keyword queries "
                    "(synonyms or distinct sub-aspects). Returns deduplicated papers grouped into "
                    "research clusters; each paper has a paper_id and compact arxiv/doi/URL handoff. "
                    "Pass the bracketed IDs to expand_by_coupling or locate_evidence."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "queries": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "1-4 short keyword queries, e.g. [\"KV cache eviction\", \"heavy-hitter attention\"].",
                        },
                        "top_n_per_cluster": {
                            "type": "integer",
                            "default": 5,
                            "description": "Maximum papers listed per cluster (default 5).",
                        },
                    },
                    "required": ["queries"],
                },
                handler=self.search_and_cluster,
            ),
            RegisteredTool(
                name="expand_by_coupling",
                description=(
                    "Call after search_and_cluster with 2-3 seed papers to find papers built on the same "
                    "foundations (shared references), including ones that neither cite nor are cited by "
                    "the seeds, which keyword search usually misses. Each result is labelled "
                    "'no direct citation link' or 'direct neighbour' and lists the shared foundation "
                    "titles. Use relation_filter='coupling_only' to keep only non-adjacent papers; page "
                    "with offset."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "seeds": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "2-3 seed papers: [paper_id]s from earlier results, DOIs, arXiv IDs or exact titles.",
                        },
                        "exclude_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "default": [],
                            "description": "Paper IDs you have already seen; hidden from the output only.",
                        },
                        "limit": {
                            "type": "integer",
                            "default": 12,
                            "description": "Number of papers to return (default 12).",
                        },
                        "offset": {
                            "type": "integer",
                            "default": 0,
                            "description": "Skip this many ranked papers (use the value suggested at the end of the previous page).",
                        },
                        "relation_filter": {
                            "type": "string",
                            "enum": ["all", "coupling_only"],
                            "default": "all",
                            "description": "'coupling_only' keeps only papers with no direct citation link to the seeds.",
                        },
                    },
                    "required": ["seeds"],
                },
                handler=self.expand_by_coupling,
            ),
            RegisteredTool(
                name="locate_evidence",
                description=(
                    "Locate relevant original quotes across several papers. Returns at most two "
                    "nonredundant complete-sentence windows per (paper, condition), with full heading "
                    "paths and a preference for different top-level sections. HIT is a lexical match; "
                    "FT_MISS is no match in fulltext, ABS_MISS is no match in abstract only, "
                    "NO_TEXT is unavailable. You must judge subject, negation and claim support "
                    "yourself, including baseline and survey mentions. Misses are not proof of absence. "
                    "Use paper_url for deep reading."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "paper_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Up to ~10 paper IDs, DOIs, arXiv IDs or exact titles.",
                        },
                        "conditions": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Short keyword phrases, one per condition; write alternatives as \"training-free | no fine-tuning\".",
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
    parser.add_argument("--snapshot-dir", default=None)
    parser.add_argument("--target-paper-id", default=None)
    parser.add_argument("--cutoff-date", default=None)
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
                "backend.snapshot_dir": args.snapshot_dir,
                "backend.target_paper_id": args.target_paper_id,
                "backend.cutoff_date": args.cutoff_date,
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
