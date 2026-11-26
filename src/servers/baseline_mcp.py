"""
Symmetric Baseline MCP Server (`src/servers/baseline_mcp.py`).

Implements the two controlled baseline arms specified in `docs/ARCHITECTURE_AND_PLAN.md`:
- `b0` (`B0: Raw MCP`):
    1. `raw_search(query: str, limit: int = 10)`
    2. `raw_citations(paper_id: str, direction: str = "both", limit: int = 20)`
    3. `raw_fulltext(paper_id: str)`
- `b1` (`B1: plain BM25 snippets`):
    1. `raw_search(query: str, limit: int = 10)`
    2. `raw_citations(paper_id: str, direction: str = "both", limit: int = 20)`
    3. `plain_bm25(paper_ids: list[str], conditions: list[str])`
       (Fixed to the exact same `section_locator` pipeline with `enable_section_weights=False`
        and `structure_aware=False`: flat BM25 without heading paths or section diversity.)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

from src.algorithms.section_locator import locate_evidence
from src.config import ConfigError, RuntimeSettings, load_settings
from src.contracts import CorpusBackend, PaperNode
from src.servers._runtime import (
    RegisteredTool,
    build_sdk_mcp_server,
    create_backend,
    run_mcp_stdio,
)
from src.trace_logger import TraceEdgeSnapshot, TraceLogger, TraceNodeSnapshot

BaselineMode = Literal["b0", "b1"]


class BaselineMCPService:
    """Stateless baseline MCP service (`b0` Raw MCP or `b1` plain BM25 snippets)."""

    def __init__(
        self,
        backend: CorpusBackend,
        backend_name: str = "fixture",
        *,
        mode: BaselineMode = "b0",
        trace_logger: Optional[TraceLogger] = None,
        log_dir: Optional[Path] = None,
        session_id: Optional[str] = None,
    ) -> None:
        norm_mode = mode.lower().strip()
        if norm_mode not in ("b0", "b1"):
            raise ValueError(f"Unsupported baseline mode {mode!r}; expected 'b0' or 'b1'.")
        self.backend = backend
        self.backend_name = backend_name
        self.mode: BaselineMode = norm_mode  # type: ignore[assignment]
        self.logger = trace_logger or TraceLogger(
            log_dir=log_dir,
            session_id=session_id,
            backend_name=f"{backend_name}_{norm_mode}",
        )

    def raw_search(self, query: str, limit: int = 10) -> str:
        """Flat single-query search returning raw paper records with full abstracts."""
        t0 = time.perf_counter()
        eff_limit = max(1, int(limit))
        inputs = {"query": query or "", "limit": eff_limit}
        try:
            res = self.backend.search_papers(query or "", limit=eff_limit)
            lines = [
                f"=== Raw Search Results (query={query!r}, showing {len(res.items)}/{res.total_estimate or len(res.items)}) ==="
            ]
            t_nodes: List[TraceNodeSnapshot] = []
            for idx, p in enumerate(res.items, start=1):
                authors_str = ", ".join(p.authors[:4]) + (" et al." if len(p.authors) > 4 else "")
                lines.append(
                    f"{idx}. [{p.paper_id}] {p.title} ({p.year or 'n.d.'}, {p.venue or 'unknown'}, Cited: {p.cited_by_count})"
                    f"{f' | URL: {p.paper_url}' if p.paper_url else ''}"
                )
                if authors_str:
                    lines.append(f"   Authors: {authors_str}")
                lines.append(f"   Abstract: {p.abstract or '(No abstract available.)'}")
                t_nodes.append(
                    TraceNodeSnapshot(
                        paper_id=p.paper_id,
                        title=p.title,
                        year=p.year,
                        cited_by_count=p.cited_by_count,
                        role="candidate",
                        score=p.raw_score,
                        source_origin="raw_search",
                    )
                )

            notes = [res.source_note] if res.truncated and res.source_note else []
            if res.truncated:
                lines.append(
                    f"Truncation Note: showing top {res.fetched_count} of {res.total_estimate or '?'}"
                )
            text_out = "\n".join(lines)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.logger.log_call(
                tool_name="raw_search",
                inputs=inputs,
                output_text=text_out,
                elapsed_ms=elapsed_ms,
                truncated=res.truncated,
                truncation_notes=notes,
                nodes=t_nodes,
                phase="exploration",
            )
            return text_out
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.logger.log_call(
                tool_name="raw_search",
                inputs=inputs,
                output_text=f"Error in raw_search: {exc}",
                elapsed_ms=elapsed_ms,
                error=str(exc),
                phase="exploration",
            )
            raise

    def raw_citations(
        self,
        paper_id: str,
        direction: str = "both",
        limit: int = 20,
    ) -> str:
        """Naive 1-hop incoming/outgoing citation listing sorted by global citation count."""
        t0 = time.perf_counter()
        eff_limit = max(1, int(limit))
        norm_dir = (direction or "both").lower().strip()
        inputs = {"paper_id": paper_id, "direction": norm_dir, "limit": eff_limit}
        try:
            clean_pid = (paper_id or "").strip()
            batch = self.backend.get_papers_batch([clean_pid]) if clean_pid else {}
            if clean_pid and clean_pid not in batch:
                batch.update(self.backend.resolve_papers([clean_pid]))
            seed: Optional[PaperNode] = batch.get(clean_pid)
            if seed is None:
                msg = f"Paper not found: {paper_id!r}"
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.logger.log_call(
                    tool_name="raw_citations",
                    inputs=inputs,
                    output_text=msg,
                    elapsed_ms=elapsed_ms,
                    phase="exploration",
                )
                return msg

            lines: List[str] = [
                f"=== 1-Hop Raw Citations for [{seed.paper_id}] {seed.title} (direction={norm_dir}) ==="
            ]
            t_nodes: List[TraceNodeSnapshot] = [
                TraceNodeSnapshot(
                    paper_id=seed.paper_id,
                    title=seed.title,
                    year=seed.year,
                    cited_by_count=seed.cited_by_count,
                    role="seed",
                    score=1.0,
                    source_origin="seed",
                )
            ]
            t_edges: List[TraceEdgeSnapshot] = []
            truncated = False
            notes: List[str] = []

            if norm_dir in ("both", "out", "references"):
                ref_map = self.backend.get_papers_batch(seed.references) if seed.references else {}
                ref_nodes = sorted(
                    ref_map.values(),
                    key=lambda x: (-x.cited_by_count, x.paper_id),
                )
                if len(ref_nodes) > eff_limit:
                    truncated = True
                    notes.append(f"references: showing {eff_limit}/{len(ref_nodes)}")
                sliced_refs = ref_nodes[:eff_limit]
                lines.append(f"## Outgoing References ({len(sliced_refs)}/{len(ref_nodes)})")
                for r in sliced_refs:
                    lines.append(
                        f"- [{r.paper_id}] {r.title} ({r.year or 'n.d.'}, Cited: {r.cited_by_count})"
                        + (f" — {r.abstract}" if r.abstract else "")
                    )
                    t_nodes.append(
                        TraceNodeSnapshot(
                            paper_id=r.paper_id,
                            title=r.title,
                            year=r.year,
                            cited_by_count=r.cited_by_count,
                            role="candidate",
                            source_origin="raw_references",
                        )
                    )
                    t_edges.append(
                        TraceEdgeSnapshot(source=seed.paper_id, target=r.paper_id, edge_type="cites")
                    )

            if norm_dir in ("both", "in", "citing"):
                citing_res = self.backend.get_citing_papers([seed.paper_id], limit=eff_limit)
                if citing_res.truncated:
                    truncated = True
                    notes.append(
                        f"citing: fetched {citing_res.fetched_count}/{citing_res.total_estimate or '?'}"
                    )
                lines.append(
                    f"## Incoming Citing Papers ({len(citing_res.items)}/{citing_res.total_estimate or len(citing_res.items)})"
                )
                for c in citing_res.items:
                    lines.append(
                        f"- [{c.paper_id}] {c.title} ({c.year or 'n.d.'}, Cited: {c.cited_by_count}) — {c.abstract}"
                    )
                    t_nodes.append(
                        TraceNodeSnapshot(
                            paper_id=c.paper_id,
                            title=c.title,
                            year=c.year,
                            cited_by_count=c.cited_by_count,
                            role="candidate",
                            source_origin="raw_citing",
                        )
                    )
                    t_edges.append(
                        TraceEdgeSnapshot(source=c.paper_id, target=seed.paper_id, edge_type="cites")
                    )

            if notes:
                lines.append(f"Truncation Note: {'; '.join(notes)}")
            text_out = "\n".join(lines)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.logger.log_call(
                tool_name="raw_citations",
                inputs=inputs,
                output_text=text_out,
                elapsed_ms=elapsed_ms,
                truncated=truncated,
                truncation_notes=notes,
                nodes=t_nodes,
                edges=t_edges,
                phase="exploration",
            )
            return text_out
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.logger.log_call(
                tool_name="raw_citations",
                inputs=inputs,
                output_text=f"Error in raw_citations: {exc}",
                elapsed_ms=elapsed_ms,
                error=str(exc),
                phase="exploration",
            )
            raise

    def raw_fulltext(self, paper_id: str) -> str:
        """Return all available raw passages of a single paper (`B0` verification tool)."""
        t0 = time.perf_counter()
        clean_pid = (paper_id or "").strip()
        inputs = {"paper_id": clean_pid}
        try:
            batch = self.backend.get_papers_batch([clean_pid]) if clean_pid else {}
            if clean_pid and clean_pid not in batch:
                batch.update(self.backend.resolve_papers([clean_pid]))
            meta = batch.get(clean_pid)
            canon_pid = meta.paper_id if meta else clean_pid
            title = meta.title if meta else canon_pid

            p_res = self.backend.get_paper_passages(canon_pid)
            lines = [
                f"=== Raw Fulltext / Passages for [{canon_pid}] {title} (sections={len(p_res.items)}) ==="
            ]
            if meta and meta.paper_url:
                lines.append(f"URL: {meta.paper_url}")
            if not p_res.items:
                lines.append("(No full text or abstract available.)")
            for p in p_res.items:
                lines.append(f"\n## {p.section_title} (scope={p.source_scope.value})")
                lines.append(p.text)

            text_out = "\n".join(lines)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ft_status = {"unavailable_papers": 1} if not p_res.items else {"sections": len(p_res.items)}
            self.logger.log_call(
                tool_name="raw_fulltext",
                inputs=inputs,
                output_text=text_out,
                elapsed_ms=elapsed_ms,
                truncated=p_res.truncated,
                nodes=[
                    TraceNodeSnapshot(
                        paper_id=canon_pid,
                        title=title,
                        year=meta.year if meta else None,
                        cited_by_count=meta.cited_by_count if meta else 0,
                        role="candidate",
                        source_origin="raw_fulltext" if p_res.items else "raw_fulltext_unavailable",
                    )
                ],
                status_summary=ft_status,
                phase="verification",
            )
            return text_out
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.logger.log_call(
                tool_name="raw_fulltext",
                inputs=inputs,
                output_text=f"Error in raw_fulltext: {exc}",
                elapsed_ms=elapsed_ms,
                error=str(exc),
                phase="verification",
            )
            raise

    def plain_bm25(self, paper_ids: list[str], conditions: list[str]) -> str:
        """
        `B1: plain BM25 snippets` snippet locator using the exact same `locate_evidence`
        implementation with heading paths and section diversity disabled (flat BM25).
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
                enable_section_weights=False,
                structure_aware=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.logger.log_call(
                tool_name="plain_bm25",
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
            self.logger.log_call(
                tool_name="plain_bm25",
                inputs=inputs,
                output_text=f"Error in plain_bm25: {exc}",
                elapsed_ms=elapsed_ms,
                error=str(exc),
                phase="verification",
            )
            raise

    def registered_tools(self) -> List[RegisteredTool]:
        common = [
            RegisteredTool(
                name="raw_search",
                description=(
                    "Search the literature for one keyword query; returns papers as [paper_id] with "
                    "title, year, citation count and abstract. Use the IDs with the other tools."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "One short keyword query."},
                        "limit": {
                            "type": "integer",
                            "default": 10,
                            "description": "Maximum number of papers to return.",
                        },
                    },
                    "required": ["query"],
                },
                handler=self.raw_search,
            ),
            RegisteredTool(
                name="raw_citations",
                description=(
                    "List the references (out) and/or citing papers (in) of one paper to explore "
                    "its direct citation neighbourhood."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "paper_id": {
                            "type": "string",
                            "description": "Paper ID, DOI, arXiv ID or exact title.",
                        },
                        "direction": {
                            "type": "string",
                            "enum": ["both", "in", "out"],
                            "default": "both",
                            "description": "out = references, in = citing papers, both = both.",
                        },
                        "limit": {
                            "type": "integer",
                            "default": 20,
                            "description": "Maximum papers per direction.",
                        },
                    },
                    "required": ["paper_id"],
                },
                handler=self.raw_citations,
            ),
        ]
        if self.mode == "b0":
            common.append(
                RegisteredTool(
                    name="raw_fulltext",
                    description=(
                        "Read the full text of one paper (all sections, or the abstract when no "
                        "full text is available)."
                    ),
                    parameters_schema={
                        "type": "object",
                        "properties": {
                            "paper_id": {
                                "type": "string",
                                "description": "Paper ID, DOI, arXiv ID or exact title.",
                            }
                        },
                        "required": ["paper_id"],
                    },
                    handler=self.raw_fulltext,
                )
            )
        else:
            common.append(
                RegisteredTool(
                    name="plain_bm25",
                    description=(
                        "Check conditions across several papers: returns the top 1-2 BM25-ranked "
                        "quotes per (paper, condition), without section paths or section diversity."
                    ),
                    parameters_schema={
                        "type": "object",
                        "properties": {
                            "paper_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Paper IDs to check.",
                            },
                            "conditions": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Short keyword phrases describing each condition.",
                            },
                        },
                        "required": ["paper_ids", "conditions"],
                    },
                    handler=self.plain_bm25,
                )
            )
        return common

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
            server_name=f"citelode-baseline-{self.mode}-mcp",
            description=f"CiteLode symmetric baseline MCP server ({self.mode.upper()}).",
            tools=self.registered_tools(),
        )


def build_baseline_service_from_argv(
    argv: Optional[Sequence[str]] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> Tuple[BaselineMCPService, RuntimeSettings, Tuple[str, ...]]:
    """
    Resolve CLI + env + TOML via `src.config.load_settings` (defaults < TOML < env < CLI)
    and instantiate `BaselineMCPService` (`b0` or `b1`) without re-reading environment variables.
    """
    parser = argparse.ArgumentParser(description="Run CiteLode Baseline MCP Server (`b0` or `b1`).")
    parser.add_argument("--snapshot-dir", default=None)
    parser.add_argument("--target-paper-id", default=None)
    parser.add_argument("--cutoff-date", default=None)
    parser.add_argument("--config", default=None, help="Path to runtime TOML config.")
    parser.add_argument(
        "--mode",
        choices=("b0", "b1"),
        default=None,
        help="Baseline arm: b0 (Raw MCP) | b1 (plain BM25 snippets).",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Backend mode override: fixture | live | bench | litsearch | doris.",
    )
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--query-id", default=None)
    args = parser.parse_args(argv)

    env_map = os.environ if environ is None else environ
    resolved_mode = (args.mode or env_map.get("CITELODE_BASELINE_MODE") or "b0").strip().lower()
    if resolved_mode not in ("b0", "b1"):
        parser.error(f"Unsupported baseline mode: {resolved_mode!r}")

    try:
        settings = load_settings(
            args.config,
            group=resolved_mode,
            environ=env_map,
            overrides={
                "backend.mode": args.backend,
                "backend.snapshot_dir": args.snapshot_dir,
                "backend.target_paper_id": args.target_paper_id,
                "backend.cutoff_date": args.cutoff_date,
                "tracing.directory": args.log_dir,
            },
        )
    except ConfigError as exc:
        parser.error(str(exc))

    assert settings.group is not None
    session_id = args.session_id or (env_map.get("CITELODE_SESSION_ID", "").strip() or None)
    extra_b_kw = {"query_id": args.query_id} if args.query_id else {}
    backend, b_name = create_backend(settings=settings, **extra_b_kw)
    service = BaselineMCPService(
        backend=backend,
        backend_name=b_name,
        log_dir=settings.log_dir,
        session_id=session_id,
        **settings.group.service_kwargs(),
    )
    tool_names = settings.group.tool_names(service)
    return service, settings, tool_names


def main(argv: Optional[Sequence[str]] = None) -> None:
    service, _settings, _tool_names = build_baseline_service_from_argv(argv)
    run_mcp_stdio(
        server_name=f"citelode-baseline-{service.mode}-mcp",
        description=f"CiteLode symmetric baseline MCP server ({service.mode.upper()}).",
        tools=service.registered_tools(),
    )


if __name__ == "__main__":
    main()
