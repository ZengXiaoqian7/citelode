"""
Second-Level End-to-End Agentic Evaluation, Milestone-1 Live Closed-Loop Runner,
Dual-Metric Token Accounting, and Audit Sheet Exporter (`eval/run_agentic.py`).

Supports:
1. `--driver milestone1`:
   Runs 5 realistic multi-condition research queries end-to-end through
   `search_and_cluster -> expand_by_coupling -> locate_evidence -> logs/trace_<session>.jsonl`
   to verify cross-tool ID continuity, pagination truncation logging, three-state evidence,
   and per-query latency/token cost on `fixture` or `live` backends.
2. `--driver scripted` / `--driver llm`:
   Evaluates the 4 controlled single-variable attribution arms:
   `b0` (Raw MCP) -> `b1` (Strong Chunk-RAG) -> `ours_no_sec_weight` -> `ours_full`,
   recording:
   - Target Recall & Trap Avoidance Rate
   - Task Completion Rate
   - End-to-End Elapsed Latency (ms)
   - Tool Payload Tokens (`exploration` + `verification` from `TraceLogger`)
   - Cumulative Conversation Tokens (`prompt_tokens + completion_tokens` across all turns)
   - Explicit `failure_cases` list + `audit_snippets.jsonl` / `.csv` for manual attribution audit.
3. Multi-Aspect Diversity Metrics (`compute_aspect_coverage_at_k`, `compute_alpha_ndcg_at_k`)
   for `DORIS-MAE` official candidate-pool evaluation (never treating unannotated out-of-pool
   papers as negative).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple

from eval.milestone_artifacts import MilestoneArtifacts, ObservedBackend, utc_now
from src.algorithms.section_locator import locate_evidence
from src.config import (
    ConfigError,
    RuntimeSettings,
    experiment_group,
    load_evaluation,
    load_settings,
)
from src.contracts import CorpusBackend, EvidenceStatus, PassageSourceScope
from src.servers._runtime import RegisteredTool, create_backend
from src.servers.baseline_mcp import BaselineMCPService
from src.servers.ours_mcp import OursMCPService
from src.trace_logger import count_tokens, read_trace_events

ArmName = Literal["b0", "b1", "ours_no_sec_weight", "ours_full"]
ALL_ARMS: Tuple[ArmName, ...] = ("b0", "b1", "ours_no_sec_weight", "ours_full")

_PAPER_ID_RE = re.compile(r"\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\]")
_ANCHOR_LINE_RE = re.compile(
    r"(?:Centrality Anchor|Query-Top Anchor):\s*\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\]"
)

AGENT_SYSTEM_PROMPT = (
    "You are a rigorous computer-science literature research assistant. "
    "Use the available MCP tools to discover candidate papers, expand citation/coupling neighborhoods "
    "to avoid missing non-obvious or recent works, and verify every required technical condition "
    "before recommending papers. Distinguish a paper's own Method/Experiments from baselines cited in "
    "Related Work, and never claim a paper lacks a property if only its abstract was available. "
    "Conclude with a JSON block `{\"recommended_ids\": [\"...\"], \"notes\": \"...\"}`."
)


@dataclass
class AgenticTaskSpec:
    task_id: str
    prompt: str
    search_queries: List[str]
    conditions: List[str]
    gold_ids: List[str] = field(default_factory=list)
    trap_ids: List[str] = field(default_factory=list)


# Built-in 5-Query Suite for Milestone 1 Live Closed-Loop Verification
MILESTONE_1_LIVE_QUERIES: List[AgenticTaskSpec] = [
    AgenticTaskSpec(
        task_id="m1_q1_kv_cache_lsh",
        prompt=(
            "Find training-free LLM KV cache compression or sparse attention methods using heavy-hitter "
            "eviction or locality-sensitive hashing (LSH) that report wall-clock GPU decoding throughput."
        ),
        search_queries=[
            "Heavy-Hitter Oracle KV cache eviction LLM inference",
            "locality sensitive hashing sparse attention KV cache generation",
        ],
        conditions=[
            "training-free without fine-tuning",
            "heavy-hitter eviction or locality-sensitive hashing",
            "wall-clock decoding throughput",
        ],
    ),
    AgenticTaskSpec(
        task_id="m1_q2_speculative_decoding",
        prompt=(
            "Find lossless speculative decoding methods that avoid training a separate draft model "
            "and report wall-clock speedup on LLaMA or Vicuna."
        ),
        search_queries=[
            "training-free speculative decoding draftless LLM acceleration",
            "self-speculative Jacobi lookahead decoding wall-clock speedup",
        ],
        conditions=[
            "lossless exact distribution",
            "without training a separate draft model",
            "LLaMA or Vicuna experiments",
            "wall-clock speedup latency",
        ],
    ),
    AgenticTaskSpec(
        task_id="m1_q3_gnn_oversmoothing_rewiring",
        prompt=(
            "Find graph rewiring or curvature-based methods addressing GNN over-smoothing and over-squashing "
            "with spectral gap or Ollivier-Ricci analysis."
        ),
        search_queries=[
            "Ollivier-Ricci curvature graph rewiring over-squashing GNN",
            "spectral expansion graph rewiring over-smoothing message passing",
        ],
        conditions=[
            "over-squashing curvature rewiring",
            "over-smoothing message passing",
            "spectral gap or Ollivier-Ricci analysis",
        ],
    ),
    AgenticTaskSpec(
        task_id="m1_q4_streaming_heavy_hitters",
        prompt=(
            "Find sublinear memory data stream sketching algorithms for heavy hitters or frequency estimation "
            "leveraging learned predictions or Count-Sketch bounds."
        ),
        search_queries=[
            "learned Count-Min Count-Sketch heavy hitters data streams",
            "sublinear frequency estimation streaming heavy hitter error bound",
        ],
        conditions=[
            "heavy hitter estimation error bound",
            "memory space sublinear",
            "learned predictions or Count-Sketch bounds",
        ],
    ),
    AgenticTaskSpec(
        task_id="m1_q5_rag_citation_attribution",
        prompt=(
            "Find retrieval-augmented generation benchmarks or methods evaluating fine-grained sentence-level "
            "citation attribution precision and recall."
        ),
        search_queries=[
            "enabling large language models to generate text with citations attribution",
            "fine-grained citation attribution evaluation retrieval augmented generation",
        ],
        conditions=[
            "fine-grained sentence-level citation attribution",
            "citation precision recall evaluation",
            "human evaluation or NLI entailment",
        ],
    ),
]

# Built-in 5-Query Suite aligned with FixtureBackend for deterministic zero-network validation
FIXTURE_CLOSED_LOOP_QUERIES: List[AgenticTaskSpec] = [
    AgenticTaskSpec(
        task_id="fix_q1_sketch_and_polytope",
        prompt=(
            "Find training-free KV cache compression or routing papers (including non-citing coupled works) "
            "that report wall-clock GPU decoding throughput, excluding supervised LoRA fine-tuning traps."
        ),
        search_queries=[
            "H2O heavy-hitter KV cache eviction",
            "MagicPIG LSH sparse attention KV cache",
        ],
        conditions=[
            "training-free without fine-tuning",
            "wall-clock decoding throughput",
        ],
        gold_ids=["oa:W_H2O_CONF", "oa:W_QSKETCH_BRIDGE", "arxiv:2611.09981"],
        trap_ids=["oa:W_FINETUNE_TRAP"],
    ),
    AgenticTaskSpec(
        task_id="fix_q2_lsh_lineage_zero_cite",
        prompt="Discover LSH / polytope key-value retrieval papers and verify zero fine-tuning + throughput.",
        search_queries=["MagicPIG HashAttention LSH KV cache"],
        conditions=["zero fine-tuning", "wall-clock decoding throughput"],
        gold_ids=["arxiv:2611.09981"],
        trap_ids=["oa:W_FINETUNE_TRAP"],
    ),
    AgenticTaskSpec(
        task_id="fix_q3_quantization_lineage",
        prompt="Identify asymmetric 2-bit per-channel KV cache quantization works.",
        search_queries=["2-bit KV cache quantization per-channel"],
        conditions=["2-bit precision", "per-channel key quantization"],
        gold_ids=["oa:W_KIVI_QUANT", "oa:W_KVQUANT"],
        trap_ids=[],
    ),
    AgenticTaskSpec(
        task_id="fix_q4_hardware_sram_fallback",
        prompt="Check hardware SRAM cache eviction tables and distinguish abstract-only coverage.",
        search_queries=["Hardware-Managed Cache Eviction SRAM Neural Accelerators"],
        conditions=["on-chip SRAM eviction", "wall-clock decoding throughput"],
        gold_ids=["oa:W_IEEE_LEGACY"],
        trap_ids=[],
    ),
    AgenticTaskSpec(
        task_id="fix_q5_survey_and_kernel_versions",
        prompt="Map KV cache compression survey parts (Part I vs Part II) and FlashKV v1/v2 kernels.",
        search_queries=[
            "Comprehensive Survey Part KV Cache Compression",
            "FlashKV Sparse Attention Kernel",
        ],
        conditions=["runtime token eviction", "Hopper tensor cores"],
        gold_ids=["oa:W_SURVEY_P2", "oa:W_FLASH_V2"],
        trap_ids=[],
    ),
]


# --- Multi-Aspect Diversity Metrics (DORIS-MAE Official Pool Compatible) ---


def compute_aspect_coverage_at_k(
    ranked_ids: Sequence[str],
    doc_to_aspects: Mapping[str, Set[str]],
    all_required_aspects: Set[str],
    k: int = 10,
) -> float:
    """
    Compute `Aspect Coverage@K` strictly within an annotated candidate pool (`doc_to_aspects`).
    Unannotated out-of-pool IDs are ignored rather than penalized as negative if filtered beforehand.
    """
    if not all_required_aspects:
        return 1.0
    covered: Set[str] = set()
    for pid in list(ranked_ids)[: max(1, k)]:
        covered |= (doc_to_aspects.get(pid, set()) & all_required_aspects)
    return round(len(covered) / len(all_required_aspects), 4)


def compute_alpha_ndcg_at_k(
    ranked_ids: Sequence[str],
    doc_to_aspects: Mapping[str, Set[str]],
    all_required_aspects: Set[str],
    k: int = 10,
    alpha: float = 0.5,
) -> float:
    """
    Compute Clarke et al. (2008) `alpha-nDCG@K` penalizing redundant aspect repetition by `(1 - alpha)^c`.
    """
    if not all_required_aspects or k <= 0:
        return 0.0

    def _dcg(seq: Sequence[str]) -> float:
        aspect_counts: Dict[str, int] = {a: 0 for a in all_required_aspects}
        val = 0.0
        for rank_idx, pid in enumerate(seq[:k], start=1):
            aspects = doc_to_aspects.get(pid, set()) & all_required_aspects
            gain = 0.0
            for asp in aspects:
                gain += (1.0 - alpha) ** aspect_counts[asp]
                aspect_counts[asp] += 1
            if gain > 0:
                val += gain / math.log2(rank_idx + 1.0)
        return val

    actual_dcg = _dcg(ranked_ids)
    if actual_dcg <= 0.0:
        return 0.0

    # Greedy ideal ordering over the annotated candidate pool (standard NP-hard approximation for alpha-nDCG)
    pool_ids = list(doc_to_aspects.keys())
    ideal_seq: List[str] = []
    used: Set[str] = set()
    ideal_counts: Dict[str, int] = {a: 0 for a in all_required_aspects}
    for _step in range(min(k, len(pool_ids))):
        best_pid: Optional[str] = None
        best_gain = -1.0
        for pid in pool_ids:
            if pid in used:
                continue
            aspects = doc_to_aspects.get(pid, set()) & all_required_aspects
            gain = sum((1.0 - alpha) ** ideal_counts[a] for a in aspects)
            if gain > best_gain:
                best_gain = gain
                best_pid = pid
        if best_pid is None or best_gain <= 0.0:
            break
        ideal_seq.append(best_pid)
        used.add(best_pid)
        for a in doc_to_aspects.get(best_pid, set()) & all_required_aspects:
            ideal_counts[a] += 1

    ideal_dcg = _dcg(ideal_seq)
    return round(actual_dcg / ideal_dcg, 4) if ideal_dcg > 0 else 0.0


# --- Single-Task Execution Data Structures ---


@dataclass
class TaskRunRecord:
    task_id: str
    arm: str
    driver: str
    backend_name: str
    completed: bool
    turns: int
    elapsed_ms: float
    payload_tokens_total: int
    payload_tokens_exploration: int
    payload_tokens_verification: int
    cumulative_conversation_tokens: int
    recommended_ids: List[str]
    gold_recall: Optional[float]
    hit_trap_ids: List[str]
    truncated_any: bool
    trace_path: str
    error_or_failure_reason: Optional[str] = None
    verified_paper_count: int = 0
    unavailable_paper_ids: List[str] = field(default_factory=list)
    text_scope_counts: Dict[str, int] = field(default_factory=dict)


def extract_paper_ids_from_text(text: str) -> List[str]:
    """Extract ordered unique canonical paper IDs `[oa:...]` / `[s2:...]` / `[arxiv:...]` from tool output."""
    return list(dict.fromkeys(_PAPER_ID_RE.findall(text or "")))


def extract_cluster_anchor_ids_from_text(text: str, max_seeds: int = 3) -> List[str]:
    """Combine Top Direct Hits (anti-miss channel) with distinct Louvain cluster anchors."""
    anchors = list(dict.fromkeys(_ANCHOR_LINE_RE.findall(text or "")))
    all_ids = extract_paper_ids_from_text(text)
    merged = list(dict.fromkeys([*all_ids[:1], *anchors[:2], *all_ids[1:]]))
    return merged[:max_seeds]


def _inspect_candidate_text_scopes(
    backend: CorpusBackend,
    paper_ids: Sequence[str],
) -> Tuple[List[str], List[str], Dict[str, int], List[str]]:
    """
    Classify candidate `paper_ids` by actual passage availability (`fulltext`,
    `abstract_fallback`, `unavailable`), never conflating zero-text stubs with verified papers.
    Returns `(actually_verified_ids, unavailable_ids, scope_counts, error_notes)`.
    """
    verified: List[str] = []
    unavailable: List[str] = []
    counts: Dict[str, int] = {"fulltext": 0, "abstract_fallback": 0, "unavailable": 0}
    errors: List[str] = []

    clean_ids = list(dict.fromkeys(p.strip() for p in (paper_ids or []) if p and p.strip()))
    if not clean_ids:
        return verified, unavailable, counts, errors

    batch_meta = backend.get_papers_batch(clean_ids)
    unresolved = [pid for pid in clean_ids if pid not in batch_meta]
    resolved_fb = backend.resolve_papers(unresolved) if unresolved else {}

    for raw_pid in clean_ids:
        meta = batch_meta.get(raw_pid) or resolved_fb.get(raw_pid)
        canon_pid = meta.paper_id if meta else raw_pid
        try:
            p_res = backend.get_paper_passages(canon_pid)
        except Exception as exc:
            unavailable.append(canon_pid)
            counts["unavailable"] += 1
            errors.append(f"{canon_pid}: {exc}")
            continue
        non_empty = [p for p in p_res.items if (p.text or "").strip()]
        if not non_empty:
            unavailable.append(canon_pid)
            counts["unavailable"] += 1
        elif any(p.source_scope == PassageSourceScope.FULLTEXT for p in non_empty):
            verified.append(canon_pid)
            counts["fulltext"] += 1
        else:
            verified.append(canon_pid)
            counts["abstract_fallback"] += 1

    return verified, unavailable, counts, errors


def _build_arm_service(
    arm: ArmName,
    backend: CorpusBackend,
    backend_name: str,
    log_dir: Path,
    session_id: str,
) -> Tuple[OursMCPService | BaselineMCPService, Tuple[str, ...]]:
    grp = experiment_group(arm)
    svc_cls = BaselineMCPService if grp.service == "baseline" else OursMCPService
    svc = svc_cls(
        backend=backend,
        backend_name=backend_name,
        log_dir=log_dir,
        session_id=session_id,
        **grp.service_kwargs(),
    )
    tool_names = grp.tool_names(svc)
    return svc, tool_names


def _simulate_turn_conversation_tokens(messages: Sequence[Dict[str, str]]) -> int:
    """Count prompt + completion tokens for a single LLM turn over current message history."""
    return sum(count_tokens(m.get("content", "")) + 4 for m in messages)


# --- Milestone 1 & Scripted Closed-Loop Drivers ---


def run_milestone1_closed_loop(
    backend_spec: Optional[str] = None,
    queries: Optional[Sequence[AgenticTaskSpec]] = None,
    log_dir: Optional[Path] = None,
    *,
    config_path: Optional[str | Path] = None,
    environ: Optional[Mapping[str, str]] = None,
    output_dir: Optional[Path] = None,
    question_limit: Optional[int] = None,
    backup_cache: bool = False,
) -> Dict[str, Any]:
    """Run fixed-order integration attempts and preserve failures, outputs and source snapshots."""
    if question_limit is not None and (
        type(question_limit) is not int or question_limit < 1
    ):
        raise ValueError("question_limit must be a positive integer")
    settings = load_settings(
        config_path,
        group="ours_full",
        environ=environ,
        overrides={
            "backend.mode": backend_spec,
            "tracing.directory": str(log_dir) if log_dir is not None else None,
        },
    )
    assert settings.group is not None
    out_log_dir = settings.log_dir
    out_log_dir.mkdir(parents=True, exist_ok=True)
    effective_mode = settings.backend.mode
    task_list = list(
        queries
        if queries is not None
        else (
            FIXTURE_CLOSED_LOOP_QUERIES
            if effective_mode == "fixture"
            else MILESTONE_1_LIVE_QUERIES
        )
    )
    if question_limit is not None:
        task_list = task_list[:question_limit]
    artifacts = MilestoneArtifacts(
        output_dir if output_dir is not None else out_log_dir / "milestone_runs",
        settings.to_manifest(),
        [asdict(task) for task in task_list],
        backup_cache=backup_cache,
    )
    records, failures = [], []
    expected_tools = ["search_and_cluster", "expand_by_coupling", "locate_evidence"]

    for index, task in enumerate(task_list, start=1):
        task_path = artifacts.task_path(index, task.task_id)
        session_id = artifacts.run_id + f"_{index:02d}"
        trace_path = out_log_dir / f"trace_{session_id}.jsonl"
        artifacts.manifest["sessions"].append(
            {
                "task_id": task.task_id,
                "session_id": session_id,
                "trace_path": str(trace_path),
                "artifact_path": task_path.as_posix(),
            }
        )
        artifacts.write_json("manifest.json", artifacts.manifest)
        artifacts.write_json(task_path / "task.json", asdict(task))
        backend, observed, service = None, None, None
        backend_name = effective_mode
        step1_ids, step2_ids, verify_pool, seeds = [], [], [], []
        verified, unavailable, paper_errors = [], [], []
        scope_counts = {"fulltext": 0, "abstract_fallback": 0, "unavailable": 0}
        exception_error, artifact_errors = None, []
        registered_tools, steps = [], []
        coupling_implementation = None
        unwatch_http = None
        started_at, t0 = utc_now(), time.perf_counter()

        def call_tool(name: str, **inputs):
            started = utc_now()
            output, call_error = None, None
            step_path = task_path / "steps" / f"{len(steps) + 1:02d}_{name}.json"
            artifacts.write_json(
                step_path,
                {
                    "tool_name": name,
                    "inputs": inputs,
                    "started_at": started,
                    "state": "running",
                },
            )
            try:
                output = getattr(service, name)(**inputs)
                return output
            except Exception as exc:
                call_error = str(exc)
                raise
            finally:
                row = {
                    "tool_name": name,
                    "inputs": inputs,
                    "output_text": output,
                    "error": call_error,
                    "started_at": started,
                    "finished_at": utc_now(),
                    "state": "failed" if call_error else "returned",
                }
                steps.append(row)
                artifacts.write_json(step_path, row)

        try:
            backend, backend_name = create_backend(settings=settings)
            unwatch_http = artifacts.watch_backend(backend, task_path)
            observed = ObservedBackend(backend)
            coupling_fn = None
            if effective_mode == "live":
                # A live integration run must never silently substitute B's fallback algorithm.
                from src.algorithms.coupling_ppr import expand_by_coupling

                coupling_fn = expand_by_coupling
            service = OursMCPService(
                backend=observed,
                backend_name=backend_name,
                log_dir=out_log_dir,
                session_id=session_id,
                coupling_fn=coupling_fn,
                **settings.group.service_kwargs(),
            )
            mounted = service._coupling_fn
            coupling_implementation = (
                f"{mounted.__module__}.{mounted.__name__}"
                if mounted is not None
                else "builtin_fallback"
            )
            registered_tools = list(settings.group.tool_names(service))
            s1_out = call_tool(
                "search_and_cluster", queries=task.search_queries, top_n_per_cluster=4
            )
            step1_ids = extract_paper_ids_from_text(s1_out)
            seeds = extract_cluster_anchor_ids_from_text(s1_out, max_seeds=3)
            if not seeds:
                raise RuntimeError("Search returned no usable seed IDs")
            s2_out = call_tool(
                "expand_by_coupling",
                seeds=seeds,
                exclude_ids=[pid for pid in step1_ids if pid not in seeds][:3],
                limit=8,
                offset=0,
            )
            step2_ids = extract_paper_ids_from_text(s2_out)
            verify_pool = list(
                dict.fromkeys([*step1_ids[:2], *seeds[:2], *step2_ids[:7]])
            )[:10]
            call_tool(
                "locate_evidence", paper_ids=verify_pool, conditions=task.conditions
            )
        except Exception as exc:
            exception_error = str(exc)
        finally:
            if observed is not None:
                verified, unavailable, scope_counts, paper_errors = (
                    observed.text_scopes()
                )
                try:
                    artifact_errors.extend(artifacts.snapshot(observed, task_path))
                except Exception as exc:
                    artifact_errors.append(f"snapshot: {exc}")
            if unwatch_http is not None:
                unwatch_http()
            close = getattr(backend, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    artifact_errors.append(f"backend_close: {exc}")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        events = read_trace_events(trace_path)
        artifacts.write_json(task_path / "trace.json", events)
        phase_totals = service.logger.phase_token_totals if service else {}
        trace_errors = [str(e["error"]) for e in events if e.get("error")]
        ev_summary = next(
            (
                e.get("status_summary", {})
                for e in reversed(events)
                if e["tool_name"] == "locate_evidence"
            ),
            {},
        )
        errors = list(
            dict.fromkeys(
                ([exception_error] if exception_error else [])
                + trace_errors
                + paper_errors
                + artifact_errors
            )
        )
        chain_ok = [e["tool_name"] for e in events] == expected_tools
        if not chain_ok and not errors:
            errors.append("Expected all three tool calls in order")
        if not verified and not errors:
            errors.append("Zero candidate papers had searchable fulltext or abstract")
        completed = chain_ok and bool(verified) and not errors
        status = "complete" if completed else ("partial" if verified else "failed")
        record = {
            "task_id": task.task_id,
            "session_id": session_id,
            "backend": backend_name,
            "tools": registered_tools,
            "coupling_implementation": coupling_implementation,
            "completed": completed,
            "status": status,
            "steps_logged": len(events),
            "started_at": started_at,
            "finished_at": utc_now(),
            "elapsed_ms": elapsed_ms,
            "step1_search_ids_count": len(step1_ids),
            "step1_search_ids": step1_ids,
            "seed_ids": seeds,
            "step2_coupled_ids_count": len(step2_ids),
            "step2_coupled_ids": step2_ids,
            "requested_verify_ids": verify_pool,
            "step3_verified_ids": verified,
            "verified_paper_count": len(verified),
            "unavailable_paper_ids": unavailable,
            "text_scope_counts": scope_counts,
            "paper_errors": paper_errors,
            "evidence_status_summary": ev_summary,
            "payload_tokens_exploration": phase_totals.get("exploration", 0),
            "payload_tokens_verification": phase_totals.get("verification", 0),
            "payload_tokens_total": sum(phase_totals.values()),
            "truncated_any": any(bool(e.get("truncated")) for e in events),
            "trace_path": str(trace_path),
            "artifact_path": str(artifacts.directory / task_path),
            "error": "; ".join(errors) or None,
            "errors": errors,
        }
        records.append(record)
        if not completed:
            failures.append(record)
        artifacts.write_json(task_path / "result.json", record)
        artifacts.write_json("attempts.json", records)

    summary = {
        "mode": "milestone1_closed_loop",
        "run_id": artifacts.run_id,
        "backend": effective_mode,
        "runtime": settings.to_manifest(),
        "artifact_directory": str(artifacts.directory),
        "num_queries": len(records),
        "completed_count": sum(r["completed"] for r in records),
        "partial_count": sum(r["status"] == "partial" for r in records),
        "failed_count": sum(r["status"] == "failed" for r in records),
        "completion_rate": round(
            sum(r["completed"] for r in records) / max(1, len(records)), 4
        ),
        "avg_elapsed_ms": round(
            sum(r["elapsed_ms"] for r in records) / max(1, len(records)), 2
        ),
        "avg_payload_tokens": round(
            sum(r["payload_tokens_total"] for r in records) / max(1, len(records)), 1
        ),
        "runs": records,
        "failure_cases": failures,
    }
    artifacts.finish(summary)
    return summary


def _select_verified_recommendations(
    verify_text: str,
    candidate_ids: Sequence[str],
    respect_cautions: bool = True,
) -> List[str]:
    """
    Parse structured evidence output (`locate_evidence` or `plain_bm25`) to pick supported papers
    while rejecting explicit negations / Related-Work-only traps when cautions or section labels are visible.
    """
    selected: List[str] = []
    blocks = verify_text.split("### [")
    for blk in blocks[1:]:
        pid = blk.split("]", 1)[0].strip()
        if "MATCH_FOUND" not in blk:
            continue
        if respect_cautions:
            # Check if every matched snippet for a condition is contradicted or purely Related Work
            cond_sections = blk.split("  - Condition ")
            positive_conds = 0
            contradicted = False
            for csec in cond_sections[1:]:
                if "**MATCH_FOUND**" not in csec:
                    continue
                lines = [ln.strip() for ln in csec.splitlines() if ln.strip().startswith("[")]
                if not lines:
                    continue
                top_snip = lines[0]
                if "NOT training-free" in top_snip or "left to future work" in top_snip:
                    contradicted = True
                elif "role=related_work" not in top_snip:
                    positive_conds += 1
            if contradicted:
                continue
            if positive_conds > 0:
                selected.append(pid)
        else:
            selected.append(pid)
    return selected or list(candidate_ids[:2])


def run_scripted_arm_task(
    arm: ArmName,
    task: AgenticTaskSpec,
    settings: RuntimeSettings,
    log_dir: Path,
    audit_rows: List[Dict[str, Any]],
) -> Tuple[TaskRunRecord, Tuple[str, ...]]:
    """
    Execute a deterministic multi-turn agent trajectory for `arm` (`b0` | `b1` | `ours_no_sec_weight` | `ours_full`),
    accounting BOTH payload tokens and multi-turn cumulative conversation tokens.
    """
    backend, b_name = create_backend(settings=settings)
    sess_id = f"scripted_{arm}_{task.task_id}"
    trace_file = log_dir / f"trace_{sess_id}.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    svc, tool_names = _build_arm_service(arm, backend, b_name, log_dir, sess_id)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]
    cum_conv_tokens = 0
    turns = 0
    t0 = time.perf_counter()
    recommended: List[str] = []
    verify_targets: List[str] = []
    err_reason: Optional[str] = None

    try:
        if isinstance(svc, BaselineMCPService):
            # Baseline trajectory: per-query raw_search -> 1-hop raw_citations -> verification
            discovered: List[str] = []
            for q in task.search_queries:
                turns += 1
                call_txt = f"call raw_search(query={q!r}, limit=8)"
                messages.append({"role": "assistant", "content": call_txt})
                cum_conv_tokens += _simulate_turn_conversation_tokens(messages)
                obs = svc.raw_search(q, limit=8)
                messages.append({"role": "tool", "content": obs})
                discovered.extend(extract_paper_ids_from_text(obs))

            dedup_disc = list(dict.fromkeys(discovered))
            if dedup_disc:
                turns += 1
                seed0 = dedup_disc[0]
                messages.append({"role": "assistant", "content": f"call raw_citations({seed0!r})"})
                cum_conv_tokens += _simulate_turn_conversation_tokens(messages)
                cit_obs = svc.raw_citations(seed0, direction="both", limit=8)
                messages.append({"role": "tool", "content": cit_obs})
                dedup_disc = list(dict.fromkeys([*dedup_disc, *extract_paper_ids_from_text(cit_obs)]))

            verify_targets = dedup_disc[:5]
            if svc.mode == "b0":
                # B0 reads raw fulltext one paper at a time, inflating conversation history
                for pid in verify_targets:
                    turns += 1
                    messages.append({"role": "assistant", "content": f"call raw_fulltext({pid!r})"})
                    cum_conv_tokens += _simulate_turn_conversation_tokens(messages)
                    ft_obs = svc.raw_fulltext(pid)
                    messages.append({"role": "tool", "content": ft_obs})
                    low_ft = ft_obs.lower()
                    if "not training-free" not in low_ft and any(
                        w in low_ft for c in task.conditions for w in c.lower().split()[:2]
                    ):
                        recommended.append(pid)
            else:
                # B1 calls plain_bm25 (uniform weights, no section-role weighting)
                turns += 1
                messages.append(
                    {"role": "assistant", "content": f"call plain_bm25({verify_targets!r}, {task.conditions!r})"}
                )
                cum_conv_tokens += _simulate_turn_conversation_tokens(messages)
                bm25_obs = svc.plain_bm25(verify_targets, task.conditions)
                messages.append({"role": "tool", "content": bm25_obs})
                recommended = _select_verified_recommendations(
                    bm25_obs, verify_targets, respect_cautions=False
                )
                _collect_audit_rows(
                    audit_rows, task, arm, backend, verify_targets, enable_section_weights=False
                )
        else:
            # Ours trajectory: 1 multi-query search_and_cluster -> 1 multi-seed expand_by_coupling -> 1 locate_evidence
            turns += 1
            messages.append(
                {"role": "assistant", "content": f"call search_and_cluster({task.search_queries!r})"}
            )
            cum_conv_tokens += _simulate_turn_conversation_tokens(messages)
            s1_obs = svc.search_and_cluster(task.search_queries, top_n_per_cluster=4)
            messages.append({"role": "tool", "content": s1_obs})
            s1_ids = extract_paper_ids_from_text(s1_obs)

            s2_ids: List[str] = []
            seeds = extract_cluster_anchor_ids_from_text(s1_obs, max_seeds=3)
            if seeds:
                turns += 1
                excl = [pid for pid in s1_ids if pid not in seeds][:3]
                messages.append(
                    {"role": "assistant", "content": f"call expand_by_coupling(seeds={seeds!r})"}
                )
                cum_conv_tokens += _simulate_turn_conversation_tokens(messages)
                s2_obs = svc.expand_by_coupling(seeds=seeds, exclude_ids=excl, limit=8)
                messages.append({"role": "tool", "content": s2_obs})
                s2_ids = extract_paper_ids_from_text(s2_obs)

            verify_targets = list(dict.fromkeys([*s1_ids[:2], *seeds[:2], *s2_ids[:7]]))[:10]
            if verify_targets:
                turns += 1
                messages.append(
                    {"role": "assistant", "content": f"call locate_evidence({verify_targets!r}, {task.conditions!r})"}
                )
                cum_conv_tokens += _simulate_turn_conversation_tokens(messages)
                ev_obs = svc.locate_evidence(verify_targets, task.conditions)
                messages.append({"role": "tool", "content": ev_obs})
                recommended = _select_verified_recommendations(
                    ev_obs,
                    verify_targets,
                    respect_cautions=svc.enable_section_weights,
                )
                _collect_audit_rows(
                    audit_rows,
                    task,
                    arm,
                    backend,
                    verify_targets,
                    enable_section_weights=svc.enable_section_weights,
                )

        # Final synthesis turn
        turns += 1
        final_ans = json.dumps({"recommended_ids": recommended})
        messages.append({"role": "assistant", "content": final_ans})
        cum_conv_tokens += _simulate_turn_conversation_tokens(messages)

    except Exception as exc:
        err_reason = str(exc)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    events = read_trace_events(svc.logger.trace_path)
    p_totals = svc.logger.phase_token_totals
    truncated_any = any(bool(e.get("truncated")) for e in events)
    verified_ids, unavail_ids, scope_counts, p_errors = _inspect_candidate_text_scopes(
        backend, verify_targets
    )
    if p_errors and err_reason is None and not verified_ids:
        err_reason = "; ".join(p_errors)

    # Resolve recommended aliases against gold_ids
    rec_set = set(recommended)
    gold_recall: Optional[float] = None
    if task.gold_ids:
        hits = len(rec_set & set(task.gold_ids))
        gold_recall = round(hits / len(task.gold_ids), 4)
        if hits == 0 and err_reason is None:
            err_reason = f"Zero gold targets recalled (expected any of {task.gold_ids}, got {recommended})"

    hit_traps = sorted(rec_set & set(task.trap_ids))

    return (
        TaskRunRecord(
            task_id=task.task_id,
            arm=arm,
            driver="scripted",
            backend_name=b_name,
            completed=err_reason is None and len(recommended) > 0 and len(verified_ids) > 0,
            turns=turns,
            elapsed_ms=elapsed_ms,
            payload_tokens_total=p_totals.get("exploration", 0) + p_totals.get("verification", 0),
            payload_tokens_exploration=p_totals.get("exploration", 0),
            payload_tokens_verification=p_totals.get("verification", 0),
            cumulative_conversation_tokens=cum_conv_tokens,
            recommended_ids=recommended,
            gold_recall=gold_recall,
            hit_trap_ids=hit_traps,
            truncated_any=truncated_any,
            trace_path=str(svc.logger.trace_path),
            error_or_failure_reason=err_reason,
            verified_paper_count=len(verified_ids),
            unavailable_paper_ids=unavail_ids,
            text_scope_counts=scope_counts,
        ),
        tool_names,
    )


# --- Live OpenAI-Compatible Tool-Calling LLM Driver ---


def _openai_chat_completion(
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    model: str,
    api_key: str,
    base_url: str,
    timeout_sec: float = 90.0,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_llm_arm_task(
    arm: ArmName,
    task: AgenticTaskSpec,
    settings: RuntimeSettings,
    log_dir: Path,
    model: str,
    api_key: str,
    base_url: str,
    max_turns: int,
    audit_rows: List[Dict[str, Any]],
) -> Tuple[TaskRunRecord, Tuple[str, ...]]:
    """Run genuine tool-calling LLM loop for `arm`, tracking exact API conversation tokens + TraceLogger payload tokens."""
    backend, b_name = create_backend(settings=settings)
    sess_id = f"llm_{arm}_{task.task_id}"
    trace_file = log_dir / f"trace_{sess_id}.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    svc, tool_names = _build_arm_service(arm, backend, b_name, log_dir, sess_id)
    tools_map: Dict[str, RegisteredTool] = {t.name: t for t in svc.registered_tools()}
    tool_schemas = svc.openai_tool_schemas()

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]

    cum_conv_tokens = 0
    turns = 0
    completed = False
    recommended: List[str] = []
    verified_papers_seen: List[str] = []
    err_reason: Optional[str] = None
    t0 = time.perf_counter()

    try:
        for _turn_idx in range(max_turns):
            turns += 1
            resp = _openai_chat_completion(
                messages=messages,
                tools=tool_schemas,
                model=model,
                api_key=api_key,
                base_url=base_url,
            )
            usage = resp.get("usage") or {}
            turn_tokens = int(usage.get("total_tokens") or 0)
            if turn_tokens <= 0:
                turn_tokens = sum(count_tokens(json.dumps(m, ensure_ascii=False)) for m in messages)
            cum_conv_tokens += turn_tokens

            msg = resp["choices"][0]["message"]
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                content = msg.get("content") or ""
                recommended = _parse_recommended_ids(content)
                completed = len(recommended) > 0
                if not completed:
                    err_reason = "LLM finished without calling tools or outputting recommended paper IDs."
                break

            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                reg_tool = tools_map.get(fn_name)
                if reg_tool is None:
                    tool_out = f"Unknown tool: {fn_name}"
                else:
                    tool_out = reg_tool.handler(**parsed_args)
                    if fn_name in ("locate_evidence", "plain_bm25"):
                        verified_papers_seen.extend(parsed_args.get("paper_ids") or [])
                    elif fn_name == "raw_fulltext" and parsed_args.get("paper_id"):
                        verified_papers_seen.append(str(parsed_args["paper_id"]))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": str(tool_out),
                    }
                )
        else:
            err_reason = f"Reached max_turns={max_turns} without final synthesis."
    except Exception as exc:
        err_reason = str(exc)

    if verified_papers_seen:
        enable_w = isinstance(svc, OursMCPService) and svc.enable_section_weights
        _collect_audit_rows(
            audit_rows,
            task,
            arm,
            backend,
            list(dict.fromkeys(verified_papers_seen)),
            enable_section_weights=enable_w,
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    events = read_trace_events(svc.logger.trace_path)
    p_totals = svc.logger.phase_token_totals
    truncated_any = any(bool(e.get("truncated")) for e in events)
    verified_ids, unavail_ids, scope_counts, _p_errors = _inspect_candidate_text_scopes(
        backend, verified_papers_seen
    )

    rec_set = set(recommended)
    gold_recall = (
        round(len(rec_set & set(task.gold_ids)) / len(task.gold_ids), 4)
        if task.gold_ids
        else None
    )
    hit_traps = sorted(rec_set & set(task.trap_ids))

    return (
        TaskRunRecord(
            task_id=task.task_id,
            arm=arm,
            driver="llm",
            backend_name=b_name,
            completed=completed and err_reason is None,
            turns=turns,
            elapsed_ms=elapsed_ms,
            payload_tokens_total=p_totals.get("exploration", 0) + p_totals.get("verification", 0),
            payload_tokens_exploration=p_totals.get("exploration", 0),
            payload_tokens_verification=p_totals.get("verification", 0),
            cumulative_conversation_tokens=cum_conv_tokens,
            recommended_ids=recommended,
            gold_recall=gold_recall,
            hit_trap_ids=hit_traps,
            truncated_any=truncated_any,
            trace_path=str(svc.logger.trace_path),
            error_or_failure_reason=err_reason,
            verified_paper_count=len(verified_ids),
            unavailable_paper_ids=unavail_ids,
            text_scope_counts=scope_counts,
        ),
        tool_names,
    )


def _parse_recommended_ids(text: str) -> List[str]:
    try:
        match = re.search(r"\{[^{}]*\"recommended_ids\"[^{}]*\}", text, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            ids = data.get("recommended_ids") or []
            if isinstance(ids, list):
                return [str(x).strip() for x in ids if str(x).strip()]
    except Exception:
        pass
    bracketed = extract_paper_ids_from_text(text)
    if bracketed:
        return bracketed
    bare = re.findall(r"(?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+", text or "")
    return list(dict.fromkeys(bare))


def _collect_audit_rows(
    audit_rows: List[Dict[str, Any]],
    task: AgenticTaskSpec,
    arm: str,
    backend: CorpusBackend,
    paper_ids: Sequence[str],
    enable_section_weights: bool,
) -> None:
    """Export all `MATCH_FOUND` snippets for two-person human attribution audit."""
    if not paper_ids or not task.conditions:
        return
    ev = locate_evidence(
        backend,
        paper_ids=paper_ids,
        conditions=task.conditions,
        enable_section_weights=enable_section_weights,
    )
    for res in ev.results:
        if res.status != EvidenceStatus.MATCH_FOUND:
            continue
        for snip_idx, snip in enumerate(res.snippets, start=1):
            audit_rows.append(
                {
                    "task_id": task.task_id,
                    "arm": arm,
                    "paper_id": res.paper_id,
                    "paper_title": res.paper_title,
                    "paper_url": res.paper_url,
                    "condition": res.condition,
                    "snippet_rank": snip_idx,
                    "section_title": snip.section_title,
                    "section_role": snip.section_role.value,
                    "score": snip.score,
                    "caution_note": snip.caution_note,
                    "snippet_text": snip.text,
                    "human_condition_supported": "",
                    "human_related_work_misattribution": "",
                }
            )


def export_audit_files(audit_rows: Sequence[Dict[str, Any]], output_dir: Path) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "audit_snippets.jsonl"
    csv_path = output_dir / "audit_snippets.csv"

    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for row in audit_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    fieldnames = [
        "task_id",
        "arm",
        "paper_id",
        "paper_title",
        "paper_url",
        "condition",
        "snippet_rank",
        "section_title",
        "section_role",
        "score",
        "caution_note",
        "snippet_text",
        "human_condition_supported",
        "human_related_work_misattribution",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in audit_rows:
            writer.writerow(row)

    return jsonl_path, csv_path


def evaluate_four_arms(
    arms: Optional[Sequence[ArmName]] = None,
    backend_spec: Optional[str] = None,
    driver: Literal["scripted", "llm"] = "scripted",
    tasks: Optional[Sequence[AgenticTaskSpec]] = None,
    log_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    model: str = "gpt-4o-mini",
    max_turns: int = 8,
    *,
    config_path: Optional[str | Path] = None,
    evaluation_config_path: Optional[str | Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Run controlled multi-arm agentic evaluation using `src.config` and persist summary + audit sheets."""
    env_map = os.environ if environ is None else environ
    eval_cfg = load_evaluation(evaluation_config_path, environ=env_map)
    configured_group_names = tuple(g.name for g in eval_cfg.groups)
    selected_arms: List[ArmName] = (
        list(arms) if arms is not None else [g.name for g in eval_cfg.groups]  # type: ignore[misc]
    )
    for arm_name in selected_arms:
        if arm_name not in configured_group_names:
            raise ConfigError(
                f"Selected group {arm_name!r} is not enabled in {eval_cfg.config_path}"
            )

    base_settings = load_settings(
        config_path,
        environ=env_map,
        overrides={
            "backend.mode": backend_spec,
            "tracing.directory": str(log_dir) if log_dir is not None else None,
        },
    )
    eff_log_dir = base_settings.log_dir
    eff_out_dir = output_dir or (eff_log_dir / "agentic_eval")
    eff_log_dir.mkdir(parents=True, exist_ok=True)
    eff_out_dir.mkdir(parents=True, exist_ok=True)
    effective_mode = base_settings.backend.mode

    task_list = list(
        tasks
        if tasks is not None
        else (FIXTURE_CLOSED_LOOP_QUERIES if effective_mode == "fixture" else MILESTONE_1_LIVE_QUERIES)
    )

    api_key = env_map.get("OPENAI_API_KEY", "")
    base_url = env_map.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    if driver == "llm" and not api_key:
        raise RuntimeError(
            "Driver 'llm' requires `OPENAI_API_KEY` environment variable (and optional `OPENAI_BASE_URL`)."
        )

    all_runs: List[TaskRunRecord] = []
    audit_rows: List[Dict[str, Any]] = []
    arm_tools: Dict[str, List[str]] = {}

    for arm in selected_arms:
        arm_settings = load_settings(
            config_path,
            group=arm,
            environ=env_map,
            overrides={
                "backend.mode": backend_spec,
                "tracing.directory": str(log_dir) if log_dir is not None else None,
            },
        )
        for task in task_list:
            if driver == "scripted":
                rec, t_names = run_scripted_arm_task(arm, task, arm_settings, eff_log_dir, audit_rows)
            else:
                rec, t_names = run_llm_arm_task(
                    arm=arm,
                    task=task,
                    settings=arm_settings,
                    log_dir=eff_log_dir,
                    model=model,
                    api_key=api_key,
                    base_url=base_url,
                    max_turns=max_turns,
                    audit_rows=audit_rows,
                )
            arm_tools[arm] = list(t_names)
            all_runs.append(rec)

    arm_summaries: Dict[str, Any] = {}
    failure_cases: List[Dict[str, Any]] = []

    for arm in selected_arms:
        arm_recs = [r for r in all_runs if r.arm == arm]
        if not arm_recs:
            continue
        recalls = [r.gold_recall for r in arm_recs if r.gold_recall is not None]
        arm_summaries[arm] = {
            "tools": arm_tools.get(arm, []),
            "tasks": len(arm_recs),
            "completion_rate": round(
                sum(1 for r in arm_recs if r.completed) / len(arm_recs), 4
            ),
            "avg_gold_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
            "trap_hit_count": sum(len(r.hit_trap_ids) for r in arm_recs),
            "avg_verified_paper_count": round(
                sum(r.verified_paper_count for r in arm_recs) / len(arm_recs), 2
            ),
            "avg_turns": round(sum(r.turns for r in arm_recs) / len(arm_recs), 2),
            "avg_elapsed_ms": round(sum(r.elapsed_ms for r in arm_recs) / len(arm_recs), 2),
            "avg_payload_tokens_total": round(
                sum(r.payload_tokens_total for r in arm_recs) / len(arm_recs), 1
            ),
            "avg_payload_tokens_exploration": round(
                sum(r.payload_tokens_exploration for r in arm_recs) / len(arm_recs), 1
            ),
            "avg_payload_tokens_verification": round(
                sum(r.payload_tokens_verification for r in arm_recs) / len(arm_recs), 1
            ),
            "avg_cumulative_conversation_tokens": round(
                sum(r.cumulative_conversation_tokens for r in arm_recs) / len(arm_recs), 1
            ),
        }

    for r in all_runs:
        if not r.completed or r.hit_trap_ids or (r.gold_recall is not None and r.gold_recall < 1.0):
            failure_cases.append(asdict(r))

    audit_jsonl, audit_csv = export_audit_files(audit_rows, eff_out_dir)
    report = {
        "backend": effective_mode,
        "driver": driver,
        "runtime": base_settings.to_manifest(),
        "evaluation_config_path": str(eval_cfg.config_path),
        "arms": arm_summaries,
        "runs": [asdict(r) for r in all_runs],
        "failure_cases": failure_cases,
        "audit_jsonl_path": str(audit_jsonl),
        "audit_csv_path": str(audit_csv),
    }

    summary_path = eff_out_dir / "agentic_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return report


def load_tasks_from_jsonl(path: Path) -> List[AgenticTaskSpec]:
    tasks: List[AgenticTaskSpec] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            tasks.append(
                AgenticTaskSpec(
                    task_id=str(obj["task_id"]),
                    prompt=str(obj["prompt"]),
                    search_queries=list(obj.get("search_queries") or [obj["prompt"]]),
                    conditions=list(obj.get("conditions") or []),
                    gold_ids=list(obj.get("gold_ids") or []),
                    trap_ids=list(obj.get("trap_ids") or []),
                )
            )
    return tasks


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="CiteLode Milestone-1 Closed-Loop & 4-Arm Agentic Evaluation Runner."
    )
    parser.add_argument("--config", default=None, help="Path to runtime TOML config.")
    parser.add_argument(
        "--evaluation-config",
        default=None,
        help="Path to controlled evaluation TOML config.",
    )
    parser.add_argument(
        "--driver",
        choices=("milestone1", "scripted", "llm"),
        default="milestone1",
        help="Execution mode: milestone1 (5-query closed-loop) | scripted (4-arm deterministic) | llm (real API agent)",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Optional backend mode override: fixture | live | bench | litsearch | doris",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=None,
        help="Optional subset of arms for scripted/llm evaluation (b0 b1 ours_no_sec_weight ours_full).",
    )
    parser.add_argument("--queries-jsonl", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--question-limit",
        type=int,
        default=None,
        help="For milestone1, run only the first N tasks (e.g. 1 for a live preflight).",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--backup-cache",
        action="store_true",
        help="milestone1 only: save one final run-level SQLite backup compressed with gzip",
    )
    parser.add_argument("--max-turns", type=int, default=8)
    args = parser.parse_args(argv)
    if args.backup_cache and args.driver != "milestone1":
        parser.error("--backup-cache is only supported with --driver milestone1")
    if args.question_limit is not None and (
        args.question_limit < 1 or args.driver != "milestone1"
    ):
        parser.error("--question-limit requires milestone1 and a positive integer")

    env_map = os.environ if environ is None else environ
    resolved_model = args.model or env_map.get("CITELODE_LLM_MODEL", "gpt-4o-mini")
    custom_tasks = (
        load_tasks_from_jsonl(args.queries_jsonl) if args.queries_jsonl else None
    )

    try:
        if args.driver == "milestone1":
            res = run_milestone1_closed_loop(
                backend_spec=args.backend,
                queries=custom_tasks,
                log_dir=args.log_dir,
                config_path=args.config,
                environ=env_map,
                output_dir=args.output_dir,
                question_limit=args.question_limit,
                backup_cache=args.backup_cache,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res["all_complete"] else 1
        else:
            res = evaluate_four_arms(
                arms=[a for a in args.arms] if args.arms is not None else None,  # type: ignore[misc]
                backend_spec=args.backend,
                driver=args.driver,
                tasks=custom_tasks,
                log_dir=args.log_dir,
                output_dir=args.output_dir,
                model=resolved_model,
                max_turns=args.max_turns,
                config_path=args.config,
                evaluation_config_path=args.evaluation_config,
                environ=env_map,
            )
            print(json.dumps(res["arms"], ensure_ascii=False, indent=2))
    except ConfigError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
