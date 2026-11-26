"""
Second-Level End-to-End Agentic Evaluation, Milestone-1 Live Closed-Loop Runner,
Transparent Dual-Metric Token Accounting, Benchmark Loader, and Blind-Audit Exporter
(`eval/run_agentic.py`).

Supports:
1. `--driver milestone1`:
   Runs 5 realistic multi-condition research queries end-to-end through
   `search_and_cluster -> expand_by_coupling -> locate_evidence -> logs/trace_<session>.jsonl`
   to verify cross-tool ID continuity, pagination truncation logging, three-state evidence,
   and per-query latency/token cost on `fixture` or `live` backends.
2. `--driver scripted` / `--driver llm`:
   Supports the legacy four-arm names and the B0/B1/Ours-Full comparison:
   `b0` (Raw MCP) -> `b1` (Strong Chunk-RAG) -> `ours_no_sec_weight` -> `ours_full`,
   recording:
   - Explicit `token_count_method` (`tiktoken:cl100k_base` | `char_heuristic_div4` |
     `provider_api_usage`), strictly separating local payload/scripted estimates from genuine
     LLM provider usage (`prompt_tokens`, `completion_tokens`, `cached_tokens`, `reasoning_tokens`).
   - External JSON/JSONL benchmark loading for LitSearch multi-condition tasks and DORIS-MAE
     official candidate-pool tasks (enforcing candidate-pool isolation & `query_id` binding).
   - Presentation-ready comparison tables (`comparison_summary.md` & `comparison_summary.csv`).
   - Full snippet audit export (`audit_snippets.jsonl` / `.csv`) PLUS deterministic 30-item
     stratified human blind-review sample (`blind_review_30.jsonl` / `.csv`, `audit_protocol.json`,
     `blind_review_key.json`) with `claim_supported`, `self_vs_prior_work_attribution`,
     `undetermined`, and `unavailable_reason`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple

import src.trace_logger as _trace_logger_mod
from eval.milestone_artifacts import MilestoneArtifacts, ObservedBackend, utc_now
from src.algorithms.section_locator import locate_evidence
from src.config import (
    PROJECT_ROOT,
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
_CLUSTER_HEADER_RE = re.compile(r"^(C\d+) \(\d+ papers?\)")
_DIRECT_HIT_CLUSTER_RE = re.compile(r"^\s*\d+\.\s+(C\d+)\b")

AGENT_SYSTEM_PROMPT = (
    "You are a rigorous computer-science literature research assistant. "
    "Use the available MCP tools to discover candidate papers, expand citation/coupling "
    "neighborhoods to avoid missing non-obvious or recent works, and verify every required "
    "technical condition before recommending papers. Distinguish a paper's own Method/"
    "Experiments from baselines cited in Related Work, and never claim a paper lacks a "
    "property if only its abstract was available. Conclude with a JSON block "
    '`{"recommended_ids": ["..."], "notes": "..."}`.'
)


NEUTRAL_SYSTEM_PROMPT = (
    "You are a computer-science literature research assistant. "
    "Use the available tools to answer the user's research task. "
    "Operate only through the mounted MCP tools. Do not read local files, execute shell "
    "commands, or use external web search. "
    "Base your answer on the material returned, state uncertainty and text coverage, "
    "and distinguish quoted descriptions of other work from a paper's own claims. "
    "Conclude with a JSON block "
    '`{"recommended_ids": ["..."], "notes": "..."}`.'
)


def detect_payload_token_count_method() -> str:
    """Return the exact local tokenizer method active inside `src.trace_logger`."""
    if getattr(_trace_logger_mod, "_ENCODING", None) is not None:
        return "tiktoken:cl100k_base"
    return "char_heuristic_div4"


@dataclass
class AgenticTaskSpec:
    task_id: str
    prompt: str
    search_queries: List[str]
    conditions: List[str]
    gold_ids: List[str] = field(default_factory=list)
    trap_ids: List[str] = field(default_factory=list)
    dataset: str = "custom"
    query_id: Optional[str] = None
    candidate_pool_ids: List[str] = field(default_factory=list)
    doc_to_aspects: Dict[str, List[str]] = field(default_factory=dict)
    required_aspects: List[str] = field(default_factory=list)
    inline_citation_context: bool = False
    target_paper_id: Optional[str] = None
    cutoff_date: Optional[str] = None


# Built-in 5-Query Suite for Milestone 1 Live Closed-Loop Verification
MILESTONE_1_LIVE_QUERIES: List[AgenticTaskSpec] = [
    AgenticTaskSpec(
        task_id="m1_q1_kv_cache_lsh",
        prompt=(
            "Find training-free LLM KV cache compression or sparse attention methods using "
            "heavy-hitter eviction or locality-sensitive hashing (LSH) that report wall-clock "
            "GPU decoding throughput."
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
        dataset="live",
    ),
    AgenticTaskSpec(
        task_id="m1_q2_speculative_decoding",
        prompt=(
            "Find lossless speculative decoding methods that avoid training a separate draft "
            "model and report wall-clock speedup on LLaMA or Vicuna."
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
        dataset="live",
    ),
    AgenticTaskSpec(
        task_id="m1_q3_gnn_oversmoothing_rewiring",
        prompt=(
            "Find graph rewiring or curvature-based methods addressing GNN over-smoothing and "
            "over-squashing with spectral gap or Ollivier-Ricci analysis."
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
        dataset="live",
    ),
    AgenticTaskSpec(
        task_id="m1_q4_streaming_heavy_hitters",
        prompt=(
            "Find sublinear memory data stream sketching algorithms for heavy hitters or "
            "frequency estimation leveraging learned predictions or Count-Sketch bounds."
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
        dataset="live",
    ),
    AgenticTaskSpec(
        task_id="m1_q5_rag_citation_attribution",
        prompt=(
            "Find retrieval-augmented generation benchmarks or methods evaluating fine-grained "
            "sentence-level citation attribution precision and recall."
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
        dataset="live",
    ),
]

# Built-in 5-Query Suite aligned with FixtureBackend for deterministic zero-network validation
FIXTURE_CLOSED_LOOP_QUERIES: List[AgenticTaskSpec] = [
    AgenticTaskSpec(
        task_id="fix_q1_sketch_and_polytope",
        prompt=(
            "Find training-free KV cache compression or routing papers (including non-citing "
            "coupled works) that report wall-clock GPU decoding throughput, excluding "
            "supervised LoRA fine-tuning traps."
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
        dataset="fixture",
    ),
    AgenticTaskSpec(
        task_id="fix_q2_lsh_lineage_zero_cite",
        prompt=(
            "Discover LSH / polytope key-value retrieval papers and verify zero fine-tuning "
            "+ throughput."
        ),
        search_queries=["MagicPIG HashAttention LSH KV cache"],
        conditions=["zero fine-tuning", "wall-clock decoding throughput"],
        gold_ids=["arxiv:2611.09981"],
        trap_ids=["oa:W_FINETUNE_TRAP"],
        dataset="fixture",
    ),
    AgenticTaskSpec(
        task_id="fix_q3_quantization_lineage",
        prompt="Identify asymmetric 2-bit per-channel KV cache quantization works.",
        search_queries=["2-bit KV cache quantization per-channel"],
        conditions=["2-bit precision", "per-channel key quantization"],
        gold_ids=["oa:W_KIVI_QUANT", "oa:W_KVQUANT"],
        trap_ids=[],
        dataset="fixture",
    ),
    AgenticTaskSpec(
        task_id="fix_q4_hardware_sram_fallback",
        prompt="Check hardware SRAM cache eviction tables and distinguish abstract-only coverage.",
        search_queries=["Hardware-Managed Cache Eviction SRAM Neural Accelerators"],
        conditions=["on-chip SRAM eviction", "wall-clock decoding throughput"],
        gold_ids=["oa:W_IEEE_LEGACY"],
        trap_ids=[],
        dataset="fixture",
    ),
    AgenticTaskSpec(
        task_id="fix_q5_survey_and_kernel_versions",
        prompt=(
            "Map KV cache compression survey parts (Part I vs Part II) and FlashKV v1/v2 kernels."
        ),
        search_queries=[
            "Comprehensive Survey Part KV Cache Compression",
            "FlashKV Sparse Attention Kernel",
        ],
        conditions=["runtime token eviction", "Hopper tensor cores"],
        gold_ids=["oa:W_SURVEY_P2", "oa:W_FLASH_V2"],
        trap_ids=[],
        dataset="fixture",
    ),
]


# --- Multi-Aspect Diversity Metrics (DORIS-MAE Official Pool Compatible) ---


def compute_aspect_coverage_at_k(
    ranked_ids: Sequence[str],
    doc_to_aspects: Mapping[str, Set[str]],
    all_required_aspects: Set[str],
    k: int = 10,
    *,
    official_pool_ids: Optional[Set[str]] = None,
) -> float:
    """
    Compute `Aspect Coverage@K` strictly within an official annotated candidate pool.
    Out-of-pool unannotated IDs are filtered BEFORE top-K evaluation so unjudged papers
    are NEVER treated as negatives (Red Line 6).
    """
    if not all_required_aspects:
        return 1.0
    pool = official_pool_ids if official_pool_ids is not None else set(doc_to_aspects.keys())
    in_pool_ranked = [pid for pid in ranked_ids if pid in pool] if pool else list(ranked_ids)
    covered: Set[str] = set()
    for pid in in_pool_ranked[: max(1, k)]:
        covered |= doc_to_aspects.get(pid, set()) & all_required_aspects
    return round(len(covered) / len(all_required_aspects), 4)


def compute_alpha_ndcg_at_k(
    ranked_ids: Sequence[str],
    doc_to_aspects: Mapping[str, Set[str]],
    all_required_aspects: Set[str],
    k: int = 10,
    alpha: float = 0.5,
    *,
    official_pool_ids: Optional[Set[str]] = None,
) -> float:
    """
    Compute Clarke et al. (2008) `alpha-nDCG@K` strictly within the official annotated pool,
    penalizing redundant aspect repetition by `(1 - alpha)^c`.
    """
    if not all_required_aspects or k <= 0:
        return 0.0
    pool = official_pool_ids if official_pool_ids is not None else set(doc_to_aspects.keys())
    in_pool_ranked = [pid for pid in ranked_ids if pid in pool] if pool else list(ranked_ids)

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

    actual_dcg = _dcg(in_pool_ranked)
    if actual_dcg <= 0.0:
        return 0.0

    pool_ids = [pid for pid in doc_to_aspects.keys() if not pool or pid in pool]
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
    model_id: Optional[str] = None
    model_ids: List[str] = field(default_factory=list)
    final_text: str = ""
    run_artifact_path: str = ""
    repeat_index: int = 0
    error_or_failure_reason: Optional[str] = None
    verified_paper_count: int = 0
    unavailable_paper_ids: List[str] = field(default_factory=list)
    text_scope_counts: Dict[str, int] = field(default_factory=dict)
    # Stage 2 transparent dual-caliber token accounting
    token_count_method: str = ""
    payload_token_count_method: str = ""
    conversation_token_count_method: str = ""
    api_prompt_tokens: Optional[int] = None
    api_completion_tokens: Optional[int] = None
    api_total_tokens: Optional[int] = None
    api_cached_tokens: Optional[int] = None
    api_reasoning_tokens: Optional[int] = None
    api_usage_turns_covered: int = 0
    local_estimated_conversation_tokens: Optional[int] = None
    # DORIS-MAE pool-isolated metrics (None when task has no aspect annotations)
    doris_aspect_coverage: Optional[float] = None
    doris_alpha_ndcg: Optional[float] = None
    doris_out_of_pool_ignored: int = 0


def extract_paper_ids_from_text(text: str) -> List[str]:
    """
    Extract ordered unique canonical paper IDs `[oa:...]` / `[s2:...]` / `[doris:...]` / `[arxiv:...]`
    from candidate listings while ignoring upstream observation/truncation notes (e.g.
    `Observation note: bridge_citations[oa:...]`) and trailing `## Unavailable Papers` sections.
    """
    if not text:
        return []
    body = text.split("\n## Unavailable Papers", 1)[0]
    filtered_lines: List[str] = []
    for raw_line in body.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith(
            ("Observation note:", "Pagination/Truncation Note:", "Truncation Note:")
        ):
            continue
        filtered_lines.append(raw_line)
    return list(dict.fromkeys(_PAPER_ID_RE.findall("\n".join(filtered_lines))))


def extract_cluster_anchor_ids_from_text(text: str, max_seeds: int = 3) -> List[str]:
    """Combine Top Direct Hits (anti-miss channel) with distinct Louvain cluster anchors."""
    anchors = list(dict.fromkeys(_ANCHOR_LINE_RE.findall(text or "")))
    all_ids = extract_paper_ids_from_text(text)
    # Prefer anchors from distinct clusters so seeds span sub-directions.
    cluster_of: Dict[str, str] = {}
    current = ""
    for line in (text or "").splitlines():
        header = _CLUSTER_HEADER_RE.match(line)
        if header:
            current = header.group(1)
            continue
        tagged = _DIRECT_HIT_CLUSTER_RE.match(line)
        anchor = _ANCHOR_LINE_RE.search(line)
        if anchor:
            cluster_of.setdefault(anchor.group(1), tagged.group(1) if tagged else current)
    picked: List[str] = all_ids[:1]
    seen_clusters = {cluster_of.get(pid, "") for pid in picked} - {""}
    for pid in anchors:
        cluster = cluster_of.get(pid, "")
        if pid in picked or (cluster and cluster in seen_clusters):
            continue
        picked.append(pid)
        if cluster:
            seen_clusters.add(cluster)
    merged = list(dict.fromkeys([*picked, *anchors, *all_ids]))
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


def _instantiate_task_backend(
    settings: RuntimeSettings,
    task: AgenticTaskSpec,
) -> Tuple[CorpusBackend, str]:
    """Instantiate backend for `task`, forwarding `query_id` when running DORIS-MAE pool tasks."""
    extra_kwargs: Dict[str, Any] = {}
    is_doris = settings.backend.mode in ("doris", "doris-mae") or task.dataset in (
        "doris",
        "doris-mae",
    )
    if is_doris and (task.query_id or task.task_id):
        extra_kwargs["query_id"] = task.query_id or task.task_id
    if settings.backend.mode == "snapshot":
        if task.target_paper_id:
            extra_kwargs["target_paper_id"] = task.target_paper_id
        if task.cutoff_date:
            extra_kwargs["cutoff_date"] = task.cutoff_date
    return create_backend(settings=settings, **extra_kwargs)


def _expand_id_equivalents(backend: CorpusBackend, ids: Sequence[str]) -> Set[str]:
    """Expand IDs with backend-known canonical IDs and aliases for namespace-safe recall matching."""
    clean = [x.strip() for x in ids if x and str(x).strip()]
    expanded: Set[str] = set(clean)
    if not clean:
        return expanded
    try:
        batch = backend.get_papers_batch(clean)
        missing = [x for x in clean if x not in batch]
        if missing:
            batch = {**batch, **backend.resolve_papers(missing)}
        for raw_key, node in batch.items():
            expanded.add(raw_key)
            expanded.add(node.paper_id)
            expanded.update(node.aliases)
    except Exception:
        pass
    return expanded


def _evaluate_task_quality_metrics(
    backend: CorpusBackend,
    task: AgenticTaskSpec,
    recommended: Sequence[str],
    k: int = 10,
) -> Tuple[Optional[float], List[str], Optional[float], Optional[float], int]:
    """
    Compute `(gold_recall, hit_traps, doris_aspect_coverage, doris_alpha_ndcg, out_of_pool_ignored)`.
    Enforces Red Line 6: DORIS metrics ignore out-of-pool IDs instead of penalizing them as negatives.
    """
    rec_equivalents = _expand_id_equivalents(backend, recommended)

    gold_recall: Optional[float] = None
    if task.gold_ids:
        matched_golds = 0
        for gid in task.gold_ids:
            gid_eq = _expand_id_equivalents(backend, [gid])
            if gid_eq & rec_equivalents:
                matched_golds += 1
        gold_recall = round(matched_golds / len(task.gold_ids), 4)

    hit_traps: List[str] = []
    for tid in task.trap_ids:
        if _expand_id_equivalents(backend, [tid]) & rec_equivalents:
            hit_traps.append(tid)
    hit_traps.sort()

    doris_cov: Optional[float] = None
    doris_ndcg: Optional[float] = None
    out_of_pool_ignored = 0

    if task.doc_to_aspects:
        doc_asp_sets: Dict[str, Set[str]] = {
            pid: set(asps) for pid, asps in task.doc_to_aspects.items()
        }
        official_pool: Set[str] = (
            set(task.candidate_pool_ids) | set(doc_asp_sets.keys())
        )
        req_aspects: Set[str] = (
            set(task.required_aspects)
            if task.required_aspects
            else set().union(*doc_asp_sets.values()) if doc_asp_sets else set()
        )
        # Map recommended IDs to canonical pool IDs if aliased, then isolate official pool
        norm_ranked: List[str] = []
        for pid in recommended:
            if pid in official_pool:
                if pid not in norm_ranked:
                    norm_ranked.append(pid)
                continue
            eq = _expand_id_equivalents(backend, [pid])
            pool_hits = sorted(eq & official_pool)
            if pool_hits:
                for ph in pool_hits:
                    if ph not in norm_ranked:
                        norm_ranked.append(ph)
            else:
                out_of_pool_ignored += 1

        doris_cov = compute_aspect_coverage_at_k(
            norm_ranked,
            doc_asp_sets,
            req_aspects,
            k=k,
            official_pool_ids=official_pool,
        )
        doris_ndcg = compute_alpha_ndcg_at_k(
            norm_ranked,
            doc_asp_sets,
            req_aspects,
            k=k,
            official_pool_ids=official_pool,
        )

    return gold_recall, hit_traps, doris_cov, doris_ndcg, out_of_pool_ignored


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
    """Estimate prompt + completion tokens for a scripted turn over current message history."""
    return sum(count_tokens(m.get("content", "")) + 4 for m in messages)


def _extract_provider_usage(usage: Mapping[str, Any]) -> Dict[str, Optional[int]]:
    """
    Extract provider-reported token usage fields without fabricating missing values or
    double-counting `total_tokens` with its `prompt_tokens` / `completion_tokens` sub-items.
    """
    def _opt_nonneg_int(val: Any) -> Optional[int]:
        if isinstance(val, bool) or val is None:
            return None
        if isinstance(val, int) and val >= 0:
            return val
        return None

    prompt_tok = _opt_nonneg_int(usage.get("prompt_tokens"))
    if prompt_tok is None:
        prompt_tok = _opt_nonneg_int(usage.get("input_tokens"))

    comp_tok = _opt_nonneg_int(usage.get("completion_tokens"))
    if comp_tok is None:
        comp_tok = _opt_nonneg_int(usage.get("output_tokens"))

    total_tok = _opt_nonneg_int(usage.get("total_tokens"))
    if total_tok is None and prompt_tok is not None and comp_tok is not None:
        total_tok = prompt_tok + comp_tok

    p_details = usage.get("prompt_tokens_details")
    cached_tok = (
        _opt_nonneg_int(p_details.get("cached_tokens"))
        if isinstance(p_details, Mapping)
        else None
    )
    if cached_tok is None:
        cached_tok = _opt_nonneg_int(usage.get("cached_tokens"))
    if cached_tok is None:
        cached_tok = _opt_nonneg_int(usage.get("prompt_cache_hit_tokens"))

    c_details = usage.get("completion_tokens_details")
    reasoning_tok = (
        _opt_nonneg_int(c_details.get("reasoning_tokens"))
        if isinstance(c_details, Mapping)
        else None
    )
    if reasoning_tok is None:
        reasoning_tok = _opt_nonneg_int(usage.get("reasoning_tokens"))

    return {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "total_tokens": total_tok,
        "cached_tokens": cached_tok,
        "reasoning_tokens": reasoning_tok,
    }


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
    payload_method = detect_payload_token_count_method()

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

        step_errors: List[str] = []
        eff_conditions = list(task.conditions) or [task.prompt[:120]]
        try:
            backend, backend_name = _instantiate_task_backend(settings, task)
            unwatch_http = artifacts.watch_backend(backend, task_path)
            observed = ObservedBackend(backend)
            service = OursMCPService(
                backend=observed,
                backend_name=backend_name,
                log_dir=out_log_dir,
                session_id=session_id,
                **settings.group.service_kwargs(),
            )
            mounted = service._coupling_fn
            coupling_implementation = f"{mounted.__module__}.{mounted.__name__}"
            registered_tools = list(settings.group.tool_names(service))
            s1_out = call_tool(
                "search_and_cluster", queries=task.search_queries, top_n_per_cluster=4
            )
            step1_ids = extract_paper_ids_from_text(s1_out)
            seeds = extract_cluster_anchor_ids_from_text(s1_out, max_seeds=3)
            if not seeds:
                raise RuntimeError("Search returned no usable seed IDs")
            try:
                s2_out = call_tool(
                    "expand_by_coupling",
                    seeds=seeds,
                    exclude_ids=[pid for pid in step1_ids if pid not in seeds][:3],
                    limit=8,
                    offset=0,
                )
                step2_ids = extract_paper_ids_from_text(s2_out)
            except Exception as s2_exc:
                # Keep probing step 3 so one live expansion failure still yields evidence data.
                step_errors.append(f"expand_by_coupling: {s2_exc}")
            verify_pool = list(
                dict.fromkeys([*step1_ids[:4], *seeds[:2], *step2_ids[:6]])
            )[:10]
            call_tool(
                "locate_evidence", paper_ids=verify_pool, conditions=eff_conditions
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
                + step_errors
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
            "token_count_method": payload_method,
            "payload_token_count_method": payload_method,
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
        "token_count_method": payload_method,
        "payload_token_count_method": payload_method,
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


_MATRIX_ROW_RE = re.compile(
    r"^\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\][^|]*\|(?P<cells>[^|]*)\|"
)


def _select_verified_recommendations(
    verify_text: str,
    candidate_ids: Sequence[str],
    respect_cautions: bool = True,
) -> List[str]:
    """Scripted smoke-test selection by lexical hits, without semantic verification."""
    selected: List[str] = []
    for line in verify_text.split("\n## Unavailable Papers", 1)[0].splitlines():
        match = _MATRIX_ROW_RE.match(line)
        if match and "HIT" in match.group("cells"):
            selected.append(match.group(1))
    return selected or list(candidate_ids[:2])


def run_scripted_arm_task(
    arm: ArmName,
    task: AgenticTaskSpec,
    settings: RuntimeSettings,
    log_dir: Path,
    audit_rows: List[Dict[str, Any]],
    neutral_system_prompt: bool = False,
    repeat_index: int = 0,
) -> Tuple[TaskRunRecord, Tuple[str, ...]]:
    """
    Execute a deterministic multi-turn agent trajectory for `arm`
    (`b0` | `b1` | `ours_no_sec_weight` | `ours_full`), accounting local payload tokens
    and local scripted multi-turn conversation estimates without masquerading as API usage.
    """
    backend, b_name = _instantiate_task_backend(settings, task)
    sess_id = f"scripted_{arm}_{task.task_id}" + (f"_r{repeat_index}" if repeat_index else "")
    trace_file = log_dir / f"trace_{sess_id}.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    payload_method = detect_payload_token_count_method()
    conv_method = f"local_scripted_estimate:{payload_method}"
    eff_conditions = task.conditions or [task.prompt[:120]]

    svc, tool_names = _build_arm_service(arm, backend, b_name, log_dir, sess_id)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": (NEUTRAL_SYSTEM_PROMPT if neutral_system_prompt else AGENT_SYSTEM_PROMPT)},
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
                dedup_disc = list(
                    dict.fromkeys([*dedup_disc, *extract_paper_ids_from_text(cit_obs)])
                )

            verify_targets = dedup_disc[:5]
            if svc.mode == "b0":
                for pid in verify_targets:
                    turns += 1
                    messages.append({"role": "assistant", "content": f"call raw_fulltext({pid!r})"})
                    cum_conv_tokens += _simulate_turn_conversation_tokens(messages)
                    ft_obs = svc.raw_fulltext(pid)
                    messages.append({"role": "tool", "content": ft_obs})
                    low_ft = ft_obs.lower()
                    if "not training-free" not in low_ft and any(
                        w in low_ft for c in eff_conditions for w in c.lower().split()[:2]
                    ):
                        recommended.append(pid)
            else:
                turns += 1
                messages.append(
                    {
                        "role": "assistant",
                        "content": f"call plain_bm25({verify_targets!r}, {eff_conditions!r})",
                    }
                )
                cum_conv_tokens += _simulate_turn_conversation_tokens(messages)
                bm25_obs = svc.plain_bm25(verify_targets, eff_conditions)
                messages.append({"role": "tool", "content": bm25_obs})
                recommended = _select_verified_recommendations(
                    bm25_obs, verify_targets, respect_cautions=False
                )
                _collect_audit_rows(
                    audit_rows,
                    task,
                    arm,
                    sess_id,
                    backend,
                    verify_targets,
                    enable_section_weights=False,
                    conditions_override=eff_conditions,
                )
        else:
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
                    {
                        "role": "assistant",
                        "content": f"call locate_evidence({verify_targets!r}, {eff_conditions!r})",
                    }
                )
                cum_conv_tokens += _simulate_turn_conversation_tokens(messages)
                ev_obs = svc.locate_evidence(verify_targets, eff_conditions)
                messages.append({"role": "tool", "content": ev_obs})
                recommended = _select_verified_recommendations(
                    ev_obs,
                    verify_targets,
                    respect_cautions=True,
                )
                _collect_audit_rows(
                    audit_rows,
                    task,
                    arm,
                    sess_id,
                    backend,
                    verify_targets,
                    enable_section_weights=svc.enable_section_weights,
                    structure_aware=svc.enable_section_weights,
                    conditions_override=eff_conditions,
                )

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

    (
        gold_recall,
        hit_traps,
        doris_cov,
        doris_ndcg,
        out_of_pool_ignored,
    ) = _evaluate_task_quality_metrics(backend, task, recommended)

    if gold_recall == 0.0 and err_reason is None:
        err_reason = (
            f"Zero gold targets recalled (expected any of {task.gold_ids}, got {recommended})"
        )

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
            token_count_method=payload_method,
            payload_token_count_method=payload_method,
            conversation_token_count_method=conv_method,
            api_prompt_tokens=None,
            api_completion_tokens=None,
            api_total_tokens=None,
            api_cached_tokens=None,
            api_reasoning_tokens=None,
            api_usage_turns_covered=0,
            local_estimated_conversation_tokens=cum_conv_tokens,
            doris_aspect_coverage=doris_cov,
            doris_alpha_ndcg=doris_ndcg,
            doris_out_of_pool_ignored=out_of_pool_ignored,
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
    neutral_system_prompt: bool = False,
    repeat_index: int = 0,
    skip_posthoc_audit: bool = False,
) -> Tuple[TaskRunRecord, Tuple[str, ...]]:
    """
    Run genuine tool-calling LLM loop for `arm`, strictly separating provider-returned
    API usage (`prompt_tokens`, `completion_tokens`, `cached_tokens`, `reasoning_tokens`)
    from local `TraceLogger` payload token estimates.
    """
    backend, b_name = _instantiate_task_backend(settings, task)
    sess_id = f"llm_{arm}_{task.task_id}" + (f"_r{repeat_index}" if repeat_index else "")
    trace_file = log_dir / f"trace_{sess_id}.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    payload_method = detect_payload_token_count_method()
    svc, tool_names = _build_arm_service(arm, backend, b_name, log_dir, sess_id)
    tools_map: Dict[str, RegisteredTool] = {t.name: t for t in svc.registered_tools()}
    tool_schemas = svc.openai_tool_schemas()

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": (NEUTRAL_SYSTEM_PROMPT if neutral_system_prompt else AGENT_SYSTEM_PROMPT)},
        {"role": "user", "content": task.prompt},
    ]

    cum_conv_tokens = 0
    api_prompt_sum = 0
    api_comp_sum = 0
    api_total_sum = 0
    api_cached_sum = 0
    api_reasoning_sum = 0
    saw_cached_field = False
    saw_reasoning_field = False
    api_turns_covered = 0
    fallback_local_est_sum = 0

    final_text = ""
    returned_model = None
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
            returned_model = resp.get("model") or returned_model
            parsed_usage = _extract_provider_usage(resp.get("usage") or {})
            if parsed_usage["total_tokens"] is not None and parsed_usage["total_tokens"] > 0:
                api_turns_covered += 1
                turn_tokens = parsed_usage["total_tokens"]
                api_total_sum += turn_tokens
                if parsed_usage["prompt_tokens"] is not None:
                    api_prompt_sum += parsed_usage["prompt_tokens"]
                if parsed_usage["completion_tokens"] is not None:
                    api_comp_sum += parsed_usage["completion_tokens"]
                if parsed_usage["cached_tokens"] is not None:
                    saw_cached_field = True
                    api_cached_sum += parsed_usage["cached_tokens"]
                if parsed_usage["reasoning_tokens"] is not None:
                    saw_reasoning_field = True
                    api_reasoning_sum += parsed_usage["reasoning_tokens"]
            else:
                turn_tokens = sum(
                    count_tokens(json.dumps(m, ensure_ascii=False)) for m in messages
                )
                fallback_local_est_sum += turn_tokens
            cum_conv_tokens += turn_tokens

            msg = resp["choices"][0]["message"]
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                content = msg.get("content") or ""
                final_text = content
                recommended = _parse_recommended_ids(content)
                completed = len(recommended) > 0
                if not completed:
                    err_reason = (
                        "LLM finished without calling tools or outputting recommended paper IDs."
                    )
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

    eff_conditions = task.conditions or [task.prompt[:120]]
    if verified_papers_seen and not skip_posthoc_audit:
        enable_w = isinstance(svc, OursMCPService) and svc.enable_section_weights
        _collect_audit_rows(
            audit_rows,
            task,
            arm,
            sess_id,
            backend,
            list(dict.fromkeys(verified_papers_seen)),
            enable_section_weights=enable_w,
            structure_aware=enable_w,
            conditions_override=eff_conditions,
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    events = read_trace_events(svc.logger.trace_path)
    p_totals = svc.logger.phase_token_totals
    truncated_any = any(bool(e.get("truncated")) for e in events)
    verified_ids, unavail_ids, scope_counts, _p_errors = _inspect_candidate_text_scopes(
        backend, verified_papers_seen
    )

    (
        gold_recall,
        hit_traps,
        doris_cov,
        doris_ndcg,
        out_of_pool_ignored,
    ) = _evaluate_task_quality_metrics(backend, task, recommended)

    if turns > 0 and api_turns_covered == turns:
        conv_method = "provider_api_usage"
        primary_method = "provider_api_usage"
    elif api_turns_covered > 0:
        conv_method = f"mixed_provider_api_and_{payload_method}"
        primary_method = conv_method
    else:
        conv_method = f"local_fallback_estimate:{payload_method}"
        primary_method = payload_method

    return (
        TaskRunRecord(
            final_text=final_text, model_id=returned_model,
            model_ids=[returned_model] if returned_model else [],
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
            token_count_method=primary_method,
            payload_token_count_method=payload_method,
            conversation_token_count_method=conv_method,
            api_prompt_tokens=api_prompt_sum if api_turns_covered == turns and turns > 0 else None,
            api_completion_tokens=api_comp_sum if api_turns_covered == turns and turns > 0 else None,
            api_total_tokens=api_total_sum if api_turns_covered == turns and turns > 0 else None,
            api_cached_tokens=api_cached_sum if saw_cached_field else None,
            api_reasoning_tokens=api_reasoning_sum if saw_reasoning_field else None,
            api_usage_turns_covered=api_turns_covered,
            local_estimated_conversation_tokens=(
                fallback_local_est_sum if fallback_local_est_sum > 0 else None
            ),
            doris_aspect_coverage=doris_cov,
            doris_alpha_ndcg=doris_ndcg,
            doris_out_of_pool_ignored=out_of_pool_ignored,
        ),
        tool_names,
    )


def _parse_recommended_ids(text: str) -> List[str]:
    if not text:
        return []
    matches = re.findall(r"\{[^{}]*\"recommended_ids\"[^{}]*\}", text, re.DOTALL)
    for candidate in reversed(matches):
        try:
            data = json.loads(candidate)
            ids = data.get("recommended_ids")
            if isinstance(ids, list):
                return list(dict.fromkeys(str(x).strip() for x in ids if str(x).strip()))
        except Exception:
            continue
    arr_matches = re.findall(r"\"recommended_ids\"\s*:\s*\[([^\]]*)\]", text, re.DOTALL)
    if arr_matches:
        found = re.findall(r"(?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+", arr_matches[-1])
        return list(dict.fromkeys(found))
    bracketed = extract_paper_ids_from_text(text)
    if bracketed:
        return bracketed
    bare = re.findall(r"(?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+", text)
    return list(dict.fromkeys(bare))


# --- Isolated Real Host CLI Drivers (`--driver codex` & `--driver claude`) ---

HostCLIDriver = Literal["codex", "claude"]
EvalDriver = Literal["scripted", "llm", "codex", "claude"]


def _strip_yaml_frontmatter(markdown_text: str) -> str:
    txt = markdown_text.lstrip()
    if txt.startswith("---"):
        parts = txt.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return markdown_text.strip()


def load_arm_skill_instructions(arm: ArmName) -> str:
    """
    Load controlled per-arm `SKILL.md` instructions.
    `ours_no_sec_weight` and `ours_full` load the EXACT same `skills/citelode/SKILL.md`
    file byte-for-byte; the legacy no-section arm disables paths and section diversity.
    """
    skills_dir = PROJECT_ROOT / "skills"
    if arm == "b0":
        skill_path = skills_dir / "citelode-b0" / "SKILL.md"
    elif arm == "b1":
        skill_path = skills_dir / "citelode-b1" / "SKILL.md"
    else:
        skill_path = skills_dir / "citelode" / "SKILL.md"

    skill_body = (
        _strip_yaml_frontmatter(skill_path.read_text(encoding="utf-8"))
        if skill_path.exists()
        else AGENT_SYSTEM_PROMPT
    )
    output_contract = (
        "\n\n## Evaluation Isolation & Final Output Contract\n"
        "- Operate strictly through the mounted MCP tools (`citelode`); do NOT read local "
        "files, execute shell commands, or query external web search.\n"
        "- After completing evidence verification, conclude your final message with a valid "
        'JSON object of the exact form:\n  `{"recommended_ids": ["oa:...", "..."], '
        '"notes": "brief evidence summary"}`'
    )
    return f"{skill_body}{output_contract}"


def resolve_host_cli_binary(
    driver: HostCLIDriver,
    environ: Optional[Mapping[str, str]] = None,
) -> str:
    """Locate `codex` or `claude` executable across `CITELODE_*_BIN`, `PATH`, and user dirs."""
    env_map = os.environ if environ is None else environ
    override_var = "CITELODE_CODEX_BIN" if driver == "codex" else "CITELODE_CLAUDE_BIN"
    explicit = env_map.get(override_var, "").strip()
    if explicit:
        if Path(explicit).is_file() and os.access(explicit, os.X_OK):
            return explicit
        found_explicit = shutil.which(explicit)
        if found_explicit:
            return found_explicit
        raise RuntimeError(f"{override_var}={explicit!r} is not an executable binary.")

    home = Path.home()
    extra_dirs = [
        str(home / ".local" / "bin"),
        str(home / ".bun" / "bin"),
        str(home / ".cargo" / "bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/Applications/Codex.app/Contents/Resources",
    ]
    search_path = os.pathsep.join([env_map.get("PATH", os.environ.get("PATH", "")), *extra_dirs])
    resolved = shutil.which(driver, path=search_path)
    if resolved:
        return resolved
    raise RuntimeError(
        f"Host CLI {driver!r} was not found on PATH or standard user binary directories. "
        f"Install `{driver}` or set `{override_var}=/path/to/{driver}`."
    )


def _select_mcp_python_executable(environ: Optional[Mapping[str, str]] = None) -> str:
    env_map = os.environ if environ is None else environ
    explicit_py = env_map.get("CITELODE_MCP_PYTHON", "").strip()
    if explicit_py:
        return explicit_py
    venv_py = PROJECT_ROOT / ".venv" / "bin" / "python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        return str(venv_py)
    return sys.executable


def _build_isolated_mcp_server_spec(
    arm: ArmName,
    task: AgenticTaskSpec,
    settings: RuntimeSettings,
    log_dir: Path,
    session_id: str,
    environ: Optional[Mapping[str, str]] = None,
) -> Tuple[str, List[str], Dict[str, str], Tuple[str, ...]]:
    """
    Build stdio MCP server launch tuple `(command, args, env, registered_tool_names)`
    for a single isolated `(arm, task)` session.
    """
    env_map = os.environ if environ is None else environ
    py_exe = _select_mcp_python_executable(env_map)

    # Validate exact registered tool names via shared group contract before launching subprocess
    probe_backend, probe_bname = _instantiate_task_backend(settings, task)
    try:
        _probe_svc, tool_names = _build_arm_service(
            arm, probe_backend, probe_bname, log_dir, f"_probe_{session_id}"
        )
        probe_trace = log_dir / f"trace__probe_{session_id}.jsonl"
        if probe_trace.exists():
            probe_trace.unlink()
    finally:
        if callable(getattr(probe_backend, "close", None)):
            probe_backend.close()  # type: ignore[attr-defined]

    if arm in ("b0", "b1"):
        args = [
            "-m",
            "src.servers.baseline_mcp",
            "--config",
            str(settings.config_path),
            "--mode",
            arm,
            "--backend",
            settings.backend.mode,
            "--log-dir",
            str(log_dir),
            "--session-id",
            session_id,
        ]
    else:
        args = [
            "-m",
            "src.servers.ours_mcp",
            "--config",
            str(settings.config_path),
            "--group",
            arm,
            "--backend",
            settings.backend.mode,
            "--log-dir",
            str(log_dir),
            "--session-id",
            session_id,
        ]

    if settings.backend.mode == "snapshot":
        args.extend(["--snapshot-dir", str(settings.backend.snapshot_dir)])
        target_id = task.target_paper_id or settings.backend.target_paper_id
        cutoff = task.cutoff_date or settings.backend.cutoff_date
        if target_id:
            args.extend(["--target-paper-id", target_id])
        if cutoff:
            args.extend(["--cutoff-date", cutoff])

    is_doris = settings.backend.mode in ("doris", "doris-mae") or task.dataset in (
        "doris",
        "doris-mae",
    )
    if is_doris and (task.query_id or task.task_id):
        args.extend(["--query-id", str(task.query_id or task.task_id)])

    srv_env: Dict[str, str] = {"PYTHONPATH": str(PROJECT_ROOT)}
    for key in (
        "CITELODE_DATA_DIR",
        "CITELODE_SQLITE_PATH",
        "CITELODE_OPENALEX_MAILTO",
        "CITELODE_FIXTURE_CITING_CAP",
    ):
        val = env_map.get(key, "").strip()
        if val:
            srv_env[key] = val

    return py_exe, args, srv_env, tool_names


def _toml_inline_str(val: str) -> str:
    escaped = val.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _build_codex_mcp_override(command: str, args: Sequence[str], env: Mapping[str, str]) -> str:
    """Format `-c mcp_servers={citelode={...}}` overriding all user MCP servers for isolation."""
    args_literal = "[" + ", ".join(_toml_inline_str(a) for a in args) + "]"
    env_pairs = ", ".join(f"{k}={_toml_inline_str(v)}" for k, v in sorted(env.items()))
    return (
        "mcp_servers={citelode={"
        f"command={_toml_inline_str(command)}, "
        f"args={args_literal}, "
        f"env={{{env_pairs}}}, "
        "startup_timeout_sec=20, tool_timeout_sec=120}}"
    )


def _opt_nonneg_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int) and val >= 0:
        return val
    return None


def _parse_claude_cli_output(stdout: str) -> Dict[str, Any]:
    """
    Parse `claude -p --output-format json` stdout (tolerating diagnostic prefix lines).
    Anthropic usage reports `input_tokens` (uncached), `cache_creation_input_tokens`, and
    `cache_read_input_tokens` separately, so total prompt tokens = sum of those three components.
    """
    result_obj: Optional[Dict[str, Any]] = None
    for raw_line in reversed((stdout or "").splitlines()):
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (obj.get("type") == "result" or "usage" in obj or "result" in obj):
            result_obj = obj
            if obj.get("type") == "result":
                break

    if result_obj is None:
        raise ValueError("Claude CLI did not emit a valid JSON result object.")

    usage = result_obj.get("usage")
    prompt_tok: Optional[int] = None
    comp_tok: Optional[int] = None
    total_tok: Optional[int] = None
    cached_tok: Optional[int] = None
    reasoning_tok: Optional[int] = None

    if isinstance(usage, Mapping):
        uncached_in = _opt_nonneg_int(usage.get("input_tokens"))
        cache_create = _opt_nonneg_int(usage.get("cache_creation_input_tokens"))
        cache_read = _opt_nonneg_int(usage.get("cache_read_input_tokens"))
        comp_tok = _opt_nonneg_int(usage.get("output_tokens"))
        if any(x is not None for x in (uncached_in, cache_create, cache_read)):
            prompt_tok = (uncached_in or 0) + (cache_create or 0) + (cache_read or 0)
        cached_tok = cache_read
        out_details = usage.get("output_tokens_details")
        if isinstance(out_details, Mapping):
            reasoning_tok = _opt_nonneg_int(out_details.get("thinking_tokens"))
        if prompt_tok is not None and comp_tok is not None:
            total_tok = prompt_tok + comp_tok

    num_turns = _opt_nonneg_int(result_obj.get("num_turns")) or 1
    is_err = bool(result_obj.get("is_error"))
    final_text = str(result_obj.get("result") or "")
    model_usage = result_obj.get("modelUsage") or {}
    model_ids = sorted(model_usage) if isinstance(model_usage, dict) else []
    returned_model = result_obj.get("model")
    model_id = returned_model if isinstance(returned_model, str) else (model_ids[0] if len(model_ids) == 1 else None)
    if model_id and model_id not in model_ids:
        model_ids.append(model_id)
    return {
        "model_id": model_id,
        "model_ids": model_ids,
        "final_text": final_text,
        "num_turns": num_turns,
        "is_error": is_err,
        "error_message": final_text if is_err else None,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "total_tokens": total_tok,
        "cached_tokens": cached_tok,
        "reasoning_tokens": reasoning_tok,
    }


def _parse_codex_cli_output(stdout: str) -> Dict[str, Any]:
    """
    Parse `codex exec --json` JSONL event stream.
    In OpenAI / Codex `turn.completed` usage, `cached_input_tokens` is ALREADY a subset of
    `input_tokens`, so `prompt_tokens = sum(input_tokens)` without double-adding cached tokens.
    """
    prompt_sum = 0
    comp_sum = 0
    cached_sum = 0
    reasoning_sum = 0
    saw_usage = False
    saw_cached = False
    saw_reasoning = False
    turns_completed = 0
    last_text = ""
    errors: List[str] = []

    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        ev_type = str(ev.get("type") or "")
        if ev_type in ("error", "turn.failed"):
            err_msg = ev.get("message") or (ev.get("error") or {}).get("message") or str(ev)
            errors.append(str(err_msg))

        item = ev.get("item")
        if isinstance(item, Mapping):
            itype = str(item.get("type") or "")
            if itype in ("agent_message", "message", "assistant_message"):
                if isinstance(item.get("text"), str) and item["text"].strip():
                    last_text = item["text"]
                elif isinstance(item.get("content"), list):
                    chunks = [
                        str(c.get("text") or "")
                        for c in item["content"]
                        if isinstance(c, Mapping) and c.get("text")
                    ]
                    if chunks:
                        last_text = "\n".join(chunks)

        if isinstance(ev.get("result"), str) and ev["result"].strip():
            last_text = ev["result"]

        usage = ev.get("usage")
        if isinstance(usage, Mapping) and (ev_type in ("turn.completed", "result", "")):
            in_t = _opt_nonneg_int(usage.get("input_tokens") or usage.get("prompt_tokens"))
            out_t = _opt_nonneg_int(usage.get("output_tokens") or usage.get("completion_tokens"))
            c_in = _opt_nonneg_int(usage.get("cached_input_tokens") or usage.get("cached_tokens"))
            r_out = _opt_nonneg_int(
                usage.get("reasoning_output_tokens")
                or (usage.get("output_tokens_details") or {}).get("reasoning_tokens")
                if isinstance(usage.get("output_tokens_details"), Mapping)
                else usage.get("reasoning_output_tokens")
            )
            if in_t is not None and out_t is not None:
                saw_usage = True
                turns_completed += 1
                prompt_sum += in_t
                comp_sum += out_t
                if c_in is not None:
                    saw_cached = True
                    cached_sum += c_in
                if r_out is not None:
                    saw_reasoning = True
                    reasoning_sum += r_out

    if not saw_usage and not last_text and not errors:
        raise ValueError("Codex CLI did not emit recognizable JSONL events.")

    return {
        "final_text": last_text,
        "num_turns": max(1, turns_completed),
        "is_error": bool(errors) and not last_text,
        "error_message": "; ".join(errors) if errors else None,
        "prompt_tokens": prompt_sum if saw_usage else None,
        "completion_tokens": comp_sum if saw_usage else None,
        "total_tokens": (prompt_sum + comp_sum) if saw_usage else None,
        "cached_tokens": cached_sum if saw_cached else None,
        "reasoning_tokens": reasoning_sum if saw_reasoning else None,
    }


def _invoke_host_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_sec: float,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=str(cwd),
        env=dict(env),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


def run_host_cli_arm_task(
    driver: HostCLIDriver,
    arm: ArmName,
    task: AgenticTaskSpec,
    settings: RuntimeSettings,
    log_dir: Path,
    *,
    model: Optional[str],
    max_turns: int,
    audit_rows: List[Dict[str, Any]],
    environ: Optional[Mapping[str, str]] = None,
    timeout_sec: float = 300.0,
    neutral_system_prompt: bool = False,
    skip_posthoc_audit: bool = True,
    repeat_index: int = 0,
) -> Tuple[TaskRunRecord, Tuple[str, ...]]:
    """
    Execute a genuine isolated `codex` or `claude` CLI session in a fresh empty temporary
    directory with ONLY the target arm's MCP server mounted and built-in repo/web tools disabled.
    """
    env_map = dict(os.environ if environ is None else environ)
    cli_bin = resolve_host_cli_binary(driver, env_map)

    sess_id = f"{driver}_{arm}_{task.task_id}" + (f"_r{repeat_index}" if repeat_index else "")
    trace_file = log_dir / f"trace_{sess_id}.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    payload_method = detect_payload_token_count_method()
    arm_instructions = (NEUTRAL_SYSTEM_PROMPT if neutral_system_prompt
                        else load_arm_skill_instructions(arm))
    mcp_cmd, mcp_args, mcp_env, tool_names = _build_isolated_mcp_server_spec(
        arm, task, settings, log_dir, sess_id, env_map
    )

    t0 = time.perf_counter()
    err_reason: Optional[str] = None
    parsed_cli: Dict[str, Any] = {}

    with (
        tempfile.TemporaryDirectory(prefix=f"citelode_{driver}_empty_") as empty_cwd_str,
        tempfile.TemporaryDirectory(prefix=f"citelode_{driver}_cfg_") as cfg_dir_str,
    ):
        empty_cwd = Path(empty_cwd_str)
        cfg_dir = Path(cfg_dir_str)

        # Strip CLAUDECODE nesting markers if launched from an outer terminal session
        child_env = {k: v for k, v in env_map.items() if k != "CLAUDECODE"}

        if driver == "claude":
            mcp_cfg_path = cfg_dir / "mcp_config.json"
            mcp_cfg_path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "citelode": {
                                "type": "stdio",
                                "command": mcp_cmd,
                                "args": mcp_args,
                                "env": mcp_env,
                            }
                        }
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            allowed_mcp_tools = ",".join(f"mcp__citelode__{t}" for t in tool_names)
            cli_argv: List[str] = [
                cli_bin,
                "-p",
                "--output-format",
                "json",
                "--no-session-persistence",
                "--strict-mcp-config",
                "--mcp-config",
                str(mcp_cfg_path),
                "--tools",
                "",
                "--allowedTools",
                allowed_mcp_tools,
                "--system-prompt",
                arm_instructions,
                "--max-turns",
                str(max(1, max_turns)),
            ]
            if model:
                cli_argv.extend(["--model", model])
            cli_argv.append(task.prompt)
        else:
            codex_prompt = f"{arm_instructions}\n\n---\n\n## Research Task\n{task.prompt}"
            cli_argv = [
                cli_bin,
                "exec",
                "--json",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "-C",
                str(empty_cwd),
                "-c",
                _build_codex_mcp_override(mcp_cmd, mcp_args, mcp_env),
                "-c",
                'web_search="disabled"',
            ]
            if model:
                cli_argv.extend(["-m", model])
            cli_argv.append(codex_prompt)

        try:
            proc = _invoke_host_subprocess(
                cli_argv,
                cwd=empty_cwd,
                env=child_env,
                timeout_sec=timeout_sec,
            )
            if driver == "claude":
                parsed_cli = _parse_claude_cli_output(proc.stdout)
            else:
                parsed_cli = _parse_codex_cli_output(proc.stdout)

            if proc.returncode != 0 and not parsed_cli.get("final_text"):
                stderr_tail = (proc.stderr or "").strip()[-400:]
                err_reason = (
                    parsed_cli.get("error_message")
                    or f"{driver} exited with code {proc.returncode}: {stderr_tail}"
                )
            elif parsed_cli.get("is_error"):
                err_reason = str(parsed_cli.get("error_message") or f"{driver} reported error")
        except Exception as exc:
            err_reason = f"{driver} host invocation failed: {exc}"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    events = read_trace_events(trace_file)
    exp_tok = sum(int(e.get("payload_tokens", 0)) for e in events if e.get("phase") == "exploration")
    ver_tok = sum(
        int(e.get("payload_tokens", 0)) for e in events if e.get("phase") == "verification"
    )
    truncated_any = any(bool(e.get("truncated")) for e in events)

    verified_papers_seen: List[str] = []
    for ev in events:
        tname = ev.get("tool_name")
        inp = ev.get("inputs") or {}
        if tname in ("locate_evidence", "plain_bm25"):
            verified_papers_seen.extend(str(x) for x in (inp.get("paper_ids") or []))
        elif tname == "raw_fulltext" and inp.get("paper_id"):
            verified_papers_seen.append(str(inp["paper_id"]))

    final_text = str(parsed_cli.get("final_text") or "")
    recommended = _parse_recommended_ids(final_text)
    run_dir = log_dir / "host_runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_artifact = run_dir / f"{sess_id}.json"
    run_artifact.write_text(json.dumps({
        "model_id": parsed_cli.get("model_id"), "model_ids": parsed_cli.get("model_ids", []),
        "requested_model": model, "final_text": final_text, "tool_events": events,
        "skip_posthoc_audit": skip_posthoc_audit, "repeat_index": repeat_index,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    eval_backend, b_name = _instantiate_task_backend(settings, task)
    try:
        eff_conditions = task.conditions or [task.prompt[:120]]
        if verified_papers_seen and not skip_posthoc_audit:
            enable_w = arm == "ours_full"
            _collect_audit_rows(
                audit_rows,
                task,
                arm,
                sess_id,
                eval_backend,
                list(dict.fromkeys(verified_papers_seen)),
                enable_section_weights=enable_w,
                structure_aware=enable_w,
                conditions_override=eff_conditions,
            )
        verified_ids, unavail_ids, scope_counts, _p_errors = _inspect_candidate_text_scopes(
            eval_backend, verified_papers_seen
        )
        (
            gold_recall,
            hit_traps,
            doris_cov,
            doris_ndcg,
            out_of_pool_ignored,
        ) = _evaluate_task_quality_metrics(eval_backend, task, recommended)
    finally:
        if callable(getattr(eval_backend, "close", None)):
            eval_backend.close()  # type: ignore[attr-defined]

    api_prompt = parsed_cli.get("prompt_tokens")
    api_comp = parsed_cli.get("completion_tokens")
    api_total = parsed_cli.get("total_tokens")
    api_cached = parsed_cli.get("cached_tokens")
    api_reasoning = parsed_cli.get("reasoning_tokens")
    turns = int(parsed_cli.get("num_turns") or max(1, len(events)))

    if api_total is not None and api_total > 0:
        conv_method = "provider_api_usage"
        prim_method = "provider_api_usage"
        cum_conv_tokens = int(api_total)
        local_est_conv: Optional[int] = None
        api_turns_cov = turns
    else:
        conv_method = f"local_fallback_estimate:{payload_method}"
        prim_method = payload_method
        cum_conv_tokens = exp_tok + ver_tok + count_tokens(final_text)
        local_est_conv = cum_conv_tokens
        api_turns_cov = 0

    if not events and err_reason is None:
        err_reason = f"{driver} completed without invoking any mounted MCP tool."
    elif not recommended and err_reason is None:
        err_reason = f"{driver} output contained no recommended paper IDs."

    return (
        TaskRunRecord(
            model_id=parsed_cli.get("model_id"),
            model_ids=parsed_cli.get("model_ids", []),
            final_text=final_text, run_artifact_path=str(run_artifact), repeat_index=repeat_index,
            task_id=task.task_id,
            arm=arm,
            driver=driver,
            backend_name=b_name,
            completed=err_reason is None and len(events) > 0 and len(recommended) > 0,
            turns=turns,
            elapsed_ms=elapsed_ms,
            payload_tokens_total=exp_tok + ver_tok,
            payload_tokens_exploration=exp_tok,
            payload_tokens_verification=ver_tok,
            cumulative_conversation_tokens=cum_conv_tokens,
            recommended_ids=recommended,
            gold_recall=gold_recall,
            hit_trap_ids=hit_traps,
            truncated_any=truncated_any,
            trace_path=str(trace_file),
            error_or_failure_reason=err_reason,
            verified_paper_count=len(verified_ids),
            unavailable_paper_ids=unavail_ids,
            text_scope_counts=scope_counts,
            token_count_method=prim_method,
            payload_token_count_method=payload_method,
            conversation_token_count_method=conv_method,
            api_prompt_tokens=api_prompt,
            api_completion_tokens=api_comp,
            api_total_tokens=api_total,
            api_cached_tokens=api_cached,
            api_reasoning_tokens=api_reasoning,
            api_usage_turns_covered=api_turns_cov,
            local_estimated_conversation_tokens=local_est_conv,
            doris_aspect_coverage=doris_cov,
            doris_alpha_ndcg=doris_ndcg,
            doris_out_of_pool_ignored=out_of_pool_ignored,
        ),
        tool_names,
    )


# --- Human Attribution Audit & 30-Item Blind-Review Sampling Pipeline ---


AUDIT_FIELDNAMES: Tuple[str, ...] = (
    "run_id",
    "task_id",
    "arm",
    "paper_id",
    "paper_title",
    "paper_url",
    "condition",
    "source_scope",
    "snippet_rank",
    "section_title",
    "section_role",
    "score",
    "caution_note",
    "system_attribution",
    "system_verdict",
    "snippet_text",
    "unavailable_reason",
    "claim_supported",
    "self_vs_prior_work_attribution",
    "undetermined",
    "human_condition_supported",
    "human_related_work_misattribution",
    "reviewer_1",
    "reviewer_2",
    "disagreement_resolution",
)

BLIND_REVIEW_FIELDNAMES: Tuple[str, ...] = (
    "review_id",
    "task_id",
    "paper_id",
    "paper_title",
    "paper_url",
    "condition",
    "source_scope",
    "section_title",
    "section_role",
    "caution_note",
    "snippet_text",
    "unavailable_reason",
    "claim_supported",
    "self_vs_prior_work_attribution",
    "undetermined",
    "reviewer_1",
    "reviewer_2",
    "disagreement_resolution",
)


def _collect_audit_rows(
    audit_rows: List[Dict[str, Any]],
    task: AgenticTaskSpec,
    arm: str,
    run_id: str,
    backend: CorpusBackend,
    paper_ids: Sequence[str],
    enable_section_weights: bool,
    *,
    structure_aware: bool = False,
    conditions_override: Optional[Sequence[str]] = None,
) -> None:
    """
    Export all `MATCH_FOUND` snippets AND any `unavailable_papers` records for two-person
    human attribution audit, preserving `claim_supported`, `self_vs_prior_work_attribution`,
    `undetermined`, and `unavailable_reason`.
    """
    eff_conds = list(conditions_override if conditions_override is not None else task.conditions)
    if not paper_ids or not eff_conds:
        return
    try:
        ev = locate_evidence(
            backend,
            paper_ids=paper_ids,
            conditions=eff_conds,
            enable_section_weights=enable_section_weights,
            structure_aware=structure_aware,
        )
    except Exception as exc:
        for pid in paper_ids:
            audit_rows.append(
                {
                    "run_id": run_id,
                    "task_id": task.task_id,
                    "arm": arm,
                    "paper_id": pid,
                    "paper_title": pid,
                    "paper_url": "",
                    "condition": "; ".join(eff_conds),
                    "source_scope": "unavailable",
                    "snippet_rank": 0,
                    "section_title": "",
                    "section_role": "unavailable",
                    "score": 0.0,
                    "caution_note": "",
                    "snippet_text": "",
                    "unavailable_reason": f"backend_error: {exc}",
                    "claim_supported": "undetermined",
                    "self_vs_prior_work_attribution": "undetermined",
                    "undetermined": "true",
                    "human_condition_supported": "",
                    "human_related_work_misattribution": "",
                    "reviewer_1": "",
                    "reviewer_2": "",
                    "disagreement_resolution": "",
                }
            )
        return

    for res in ev.results:
        if res.status != EvidenceStatus.MATCH_FOUND:
            continue
        for snip_idx, snip in enumerate(res.snippets, start=1):
            audit_rows.append(
                {
                    "run_id": run_id,
                    "task_id": task.task_id,
                    "arm": arm,
                    "paper_id": res.paper_id,
                    "paper_title": res.paper_title,
                    "paper_url": res.paper_url,
                    "condition": res.condition,
                    "source_scope": res.source_scope.value,
                    "snippet_rank": snip_idx,
                    "section_title": snip.section_title,
                    "section_role": snip.section_role.value,
                    "score": snip.score,
                    "caution_note": snip.caution_note,
                    "system_attribution": getattr(snip, "attribution", ""),
                    "system_verdict": getattr(res, "verdict", ""),
                    "snippet_text": snip.text,
                    "unavailable_reason": "",
                    "claim_supported": "",
                    "self_vs_prior_work_attribution": "",
                    "undetermined": "",
                    "human_condition_supported": "",
                    "human_related_work_misattribution": "",
                    "reviewer_1": "",
                    "reviewer_2": "",
                    "disagreement_resolution": "",
                }
            )

    for unavail in ev.unavailable_papers:
        audit_rows.append(
            {
                "run_id": run_id,
                "task_id": task.task_id,
                "arm": arm,
                "paper_id": unavail.paper_id,
                "paper_title": unavail.paper_title,
                "paper_url": unavail.paper_url,
                "condition": "; ".join(eff_conds),
                "source_scope": "unavailable",
                "snippet_rank": 0,
                "section_title": "",
                "section_role": "unavailable",
                "score": 0.0,
                "caution_note": "",
                "snippet_text": "",
                "unavailable_reason": unavail.reason,
                "claim_supported": "undetermined",
                "self_vs_prior_work_attribution": "undetermined",
                "undetermined": "true",
                "human_condition_supported": "",
                "human_related_work_misattribution": "",
                "reviewer_1": "",
                "reviewer_2": "",
                "disagreement_resolution": "",
            }
        )


def export_audit_files(
    audit_rows: Sequence[Dict[str, Any]], output_dir: Path
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "audit_snippets.jsonl"
    csv_path = output_dir / "audit_snippets.csv"

    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for row in audit_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(AUDIT_FIELDNAMES), extrasaction="ignore")
        writer.writeheader()
        for row in audit_rows:
            writer.writerow(row)

    return jsonl_path, csv_path


def export_blind_review_pack(
    audit_rows: Sequence[Dict[str, Any]],
    output_dir: Path,
    *,
    sample_size: int = 30,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Generate deterministic stratified 30-item blind-review sheets (`blind_review_30.jsonl` & `.csv`),
    separate arm unblinding key (`blind_review_key.json`), and pre-declared sampling denominator
    protocol (`audit_protocol.json`).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    target_k = max(1, int(sample_size))
    rng = random.Random(seed)

    indexed_rows = list(enumerate(audit_rows))
    total_pop = len(indexed_rows)
    unavailable_pop = sum(1 for _, r in indexed_rows if r.get("unavailable_reason"))
    searchable_pop = total_pop - unavailable_pop

    if total_pop <= target_k:
        selected = list(indexed_rows)
        sampling_method = "full_census"
    else:
        sampling_method = "stratified_seeded_blind_sample"
        buckets: Dict[Tuple[str, str], List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
        for idx, row in indexed_rows:
            buckets[(str(row.get("arm", "")), str(row.get("task_id", "")))].append((idx, row))

        # Prioritize edge cases (Related Work cautions, unavailable stubs, abstract_fallback) inside each stratum
        for key in sorted(buckets.keys()):
            group_items = list(buckets[key])
            rng.shuffle(group_items)
            group_items.sort(
                key=lambda pair: (
                    0
                    if (
                        pair[1].get("caution_note")
                        or pair[1].get("unavailable_reason")
                        or pair[1].get("source_scope") == "abstract_fallback"
                    )
                    else 1
                )
            )
            buckets[key] = group_items

        selected = []
        ordered_keys = sorted(buckets.keys())
        rng.shuffle(ordered_keys)
        round_idx = 0
        while len(selected) < target_k:
            added_in_round = False
            for key in ordered_keys:
                if round_idx < len(buckets[key]):
                    selected.append(buckets[key][round_idx])
                    added_in_round = True
                    if len(selected) >= target_k:
                        break
            if not added_in_round:
                break
            round_idx += 1

    # Shuffle selected items deterministically so arm order is completely masked for blind reviewers
    rng.shuffle(selected)

    blind_rows: List[Dict[str, Any]] = []
    unblind_key: List[Dict[str, Any]] = []
    arm_population_counts: Dict[str, int] = defaultdict(int)
    arm_sampled_counts: Dict[str, int] = defaultdict(int)

    for _, r in indexed_rows:
        arm_population_counts[str(r.get("arm", "unknown"))] += 1

    for rank_idx, (orig_idx, row) in enumerate(selected, start=1):
        rev_id = f"br_{rank_idx:03d}"
        arm_name = str(row.get("arm", "unknown"))
        arm_sampled_counts[arm_name] += 1
        blind_entry = {
            "review_id": rev_id,
            "task_id": row.get("task_id", ""),
            "paper_id": row.get("paper_id", ""),
            "paper_title": row.get("paper_title", ""),
            "paper_url": row.get("paper_url", ""),
            "condition": row.get("condition", ""),
            "source_scope": row.get("source_scope", ""),
            "section_title": row.get("section_title", ""),
            "section_role": row.get("section_role", ""),
            "caution_note": row.get("caution_note", ""),
            "snippet_text": row.get("snippet_text", ""),
            "unavailable_reason": row.get("unavailable_reason", ""),
            "claim_supported": row.get("claim_supported", ""),
            "self_vs_prior_work_attribution": row.get("self_vs_prior_work_attribution", ""),
            "undetermined": row.get("undetermined", ""),
            "reviewer_1": row.get("reviewer_1", ""),
            "reviewer_2": row.get("reviewer_2", ""),
            "disagreement_resolution": row.get("disagreement_resolution", ""),
        }
        blind_rows.append(blind_entry)
        unblind_key.append(
            {
                "review_id": rev_id,
                "original_audit_index": orig_idx,
                "arm": arm_name,
                "run_id": row.get("run_id", ""),
                "task_id": row.get("task_id", ""),
                "paper_id": row.get("paper_id", ""),
                "condition": row.get("condition", ""),
                "snippet_rank": row.get("snippet_rank", 0),
                "score": row.get("score", 0.0),
            }
        )

    blind_jsonl = output_dir / "blind_review_30.jsonl"
    blind_csv = output_dir / "blind_review_30.csv"
    key_json = output_dir / "blind_review_key.json"
    protocol_json = output_dir / "audit_protocol.json"

    with open(blind_jsonl, "w", encoding="utf-8") as fh:
        for brow in blind_rows:
            fh.write(json.dumps(brow, ensure_ascii=False) + "\n")

    with open(blind_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(BLIND_REVIEW_FIELDNAMES))
        writer.writeheader()
        for brow in blind_rows:
            writer.writerow(brow)

    with open(key_json, "w", encoding="utf-8") as fh:
        json.dump(unblind_key, fh, ensure_ascii=False, indent=2)

    protocol = {
        "sampling_method": sampling_method,
        "is_full_census": total_pop <= target_k,
        "target_sample_size": target_k,
        "sampled_count": len(blind_rows),
        "random_seed": seed,
        "population_denominator": {
            "total_audit_records": total_pop,
            "searchable_snippet_records": searchable_pop,
            "unavailable_paper_records": unavailable_pop,
            "by_arm": dict(sorted(arm_population_counts.items())),
        },
        "sampled_breakdown": {
            "by_arm": dict(sorted(arm_sampled_counts.items())),
            "unavailable_records_in_sample": sum(
                1 for b in blind_rows if b.get("unavailable_reason")
            ),
            "related_work_caution_records_in_sample": sum(
                1 for b in blind_rows if b.get("section_role") == "related_work"
            ),
        },
        "label_guide": {
            "claim_supported": ["yes", "no", "undetermined"],
            "self_vs_prior_work_attribution": [
                "self_contribution",
                "prior_related_work",
                "both",
                "undetermined",
            ],
            "undetermined": ["true", "false"],
        },
        "files": {
            "blind_review_jsonl": str(blind_jsonl),
            "blind_review_csv": str(blind_csv),
            "blind_review_key_json": str(key_json),
        },
    }
    with open(protocol_json, "w", encoding="utf-8") as fh:
        json.dump(protocol, fh, ensure_ascii=False, indent=2)

    return {
        "blind_review_jsonl_path": str(blind_jsonl),
        "blind_review_csv_path": str(blind_csv),
        "blind_review_key_path": str(key_json),
        "audit_protocol_path": str(protocol_json),
        "sampled_count": len(blind_rows),
        "sampling_method": sampling_method,
    }


def compute_human_audit_metrics(reviewed_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """
    Compute Condition Support Accuracy (both decidable-only and conservative all-reviewed
    denominators) and Prior-Work Misattribution Rate per `docs/evaluation.md` §6.
    """
    total = len(reviewed_rows)
    supported = 0
    unsupported = 0
    undetermined_cnt = 0
    attributed_instances = 0
    prior_work_misattributed = 0

    for r in reviewed_rows:
        sup = str(r.get("claim_supported") or r.get("human_condition_supported") or "").strip().lower()
        attr = str(r.get("self_vs_prior_work_attribution") or "").strip().lower()
        mis = str(r.get("human_related_work_misattribution") or "").strip().lower()
        undet_flag = str(r.get("undetermined") or "").strip().lower() == "true"

        if undet_flag or sup in ("undetermined", "unknown", ""):
            undetermined_cnt += 1
        elif sup in ("yes", "true", "1", "supported"):
            supported += 1
        else:
            unsupported += 1

        if attr in ("self_contribution", "prior_related_work", "both") or mis in ("yes", "no", "true", "false"):
            attributed_instances += 1
            if attr == "prior_related_work" or mis in ("yes", "true", "1"):
                prior_work_misattributed += 1

    decidable = supported + unsupported
    return {
        "total_reviewed": total,
        "decidable_count": decidable,
        "undetermined_count": undetermined_cnt,
        "condition_support_accuracy_decidable": (
            round(supported / decidable, 4) if decidable > 0 else None
        ),
        "condition_support_accuracy_conservative": (
            round(supported / total, 4) if total > 0 else None
        ),
        "attributed_instance_denominator": attributed_instances,
        "prior_work_misattribution_count": prior_work_misattributed,
        "prior_work_misattribution_rate": (
            round(prior_work_misattributed / attributed_instances, 4)
            if attributed_instances > 0
            else None
        ),
    }


# --- Presentation Comparison Table Exporter (Markdown & CSV) ---


COMPARISON_CSV_FIELDS: Tuple[str, ...] = (
    "arm",
    "model_id",
    "tools",
    "tasks",
    "completion_rate",
    "avg_gold_recall",
    "avg_doris_aspect_coverage",
    "avg_doris_alpha_ndcg",
    "trap_avoidance_rate",
    "trap_hit_count",
    "truncation_rate",
    "avg_verified_paper_count",
    "avg_unavailable_paper_count",
    "avg_turns",
    "avg_elapsed_ms",
    "avg_payload_tokens_exploration",
    "avg_payload_tokens_verification",
    "avg_payload_tokens_total",
    "payload_token_count_method",
    "avg_cumulative_conversation_tokens",
    "avg_api_prompt_tokens",
    "avg_api_completion_tokens",
    "avg_api_cached_tokens",
    "conversation_token_count_method",
)


def export_comparison_tables(
    arm_summaries: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
    *,
    backend_mode: str,
    driver: str,
) -> Tuple[Path, Path]:
    """Export Dec-1 presentation-ready Markdown & CSV comparison tables across evaluated arms."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "comparison_summary.csv"
    md_path = output_dir / "comparison_summary.md"

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(COMPARISON_CSV_FIELDS))
        writer.writeheader()
        for arm_name, stats in arm_summaries.items():
            row = {"arm": arm_name}
            for col in COMPARISON_CSV_FIELDS[1:]:
                val = stats.get(col)
                if isinstance(val, (list, tuple)):
                    row[col] = "+".join(str(x) for x in val)
                else:
                    row[col] = "" if val is None else val
            writer.writerow(row)

    def _fmt_pct(val: Any) -> str:
        return f"{float(val) * 100:.1f}%" if isinstance(val, (int, float)) else "—"

    def _fmt_num(val: Any, digits: int = 1) -> str:
        return f"{float(val):.{digits}f}" if isinstance(val, (int, float)) else "—"

    md_lines: List[str] = [
        f"# CiteLode Controlled Arm Comparison (`backend={backend_mode}`, `driver={driver}`)",
        "",
        "| Arm | Returned model | Completion | Gold Recall | Aspect Cov@K | α-nDCG@K | Trap Avoidance | Truncation | Payload Tok (Exp+Ver) | Conv Tok | Latency (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    payload_methods: Set[str] = set()
    conv_methods: Set[str] = set()
    for arm_name, s in arm_summaries.items():
        if s.get("payload_token_count_method"):
            payload_methods.add(str(s["payload_token_count_method"]))
        if s.get("conversation_token_count_method"):
            conv_methods.add(str(s["conversation_token_count_method"]))
        p_tot = _fmt_num(s.get("avg_payload_tokens_total"), 1)
        p_exp = _fmt_num(s.get("avg_payload_tokens_exploration"), 0)
        p_ver = _fmt_num(s.get("avg_payload_tokens_verification"), 0)
        conv_str = _fmt_num(s.get("avg_cumulative_conversation_tokens"), 1)
        if s.get("avg_api_prompt_tokens") is not None:
            conv_str += (
                f" (in:{_fmt_num(s.get('avg_api_prompt_tokens'), 0)}"
                f"/out:{_fmt_num(s.get('avg_api_completion_tokens'), 0)})"
            )
        md_lines.append(
            f"| `{arm_name}` | {s.get('model_id') or '+'.join(s.get('model_ids') or []) or 'unknown'} | {_fmt_pct(s.get('completion_rate'))} | "
            f"{_fmt_pct(s.get('avg_gold_recall'))} | "
            f"{_fmt_pct(s.get('avg_doris_aspect_coverage'))} | "
            f"{_fmt_num(s.get('avg_doris_alpha_ndcg'), 3)} | "
            f"{_fmt_pct(s.get('trap_avoidance_rate'))} (hits={s.get('trap_hit_count', 0)}) | "
            f"{_fmt_pct(s.get('truncation_rate'))} | "
            f"{p_tot} ({p_exp}+{p_ver}) | {conv_str} | {_fmt_num(s.get('avg_elapsed_ms'), 1)} |"
        )

    md_lines.extend(
        [
            "",
            "## Token Accounting & Evaluation Scope Notes",
            f"- **Tool Payload Token Method**: `{', '.join(sorted(payload_methods)) or 'unknown'}` "
            "(local measurement over serialized MCP tool return strings; NOT provider billing).",
            f"- **Conversation Token Method**: `{', '.join(sorted(conv_methods)) or 'unknown'}` "
            "(only `provider_api_usage` represents genuine LLM API `prompt_tokens + completion_tokens`; "
            "local scripted estimates never masquerade as provider invoices).",
            "- **DORIS-MAE Candidate Pool Isolation**: `Aspect Cov@K` and `α-nDCG@K` are evaluated "
            "strictly within each query's official annotated candidate pool; unjudged out-of-pool "
            "papers are never penalized as negatives.",
        ]
    )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return md_path, csv_path


# --- Multi-Arm Orchestrator ---


def evaluate_four_arms(
    arms: Optional[Sequence[ArmName]] = None,
    backend_spec: Optional[str] = None,
    driver: EvalDriver = "scripted",
    tasks: Optional[Sequence[AgenticTaskSpec]] = None,
    log_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    model: Optional[str] = None,
    max_turns: int = 12,
    *,
    config_path: Optional[str | Path] = None,
    evaluation_config_path: Optional[str | Path] = None,
    environ: Optional[Mapping[str, str]] = None,
    blind_review_size: int = 30,
    seed: int = 42,
    neutral_system_prompt: bool = False,
    snapshot_dir: Optional[str | Path] = None,
    repeats: int = 1,
    skip_posthoc_audit: bool = True,
) -> Dict[str, Any]:
    """
    Run controlled multi-arm agentic evaluation using `src.config` and persist summary JSON,
    Markdown/CSV presentation tables, full audit sheets, and 30-item blind-review pack.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    env_map = dict(os.environ if environ is None else environ)
    if snapshot_dir is not None:
        env_map["CITELODE_SNAPSHOT_DIR"] = str(snapshot_dir)
    eval_cfg = load_evaluation(evaluation_config_path, environ=env_map)
    configured_group_names = tuple(g.name for g in eval_cfg.groups)
    selected_arms: List[ArmName] = (
        list(arms) if arms is not None else [g.name for g in eval_cfg.groups if g.name != "ours_no_sec_weight"]  # type: ignore[misc]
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
    payload_method = detect_payload_token_count_method()

    task_list = list(
        tasks
        if tasks is not None
        else (
            FIXTURE_CLOSED_LOOP_QUERIES
            if effective_mode == "fixture"
            else MILESTONE_1_LIVE_QUERIES
        )
    )
    task_map = {t.task_id: t for t in task_list}

    api_key = env_map.get("OPENAI_API_KEY", "")
    base_url = env_map.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    if driver == "llm" and not api_key:
        raise RuntimeError(
            "Driver 'llm' requires `OPENAI_API_KEY` environment variable "
            "(and optional `OPENAI_BASE_URL`)."
        )
    if driver in ("codex", "claude"):
        resolve_host_cli_binary(driver, env_map)

    eff_llm_model = model or "gpt-4o-mini"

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
        for repeat_index in range(repeats):
            for task in task_list:
                if driver == "scripted":
                    rec, t_names = run_scripted_arm_task(
                        arm, task, arm_settings, eff_log_dir, audit_rows,
                        neutral_system_prompt=neutral_system_prompt,
                        repeat_index=repeat_index,
                    )
                elif driver in ("codex", "claude"):
                    rec, t_names = run_host_cli_arm_task(
                        driver=driver,
                        arm=arm,
                        task=task,
                        settings=arm_settings,
                        log_dir=eff_log_dir,
                        model=model,
                        max_turns=max_turns,
                        audit_rows=audit_rows,
                        environ=env_map,
                        neutral_system_prompt=neutral_system_prompt,
                        skip_posthoc_audit=skip_posthoc_audit,
                        repeat_index=repeat_index,
                    )
                else:
                    rec, t_names = run_llm_arm_task(
                        arm=arm,
                        task=task,
                        settings=arm_settings,
                        log_dir=eff_log_dir,
                        model=eff_llm_model,
                        api_key=api_key,
                        base_url=base_url,
                        max_turns=max_turns,
                        audit_rows=audit_rows,
                        neutral_system_prompt=neutral_system_prompt,
                        repeat_index=repeat_index,
                    )
                arm_tools[arm] = list(t_names)
                rec.repeat_index = repeat_index
                all_runs.append(rec)
    arm_summaries: Dict[str, Any] = {}
    failure_cases: List[Dict[str, Any]] = []

    for arm in selected_arms:
        arm_recs = [r for r in all_runs if r.arm == arm]
        if not arm_recs:
            continue
        recalls = [r.gold_recall for r in arm_recs if r.gold_recall is not None]
        doris_covs = [
            r.doris_aspect_coverage for r in arm_recs if r.doris_aspect_coverage is not None
        ]
        doris_ndcgs = [r.doris_alpha_ndcg for r in arm_recs if r.doris_alpha_ndcg is not None]
        trap_bearing_recs = [r for r in arm_recs if task_map[r.task_id].trap_ids]
        trap_avoidance = (
            round(
                sum(1 for r in trap_bearing_recs if not r.hit_trap_ids) / len(trap_bearing_recs),
                4,
            )
            if trap_bearing_recs
            else None
        )
        api_prompts = [r.api_prompt_tokens for r in arm_recs if r.api_prompt_tokens is not None]
        api_comps = [
            r.api_completion_tokens for r in arm_recs if r.api_completion_tokens is not None
        ]
        api_tots = [r.api_total_tokens for r in arm_recs if r.api_total_tokens is not None]
        api_cached = [r.api_cached_tokens for r in arm_recs if r.api_cached_tokens is not None]
        conv_methods = sorted({r.conversation_token_count_method for r in arm_recs})
        prim_methods = sorted({r.token_count_method for r in arm_recs})

        arm_summaries[arm] = {
            "model_id": "+".join(sorted({r.model_id for r in arm_recs if r.model_id})) or None,
            "model_ids": sorted({mid for r in arm_recs for mid in r.model_ids}),
            "tools": arm_tools.get(arm, []),
            "tasks": len(arm_recs),
            "completion_rate": round(
                sum(1 for r in arm_recs if r.completed) / len(arm_recs), 4
            ),
            "avg_gold_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
            "avg_doris_aspect_coverage": (
                round(sum(doris_covs) / len(doris_covs), 4) if doris_covs else None
            ),
            "avg_doris_alpha_ndcg": (
                round(sum(doris_ndcgs) / len(doris_ndcgs), 4) if doris_ndcgs else None
            ),
            "trap_hit_count": sum(len(r.hit_trap_ids) for r in arm_recs),
            "trap_avoidance_rate": trap_avoidance,
            "truncation_rate": round(
                sum(1 for r in arm_recs if r.truncated_any) / len(arm_recs), 4
            ),
            "avg_verified_paper_count": round(
                sum(r.verified_paper_count for r in arm_recs) / len(arm_recs), 2
            ),
            "avg_unavailable_paper_count": round(
                sum(len(r.unavailable_paper_ids) for r in arm_recs) / len(arm_recs), 2
            ),
            "avg_turns": round(sum(r.turns for r in arm_recs) / len(arm_recs), 2),
            "avg_elapsed_ms": round(sum(r.elapsed_ms for r in arm_recs) / len(arm_recs), 2),
            "token_count_method": "+".join(prim_methods),
            "payload_token_count_method": payload_method,
            "conversation_token_count_method": "+".join(conv_methods),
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
            "avg_api_prompt_tokens": (
                round(sum(api_prompts) / len(api_prompts), 1)
                if len(api_prompts) == len(arm_recs)
                else None
            ),
            "avg_api_completion_tokens": (
                round(sum(api_comps) / len(api_comps), 1)
                if len(api_comps) == len(arm_recs)
                else None
            ),
            "avg_api_total_tokens": (
                round(sum(api_tots) / len(api_tots), 1)
                if len(api_tots) == len(arm_recs)
                else None
            ),
            "avg_api_cached_tokens": (
                round(sum(api_cached) / len(api_cached), 1) if api_cached else None
            ),
        }

    for r in all_runs:
        if not r.completed or r.hit_trap_ids or (r.gold_recall is not None and r.gold_recall < 1.0):
            failure_cases.append(asdict(r))

    audit_jsonl, audit_csv = export_audit_files(audit_rows, eff_out_dir)
    blind_pack = export_blind_review_pack(
        audit_rows,
        eff_out_dir,
        sample_size=blind_review_size,
        seed=seed,
    )
    comp_md, comp_csv = export_comparison_tables(
        arm_summaries,
        eff_out_dir,
        backend_mode=effective_mode,
        driver=driver,
    )

    all_exact_api = bool(
        driver in ("llm", "codex", "claude")
        and all_runs
        and all(r.conversation_token_count_method == "provider_api_usage" for r in all_runs)
    )
    report = {
        "neutral_system_prompt": neutral_system_prompt,
        "repeats": repeats,
        "host_skip_posthoc_audit": skip_posthoc_audit,
        "backend": effective_mode,
        "driver": driver,
        "runtime": base_settings.to_manifest(),
        "evaluation_config_path": str(eval_cfg.config_path),
        "token_accounting": {
            "payload_token_count_method": payload_method,
            "conversation_token_count_methods": sorted(
                {r.conversation_token_count_method for r in all_runs}
            ),
            "is_exact_provider_billing": all_exact_api,
        },
        "arms": arm_summaries,
        "runs": [asdict(r) for r in all_runs],
        "failure_cases": failure_cases,
        "audit_jsonl_path": str(audit_jsonl),
        "audit_csv_path": str(audit_csv),
        "blind_review_jsonl_path": blind_pack["blind_review_jsonl_path"],
        "blind_review_csv_path": blind_pack["blind_review_csv_path"],
        "blind_review_key_path": blind_pack["blind_review_key_path"],
        "audit_protocol_path": blind_pack["audit_protocol_path"],
        "comparison_markdown_path": str(comp_md),
        "comparison_csv_path": str(comp_csv),
    }

    summary_path = eff_out_dir / "agentic_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return report


# --- External Benchmark Loader (LitSearch / DORIS-MAE / Custom JSON & JSONL) ---


def _normalize_benchmark_record(obj: Mapping[str, Any], index: int) -> AgenticTaskSpec:
    """
    Normalize a raw JSON/JSONL benchmark item from LitSearch, DORIS-MAE, or custom suites
    into `AgenticTaskSpec`, preserving official DORIS candidate-pool isolation metadata.
    """
    raw_tid = obj.get("task_id") or obj.get("query_id") or obj.get("id") or f"q_{index:03d}"
    task_id = str(raw_tid).strip()

    prompt_val = (
        obj.get("prompt")
        or obj.get("query")
        or obj.get("question")
        or obj.get("query_text")
        or ""
    )
    prompt = str(prompt_val).strip()
    if not prompt:
        raise ValueError(f"Benchmark item {task_id!r} has no non-empty prompt/query field.")

    raw_aspects = obj.get("doc_to_aspects") or obj.get("aspect_annotations") or {}
    doc_to_aspects: Dict[str, List[str]] = {}
    if isinstance(raw_aspects, Mapping):
        for doc_id, asps in raw_aspects.items():
            if isinstance(asps, (list, tuple, set)):
                doc_to_aspects[str(doc_id).strip()] = [
                    str(a).strip() for a in asps if str(a).strip()
                ]

    cand_pool = [
        str(x).strip()
        for x in (obj.get("candidate_pool_ids") or obj.get("candidate_pool") or [])
        if str(x).strip()
    ]
    if doc_to_aspects and not cand_pool:
        cand_pool = list(doc_to_aspects.keys())

    req_aspects = [
        str(x).strip()
        for x in (obj.get("required_aspects") or obj.get("aspects") or [])
        if str(x).strip()
    ]
    if doc_to_aspects and not req_aspects:
        req_aspects = sorted({a for asps in doc_to_aspects.values() for a in asps})

    dataset = str(obj.get("dataset") or "").strip().lower()
    if not dataset:
        if doc_to_aspects or cand_pool:
            dataset = "doris-mae"
        elif "corpusids" in obj or "specificity" in obj or "quality" in obj:
            dataset = "litsearch"
        else:
            dataset = "custom"

    raw_golds = (
        obj.get("gold_ids")
        or obj.get("target_ids")
        or obj.get("relevant_ids")
        or obj.get("corpusids")
        or []
    )
    gold_ids: List[str] = []
    for g in raw_golds:
        gs = str(g).strip()
        if not gs:
            continue
        if dataset == "litsearch" and gs.isdigit():
            gold_ids.append(f"s2:{gs}")
        else:
            gold_ids.append(gs)

    trap_ids = [str(x).strip() for x in (obj.get("trap_ids") or []) if str(x).strip()]
    search_queries = [
        str(q).strip()
        for q in (obj.get("search_queries") or obj.get("subqueries") or [])
        if str(q).strip()
    ] or [prompt]
    conditions = [
        str(c).strip()
        for c in (
            obj.get("conditions")
            or obj.get("requirements")
            or obj.get("aspect_descriptions")
            or []
        )
        if str(c).strip()
    ]
    if not conditions:
        # Derive concise verification condition phrases when raw LitSearch only supplies `query`
        clauses = [
            seg.strip()
            for seg in re.split(r"[.;]|(?:\band\b)|(?:\bthat\b)|(?:\bwith\b)", prompt)
            if len(seg.strip()) >= 10
        ]
        conditions = clauses[:2] if clauses else [prompt[:120]]

    explicit_qid = obj.get("query_id")
    query_id = (
        str(explicit_qid).strip()
        if explicit_qid is not None and str(explicit_qid).strip()
        else (task_id if dataset in ("doris", "doris-mae") else None)
    )
    inline_flag = bool(
        obj.get("inline_citation_context")
        or str(obj.get("query_type") or "").lower() == "inline"
    )

    return AgenticTaskSpec(
        target_paper_id=obj.get("target_paper_id"), cutoff_date=obj.get("cutoff_date"),
        task_id=task_id,
        prompt=prompt,
        search_queries=search_queries,
        conditions=conditions,
        gold_ids=gold_ids,
        trap_ids=trap_ids,
        dataset=dataset,
        query_id=query_id,
        candidate_pool_ids=cand_pool,
        doc_to_aspects=doc_to_aspects,
        required_aspects=req_aspects,
        inline_citation_context=inline_flag,
    )


def load_tasks_from_file(
    path: Path,
    *,
    max_tasks: Optional[int] = None,
    seed: int = 42,
) -> List[AgenticTaskSpec]:
    """
    Load benchmark tasks from `.jsonl` or `.json` (list or `{"tasks"|"queries"|"data": [...]}`).
    Optionally sample `max_tasks` deterministically with `seed` when a large suite (e.g. 597-item
    LitSearch) is supplied for controlled 25-30 question agentic runs.
    """
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    raw_items: List[Mapping[str, Any]] = []
    if path.suffix.lower() == ".json" or raw_text.startswith(("[", "{")):
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, list):
                raw_items = [x for x in parsed if isinstance(x, Mapping)]
            elif isinstance(parsed, Mapping):
                for container_key in ("tasks", "queries", "data", "items"):
                    seq = parsed.get(container_key)
                    if isinstance(seq, list):
                        raw_items = [x for x in seq if isinstance(x, Mapping)]
                        break
                else:
                    raw_items = [parsed]
        except json.JSONDecodeError:
            raw_items = []

    if not raw_items:
        for line in raw_text.splitlines():
            s = line.strip()
            if s:
                raw_items.append(json.loads(s))

    tasks = [_normalize_benchmark_record(item, idx + 1) for idx, item in enumerate(raw_items)]
    if max_tasks is not None and max_tasks > 0 and len(tasks) > max_tasks:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(tasks)), k=max_tasks))
        tasks = [tasks[i] for i in indices]
    return tasks


def load_tasks_from_jsonl(path: Path) -> List[AgenticTaskSpec]:
    """Backward-compatible entry point accepting both `.jsonl` and `.json` benchmark files."""
    return load_tasks_from_file(path)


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
        choices=("milestone1", "scripted", "codex", "claude", "llm"),
        default="milestone1",
        help="Execution mode: milestone1 | scripted | codex (Codex CLI) | claude (Claude Code CLI) | llm",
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
        help="Optional subset of arms (b0 b1 ours_no_sec_weight ours_full).",
    )
    parser.add_argument(
        "--queries-jsonl",
        type=Path,
        default=None,
        help="External JSON/JSONL benchmark file (LitSearch, DORIS-MAE, or custom).",
    )
    parser.add_argument(
        "--queries-file",
        type=Path,
        default=None,
        help="Alias for `--queries-jsonl` accepting `.json` or `.jsonl` benchmark files.",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="Optional deterministic subsample size when loading large external suites.",
    )
    parser.add_argument(
        "--blind-review-size",
        type=int,
        default=30,
        help="Target sample size for stratified blind human review sheet (default: 30).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed.")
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
    parser.add_argument("--neutral-system-prompt", action="store_true",
                        help="Use byte-identical neutral instructions in every arm; omit arm skill text.")
    parser.add_argument("--snapshot-dir", default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--posthoc-audit", action="store_true", help="Legacy reconstruction; off for genuine E3 runs.")
    parser.add_argument("--max-turns", type=int, default=12)
    args = parser.parse_args(argv)
    if args.backup_cache and args.driver != "milestone1":
        parser.error("--backup-cache is only supported with --driver milestone1")
    if args.question_limit is not None and (
        args.question_limit < 1 or args.driver != "milestone1"
    ):
        parser.error("--question-limit requires milestone1 and a positive integer")

    env_map = os.environ if environ is None else environ
    raw_env_model = env_map.get("CITELODE_LLM_MODEL", "").strip() or None
    resolved_model = (
        args.model
        or raw_env_model
        or ("gpt-4o-mini" if args.driver == "llm" else None)
    )
    q_file = args.queries_file or args.queries_jsonl
    custom_tasks = (
        load_tasks_from_file(q_file, max_tasks=args.max_tasks, seed=args.seed)
        if q_file is not None
        else None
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
                blind_review_size=args.blind_review_size,
                seed=args.seed,
                neutral_system_prompt=args.neutral_system_prompt,
                snapshot_dir=args.snapshot_dir,
                repeats=args.repeats,
                skip_posthoc_audit=not args.posthoc_audit,
            )
            print(json.dumps(res["arms"], ensure_ascii=False, indent=2))
    except ConfigError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
