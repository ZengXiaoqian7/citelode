"""
End-to-End Multi-Arm Agentic Evaluation Runner (`eval/run_agentic.py`).

Supports:
1. `--driver claude` / `--driver codex`:
   Isolated real host CLI execution in fresh empty temporary directories with built-in
   local/web tools disabled and only the target arm's MCP server mounted.
2. `--driver scripted`:
   Zero-API-cost deterministic multi-turn smoke trajectory across arms (`b0`, `b1`,
   `ours_no_sec_weight`, `ours_full`).
3. Transparent dual-caliber token accounting (`tiktoken:cl100k_base` payload tokens vs
   genuine `provider_api_usage`), external benchmark loading, and presentation-ready
   comparison tables (`comparison_summary.md` & `comparison_summary.csv`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple

import src.trace_logger as _trace_logger_mod
from src.config import (
    PROJECT_ROOT,
    ConfigError,
    RuntimeSettings,
    experiment_group,
    load_evaluation,
    load_settings,
)
from src.contracts import CorpusBackend, PassageSourceScope
from src.servers._runtime import create_backend
from src.servers.baseline_mcp import BaselineMCPService
from src.servers.ours_mcp import OursMCPService
from src.trace_logger import count_tokens, read_trace_events

ArmName = Literal["bare_agent", "b0", "b1", "ours_no_sec_weight", "ours_full"]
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
    "Operate strictly through the mounted MCP tools; do NOT read local files, execute shell "
    "commands, or use external web search.\n"
    "Follow a strict PRECISION-FIRST (quality over quantity) verification standard:\n"
    "1. Include a paper in `recommended_ids` ONLY when text returned by the tools verifies "
    "that ALL required conditions of the user's task are simultaneously satisfied by THAT "
    "PAPER'S OWN proposed method, theoretical analysis, and experiments.\n"
    "2. NEVER recommend: (a) surveys, tutorials, or overview papers; (b) papers that mention "
    "a required mechanism or metric only in Related Work, Background, or Baselines when "
    "describing other authors' prior work; (c) papers that satisfy only a subset of the "
    "conditions or violate an exclusion constraint; or (d) papers where only an abstract "
    "was available and at least one required experimental or methodological condition remains "
    "unverified.\n"
    "3. Order `recommended_ids` from highest confidence to lowest confidence. Place candidate "
    "papers that fail a condition, are surveys/baseline-mentions, or remain unverifiable from "
    "abstract-only text into `excluded_or_uncertain`.\n"
    "4. Conclude your final response with a valid JSON object of the exact form:\n"
    "```json\n"
    "{\n"
    '  "recommended_ids": ["oa:...", "..."],\n'
    '  "excluded_or_uncertain": [{"paper_id": "oa:...", "reason": "..."}],\n'
    '  "evidence_by_paper": {\n'
    '    "oa:...": {"C1": "brief verified basis", "C2": "...", "C3": "..."}\n'
    "  },\n"
    '  "notes": "concise summary of coverage and exclusions"\n'
    "}\n"
    "```"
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
    postprocess_warning: Optional[str] = None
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
    api_cost_usd: float = 0.0
    api_usage_turns_covered: int = 0
    local_estimated_conversation_tokens: Optional[int] = None
    raw_recommended_ids: List[str] = field(default_factory=list)
    excluded_or_uncertain_ids: List[str] = field(default_factory=list)
    evidence_by_paper: Dict[str, Any] = field(default_factory=dict)
    tool_call_count: int = 0
    mcp_tool_call_count: int = 0
    native_tool_call_count: int = 0
    native_tool_counts: Dict[str, int] = field(default_factory=dict)
    native_tool_events: List[Dict[str, Any]] = field(default_factory=list)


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
    """Instantiate backend for `task`, applying per-task target/cutoff guards in snapshot mode."""
    extra_kwargs: Dict[str, Any] = {}
    if settings.backend.mode == "snapshot":
        if task.target_paper_id:
            extra_kwargs["target_paper_id"] = task.target_paper_id
        if task.cutoff_date:
            extra_kwargs["cutoff_date"] = task.cutoff_date
    return create_backend(settings=settings, **extra_kwargs)


def _clean_raw_paper_identifier(raw: str) -> str:
    val = (raw or "").strip()
    if val.startswith("[") and val.endswith("]"):
        val = val[1:-1].strip()
    m_ax = re.match(
        r"^(?:https?://(?:www\.|export\.|ar5iv\.labs\.)?arxiv\.org/(?:abs|pdf|html)/|"
        r"https?://ar5iv\.org/html/|arxiv:|10\.48550/arxiv\.)"
        r"(\d{4}\.\d{4,5}|[a-z][a-z.\-]*/\d{7})(?:v\d+)?(?:\.pdf)?$",
        val,
        flags=re.IGNORECASE,
    )
    if m_ax:
        return f"arxiv:{m_ax.group(1).lower()}"
    m_oa = re.match(r"^(?:https?://(?:api\.)?openalex\.org/)?(W\d+)$", val, flags=re.IGNORECASE)
    if m_oa:
        return f"oa:{m_oa.group(1).upper()}"
    m_doi = re.match(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)(10\.\d{4,9}/\S+)$", val, flags=re.IGNORECASE)
    if m_doi:
        return f"doi:{m_doi.group(1).lower()}"
    if re.match(r"^10\.\d{4,9}/\S+$", val, flags=re.IGNORECASE):
        return f"doi:{val.lower()}"
    return val


def canonicalize_paper_ids(backend: CorpusBackend, ids: Sequence[str]) -> List[str]:
    """Align raw IDs and `arxiv:`/`doi:` aliases to snapshot canonical IDs, preserving rank order."""
    cleaned = [_clean_raw_paper_identifier(str(x)) for x in (ids or []) if x and str(x).strip()]
    cleaned = [c for c in cleaned if c]
    if not cleaned:
        return []
    resolved_map: Dict[str, str] = {}
    try:
        batch = backend.get_papers_batch(cleaned)
        for k, node in batch.items():
            resolved_map[k] = node.paper_id
        missing = [c for c in cleaned if c not in resolved_map]
        if missing:
            extra = backend.resolve_papers(missing)
            for k, node in extra.items():
                resolved_map[k] = node.paper_id
    except Exception:
        pass
    out: List[str] = []
    seen: Set[str] = set()
    for raw_item, norm_item in zip([str(x).strip() for x in ids if x and str(x).strip()], cleaned):
        canon = resolved_map.get(norm_item) or resolved_map.get(raw_item) or norm_item
        if canon and canon not in seen:
            seen.add(canon)
            out.append(canon)
    return out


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
) -> Tuple[Optional[float], List[str]]:
    """Compute `(gold_recall, hit_traps)` with backend-resolved alias equivalence."""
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

    return gold_recall, hit_traps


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


# --- Scripted Smoke-Test Driver ---

_MATRIX_ROW_RE = re.compile(
    r"^\[((?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+)\][^|]*\|(?P<cells>[^|]*)\|"
)


def _select_verified_recommendations(
    verify_text: str,
    candidate_ids: Sequence[str],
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
    neutral_system_prompt: bool = False,
    repeat_index: int = 0,
    system_prompt_text: Optional[str] = None,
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

    if arm == "bare_agent":
        raise ValueError("bare_agent is only supported for real host CLI drivers")
    svc, tool_names = _build_arm_service(arm, backend, b_name, log_dir, sess_id)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": (system_prompt_text or (NEUTRAL_SYSTEM_PROMPT if neutral_system_prompt else AGENT_SYSTEM_PROMPT))},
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
                recommended = _select_verified_recommendations(bm25_obs, verify_targets)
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
                recommended = _select_verified_recommendations(ev_obs, verify_targets)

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

    gold_recall, hit_traps = _evaluate_task_quality_metrics(backend, task, recommended)

    if gold_recall == 0.0 and err_reason is None:
        err_reason = (
            f"Zero gold targets recalled (expected any of {task.gold_ids}, got {recommended})"
        )
    tool_call_count = len(read_trace_events(svc.logger.trace_path))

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
            tool_call_count=tool_call_count,
        ),
        tool_names,
    )


def _extract_final_json_payload(text: str) -> Optional[Dict[str, Any]]:
    """Extract the final JSON object containing `recommended_ids` (supports nested dicts/arrays)."""
    if not text or '"recommended_ids"' not in text:
        return None
    decoder = json.JSONDecoder()
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for pos in reversed(starts):
        snippet = text[pos:]
        if '"recommended_ids"' not in snippet:
            continue
        try:
            obj, _ = decoder.raw_decode(snippet)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "recommended_ids" in obj:
            return obj
    return None


def _coerce_id_entries(entries: Any) -> List[str]:
    if not isinstance(entries, list):
        return []
    out: List[str] = []
    for item in entries:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, Mapping):
            pid = item.get("paper_id") or item.get("id")
            if isinstance(pid, str) and pid.strip():
                out.append(pid.strip())
    return list(dict.fromkeys(out))


def _parse_recommended_ids(text: str) -> List[str]:
    if not text:
        return []
    parsed_obj = _extract_final_json_payload(text)
    if parsed_obj is not None and isinstance(parsed_obj.get("recommended_ids"), list):
        return _coerce_id_entries(parsed_obj["recommended_ids"])
    arr_matches = re.findall(r"\"recommended_ids\"\s*:\s*\[([^\]]*)\]", text, re.DOTALL)
    if arr_matches:
        found = re.findall(
            r"(?:oa|s2|doris|arxiv|doi):[A-Za-z0-9_.\-/]+|10\.\d{4,9}/[^\s\"',\]]+",
            arr_matches[-1],
        )
        return list(dict.fromkeys(found))
    bracketed = extract_paper_ids_from_text(text)
    if bracketed:
        return bracketed
    bare = re.findall(r"(?:oa|s2|doris|arxiv):[A-Za-z0-9_.\-]+", text)
    return list(dict.fromkeys(bare))


# --- Isolated Real Host CLI Drivers (`--driver codex` & `--driver claude`) ---

HostCLIDriver = Literal["codex", "claude"]
EvalDriver = Literal["scripted", "codex", "claude"]


def _strip_yaml_frontmatter(markdown_text: str) -> str:
    txt = markdown_text.lstrip()
    if txt.startswith("---"):
        parts = txt.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return markdown_text.strip()


def load_citelode_skill_body() -> str:
    """Return the shipped CiteLode Skill body without YAML frontmatter."""
    skill_path = PROJECT_ROOT / "skills" / "citelode" / "SKILL.md"
    return _strip_yaml_frontmatter(skill_path.read_text(encoding="utf-8"))


def load_arm_skill_instructions(arm: ArmName) -> str:
    """
    Load controlled per-arm `SKILL.md` instructions.
    `ours_no_sec_weight` and `ours_full` load the EXACT same `skills/citelode/SKILL.md`
    file byte-for-byte; the legacy no-section arm disables heading paths.
    """
    if arm == "bare_agent":
        skill_path = None
    elif arm == "b0":
        skill_path = PROJECT_ROOT / "eval" / "skills" / "citelode-b0" / "SKILL.md"
    elif arm == "b1":
        skill_path = PROJECT_ROOT / "eval" / "skills" / "citelode-b1" / "SKILL.md"
    else:
        skill_path = PROJECT_ROOT / "skills" / "citelode" / "SKILL.md"

    skill_body = (
        _strip_yaml_frontmatter(skill_path.read_text(encoding="utf-8"))
        if skill_path is not None and skill_path.exists()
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


def compose_arm_system_prompt(
    arm: ArmName,
    *,
    system_prompt_text: Optional[str] = None,
    neutral_system_prompt: bool = False,
) -> str:
    """Compose the exact effective system prompt for an arm."""
    if system_prompt_text is not None:
        if arm == "ours_full":
            return (
                f"{system_prompt_text.rstrip()}\n\n## Installed CiteLode Product Skill\n"
                f"{load_citelode_skill_body()}"
            )
        return system_prompt_text
    if neutral_system_prompt:
        return NEUTRAL_SYSTEM_PROMPT
    return load_arm_skill_instructions(arm)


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
        "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin",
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

    srv_env: Dict[str, str] = {"PYTHONPATH": str(PROJECT_ROOT)}
    for key in (
        "CITELODE_SQLITE_PATH",
        "CITELODE_OPENALEX_MAILTO",
        "CITELODE_FIXTURE_CITING_CAP",
    ):
        val = env_map.get(key, "").strip()
        if val:
            srv_env[key] = val
    if settings.backend.mode == "live":
        key = env_map.get("OPENALEX_API_KEY", "").strip()
        if key:
            srv_env["OPENALEX_API_KEY"] = key
    if (
        settings.backend.mode == "live"
        and env_map.get("CITELODE_LIVE_CACHE_ISOLATION", "").strip().lower() in {"1", "true", "per-session"}
    ):
        cache_dir = log_dir / "live_caches"
        cache_dir.mkdir(parents=True, exist_ok=True)
        srv_env["CITELODE_SQLITE_PATH"] = str(cache_dir / f"{session_id}.sqlite3")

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
        "cost_usd": float(result_obj.get("total_cost_usd") or 0.0),
    }


def _stringify_native_tool_result(content: Any) -> str:
    """Best-effort text extraction from Claude stream-json tool_result content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, Mapping):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if content is None:
        return ""
    if isinstance(content, (dict, list)):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _parse_claude_stream_json_output(stdout: str) -> Dict[str, Any]:
    """Parse Claude `--output-format stream-json` and extract native WebSearch/WebFetch calls."""
    objects: List[Dict[str, Any]] = []
    result_obj: Optional[Dict[str, Any]] = None
    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        objects.append(obj)
        if obj.get("type") == "result":
            result_obj = obj
    if result_obj is None:
        raise ValueError("Claude CLI stream-json did not emit a result object.")

    parsed = _parse_claude_cli_output(json.dumps(result_obj, ensure_ascii=False))
    init_obj = next(
        (obj for obj in objects if obj.get("type") == "system" and obj.get("subtype") == "init"),
        {},
    )
    parsed["available_tools"] = list(init_obj.get("tools") or [])
    parsed["mcp_servers"] = list(init_obj.get("mcp_servers") or [])
    parsed["skills"] = list(init_obj.get("skills") or [])
    parsed["slash_commands"] = list(init_obj.get("slash_commands") or [])
    tool_events: List[Dict[str, Any]] = []
    by_use_id: Dict[str, Dict[str, Any]] = {}
    for obj in objects:
        message = obj.get("message")
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        obj_type = obj.get("type")
        for item in content:
            if not isinstance(item, Mapping):
                continue
            if obj_type == "assistant" and item.get("type") == "tool_use":
                name = str(item.get("name") or "unknown")
                if name not in {"WebSearch", "WebFetch"}:
                    continue
                phase = "verification" if name == "WebFetch" else "exploration"
                ev: Dict[str, Any] = {
                    "session_id": "native_web_stream",
                    "step_index": len(tool_events) + 1,
                    "timestamp_utc": obj.get("timestamp") or obj.get("timestamp_utc") or "",
                    "tool_name": name,
                    "phase": phase,
                    "backend_name": "claude_native",
                    "inputs": dict(item.get("input") or {}),
                    "elapsed_ms": None,
                    "payload_chars": 0,
                    "payload_tokens": 0,
                    "cumulative_payload_tokens": 0,
                    "output_text": "",
                    "truncated": False,
                    "error": None,
                }
                tool_events.append(ev)
                use_id = item.get("id")
                if isinstance(use_id, str):
                    by_use_id[use_id] = ev
            elif obj_type == "user" and item.get("type") == "tool_result":
                use_id = item.get("tool_use_id")
                ev = by_use_id.get(str(use_id)) if use_id else None
                if ev is None:
                    continue
                text = _stringify_native_tool_result(item.get("content"))
                ev["payload_chars"] = len(text)
                ev["payload_tokens"] = count_tokens(text) if text else 0
                ev["output_text"] = text[:4000]
                ev["truncated"] = len(text) > 4000
                ev["error"] = item.get("is_error") if isinstance(item.get("is_error"), bool) else None
    cumulative = 0
    for ev in tool_events:
        cumulative += int(ev.get("payload_tokens") or 0)
        ev["cumulative_payload_tokens"] = cumulative
    parsed["native_tool_events"] = tool_events
    return parsed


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
    timeout_sec: Optional[float],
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


def compact_native_tool_events(events: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Distill native web events for committed outputs; raw result text stays in local logs."""
    compact: List[Dict[str, Any]] = []
    for ev in events:
        item = dict(ev)
        item.pop("output_text", None)
        compact.append(item)
    return compact


def run_host_cli_arm_task(
    driver: HostCLIDriver,
    arm: ArmName,
    task: AgenticTaskSpec,
    settings: RuntimeSettings,
    log_dir: Path,
    *,
    model: Optional[str],
    max_turns: int,
    environ: Optional[Mapping[str, str]] = None,
    timeout_sec: Optional[float] = 600.0,
    neutral_system_prompt: bool = False,
    repeat_index: int = 0,
    system_prompt_text: Optional[str] = None,
    allow_native_web: bool = False,
) -> Tuple[TaskRunRecord, Tuple[str, ...]]:
    """
    Execute a genuine isolated host CLI session. Controlled historical arms disable native
    tools; E4 product mode may expose native WebSearch/WebFetch alongside or without MCP.
    """
    env_map = dict(os.environ if environ is None else environ)
    if arm == "bare_agent" and (driver != "claude" or not allow_native_web):
        raise ValueError("bare_agent requires --driver claude and allow_native_web=True")
    cli_bin = resolve_host_cli_binary(driver, env_map)

    sess_id = f"{driver}_{arm}_{task.task_id}" + (f"_r{repeat_index}" if repeat_index else "")
    trace_file = log_dir / f"trace_{sess_id}.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    payload_method = detect_payload_token_count_method()
    arm_instructions = compose_arm_system_prompt(
        arm,
        system_prompt_text=system_prompt_text,
        neutral_system_prompt=neutral_system_prompt,
    )
    if arm == "bare_agent":
        mcp_cmd, mcp_args, mcp_env, tool_names = "", [], {}, ()
    else:
        mcp_cmd, mcp_args, mcp_env, tool_names = _build_isolated_mcp_server_spec(
            arm, task, settings, log_dir, sess_id, env_map
        )

    t0 = time.perf_counter()
    err_reason: Optional[str] = None
    parsed_cli: Dict[str, Any] = {}

    with (
        tempfile.TemporaryDirectory(prefix=f"citelode_{driver}_{sess_id}_empty_") as empty_cwd_str,
        tempfile.TemporaryDirectory(prefix=f"citelode_{driver}_{sess_id}_cfg_") as cfg_dir_str,
    ):
        empty_cwd = Path(empty_cwd_str)
        cfg_dir = Path(cfg_dir_str)

        # Strip CLAUDECODE nesting markers if launched from an outer terminal session
        child_env = {k: v for k, v in env_map.items() if k != "CLAUDECODE"}

        if driver == "claude":
            mcp_cfg_path = cfg_dir / "mcp_config.json"
            mcp_servers: Dict[str, Any] = {}
            if arm != "bare_agent":
                mcp_servers["citelode"] = {
                    "type": "stdio",
                    "command": mcp_cmd,
                    "args": mcp_args,
                    "env": mcp_env,
                }
            mcp_cfg_path.write_text(
                json.dumps({"mcpServers": mcp_servers}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            mcp_allowed = [f"mcp__citelode__{t}" for t in tool_names]
            if allow_native_web:
                available_builtin_tools = "WebSearch,WebFetch"
                allowed_tools = ",".join(["WebSearch", "WebFetch", *mcp_allowed])
                cli_argv = [
                    cli_bin,
                    "-p",
                    "--output-format",
                    "stream-json",
                    "--verbose",
                    "--no-session-persistence",
                    "--disable-slash-commands",
                    "--strict-mcp-config",
                    "--mcp-config",
                    str(mcp_cfg_path),
                    "--tools",
                    available_builtin_tools,
                    "--allowedTools",
                    allowed_tools,
                    "--system-prompt",
                    arm_instructions,
                ]
            else:
                allowed_tools = ",".join(mcp_allowed)
                cli_argv = [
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
                    allowed_tools,
                    "--system-prompt",
                    arm_instructions,
                ]
            if max_turns > 0:
                cli_argv.extend(["--max-turns", str(max_turns)])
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
                if allow_native_web:
                    parsed_cli = _parse_claude_stream_json_output(proc.stdout)
                else:
                    parsed_cli = _parse_claude_cli_output(proc.stdout)
            else:
                parsed_cli = _parse_codex_cli_output(proc.stdout)

            if driver == "claude" and allow_native_web:
                mcp_servers = parsed_cli.get("mcp_servers") or []
                citelode_connected = any(
                    isinstance(server, Mapping)
                    and server.get("name") == "citelode"
                    and server.get("status") == "connected"
                    for server in mcp_servers
                )
                available_tools = set(parsed_cli.get("available_tools") or [])
                if arm == "bare_agent":
                    if citelode_connected or any(str(t).startswith("mcp__citelode__") for t in available_tools):
                        err_reason = "Harness isolation failure: CiteLode MCP was visible to bare_agent."
                elif not citelode_connected:
                    err_reason = "Harness failure: CiteLode MCP server did not connect."
                elif not any(str(t).startswith("mcp__citelode__") for t in available_tools):
                    err_reason = "Harness failure: CiteLode MCP tools were not exposed."

            if err_reason is None and proc.returncode != 0 and not parsed_cli.get("final_text"):
                stderr_tail = (proc.stderr or "").strip()[-400:]
                err_reason = (
                    parsed_cli.get("error_message")
                    or f"{driver} exited with code {proc.returncode}: {stderr_tail}"
                )
            elif err_reason is None and parsed_cli.get("is_error"):
                err_reason = str(parsed_cli.get("error_message") or f"{driver} reported error")
        except Exception as exc:
            err_reason = f"{driver} host invocation failed: {exc}"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    events = read_trace_events(trace_file)
    native_events = list(parsed_cli.get("native_tool_events") or [])
    exp_tok = sum(int(e.get("payload_tokens", 0)) for e in events if e.get("phase") == "exploration")
    ver_tok = sum(
        int(e.get("payload_tokens", 0)) for e in events if e.get("phase") == "verification"
    )
    exp_tok += sum(int(e.get("payload_tokens", 0)) for e in native_events if e.get("phase") == "exploration")
    ver_tok += sum(int(e.get("payload_tokens", 0)) for e in native_events if e.get("phase") == "verification")
    truncated_any = any(bool(e.get("truncated")) for e in [*events, *native_events])
    native_tool_counts: Dict[str, int] = {}
    for ev in native_events:
        name = str(ev.get("tool_name") or "unknown")
        native_tool_counts[name] = native_tool_counts.get(name, 0) + 1
    mcp_tool_call_count = len(events)
    native_tool_call_count = len(native_events)
    total_tool_call_count = mcp_tool_call_count + native_tool_call_count

    verified_papers_seen: List[str] = []
    for ev in events:
        tname = ev.get("tool_name")
        inp = ev.get("inputs") or {}
        if tname in ("locate_evidence", "plain_bm25"):
            verified_papers_seen.extend(str(x) for x in (inp.get("paper_ids") or []))
        elif tname == "raw_fulltext" and inp.get("paper_id"):
            verified_papers_seen.append(str(inp["paper_id"]))

    final_text = str(parsed_cli.get("final_text") or "")
    parsed_json = _extract_final_json_payload(final_text)
    raw_recommended = _parse_recommended_ids(final_text)
    raw_excluded = (
        _coerce_id_entries(parsed_json.get("excluded_or_uncertain"))
        if parsed_json is not None
        else []
    )
    ev_by_paper = (
        dict(parsed_json["evidence_by_paper"])
        if parsed_json is not None and isinstance(parsed_json.get("evidence_by_paper"), Mapping)
        else {}
    )

    run_dir = log_dir / "host_runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_artifact = run_dir / f"{sess_id}.json"

    def _write_run_artifact(
        canonical_recommended: Sequence[str],
        canonical_excluded: Sequence[str],
        warning: Optional[str],
    ) -> None:
        run_artifact.write_text(json.dumps({
            "session_id": sess_id,
            "arm": arm,
            "task_id": task.task_id,
            "repeat_index": repeat_index,
            "model_id": parsed_cli.get("model_id"),
            "model_ids": parsed_cli.get("model_ids", []),
            "requested_model": model,
            "system_prompt_sha256": hashlib.sha256(arm_instructions.encode("utf-8")).hexdigest(),
            "available_tools": parsed_cli.get("available_tools", []),
            "mcp_servers": parsed_cli.get("mcp_servers", []),
            "skills": parsed_cli.get("skills", []),
            "slash_commands": parsed_cli.get("slash_commands", []),
            "final_text": final_text,
            "parsed_final_json": parsed_json,
            "raw_recommended_ids": raw_recommended,
            "canonical_recommended_ids": list(canonical_recommended),
            "canonical_excluded_or_uncertain_ids": list(canonical_excluded),
            "postprocess_warning": warning,
            "evidence_by_paper": ev_by_paper,
            "tool_events": events,
            "native_tool_events": native_events,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    fallback_recommended = list(dict.fromkeys(
        x for x in (_clean_raw_paper_identifier(str(v)) for v in raw_recommended) if x
    ))
    fallback_excluded = list(dict.fromkeys(
        x for x in (_clean_raw_paper_identifier(str(v)) for v in raw_excluded) if x
    ))
    _write_run_artifact(fallback_recommended, fallback_excluded, "postprocess_pending")

    postprocess_warning: Optional[str] = None
    eval_backend, b_name = _instantiate_task_backend(settings, task)
    try:
        recommended = canonicalize_paper_ids(eval_backend, raw_recommended)
        excluded_canon = canonicalize_paper_ids(eval_backend, raw_excluded)
        canon_verified_seen = canonicalize_paper_ids(eval_backend, verified_papers_seen)
        verified_ids, unavail_ids, scope_counts, _p_errors = _inspect_candidate_text_scopes(
            eval_backend, canon_verified_seen
        )
        gold_recall, hit_traps = _evaluate_task_quality_metrics(eval_backend, task, recommended)
    except Exception as exc:
        postprocess_warning = f"{type(exc).__name__}: {exc}"
        recommended = fallback_recommended
        excluded_canon = fallback_excluded
        canon_verified_seen = list(dict.fromkeys(
            x for x in (_clean_raw_paper_identifier(str(v)) for v in verified_papers_seen) if x
        ))
        verified_ids, unavail_ids, scope_counts = [], [], {}
        gold_recall, hit_traps = None, []
    finally:
        if callable(getattr(eval_backend, "close", None)):
            eval_backend.close()  # type: ignore[attr-defined]

    _write_run_artifact(recommended, excluded_canon, postprocess_warning)

    api_prompt = parsed_cli.get("prompt_tokens")
    api_comp = parsed_cli.get("completion_tokens")
    api_total = parsed_cli.get("total_tokens")
    api_cached = parsed_cli.get("cached_tokens")
    api_reasoning = parsed_cli.get("reasoning_tokens")
    turns = int(parsed_cli.get("num_turns") or max(1, total_tool_call_count))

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

    has_structured_conclusion = parsed_json is not None and isinstance(
        parsed_json.get("recommended_ids"), list
    )
    if arm == "bare_agent":
        if not native_events and err_reason is None:
            err_reason = f"{driver} completed without invoking any native web tool."
    elif not events and err_reason is None:
        err_reason = f"{driver} completed without invoking any mounted MCP tool."
    elif not recommended and not has_structured_conclusion and err_reason is None:
        err_reason = f"{driver} output contained no recommended paper IDs."

    return (
        TaskRunRecord(
            model_id=parsed_cli.get("model_id"),
            model_ids=parsed_cli.get("model_ids", []),
            final_text=final_text,
            run_artifact_path=str(run_artifact),
            repeat_index=repeat_index,
            task_id=task.task_id,
            arm=arm,
            driver=driver,
            backend_name=b_name,
            completed=err_reason is None and total_tool_call_count > 0 and (len(recommended) > 0 or has_structured_conclusion),
            turns=turns,
            elapsed_ms=elapsed_ms,
            payload_tokens_total=exp_tok + ver_tok,
            payload_tokens_exploration=exp_tok,
            payload_tokens_verification=ver_tok,
            cumulative_conversation_tokens=cum_conv_tokens,
            recommended_ids=recommended,
            raw_recommended_ids=raw_recommended,
            excluded_or_uncertain_ids=excluded_canon,
            evidence_by_paper=ev_by_paper,
            gold_recall=gold_recall,
            hit_trap_ids=hit_traps,
            truncated_any=truncated_any,
            trace_path=str(trace_file),
            error_or_failure_reason=err_reason,
            postprocess_warning=postprocess_warning,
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
            api_cost_usd=float(parsed_cli.get("cost_usd") or 0.0),
            api_usage_turns_covered=api_turns_cov,
            local_estimated_conversation_tokens=local_est_conv,
            tool_call_count=total_tool_call_count,
            mcp_tool_call_count=mcp_tool_call_count,
            native_tool_call_count=native_tool_call_count,
            native_tool_counts=native_tool_counts,
            native_tool_events=compact_native_tool_events(native_events),
        ),
        tool_names,
    )


# --- Presentation Comparison Table Exporter (Markdown & CSV) ---


COMPARISON_CSV_FIELDS: Tuple[str, ...] = (
    "arm",
    "model_id",
    "tools",
    "tasks",
    "completion_rate",
    "avg_gold_recall",
    "trap_avoidance_rate",
    "trap_hit_count",
    "truncation_rate",
    "avg_verified_paper_count",
    "avg_unavailable_paper_count",
    "avg_turns",
    "avg_tool_calls",
    "avg_mcp_tool_calls",
    "avg_native_tool_calls",
    "avg_elapsed_ms",
    "avg_payload_tokens_exploration",
    "avg_payload_tokens_verification",
    "avg_payload_tokens_total",
    "payload_token_count_method",
    "avg_cumulative_conversation_tokens",
    "avg_api_prompt_tokens",
    "avg_api_completion_tokens",
    "avg_api_cached_tokens",
    "avg_api_cost_usd",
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
        "| Arm | Returned model | Completion | Gold Recall | Trap Avoidance | Truncation | Payload Tok (Exp+Ver) | Conv Tok | Latency (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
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
        ]
    )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return md_path, csv_path


# --- Multi-Arm Orchestrator ---


def build_latin_square_work_items(
    selected_arms: Sequence[ArmName],
    task_list: Sequence[AgenticTaskSpec],
    repeats: int,
) -> List[Tuple[int, ArmName, int, AgenticTaskSpec]]:
    """Interleave arms within each task, alternating arm order by task/repeat."""
    work_items: List[Tuple[int, ArmName, int, AgenticTaskSpec]] = []
    idx_counter = 0
    for repeat_index in range(repeats):
        for task_index, task in enumerate(task_list):
            arm_order = (
                list(selected_arms)
                if (task_index + repeat_index) % 2 == 0
                else list(reversed(selected_arms))
            )
            for arm in arm_order:
                work_items.append((idx_counter, arm, repeat_index, task))
                idx_counter += 1
    return work_items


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
    neutral_system_prompt: bool = False,
    system_prompt_text: Optional[str] = None,
    allow_native_web: bool = False,
    snapshot_dir: Optional[str | Path] = None,
    repeats: int = 1,
    workers: int = 1,
    timeout_sec: float = 600.0,
    resume: bool = False,
) -> Dict[str, Any]:
    """
    Run controlled multi-arm agentic evaluation using `src.config` and persist summary JSON
    and Markdown/CSV presentation tables.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if max_turns < 0:
        raise ValueError("max_turns must be non-negative; zero omits the host turn cap")
    if workers < 1:
        raise ValueError("workers must be positive")
    if timeout_sec < 0:
        raise ValueError("timeout_sec must be non-negative; zero disables the wall-clock timeout")
    if driver not in ("scripted", "codex", "claude"):
        raise ValueError(f"Unsupported driver: {driver!r}; expected scripted | codex | claude.")
    effective_timeout_sec: Optional[float] = timeout_sec if timeout_sec > 0 else None
    env_map = dict(os.environ if environ is None else environ)
    if snapshot_dir is not None:
        env_map["CITELODE_SNAPSHOT_DIR"] = str(snapshot_dir)
    eval_cfg = load_evaluation(evaluation_config_path, environ=env_map)
    configured_group_names = tuple(g.name for g in eval_cfg.groups)
    selected_arms: List[ArmName] = (
        list(arms) if arms is not None else [g.name for g in eval_cfg.groups if g.name != "ours_no_sec_weight"]  # type: ignore[misc]
    )
    for arm_name in selected_arms:
        if arm_name == "bare_agent":
            if driver != "claude" or not allow_native_web:
                raise ConfigError("bare_agent requires --driver claude and --allow-native-web")
        elif arm_name not in configured_group_names:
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
    runs_ckpt_dir = eff_out_dir / "runs"
    runs_ckpt_dir.mkdir(parents=True, exist_ok=True)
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

    if driver in ("codex", "claude"):
        resolve_host_cli_binary(driver, env_map)

    arm_settings_map: Dict[ArmName, RuntimeSettings] = {}
    for arm in selected_arms:
        arm_settings_map[arm] = load_settings(
            config_path,
            group=None if arm == "bare_agent" else arm,
            environ=env_map,
            overrides={
                "backend.mode": backend_spec,
                "tracing.directory": str(log_dir) if log_dir is not None else None,
            },
        )

    if allow_native_web:
        work_items = build_latin_square_work_items(selected_arms, task_list, repeats)
    else:
        work_items = []
        idx_counter = 0
        for arm in selected_arms:
            for repeat_index in range(repeats):
                for task in task_list:
                    work_items.append((idx_counter, arm, repeat_index, task))
                    idx_counter += 1

    total_jobs = len(work_items)
    progress_lock = threading.Lock()
    done_counter = [0]

    def _execute_one(
        item: Tuple[int, ArmName, int, AgenticTaskSpec]
    ) -> Tuple[int, ArmName, TaskRunRecord, Tuple[str, ...]]:
        order_idx, arm, repeat_index, task = item
        sess_id = f"{driver}_{arm}_{task.task_id}" + (f"_r{repeat_index}" if repeat_index else "")
        ckpt_path = runs_ckpt_dir / f"{sess_id}.json"
        arm_settings = arm_settings_map[arm]

        if resume and ckpt_path.is_file():
            try:
                saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
                saved_rec = saved.get("record")
                saved_tools = tuple(saved.get("tools") or ())
                if (
                    isinstance(saved_rec, dict)
                    and saved.get("tools") is not None
                    and not str(saved_rec.get("error_or_failure_reason") or "").startswith(
                        f"{driver} host invocation failed:"
                    )
                ):
                    rec = TaskRunRecord(**saved_rec)
                    with progress_lock:
                        done_counter[0] += 1
                        if driver in ("claude", "codex") and total_jobs > 1:
                            print(
                                f"[{done_counter[0]}/{total_jobs}] RESUMED {sess_id} "
                                f"completed={rec.completed} rec={len(rec.recommended_ids)}",
                                file=sys.stderr,
                                flush=True,
                            )
                    return order_idx, arm, rec, saved_tools
            except Exception:
                pass

        if driver == "scripted":
            rec, t_names = run_scripted_arm_task(
                arm,
                task,
                arm_settings,
                eff_log_dir,
                neutral_system_prompt=neutral_system_prompt,
                repeat_index=repeat_index,
                system_prompt_text=system_prompt_text,
            )
        else:
            rec, t_names = run_host_cli_arm_task(
                driver=driver,
                arm=arm,
                task=task,
                settings=arm_settings,
                log_dir=eff_log_dir,
                model=model,
                max_turns=max_turns,
                environ=env_map,
                timeout_sec=effective_timeout_sec,
                neutral_system_prompt=neutral_system_prompt,
                repeat_index=repeat_index,
                system_prompt_text=system_prompt_text,
                allow_native_web=allow_native_web,
            )
        rec.repeat_index = repeat_index
        ckpt_path.write_text(
            json.dumps({"record": asdict(rec), "tools": list(t_names)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with progress_lock:
            done_counter[0] += 1
            if driver in ("claude", "codex") and total_jobs > 1:
                print(
                    f"[{done_counter[0]}/{total_jobs}] DONE {sess_id} "
                    f"completed={rec.completed} turns={rec.turns} "
                    f"rec={len(rec.recommended_ids)} elapsed={rec.elapsed_ms / 1000:.1f}s"
                    + (f" err={rec.error_or_failure_reason}" if rec.error_or_failure_reason else ""),
                    file=sys.stderr,
                    flush=True,
                )
        return order_idx, arm, rec, t_names

    indexed_results: List[Tuple[int, ArmName, TaskRunRecord, Tuple[str, ...]]] = []
    if workers == 1 or total_jobs <= 1:
        for item in work_items:
            indexed_results.append(_execute_one(item))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_execute_one, item) for item in work_items]
            for fut in as_completed(futures):
                indexed_results.append(fut.result())

    indexed_results.sort(key=lambda x: x[0])
    all_runs: List[TaskRunRecord] = []
    arm_tools: Dict[str, List[str]] = {}
    for _idx, arm, rec, t_names in indexed_results:
        arm_tools[arm] = list(t_names)
        all_runs.append(rec)
    arm_summaries: Dict[str, Any] = {}
    failure_cases: List[Dict[str, Any]] = []

    for arm in selected_arms:
        arm_recs = [r for r in all_runs if r.arm == arm]
        if not arm_recs:
            continue
        recalls = [r.gold_recall for r in arm_recs if r.gold_recall is not None]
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
            "avg_tool_calls": round(sum(r.tool_call_count for r in arm_recs) / len(arm_recs), 2),
            "avg_mcp_tool_calls": round(sum(r.mcp_tool_call_count for r in arm_recs) / len(arm_recs), 2),
            "avg_native_tool_calls": round(sum(r.native_tool_call_count for r in arm_recs) / len(arm_recs), 2),
            "native_tool_counts": dict(sorted({
                name: sum(r.native_tool_counts.get(name, 0) for r in arm_recs)
                for name in {n for r in arm_recs for n in r.native_tool_counts}
            }.items())),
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
            "avg_api_cost_usd": round(sum(float(r.api_cost_usd or 0.0) for r in arm_recs) / len(arm_recs), 6),
        }

    for r in all_runs:
        if not r.completed or r.hit_trap_ids or (r.gold_recall is not None and r.gold_recall < 1.0):
            failure_cases.append(asdict(r))

    comp_md, comp_csv = export_comparison_tables(
        arm_summaries,
        eff_out_dir,
        backend_mode=effective_mode,
        driver=driver,
    )

    all_exact_api = bool(
        driver in ("codex", "claude")
        and all_runs
        and all(r.conversation_token_count_method == "provider_api_usage" for r in all_runs)
    )
    uniform_system_prompt = system_prompt_text or (NEUTRAL_SYSTEM_PROMPT if neutral_system_prompt else None)
    effective_prompt_hashes = {
        arm: hashlib.sha256(
            compose_arm_system_prompt(
                arm,
                system_prompt_text=system_prompt_text,
                neutral_system_prompt=neutral_system_prompt,
            ).encode("utf-8")
        ).hexdigest()
        for arm in selected_arms
    }
    report = {
        "neutral_system_prompt": neutral_system_prompt,
        "max_turns": max_turns if max_turns > 0 else None,
        "timeout_sec": effective_timeout_sec,
        "allow_native_web": allow_native_web,
        "budget_policy": (
            "unbounded_agentic_budget"
            if max_turns <= 0 and effective_timeout_sec is None
            else "bounded_agentic_budget"
        ),
        "system_prompt_sha256": (
            hashlib.sha256(uniform_system_prompt.encode("utf-8")).hexdigest()
            if uniform_system_prompt is not None
            else None
        ),
        "effective_system_prompt_sha256_by_arm": effective_prompt_hashes,
        "citelode_skill_sha256": hashlib.sha256(load_citelode_skill_body().encode("utf-8")).hexdigest(),
        "repeats": repeats,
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
        "comparison_markdown_path": str(comp_md),
        "comparison_csv_path": str(comp_csv),
    }

    report["summary_path"] = str(eff_out_dir / "agentic_summary.json")
    summary_path = eff_out_dir / "agentic_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return report


# --- External Task Suite Loader (JSON & JSONL) ---


def _normalize_benchmark_record(obj: Mapping[str, Any], index: int) -> AgenticTaskSpec:
    """Normalize a raw JSON/JSONL task item into `AgenticTaskSpec`."""
    raw_tid = obj.get("task_id") or obj.get("id") or f"q_{index:03d}"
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
        raise ValueError(f"Task item {task_id!r} has no non-empty prompt/query field.")

    dataset = str(obj.get("dataset") or "custom").strip().lower()
    raw_golds = obj.get("gold_ids") or obj.get("target_ids") or obj.get("relevant_ids") or []
    gold_ids = [str(g).strip() for g in raw_golds if str(g).strip()]
    trap_ids = [str(x).strip() for x in (obj.get("trap_ids") or []) if str(x).strip()]
    search_queries = [
        str(q).strip()
        for q in (obj.get("search_queries") or obj.get("subqueries") or [])
        if str(q).strip()
    ] or [prompt]
    conditions = [
        str(c).strip()
        for c in (obj.get("conditions") or obj.get("requirements") or [])
        if str(c).strip()
    ]
    if not conditions:
        clauses = [
            seg.strip()
            for seg in re.split(r"[.;]|(?:\band\b)|(?:\bthat\b)|(?:\bwith\b)", prompt)
            if len(seg.strip()) >= 10
        ]
        conditions = clauses[:2] if clauses else [prompt[:120]]

    return AgenticTaskSpec(
        target_paper_id=obj.get("target_paper_id"),
        cutoff_date=obj.get("cutoff_date"),
        task_id=task_id,
        prompt=prompt,
        search_queries=search_queries,
        conditions=conditions,
        gold_ids=gold_ids,
        trap_ids=trap_ids,
        dataset=dataset,
    )


def load_tasks_from_file(
    path: Path,
    *,
    max_tasks: Optional[int] = None,
    seed: int = 42,
) -> List[AgenticTaskSpec]:
    """
    Load agentic tasks from `.jsonl` or `.json` (list or `{"tasks"|"queries"|"data": [...]}`).
    Optionally sample `max_tasks` deterministically with `seed`.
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
        description="CiteLode Multi-Arm Agentic Evaluation Runner (`claude`, `codex`, `scripted`)."
    )
    parser.add_argument("--config", default=None, help="Path to runtime TOML config.")
    parser.add_argument(
        "--evaluation-config",
        default=None,
        help="Path to controlled evaluation TOML config.",
    )
    parser.add_argument(
        "--driver",
        choices=("scripted", "codex", "claude"),
        default="scripted",
        help="Execution mode: scripted | codex (Codex CLI) | claude (Claude Code CLI)",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Optional backend mode override: fixture | snapshot | live.",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=None,
        help="Optional subset of arms (bare_agent b0 b1 ours_no_sec_weight ours_full).",
    )
    parser.add_argument(
        "--queries-jsonl",
        type=Path,
        default=None,
        help="Task suite file (.json or .jsonl, e.g. data/snapshots/e3_agentic_v2/tasks.jsonl).",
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
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed.")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--neutral-system-prompt",
        action="store_true",
        help="Use byte-identical neutral instructions in every arm; omit arm skill text.",
    )
    parser.add_argument(
        "--system-prompt-file",
        type=Path,
        default=None,
        help="UTF-8 file containing the exact byte-identical system prompt for every arm.",
    )
    parser.add_argument(
        "--allow-native-web",
        action="store_true",
        help="Expose native WebSearch/WebFetch (required for bare_agent product comparisons).",
    )
    parser.add_argument("--snapshot-dir", default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--max-turns",
        type=int,
        default=12,
        help="Maximum host turns; 0 omits the host turn cap for unbounded-budget evaluation.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent session worker threads across isolated temp dirs (default: 1).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=600.0,
        help="Per-session host CLI subprocess timeout in seconds; 0 disables it (default: 600).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed per-session checkpoints from `<output-dir>/runs/`.",
    )
    args = parser.parse_args(argv)
    if args.system_prompt_file is not None and args.neutral_system_prompt:
        parser.error("Use either --neutral-system-prompt or --system-prompt-file, not both.")
    system_prompt_text = (
        args.system_prompt_file.read_text(encoding="utf-8")
        if args.system_prompt_file is not None
        else None
    )

    env_map = os.environ if environ is None else environ
    q_file = args.queries_file or args.queries_jsonl
    custom_tasks = (
        load_tasks_from_file(q_file, max_tasks=args.max_tasks, seed=args.seed)
        if q_file is not None
        else None
    )

    try:
        res = evaluate_four_arms(
            arms=[a for a in args.arms] if args.arms is not None else None,  # type: ignore[misc]
            backend_spec=args.backend,
            driver=args.driver,
            tasks=custom_tasks,
            log_dir=args.log_dir,
            output_dir=args.output_dir,
            model=args.model,
            max_turns=args.max_turns,
            config_path=args.config,
            evaluation_config_path=args.evaluation_config,
            environ=env_map,
            neutral_system_prompt=args.neutral_system_prompt,
            system_prompt_text=system_prompt_text,
            allow_native_web=args.allow_native_web,
            snapshot_dir=args.snapshot_dir,
            repeats=args.repeats,
            workers=args.workers,
            timeout_sec=args.timeout_sec,
            resume=args.resume,
        )
        print(json.dumps(res["arms"], ensure_ascii=False, indent=2))
    except ConfigError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
