"""Pooled blind full-text Cranfield evaluation for multi-arm E3 runs (`eval/run_e3_pool_audit.py`).

Protocol:
1. Extract the de-duplicated union of `(task_id, canonical_paper_id)` across all evaluated runs,
   stripping arm names, recommendation frequencies, ranks, and host prose.
2. Read full metadata and all `citelode-html-v2` passages from `SnapshotBackend` (marking
   abstract-only fallback explicitly when full text is absent in the snapshot).
3. Invoke an air-gapped toolless Claude judge (`claude -p --tools "" --strict-mcp-config`) in an
   empty temporary directory outside the repository to classify each pooled candidate into:
   - `STRICT_VALID`
   - `MISATTRIBUTION_TRAP`
   - `PARTIAL_ONLY`
   - `UNVERIFIABLE_ABS_ONLY`
4. Compute per-repeat (`repeats=3`) `Mean ± Std` and paired ablation deltas across
   `b0 -> b1 -> ours_no_sec_weight -> ours_full`, exporting `pool_judgments.json`,
   `pool_audit_sheet.csv`, and `e3_v2_summary.md` / `e3_v2_summary.csv`.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from eval.run_agentic import (
    AgenticTaskSpec,
    _parse_claude_cli_output,
    _parse_codex_cli_output,
    canonicalize_paper_ids,
    load_tasks_from_file,
    resolve_host_cli_binary,
)
from src.algorithms.search_cluster import search_and_cluster
from src.backends.snapshot_backend import SnapshotBackend
from src.contracts import PassageSourceScope

JUDGMENT_LABELS: Tuple[str, ...] = (
    "STRICT_VALID",
    "MISATTRIBUTION_TRAP",
    "PARTIAL_ONLY",
    "UNVERIFIABLE_ABS_ONLY",
)

MAX_FULLTEXT_PROMPT_CHARS = 75_000

BLIND_POOL_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, rigorous senior computer-science peer reviewer conducting a blind "
    "Cranfield literature audit.\n"
    "You are given:\n"
    "1. A research task specification with required conditions (C1, C2, C3, ...) and explicit "
    "method/exclusion boundaries.\n"
    "2. One candidate paper's metadata and full-text hierarchical sections (or abstract-only text "
    "when marked `text_scope=abstract_only`).\n\n"
    "You do NOT know which system retrieved this paper. Judge strictly from the supplied paper text:\n"
    "- Verify EVERY required condition and exclusion boundary independently.\n"
    "- Crucial rule: Distinguish THIS PAPER'S OWN proposed method, theoretical bounds, and "
    "experiments from descriptions of prior work or baselines in Introduction, Related Work, "
    "Background, or Baselines.\n"
    "- Surveys, tutorials, literature reviews, and benchmark-overview papers that do not themselves "
    "propose a qualifying method/system under the task prompt MUST be classified as "
    "`MISATTRIBUTION_TRAP`.\n"
    "- Classify the paper into EXACTLY ONE of the four categories:\n"
    "  * `STRICT_VALID`: Original research paper (not a survey/review), AND this paper's OWN "
    "proposed method/system and OWN experiments/proofs simultaneously satisfy ALL required "
    "conditions and exclusion boundaries, directly supported by the supplied text.\n"
    "  * `MISATTRIBUTION_TRAP`: (a) Survey / review / overview paper; OR (b) paper where a key "
    "required mechanism, property, or evaluation appears ONLY when describing prior work / "
    "baselines / negative contrasts (e.g. Related Work or Baselines), or explicitly violates an "
    "exclusion rule (such as fine-tuning when training-free is required, or training an external "
    "draft head when draftless/training-free is required).\n"
    "  * `PARTIAL_ONLY`: Original research paper whose own method addresses part of the problem "
    "without being a baseline-mention trap or survey, but genuinely omits or fails at least one "
    "required condition in its own method/experiments.\n"
    "  * `UNVERIFIABLE_ABS_ONLY`: `text_scope` is NOT `fulltext` (only abstract/metadata is "
    "available), the abstract does not already disqualify the paper as a survey or clear violation, "
    "AND at least one required condition cannot be confirmed from the abstract alone.\n\n"
    "Respond ONLY with a single valid JSON object of the exact schema:\n"
    "```json\n"
    "{\n"
    '  "verdict": "STRICT_VALID | MISATTRIBUTION_TRAP | PARTIAL_ONLY | UNVERIFIABLE_ABS_ONLY",\n'
    '  "is_survey_or_review": false,\n'
    '  "condition_checks": [\n'
    '    {\n'
    '      "condition": "C1 ...",\n'
    '      "status": "MET_OWN_WORK | MENTIONED_ONLY_OTHER_OR_BASELINE | VIOLATED_OR_ABSENT | UNVERIFIABLE_FROM_ABSTRACT",\n'
    '      "section_title": "exact section path or Abstract",\n'
    '      "verbatim_quote": "short verbatim quote from the supplied text"\n'
    "    }\n"
    "  ],\n"
    '  "rationale": "2-3 sentence rigorous justification referencing own-work vs baseline/survey evidence."\n'
    "}\n"
    "```"
)


def _interleave_lists(lists: Sequence[Sequence[str]]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    max_len = max((len(lst) for lst in lists), default=0)
    for idx in range(max_len):
        for lst in lists:
            if idx < len(lst):
                val = lst[idx]
                if val and val not in seen:
                    seen.add(val)
                    out.append(val)
    return out


def compute_task_keyword_seeds_and_one_hop(
    backend: SnapshotBackend,
    task: AgenticTaskSpec,
    *,
    top_k_seeds: int = 3,
) -> Tuple[List[str], Set[str]]:
    """
    Deterministically compute a task's top keyword search seeds and their complete 1-hop
    direct citation neighborhood (`cites` union `cited_by`) in `backend`.
    Any paper outside `seeds | one_hop_neighbors` is a true 0-citation-link blind-spot paper
    relative to the top keyword seeds.
    """
    raw_lists = [
        [p.paper_id for p in backend.search_papers(q, limit=10).items]
        for q in task.search_queries
    ]
    b_top = _interleave_lists(raw_lists)[:top_k_seeds]
    s1 = search_and_cluster(backend, task.search_queries, top_n_per_cluster=4)
    o_top = [rp.node.paper_id for rp in s1.direct_hits[:top_k_seeds]]
    seeds = list(dict.fromkeys([*b_top, *o_top]))

    adjacent: Set[str] = set(seeds)
    if not seeds:
        return seeds, adjacent

    seed_nodes = backend.get_papers_batch(seeds)
    for sid in seeds:
        s_node = seed_nodes.get(sid)
        if s_node and s_node.references:
            for ref_id in s_node.references:
                adjacent.add(backend._canonical(ref_id))
        rows = backend.connection.execute(
            "SELECT source FROM citations WHERE target=?", (sid,)
        ).fetchall()
        for (src_id,) in rows:
            adjacent.add(backend._canonical(src_id))
        out_rows = backend.connection.execute(
            "SELECT target FROM citations WHERE source=?", (sid,)
        ).fetchall()
        for (dst_id,) in out_rows:
            adjacent.add(backend._canonical(dst_id))
    return seeds, adjacent


def extract_blind_candidate_pool(
    agentic_summary: Mapping[str, Any],
    snapshot_dir: str | Path,
) -> List[Tuple[str, str]]:
    """
    Extract sorted unique `(task_id, canonical_paper_id)` pairs across all runs, completely
    discarding arm identity, recommendation frequency, rank, and agent text.
    """
    pairs: Set[Tuple[str, str]] = set()
    with SnapshotBackend(snapshot_dir) as backend:
        for run in agentic_summary.get("runs", []):
            task_id = str(run.get("task_id") or "").strip()
            raw_ids = run.get("recommended_ids") or []
            if not task_id or not raw_ids:
                continue
            canon_ids = canonicalize_paper_ids(backend, raw_ids)
            for cid in canon_ids:
                if cid:
                    pairs.add((task_id, cid))
    return sorted(pairs)


def build_paper_evidence_packet(
    backend: SnapshotBackend,
    paper_id: str,
    *,
    max_chars: int = MAX_FULLTEXT_PROMPT_CHARS,
) -> Dict[str, Any]:
    """Assemble metadata and full `citelode-html-v2` section text (or abstract fallback) for blind review."""
    canon_id = backend._canonical(paper_id)
    meta_map = backend.get_papers_batch([canon_id])
    if canon_id not in meta_map:
        meta_map.update(backend.resolve_papers([canon_id]))
    node = meta_map.get(canon_id)

    passages_res = backend.get_paper_passages(canon_id)
    non_empty = [p for p in passages_res.items if (p.text or "").strip()]
    has_fulltext = any(p.source_scope == PassageSourceScope.FULLTEXT for p in non_empty)

    if has_fulltext:
        text_scope = "fulltext"
        ft_passages = [p for p in non_empty if p.source_scope == PassageSourceScope.FULLTEXT]
    elif non_empty:
        text_scope = "abstract_only"
        ft_passages = non_empty
    elif node and (node.abstract or "").strip():
        text_scope = "abstract_only"
        ft_passages = []
    else:
        text_scope = "unavailable"
        ft_passages = []

    sections_rendered: List[str] = []
    grouped_header: Optional[str] = None
    buf: List[str] = []
    for p in ft_passages:
        sec = p.section_title or "Untitled Section"
        if sec != grouped_header:
            if grouped_header is not None and buf:
                sections_rendered.append(f"### [{grouped_header}]\n" + "\n".join(buf))
            grouped_header = sec
            buf = [p.text.strip()]
        else:
            buf.append(p.text.strip())
    if grouped_header is not None and buf:
        sections_rendered.append(f"### [{grouped_header}]\n" + "\n".join(buf))

    full_body = "\n\n".join(sections_rendered)
    truncated_for_prompt = False
    if len(full_body) > max_chars:
        truncated_for_prompt = True
        head_budget = int(max_chars * 0.72)
        tail_budget = max_chars - head_budget - 120
        full_body = (
            full_body[:head_budget]
            + "\n\n[... middle appendix/proof passages omitted for length ...]\n\n"
            + full_body[-tail_budget:]
        )

    return {
        "paper_id": canon_id,
        "exists_in_snapshot": node is not None,
        "title": node.title if node else canon_id,
        "authors": list(node.authors[:8]) if node else [],
        "year": node.year if node else None,
        "venue": node.venue if node else "",
        "work_type": node.work_type if node else "",
        "abstract": node.abstract if node else "",
        "text_scope": text_scope,
        "passage_count": len(ft_passages),
        "prompt_body_truncated": truncated_for_prompt,
        "rendered_sections_text": full_body,
    }


def _extract_judge_json(text: str) -> Dict[str, Any]:
    if not text:
        raise ValueError("Empty judge response")
    decoder = json.JSONDecoder()
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for pos in reversed(starts):
        snippet = text[pos:]
        if '"verdict"' not in snippet:
            continue
        try:
            obj, _ = decoder.raw_decode(snippet)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("verdict") in JUDGMENT_LABELS:
            return obj
    raise ValueError(f"Could not parse valid verdict JSON from judge output: {text[:300]!r}")


def format_blind_judge_prompt(task: AgenticTaskSpec, packet: Mapping[str, Any]) -> str:
    cond_lines = "\n".join(
        f"- C{idx}: {cond}" for idx, cond in enumerate(task.conditions, start=1)
    )
    lines = [
        "## Research Task Specification",
        f"Task Prompt: {task.prompt}",
        "Required Conditions (ALL must hold in the paper's OWN proposed method & experiments):",
        cond_lines,
        "",
        "## Candidate Paper Metadata (Blind Item)",
        f"- Title: {packet.get('title')}",
        f"- Year / Venue / Type: {packet.get('year') or 'n.d.'} | {packet.get('venue') or 'unknown'} | {packet.get('work_type') or 'article'}",
        f"- Authors: {', '.join(packet.get('authors') or []) or 'unknown'}",
        f"- Text Scope Available in Snapshot: `{packet.get('text_scope')}` (passages={packet.get('passage_count')})",
        "",
        "### Abstract",
        str(packet.get("abstract") or "(No abstract available.)"),
    ]
    if packet.get("rendered_sections_text"):
        lines.extend(
            [
                "",
                "### Hierarchical Full-Text Sections (`citelode-html-v2`)",
                str(packet["rendered_sections_text"]),
            ]
        )
    else:
        lines.extend(
            [
                "",
                "### Full-Text Status",
                "(No full-text HTML sections available in snapshot; evaluate strictly under `text_scope` rules.)",
            ]
        )
    return "\n".join(lines)


JudgeCallable = Callable[[AgenticTaskSpec, Mapping[str, Any]], Dict[str, Any]]


def invoke_airgapped_host_judge(
    task: AgenticTaskSpec,
    packet: Mapping[str, Any],
    *,
    judge_driver: str = "claude",
    model: Optional[str] = None,
    timeout_sec: float = 300.0,
    environ: Optional[Mapping[str, str]] = None,
    system_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """Run toolless, MCP-isolated Claude or Codex judge in a fresh empty `/tmp` directory."""
    if not packet.get("exists_in_snapshot") and packet.get("text_scope") == "unavailable":
        return {
            "verdict": "UNVERIFIABLE_ABS_ONLY",
            "is_survey_or_review": False,
            "condition_checks": [
                {
                    "condition": f"C{i}: {c}",
                    "status": "UNVERIFIABLE_FROM_ABSTRACT",
                    "section_title": "Unavailable",
                    "verbatim_quote": "",
                }
                for i, c in enumerate(task.conditions, start=1)
            ],
            "rationale": "Paper metadata and text are absent from the frozen snapshot; cannot verify conditions.",
            "judge_model_id": "deterministic_unavailable_guard",
        }

    if judge_driver not in ("claude", "codex"):
        raise ValueError(f"Unsupported judge_driver: {judge_driver!r}")
    env_map = dict(os.environ if environ is None else environ)
    cli_bin = resolve_host_cli_binary(judge_driver, env_map)  # type: ignore[arg-type]
    child_env = {k: v for k, v in env_map.items() if k != "CLAUDECODE"}
    prompt = format_blind_judge_prompt(task, packet)
    judge_system_prompt = system_prompt or BLIND_POOL_JUDGE_SYSTEM_PROMPT

    last_err: Optional[Exception] = None
    for attempt in range(3):
        with tempfile.TemporaryDirectory(prefix=f"citelode_e3_blind_{judge_driver}_") as tmp_str:
            tmp_dir = Path(tmp_str)
            out_file = tmp_dir / "stdout.txt"
            err_file = tmp_dir / "stderr.txt"
            if judge_driver == "claude":
                empty_mcp = tmp_dir / "empty.json"
                empty_mcp.write_text('{"mcpServers": {}}', encoding="utf-8")
                argv = [
                    cli_bin,
                    "-p",
                    "--output-format",
                    "json",
                    "--no-session-persistence",
                    "--strict-mcp-config",
                    "--mcp-config",
                    str(empty_mcp),
                    "--tools",
                    "",
                    "--system-prompt",
                    judge_system_prompt,
                    "--max-turns",
                    "1",
                ]
                if model:
                    argv.extend(["--model", model])
                argv.append(prompt)
            else:
                combined_prompt = f"{judge_system_prompt}\n\n---\n\n{prompt}"
                argv = [
                    cli_bin,
                    "exec",
                    "--json",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "-C",
                    str(tmp_dir),
                    "-c",
                    "mcp_servers={}",
                    "-c",
                    'web_search="disabled"',
                    "-c",
                    'model_reasoning_effort="medium"',
                ]
                if model:
                    argv.extend(["-m", model])
                argv.append(combined_prompt)
            try:
                with out_file.open("w+", encoding="utf-8") as f_out, err_file.open(
                    "w+", encoding="utf-8"
                ) as f_err:
                    proc = subprocess.Popen(
                        argv,
                        cwd=str(tmp_dir),
                        env=child_env,
                        stdin=subprocess.DEVNULL,
                        stdout=f_out,
                        stderr=f_err,
                        text=True,
                        start_new_session=True,
                    )
                    try:
                        proc.wait(timeout=timeout_sec)
                    except subprocess.TimeoutExpired as te:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except OSError:
                            proc.kill()
                        proc.wait(timeout=5)
                        raise RuntimeError(f"timed out after {timeout_sec}s") from te
                stdout_txt = out_file.read_text(encoding="utf-8", errors="replace")
                parsed_cli = (
                    _parse_claude_cli_output(stdout_txt)
                    if judge_driver == "claude"
                    else _parse_codex_cli_output(stdout_txt)
                )
                if parsed_cli.get("is_error"):
                    raise RuntimeError(str(parsed_cli.get("error_message") or "judge error"))
                verdict_obj = _extract_judge_json(str(parsed_cli.get("final_text") or ""))
                verdict_obj["judge_driver"] = judge_driver
                verdict_obj["judge_model_id"] = parsed_cli.get("model_id") or model or judge_driver
                verdict_obj["judge_prompt_tokens"] = parsed_cli.get("prompt_tokens")
                verdict_obj["judge_completion_tokens"] = parsed_cli.get("completion_tokens")
                return verdict_obj
            except Exception as exc:
                last_err = exc
                if attempt == 2:
                    raise RuntimeError(
                        f"Blind judge failed for ({task.task_id}, {packet.get('paper_id')}): {exc}"
                    ) from exc
    raise RuntimeError(str(last_err))


def _mean_std(values: Sequence[float]) -> Dict[str, Optional[float]]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    m = mean(vals)
    sd = stdev(vals) if len(vals) >= 2 else 0.0
    return {"mean": round(m, 4), "std": round(sd, 4), "n": len(vals)}


def _paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    samples: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    clean = [float(d) for d in deltas if d is not None and math.isfinite(float(d))]
    if not clean:
        return {"mean_delta": None, "ci95": [None, None], "n_units": 0, "exact_signflip_p": None}
    m = mean(clean)
    if len(clean) == 1:
        return {"mean_delta": round(m, 4), "ci95": [round(m, 4), round(m, 4)], "n_units": 1, "exact_signflip_p": 1.0}
    rng = random.Random(seed)
    n = len(clean)
    boot = sorted(mean(clean[rng.randrange(n)] for _ in range(n)) for _ in range(samples))
    lo = boot[int(0.025 * (samples - 1))]
    hi = boot[int(0.975 * (samples - 1))]
    exact_p = None
    if n <= 20:
        observed = abs(sum(clean) / n)
        extreme = 0
        for signs in itertools.product((1.0, -1.0), repeat=n):
            stat = abs(sum(sign * d for sign, d in zip(signs, clean)) / n)
            if stat >= observed - 1e-12:
                extreme += 1
        exact_p = extreme / (2 ** n)
    return {
        "mean_delta": round(m, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "n_units": n,
        "exact_signflip_p": exact_p,
    }


def evaluate_pooled_e3_runs(
    agentic_summary: Mapping[str, Any],
    tasks: Sequence[AgenticTaskSpec],
    snapshot_dir: str | Path,
    output_dir: str | Path,
    *,
    judge_fn: Optional[JudgeCallable] = None,
    judge_driver: str = "claude",
    workers: int = 4,
    model: Optional[str] = None,
    timeout_sec: float = 300.0,
    resume: bool = True,
) -> Dict[str, Any]:
    """
    Execute full pooled blind Cranfield audit and compute per-repeat `Mean ± Std` + paired deltas.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_path / "pool_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    task_map = {t.task_id: t for t in tasks}
    pool_pairs = extract_blind_candidate_pool(agentic_summary, snapshot_dir)

    # 1. Precompute deterministic keyword top seeds & 1-hop neighborhoods per task
    task_seed_info: Dict[str, Dict[str, Any]] = {}
    packets: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with SnapshotBackend(snapshot_dir) as backend:
        for t in tasks:
            kw_seeds, one_hop_adj = compute_task_keyword_seeds_and_one_hop(backend, t)
            task_seed_info[t.task_id] = {
                "keyword_top_seeds": kw_seeds,
                "adjacent_set": one_hop_adj,
            }
        for task_id, cid in pool_pairs:
            if task_id not in task_map:
                continue
            packets[(task_id, cid)] = build_paper_evidence_packet(backend, cid)

    eff_judge: JudgeCallable = judge_fn or (
        lambda t, pkt: invoke_airgapped_host_judge(
            t,
            pkt,
            judge_driver=judge_driver,
            model=model,
            timeout_sec=timeout_sec,
        )
    )

    judgments_by_pair: Dict[Tuple[str, str], Dict[str, Any]] = {}
    progress_lock = threading.Lock()
    done_cnt = [0]
    work_pairs = [pair for pair in pool_pairs if pair in packets]
    total_pairs = len(work_pairs)

    def _judge_one(pair: Tuple[str, str]) -> Tuple[Tuple[str, str], Dict[str, Any]]:
        task_id, cid = pair
        safe_cid = re.sub(r"[^A-Za-z0-9_.\-]", "_", cid)
        ckpt_file = ckpt_dir / f"{task_id}__{safe_cid}.json"
        if resume and ckpt_file.is_file():
            try:
                cached_j = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if cached_j.get("verdict") in JUDGMENT_LABELS:
                    with progress_lock:
                        done_cnt[0] += 1
                    return pair, cached_j
            except Exception:
                pass

        pkt = packets[pair]
        verdict_data = eff_judge(task_map[task_id], pkt)
        verdict = str(verdict_data.get("verdict") or "")
        if verdict not in JUDGMENT_LABELS:
            raise ValueError(f"Invalid verdict {verdict!r} for {pair}")
        adj_set = task_seed_info[task_id]["adjacent_set"]
        merged_entry = {
            "task_id": task_id,
            "paper_id": cid,
            "title": pkt["title"],
            "year": pkt["year"],
            "venue": pkt["venue"],
            "work_type": pkt["work_type"],
            "text_scope": pkt["text_scope"],
            "passage_count": pkt["passage_count"],
            "is_non_adjacent_blind_spot": cid not in adj_set,
            "verdict": verdict,
            "is_survey_or_review": bool(verdict_data.get("is_survey_or_review", False)),
            "condition_checks": verdict_data.get("condition_checks") or [],
            "rationale": str(verdict_data.get("rationale") or ""),
            "judge_model_id": verdict_data.get("judge_model_id"),
        }
        ckpt_file.write_text(
            json.dumps(merged_entry, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with progress_lock:
            done_cnt[0] += 1
            if judge_fn is None and total_pairs > 1:
                print(
                    f"[e3_pool_audit {done_cnt[0]}/{total_pairs}] {task_id} | {cid} "
                    f"({pkt['text_scope']}) -> {verdict}"
                    + (" [BLIND_SPOT]" if merged_entry["is_non_adjacent_blind_spot"] else ""),
                    file=sys.stderr,
                    flush=True,
                )
        return pair, merged_entry

    if workers <= 1 or total_pairs <= 1:
        for p in work_pairs:
            k, v = _judge_one(p)
            judgments_by_pair[k] = v
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_judge_one, p) for p in work_pairs]
            for fut in as_completed(futs):
                k, v = fut.result()
                judgments_by_pair[k] = v

    # 2. Build per-task ground-truth sets from pooled blind judgments
    valid_by_task: Dict[str, Set[str]] = {t.task_id: set() for t in tasks}
    blind_spot_valid_by_task: Dict[str, Set[str]] = {t.task_id: set() for t in tasks}
    trap_by_task: Dict[str, Set[str]] = {t.task_id: set() for t in tasks}
    for (task_id, cid), j in judgments_by_pair.items():
        if j["verdict"] == "STRICT_VALID":
            valid_by_task[task_id].add(cid)
            if j["is_non_adjacent_blind_spot"]:
                blind_spot_valid_by_task[task_id].add(cid)
        elif j["verdict"] == "MISATTRIBUTION_TRAP":
            trap_by_task[task_id].add(cid)

    # 3. Canonicalize every run's recommendations and score per-run metrics
    runs_scored: List[Dict[str, Any]] = []
    with SnapshotBackend(snapshot_dir) as backend:
        for run in agentic_summary.get("runs", []):
            task_id = str(run.get("task_id") or "")
            if task_id not in task_map:
                continue
            arm = str(run.get("arm") or "")
            repeat_idx = int(run.get("repeat_index") or 0)
            rec_ids = canonicalize_paper_ids(backend, run.get("recommended_ids") or [])
            v_set = valid_by_task[task_id]
            bs_set = blind_spot_valid_by_task[task_id]
            t_set = trap_by_task[task_id]

            n_rec = len(rec_ids)
            valid_hits = [pid for pid in rec_ids if pid in v_set]
            bs_valid_hits = [pid for pid in rec_ids if pid in bs_set]
            trap_hits = [pid for pid in rec_ids if pid in t_set]
            partial_hits = [
                pid
                for pid in rec_ids
                if judgments_by_pair.get((task_id, pid), {}).get("verdict") == "PARTIAL_ONLY"
            ]
            unverif_hits = [
                pid
                for pid in rec_ids
                if judgments_by_pair.get((task_id, pid), {}).get("verdict")
                == "UNVERIFIABLE_ABS_ONLY"
            ]

            strict_prec = (len(valid_hits) / n_rec) if n_rec > 0 else 0.0
            top5 = rec_ids[:5]
            prec_at_5 = (
                sum(1 for pid in top5 if pid in v_set) / len(top5) if top5 else 0.0
            )
            trap_rate = (len(trap_hits) / n_rec) if n_rec > 0 else 0.0
            pooled_rec = (len(valid_hits) / len(v_set)) if v_set else None
            strict_f1 = (
                (2 * strict_prec * pooled_rec / (strict_prec + pooled_rec))
                if (pooled_rec is not None and (strict_prec + pooled_rec) > 0)
                else (0.0 if pooled_rec is not None else None)
            )
            bs_rec = (len(bs_valid_hits) / len(bs_set)) if bs_set else None

            runs_scored.append(
                {
                    "task_id": task_id,
                    "arm": arm,
                    "repeat_index": repeat_idx,
                    "completed": bool(run.get("completed")),
                    "turns": int(run.get("turns") or 0),
                    "elapsed_ms": float(run.get("elapsed_ms") or 0.0),
                    "payload_tokens_total": int(run.get("payload_tokens_total") or 0),
                    "payload_tokens_exploration": int(run.get("payload_tokens_exploration") or 0),
                    "payload_tokens_verification": int(run.get("payload_tokens_verification") or 0),
                    "api_total_tokens": run.get("api_total_tokens")
                    if run.get("api_total_tokens") is not None
                    else int(run.get("cumulative_conversation_tokens") or 0),
                    "recommended_ids": rec_ids,
                    "recommended_count": n_rec,
                    "strict_valid_ids": valid_hits,
                    "strict_valid_count": len(valid_hits),
                    "blind_spot_valid_ids": bs_valid_hits,
                    "blind_spot_valid_count": len(bs_valid_hits),
                    "misattribution_trap_ids": trap_hits,
                    "misattribution_trap_count": len(trap_hits),
                    "partial_only_count": len(partial_hits),
                    "unverifiable_abs_only_count": len(unverif_hits),
                    "strict_precision": round(strict_prec, 4),
                    "precision_at_5": round(prec_at_5, 4),
                    "misattribution_trap_rate": round(trap_rate, 4),
                    "pooled_recall": round(pooled_rec, 4) if pooled_rec is not None else None,
                    "strict_f1": round(strict_f1, 4) if strict_f1 is not None else None,
                    "blind_spot_recall": round(bs_rec, 4) if bs_rec is not None else None,
                }
            )

    # 4. Aggregate per-(arm, repeat) across the 8 tasks, then compute Mean ± Std across repeats
    arm_order = [
        a
        for a in ("b0", "b1", "ours_no_sec_weight", "ours_full")
        if any(r["arm"] == a for r in runs_scored)
    ]
    for r in runs_scored:
        if r["arm"] not in arm_order:
            arm_order.append(r["arm"])

    arm_metrics: Dict[str, Any] = {}
    per_task_arm_means: Dict[Tuple[str, str], Dict[str, float]] = {}

    for arm in arm_order:
        arm_runs = [r for r in runs_scored if r["arm"] == arm]
        repeat_indices = sorted({r["repeat_index"] for r in arm_runs})
        rep_macro_prec: List[float] = []
        rep_micro_prec: List[float] = []
        rep_p5: List[float] = []
        rep_trap_rate: List[float] = []
        rep_micro_trap_rate: List[float] = []
        rep_recall: List[float] = []
        rep_f1: List[float] = []
        rep_bs_count: List[float] = []
        rep_bs_recall: List[float] = []
        rep_comp: List[float] = []
        rep_turns: List[float] = []
        rep_payload_tok: List[float] = []
        rep_exp_tok: List[float] = []
        rep_ver_tok: List[float] = []
        rep_api_tok: List[float] = []
        rep_tok_per_valid: List[float] = []
        rep_valid_total: List[float] = []
        rep_trap_total: List[float] = []

        for rep in repeat_indices:
            sub = [r for r in arm_runs if r["repeat_index"] == rep]
            if not sub:
                continue
            tot_rec = sum(r["recommended_count"] for r in sub)
            tot_val = sum(r["strict_valid_count"] for r in sub)
            tot_trap = sum(r["misattribution_trap_count"] for r in sub)
            tot_bs = sum(r["blind_spot_valid_count"] for r in sub)
            tot_api = sum(float(r["api_total_tokens"] or 0) for r in sub)

            rep_macro_prec.append(mean(r["strict_precision"] for r in sub))
            rep_micro_prec.append((tot_val / tot_rec) if tot_rec > 0 else 0.0)
            rep_p5.append(mean(r["precision_at_5"] for r in sub))
            rep_trap_rate.append(mean(r["misattribution_trap_rate"] for r in sub))
            rep_micro_trap_rate.append((tot_trap / tot_rec) if tot_rec > 0 else 0.0)

            recs_defined = [r["pooled_recall"] for r in sub if r["pooled_recall"] is not None]
            if recs_defined:
                rep_recall.append(mean(recs_defined))
            f1s_defined = [r["strict_f1"] for r in sub if r["strict_f1"] is not None]
            if f1s_defined:
                rep_f1.append(mean(f1s_defined))
            bs_defined = [r["blind_spot_recall"] for r in sub if r["blind_spot_recall"] is not None]
            if bs_defined:
                rep_bs_recall.append(mean(bs_defined))

            rep_bs_count.append(float(tot_bs))
            rep_valid_total.append(float(tot_val))
            rep_trap_total.append(float(tot_trap))
            rep_comp.append(mean(1.0 if r["completed"] else 0.0 for r in sub))
            rep_turns.append(mean(r["turns"] for r in sub))
            rep_payload_tok.append(mean(r["payload_tokens_total"] for r in sub))
            rep_exp_tok.append(mean(r["payload_tokens_exploration"] for r in sub))
            rep_ver_tok.append(mean(r["payload_tokens_verification"] for r in sub))
            rep_api_tok.append(mean(float(r["api_total_tokens"] or 0) for r in sub))
            if tot_val > 0:
                rep_tok_per_valid.append(tot_api / tot_val)

        # Also store task-averaged metrics across repeats for paired task-level bootstrap
        for t in tasks:
            t_sub = [r for r in arm_runs if r["task_id"] == t.task_id]
            if not t_sub:
                continue
            per_task_arm_means[(arm, t.task_id)] = {
                "strict_precision": mean(r["strict_precision"] for r in t_sub),
                "precision_at_5": mean(r["precision_at_5"] for r in t_sub),
                "misattribution_trap_rate": mean(r["misattribution_trap_rate"] for r in t_sub),
                "pooled_recall": mean(
                    [r["pooled_recall"] for r in t_sub if r["pooled_recall"] is not None]
                )
                if any(r["pooled_recall"] is not None for r in t_sub)
                else float("nan"),
                "strict_f1": mean([r["strict_f1"] for r in t_sub if r["strict_f1"] is not None])
                if any(r["strict_f1"] is not None for r in t_sub)
                else float("nan"),
                "blind_spot_recall": mean(
                    [r["blind_spot_recall"] for r in t_sub if r["blind_spot_recall"] is not None]
                )
                if any(r["blind_spot_recall"] is not None for r in t_sub)
                else float("nan"),
            }

        total_rec_all = sum(r["recommended_count"] for r in arm_runs)
        total_val_all = sum(r["strict_valid_count"] for r in arm_runs)
        total_trap_all = sum(r["misattribution_trap_count"] for r in arm_runs)
        total_part_all = sum(r["partial_only_count"] for r in arm_runs)
        total_unv_all = sum(r["unverifiable_abs_only_count"] for r in arm_runs)

        arm_metrics[arm] = {
            "sessions": len(arm_runs),
            "repeats": len(repeat_indices),
            "strict_precision": _mean_std(rep_macro_prec),
            "micro_strict_precision": _mean_std(rep_micro_prec),
            "precision_at_5": _mean_std(rep_p5),
            "misattribution_trap_rate": _mean_std(rep_trap_rate),
            "micro_misattribution_trap_rate": _mean_std(rep_micro_trap_rate),
            "pooled_recall": _mean_std(rep_recall),
            "strict_f1": _mean_std(rep_f1),
            "blind_spot_valid_count_per_repeat": _mean_std(rep_bs_count),
            "blind_spot_recall": _mean_std(rep_bs_recall),
            "strict_valid_count_per_repeat": _mean_std(rep_valid_total),
            "misattribution_trap_count_per_repeat": _mean_std(rep_trap_total),
            "completion_rate": _mean_std(rep_comp),
            "avg_turns": _mean_std(rep_turns),
            "avg_payload_tokens_total": _mean_std(rep_payload_tok),
            "avg_payload_tokens_exploration": _mean_std(rep_exp_tok),
            "avg_payload_tokens_verification": _mean_std(rep_ver_tok),
            "avg_api_conversation_tokens": _mean_std(rep_api_tok),
            "api_tokens_per_strict_valid_paper": _mean_std(rep_tok_per_valid),
            "pooled_verdict_totals_across_all_sessions": {
                "total_recommendations": total_rec_all,
                "STRICT_VALID": total_val_all,
                "MISATTRIBUTION_TRAP": total_trap_all,
                "PARTIAL_ONLY": total_part_all,
                "UNVERIFIABLE_ABS_ONLY": total_unv_all,
                "unique_strict_valid_across_repeats": len(
                    {(r["task_id"], pid) for r in arm_runs for pid in r["strict_valid_ids"]}
                ),
                "unique_blind_spot_valid_across_repeats": len(
                    {(r["task_id"], pid) for r in arm_runs for pid in r["blind_spot_valid_ids"]}
                ),
            },
        }

    # 5. Paired ablation deltas (right minus left across tasks)
    ablation_pairs = [
        ("b0", "b1"),
        ("b1", "ours_no_sec_weight"),
        ("ours_no_sec_weight", "ours_full"),
        ("b1", "ours_full"),
        ("b0", "ours_full"),
    ]
    paired_deltas: List[Dict[str, Any]] = []
    for left, right in ablation_pairs:
        if left not in arm_metrics or right not in arm_metrics:
            continue
        for metric_key in (
            "strict_precision",
            "precision_at_5",
            "misattribution_trap_rate",
            "pooled_recall",
            "strict_f1",
            "blind_spot_recall",
        ):
            deltas = []
            for t in tasks:
                l_val = per_task_arm_means.get((left, t.task_id), {}).get(metric_key)
                r_val = per_task_arm_means.get((right, t.task_id), {}).get(metric_key)
                if (
                    l_val is not None
                    and r_val is not None
                    and math.isfinite(l_val)
                    and math.isfinite(r_val)
                ):
                    deltas.append(r_val - l_val)
            ci_info = _paired_bootstrap_ci(deltas)
            paired_deltas.append(
                {
                    "pair": f"{left} -> {right}",
                    "left": left,
                    "right": right,
                    "metric": metric_key,
                    **ci_info,
                }
            )

    # 6. Export audit CSV, summary CSV/MD, and full JSON
    audit_csv_path = out_path / "pool_audit_sheet.csv"
    audit_fields = [
        "task_id",
        "paper_id",
        "title",
        "year",
        "venue",
        "work_type",
        "text_scope",
        "passage_count",
        "is_non_adjacent_blind_spot",
        "verdict",
        "is_survey_or_review",
        "c1_status",
        "c2_status",
        "c3_status",
        "evidence_quotes",
        "rationale",
    ]
    with audit_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=audit_fields)
        writer.writeheader()
        for pair in sorted(judgments_by_pair):
            j = judgments_by_pair[pair]
            checks = j.get("condition_checks") or []
            statuses = [
                str(checks[i].get("status") or "") if i < len(checks) else "" for i in range(3)
            ]
            quotes = " || ".join(
                f"[{c.get('section_title', '')}] {c.get('verbatim_quote', '')}"
                for c in checks
                if isinstance(c, Mapping) and c.get("verbatim_quote")
            )
            writer.writerow(
                {
                    "task_id": j["task_id"],
                    "paper_id": j["paper_id"],
                    "title": j["title"],
                    "year": j["year"] or "",
                    "venue": j["venue"],
                    "work_type": j["work_type"],
                    "text_scope": j["text_scope"],
                    "passage_count": j["passage_count"],
                    "is_non_adjacent_blind_spot": int(bool(j["is_non_adjacent_blind_spot"])),
                    "verdict": j["verdict"],
                    "is_survey_or_review": int(bool(j["is_survey_or_review"])),
                    "c1_status": statuses[0],
                    "c2_status": statuses[1],
                    "c3_status": statuses[2],
                    "evidence_quotes": quotes,
                    "rationale": j["rationale"],
                }
            )

    _export_e3_summary_tables(arm_order, arm_metrics, paired_deltas, out_path)

    verdict_counts = {lbl: 0 for lbl in JUDGMENT_LABELS}
    for j in judgments_by_pair.values():
        verdict_counts[j["verdict"]] += 1

    result_payload = {
        "schema_version": 1,
        "protocol": {
            "evaluation_paradigm": "TREC_pooled_blind_fulltext_cranfield_audit",
            "judge_isolation": "airgapped_empty_tmp_cwd_strict_empty_mcp_no_tools",
            "blindness": "arm_identity_frequency_rank_and_agent_prose_stripped",
            "non_adjacent_blind_spot_definition": (
                "STRICT_VALID paper outside the task's top keyword search seeds and having "
                "zero 1-hop incoming or outgoing citation links to any top keyword seed."
            ),
            "task_count": len(tasks),
            "pooled_unique_task_paper_pairs": len(judgments_by_pair),
            "pooled_verdict_distribution": verdict_counts,
            "pooled_strict_valid_per_task": {t.task_id: sorted(valid_by_task[t.task_id]) for t in tasks},
            "pooled_blind_spot_valid_per_task": {
                t.task_id: sorted(blind_spot_valid_by_task[t.task_id]) for t in tasks
            },
            "task_keyword_top_seeds": {
                tid: info["keyword_top_seeds"] for tid, info in task_seed_info.items()
            },
        },
        "arm_summary": arm_metrics,
        "paired_ablation_deltas": paired_deltas,
        "scored_runs": runs_scored,
        "judgments": [judgments_by_pair[k] for k in sorted(judgments_by_pair)],
    }
    (out_path / "pool_judgments.json").write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result_payload


def _fmt_ms_pct(stat: Mapping[str, Any]) -> str:
    m, s = stat.get("mean"), stat.get("std")
    if m is None:
        return "—"
    return f"{m * 100:.1f}% ± {(s or 0.0) * 100:.1f}%"


def _fmt_ms_num(stat: Mapping[str, Any], digits: int = 1) -> str:
    m, s = stat.get("mean"), stat.get("std")
    if m is None:
        return "—"
    return f"{m:.{digits}f} ± {(s or 0.0):.{digits}f}"


def _export_e3_summary_tables(
    arm_order: Sequence[str],
    arm_metrics: Mapping[str, Any],
    paired_deltas: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    csv_fields = [
        "arm",
        "sessions",
        "repeats",
        "strict_precision_mean",
        "strict_precision_std",
        "micro_strict_precision_mean",
        "precision_at_5_mean",
        "precision_at_5_std",
        "misattribution_trap_rate_mean",
        "misattribution_trap_rate_std",
        "pooled_recall_mean",
        "pooled_recall_std",
        "strict_f1_mean",
        "strict_f1_std",
        "blind_spot_valid_count_mean",
        "blind_spot_valid_count_std",
        "blind_spot_recall_mean",
        "blind_spot_recall_std",
        "completion_rate_mean",
        "avg_turns_mean",
        "avg_payload_tokens_mean",
        "avg_api_tokens_mean",
        "api_tokens_per_strict_valid_mean",
    ]
    with (out_path / "e3_v2_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for arm in arm_order:
            m = arm_metrics[arm]
            writer.writerow(
                {
                    "arm": arm,
                    "sessions": m["sessions"],
                    "repeats": m["repeats"],
                    "strict_precision_mean": m["strict_precision"]["mean"],
                    "strict_precision_std": m["strict_precision"]["std"],
                    "micro_strict_precision_mean": m["micro_strict_precision"]["mean"],
                    "precision_at_5_mean": m["precision_at_5"]["mean"],
                    "precision_at_5_std": m["precision_at_5"]["std"],
                    "misattribution_trap_rate_mean": m["misattribution_trap_rate"]["mean"],
                    "misattribution_trap_rate_std": m["misattribution_trap_rate"]["std"],
                    "pooled_recall_mean": m["pooled_recall"]["mean"],
                    "pooled_recall_std": m["pooled_recall"]["std"],
                    "strict_f1_mean": m["strict_f1"]["mean"],
                    "strict_f1_std": m["strict_f1"]["std"],
                    "blind_spot_valid_count_mean": m["blind_spot_valid_count_per_repeat"]["mean"],
                    "blind_spot_valid_count_std": m["blind_spot_valid_count_per_repeat"]["std"],
                    "blind_spot_recall_mean": m["blind_spot_recall"]["mean"],
                    "blind_spot_recall_std": m["blind_spot_recall"]["std"],
                    "completion_rate_mean": m["completion_rate"]["mean"],
                    "avg_turns_mean": m["avg_turns"]["mean"],
                    "avg_payload_tokens_mean": m["avg_payload_tokens_total"]["mean"],
                    "avg_api_tokens_mean": m["avg_api_conversation_tokens"]["mean"],
                    "api_tokens_per_strict_valid_mean": m["api_tokens_per_strict_valid_paper"][
                        "mean"
                    ],
                }
            )

    lines = [
        "# E3 v2 Four-Arm Pooled Blind Full-Text Evaluation Summary (`Mean ± Std` across repeats)",
        "",
        "## 1. Accuracy, Anti-Misattribution & Blind-Spot Discovery",
        "",
        "| Arm | Strict Precision | Precision@5 | Misattribution Trap Rate | Pooled Recall | Strict F1 | Blind-Spot Valid / Repeat | Blind-Spot Recall |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arm_order:
        m = arm_metrics[arm]
        lines.append(
            f"| `{arm}` | {_fmt_ms_pct(m['strict_precision'])} | {_fmt_ms_pct(m['precision_at_5'])} | "
            f"{_fmt_ms_pct(m['misattribution_trap_rate'])} | {_fmt_ms_pct(m['pooled_recall'])} | "
            f"{_fmt_ms_num(m['strict_f1'], 3)} | {_fmt_ms_num(m['blind_spot_valid_count_per_repeat'], 2)} | "
            f"{_fmt_ms_pct(m['blind_spot_recall'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. Completion & Token Efficiency",
            "",
            "| Arm | Completion (25t) | Avg Turns | Payload Tokens | API Conversation Tokens | API Tokens / Valid Paper |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm in arm_order:
        m = arm_metrics[arm]
        lines.append(
            f"| `{arm}` | {_fmt_ms_pct(m['completion_rate'])} | {_fmt_ms_num(m['avg_turns'], 1)} | "
            f"{_fmt_ms_num(m['avg_payload_tokens_total'], 0)} | {_fmt_ms_num(m['avg_api_conversation_tokens'], 0)} | "
            f"{_fmt_ms_num(m['api_tokens_per_strict_valid_paper'], 0)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Paired Task-Level Ablation Deltas (Right minus Left, Bootstrap CI + exact sign-flip p)",
            "",
            "| Ablation Step | Metric | Mean Delta | 95% CI | Exact sign-flip p | Tasks |",
            "| :--- | :--- | ---: | :--- | ---: | ---: |",
        ]
    )
    for d in paired_deltas:
        if d["mean_delta"] is None:
            continue
        exact_p = d.get("exact_signflip_p")
        exact_p_text = f"{exact_p:.4f}" if exact_p is not None else "n/a"
        lines.append(
            f"| `{d['pair']}` | `{d['metric']}` | {d['mean_delta']:+.4f} | "
            f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {exact_p_text} | {d['n_units']} |"
        )
    (out_path / "e3_v2_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agentic-summary", type=Path, required=True)
    parser.add_argument("--tasks-file", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--judge-driver", choices=("claude", "codex"), default="claude")
    parser.add_argument("--model", default=None)
    parser.add_argument("--timeout-sec", type=float, default=300.0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    summary_data = json.loads(args.agentic_summary.read_text(encoding="utf-8"))
    tasks = load_tasks_from_file(args.tasks_file)
    result = evaluate_pooled_e3_runs(
        summary_data,
        tasks,
        args.snapshot_dir,
        args.output_dir,
        judge_driver=args.judge_driver,
        workers=args.workers,
        model=args.model,
        timeout_sec=args.timeout_sec,
        resume=not args.no_resume,
    )
    print(json.dumps(result["arm_summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
