"""Pooled blind full-text adjudication for the E4 two-arm product comparison.

The audit pool is the de-identified union of task-level recommendations across
`bare_agent` and `ours_full`.  Evidence is acquired through LiveBackend
(OpenAlex/arXiv metadata plus arXiv HTML fulltext when available), then judged
by an air-gapped toolless Codex CLI in the E3 style.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import unescape
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from eval.run_agentic import (
    AgenticTaskSpec,
    _clean_raw_paper_identifier,
    canonicalize_paper_ids,
    load_tasks_from_file,
)
from eval.run_e3_pool_audit import (
    JUDGMENT_LABELS,
    invoke_airgapped_host_judge,
)
from src.contracts import PassageSourceScope
from src.servers._runtime import create_backend

MAX_FULLTEXT_PROMPT_CHARS = 75_000
VALID = "STRICT_VALID"
TRAP = "MISATTRIBUTION_TRAP"
PARTIAL = "PARTIAL_ONLY"
UNVERIFIABLE = "UNVERIFIABLE_ABS_ONLY"

E4_BLIND_POOL_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, rigorous senior computer-science peer reviewer conducting a blind "
    "literature adjudication.\n"
    "You are given a user literature request, required conditions, and one candidate paper's "
    "metadata plus full text when available (or explicitly marked abstract-only evidence). "
    "You do NOT know which system recommended the paper.\n\n"
    "Judge fit relative to the user's actual requested entity type. If the user asks for a "
    "dataset, resource, survey, system, theoretical result, or empirical analysis, do not reject "
    "the paper merely because it is not a new algorithm paper. Conversely, when the request is "
    "about a method or empirical result, verify the claim as the paper's OWN contribution.\n"
    "Distinguish the paper's own Method/Experiments/Resource contribution from baselines, "
    "Related Work, Background, and survey descriptions of other authors. Never treat a lexical "
    "match or baseline/prior-work mention as verified evidence for this paper.\n"
    "Classify into EXACTLY ONE category:\n"
    "  * `STRICT_VALID`: the paper itself satisfies ALL required conditions for the requested "
    "entity type, directly supported by supplied text.\n"
    "  * `MISATTRIBUTION_TRAP`: the apparent fit depends mainly on prior work/baselines/negative "
    "contrasts, or the paper violates an explicit boundary. A survey/review is a trap unless the "
    "user actually requested a survey/review/resource of that kind.\n"
    "  * `PARTIAL_ONLY`: the paper's own contribution addresses part of the request but genuinely "
    "omits or fails at least one required condition.\n"
    "  * `UNVERIFIABLE_ABS_ONLY`: available evidence is abstract-only or otherwise insufficient, "
    "the abstract does not already disqualify the paper, and at least one required condition "
    "cannot be confirmed.\n\n"
    "Respond ONLY with a single valid JSON object of the exact schema:\n"
    "```json\n"
    "{\n"
    '  "verdict": "STRICT_VALID | MISATTRIBUTION_TRAP | PARTIAL_ONLY | UNVERIFIABLE_ABS_ONLY",\n'
    '  "is_survey_or_review": false,\n'
    '  "condition_checks": [\n'
    '    {"condition": "C1 ...", "status": "MET_OWN_WORK | MENTIONED_ONLY_OTHER_OR_BASELINE | VIOLATED_OR_ABSENT | UNVERIFIABLE_FROM_ABSTRACT", "section_title": "exact section path or Abstract", "verbatim_quote": "short verbatim quote"}\n'
    "  ],\n"
    '  "rationale": "2-3 sentence rigorous justification referencing own-work vs baseline/survey evidence and entity type."\n'
    "}\n"
    "```"
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clean_fallback_ids(ids: Sequence[str]) -> List[str]:
    out: List[str] = []
    for raw in ids or []:
        clean = _clean_raw_paper_identifier(str(raw))
        if clean and clean not in out:
            out.append(clean)
    return out


def canonicalize_lenient(backend: Any, ids: Sequence[str]) -> Tuple[List[str], Dict[str, str]]:
    """Canonicalize IDs one at a time so one bad title/ID cannot discard the whole list."""
    out: List[str] = []
    warnings: Dict[str, str] = {}
    for raw in ids or []:
        raw_s = str(raw)
        try:
            canon = canonicalize_paper_ids(backend, [raw_s])
            val = canon[0] if canon else _clean_raw_paper_identifier(raw_s)
        except Exception as exc:  # adjudication must isolate bad candidates, not crash the batch
            val = _clean_raw_paper_identifier(raw_s)
            warnings[raw_s] = f"{type(exc).__name__}: {exc}"
        if val and val not in out:
            out.append(val)
    return out, warnings


def _fetch_bytes(url: str, cache_file: Path, *, timeout: float = 30.0) -> Optional[bytes]:
    if cache_file.is_file() and cache_file.stat().st_size > 0:
        return cache_file.read_bytes()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "citelode-e4-adjudication/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
    except Exception:
        return None
    if payload:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_bytes(payload)
    return payload or None


def web_pdf_candidate(paper_id: str) -> Optional[Tuple[str, str]]:
    """Return `(kind, pdf_url)` for ACL Anthology / CEUR web-native identifiers."""
    acl_id = None
    if paper_id.startswith("aclanthology:"):
        acl_id = paper_id.split(":", 1)[1].strip().strip("/")
    elif "aclanthology.org/" in paper_id:
        acl_id = paper_id.split("aclanthology.org/", 1)[1].strip().strip("/")
        acl_id = acl_id[:-4] if acl_id.endswith(".pdf") else acl_id
    if acl_id and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]*", acl_id):
        return "acl", f"https://aclanthology.org/{acl_id}.pdf"
    if paper_id.startswith("ceur-ws:"):
        rest = paper_id.split(":", 1)[1].strip().strip("/")
        if re.fullmatch(r"Vol-[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+", rest):
            return "ceur", f"https://ceur-ws.org/{rest}.pdf"
    return None


def acquire_web_pdf_evidence(paper_id: str, cache_root: Path) -> Optional[Dict[str, Any]]:
    cand = web_pdf_candidate(paper_id)
    if cand is None:
        return None
    kind, pdf_url = cand
    safe = re.sub(r"[^A-Za-z0-9_.\-]", "_", paper_id)
    pdf_path = cache_root / f"{safe}.pdf"
    payload = _fetch_bytes(pdf_url, pdf_path)
    if payload is None:
        return None
    txt_path = cache_root / f"{safe}.txt"
    if txt_path.is_file() and txt_path.stat().st_size > 0:
        text = txt_path.read_text(encoding="utf-8", errors="replace")
    else:
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
                tmp.write(payload)
                tmp.flush()
                proc = subprocess.run(
                    ["pdftotext", "-layout", tmp.name, "-"],
                    capture_output=True,
                    check=False,
                    timeout=45,
                )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            text = proc.stdout.decode("utf-8", errors="replace")
        except Exception:
            return None
        text = re.sub(r"\f", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) < 1000:
            return None
        txt_path.write_text(text, encoding="utf-8")
    title = paper_id
    authors: List[str] = []
    year = None
    venue = ""
    abstract = ""
    if kind == "acl":
        page_url = pdf_url[:-4] + "/"
        html_bytes = _fetch_bytes(page_url, cache_root / f"{safe}.html")
        if html_bytes:
            html = html_bytes.decode("utf-8", errors="replace")
            def meta(name: str) -> str:
                m = re.search(
                    rf'<meta[^>]+name=["\']{re.escape(name)}["\'][^>]+content=["\']([^"\']+)["\']',
                    html,
                    flags=re.IGNORECASE,
                )
                return unescape(m.group(1)).strip() if m else ""
            title = meta("citation_title") or title
            authors = [unescape(x).strip() for x in re.findall(r'<meta[^>]+name=["\']citation_author["\'][^>]+content=["\']([^"\']+)["\']', html, flags=re.IGNORECASE)]
            venue = meta("citation_conference_title") or meta("citation_journal_title")
            abstract = meta("citation_abstract")
            date = meta("citation_publication_date") or meta("citation_online_date")
            ym = re.search(r"(19|20)\d{2}", date)
            if ym:
                year = int(ym.group(0))
    return {
        "kind": kind,
        "pdf_url": pdf_url,
        "text": text,
        "title": title,
        "authors": authors[:8],
        "year": year,
        "venue": venue,
        "abstract": abstract,
    }


def build_live_evidence_packet(
    backend: Any,
    paper_id: str,
    *,
    max_chars: int = MAX_FULLTEXT_PROMPT_CHARS,
) -> Dict[str, Any]:
    """Build the E3-style blind evidence packet from LiveBackend metadata/passages."""
    node = None
    metadata_error = None
    passage_error = None
    try:
        node = backend.get_papers_batch([paper_id]).get(paper_id)
        if node is None:
            node = backend.resolve_papers([paper_id]).get(paper_id)
    except Exception as exc:
        metadata_error = f"{type(exc).__name__}: {exc}"

    passages = []
    try:
        passages = list(backend.get_paper_passages(paper_id).items)
    except Exception as exc:
        passage_error = f"{type(exc).__name__}: {exc}"

    non_empty = [p for p in passages if (p.text or "").strip()]
    has_fulltext = any(p.source_scope == PassageSourceScope.FULLTEXT for p in non_empty)
    if has_fulltext:
        text_scope = "fulltext"
        usable = [p for p in non_empty if p.source_scope == PassageSourceScope.FULLTEXT]
    elif non_empty:
        text_scope = "abstract_only"
        usable = non_empty
    elif node is not None and (node.abstract or "").strip():
        text_scope = "abstract_only"
        usable = []
    else:
        text_scope = "unavailable"
        usable = []

    pdf_fallback = None
    if text_scope != "fulltext":
        pdf_fallback = acquire_web_pdf_evidence(paper_id, Path("data/cache/e4_judge_pdf"))
        if pdf_fallback is not None:
            text_scope = "fulltext"

    rendered: List[str] = []
    current_sec = None
    buf: List[str] = []
    for passage in usable:
        sec = passage.section_title or "Untitled Section"
        if sec != current_sec:
            if current_sec is not None and buf:
                rendered.append(f"### [{current_sec}]\n" + "\n".join(buf))
            current_sec = sec
            buf = [passage.text.strip()]
        else:
            buf.append(passage.text.strip())
    if current_sec is not None and buf:
        rendered.append(f"### [{current_sec}]\n" + "\n".join(buf))
    body = "\n\n".join(rendered)
    if pdf_fallback is not None:
        body = "### [PDF Full Text]\n" + pdf_fallback["text"]
    truncated = False
    if len(body) > max_chars:
        truncated = True
        head = int(max_chars * 0.72)
        tail = max_chars - head - 120
        body = body[:head] + "\n\n[... middle appendix/proof passages omitted for length ...]\n\n" + body[-tail:]

    packet = {
        "paper_id": paper_id,
        "exists_in_snapshot": node is not None,
        "title": (node.title if node else "") or (pdf_fallback or {}).get("title") or paper_id,
        "authors": list(node.authors[:8]) if node else list((pdf_fallback or {}).get("authors") or []),
        "year": (node.year if node else None) or (pdf_fallback or {}).get("year"),
        "venue": (node.venue if node else "") or (pdf_fallback or {}).get("venue") or "",
        "work_type": node.work_type if node else "",
        "abstract": node.abstract if node else "",
        "text_scope": text_scope,
        "passage_count": 1 if pdf_fallback is not None else len(usable),
        "acquisition_method": (pdf_fallback or {}).get("kind") + "_pdf" if pdf_fallback is not None else "live_backend",
        "prompt_body_truncated": truncated,
        "rendered_sections_text": body,
        "metadata_error": metadata_error,
        "passage_error": passage_error,
    }
    packet["evidence_sha256"] = _sha(
        json.dumps(
            {
                "paper_id": paper_id,
                "title": packet["title"],
                "abstract": packet["abstract"],
                "text_scope": text_scope,
                "body": body,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
    )
    return packet


def extract_e4_pool(agentic_summary: Mapping[str, Any], backend: Any) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """Return sorted blind `(task_id, canonical_paper_id)` pairs and canonicalization metadata."""
    raw_pairs = set()
    canonical_map: Dict[str, str] = {}
    warnings: Dict[str, str] = {}
    unique_raw = sorted({
        str(pid)
        for run in agentic_summary.get("runs", [])
        for pid in (run.get("recommended_ids") or [])
    })
    for raw in unique_raw:
        canon, warn = canonicalize_lenient(backend, [raw])
        if canon:
            canonical_map[raw] = canon[0]
        warnings.update(warn)
    for run in agentic_summary.get("runs", []):
        task_id = str(run.get("task_id") or "")
        for raw in run.get("recommended_ids") or []:
            cid = canonical_map.get(str(raw)) or _clean_raw_paper_identifier(str(raw))
            if task_id and cid:
                raw_pairs.add((task_id, cid))
    meta = {
        "raw_unique_count": len(unique_raw),
        "canonical_pair_count": len(raw_pairs),
        "canonical_map": canonical_map,
        "canonicalization_warnings": warnings,
    }
    return sorted(raw_pairs), meta


def exact_signflip_p(deltas: Sequence[float]) -> Optional[float]:
    vals = [float(x) for x in deltas if x is not None and math.isfinite(float(x))]
    if not vals:
        return None
    if len(vals) > 20:
        raise ValueError("exact signflip is implemented for at most 20 units")
    observed = abs(sum(vals) / len(vals))
    extreme = 0
    for mask in range(1 << len(vals)):
        stat = abs(sum((1 if (mask >> i) & 1 else -1) * v for i, v in enumerate(vals)) / len(vals))
        if stat >= observed - 1e-12:
            extreme += 1
    return extreme / (2 ** len(vals))


def bootstrap_ci(deltas: Sequence[float], *, samples: int = 5000, seed: int = 42) -> List[Optional[float]]:
    vals = [float(x) for x in deltas if x is not None and math.isfinite(float(x))]
    if not vals:
        return [None, None]
    if len(vals) == 1:
        return [round(vals[0], 4), round(vals[0], 4)]
    rng = random.Random(seed)
    n = len(vals)
    boot = sorted(mean(vals[rng.randrange(n)] for _ in range(n)) for _ in range(samples))
    return [round(boot[int(0.025 * (samples - 1))], 4), round(boot[int(0.975 * (samples - 1))], 4)]


def mean_or_none(values: Sequence[Any]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    return mean(vals) if vals else None


def score_runs(
    agentic_summary: Mapping[str, Any],
    tasks: Sequence[AgenticTaskSpec],
    judgments: Mapping[Tuple[str, str], Mapping[str, Any]],
    canonical_map: Mapping[str, str],
) -> Dict[str, Any]:
    task_order = [t.task_id for t in tasks]
    valid_by_task = {tid: set() for tid in task_order}
    trap_by_task = {tid: set() for tid in task_order}
    for (tid, pid), judgment in judgments.items():
        if judgment.get("verdict") == VALID:
            valid_by_task.setdefault(tid, set()).add(pid)
        elif judgment.get("verdict") == TRAP:
            trap_by_task.setdefault(tid, set()).add(pid)

    scored = []
    for run in agentic_summary.get("runs", []):
        tid = str(run.get("task_id") or "")
        if tid not in valid_by_task:
            continue
        rec_raw = [str(x) for x in (run.get("recommended_ids") or [])]
        rec = []
        for raw in rec_raw:
            cid = canonical_map.get(raw) or _clean_raw_paper_identifier(raw)
            if cid and cid not in rec:
                rec.append(cid)
        n = len(rec)
        valid_hits = [pid for pid in rec if pid in valid_by_task[tid]]
        trap_hits = [pid for pid in rec if pid in trap_by_task[tid]]
        labels = [judgments.get((tid, pid), {}).get("verdict") for pid in rec]
        precision = len(valid_hits) / n if n else 0.0
        p5ids = rec[:5]
        pooled = len(valid_hits) / len(valid_by_task[tid]) if valid_by_task[tid] else None
        scored.append({
            "task_id": tid,
            "arm": run.get("arm"),
            "repeat_index": run.get("repeat_index") or 0,
            "recommended_count": n,
            "recommended_ids": rec,
            "strict_valid_ids": valid_hits,
            "strict_valid_count": len(valid_hits),
            "strict_precision": precision,
            "conditional_nonempty_precision": precision if n else None,
            "precision_at_5": (sum(1 for pid in p5ids if pid in valid_by_task[tid]) / len(p5ids)) if p5ids else 0.0,
            "misattribution_trap_count": len(trap_hits),
            "misattribution_trap_rate": len(trap_hits) / n if n else 0.0,
            "partial_only_count": sum(x == PARTIAL for x in labels),
            "unverifiable_abs_only_count": sum(x == UNVERIFIABLE for x in labels),
            "relative_pooled_recall": pooled,
            "elapsed_ms": run.get("elapsed_ms"),
            "api_total_tokens": run.get("api_total_tokens"),
            "api_cost_usd": run.get("api_cost_usd"),
            "tool_call_count": run.get("tool_call_count"),
            "mcp_tool_call_count": run.get("mcp_tool_call_count"),
            "native_tool_call_count": run.get("native_tool_call_count"),
        })

    by_arm: Dict[str, Dict[str, Any]] = {}
    for arm in sorted({str(r.get("arm")) for r in agentic_summary.get("runs", [])}):
        rows = [r for r in scored if r["arm"] == arm]
        task_rows = {r["task_id"]: r for r in rows}
        by_arm[arm] = {
            "n_tasks": len(task_rows),
            "mean_strict_precision": mean_or_none([r["strict_precision"] for r in rows]),
            "mean_conditional_nonempty_precision": mean_or_none([r["conditional_nonempty_precision"] for r in rows if r["conditional_nonempty_precision"] is not None]),
            "mean_precision_at_5": mean_or_none([r["precision_at_5"] for r in rows]),
            "mean_trap_rate": mean_or_none([r["misattribution_trap_rate"] for r in rows]),
            "mean_verified_yield": mean_or_none([r["strict_valid_count"] for r in rows]),
            "mean_relative_pooled_recall": mean_or_none([r["relative_pooled_recall"] for r in rows if r["relative_pooled_recall"] is not None]),
            "mean_elapsed_ms": mean_or_none([r["elapsed_ms"] for r in rows]),
            "mean_api_total_tokens": mean_or_none([r["api_total_tokens"] for r in rows]),
            "mean_api_cost_usd": mean_or_none([r["api_cost_usd"] for r in rows]),
            "mean_tool_calls": mean_or_none([r["tool_call_count"] for r in rows]),
            "task_rows": task_rows,
        }

    deltas = []
    if "bare_agent" in by_arm and "ours_full" in by_arm:
        for tid in task_order:
            a = by_arm["ours_full"]["task_rows"].get(tid)
            b = by_arm["bare_agent"]["task_rows"].get(tid)
            if a and b:
                deltas.append({
                    "task_id": tid,
                    "precision_delta": a["strict_precision"] - b["strict_precision"],
                    "elapsed_ms_delta": float(a["elapsed_ms"] or 0) - float(b["elapsed_ms"] or 0),
                    "api_cost_delta": float(a["api_cost_usd"] or 0) - float(b["api_cost_usd"] or 0),
                    "tool_call_delta": float(a["tool_call_count"] or 0) - float(b["tool_call_count"] or 0),
                })
    primary = [d["precision_delta"] for d in deltas]
    comparison = {
        "contrast": "ours_full - bare_agent",
        "n_tasks": len(deltas),
        "precision_delta_mean": mean(primary) if primary else None,
        "precision_delta_ci95": bootstrap_ci(primary),
        "precision_exact_signflip_p": exact_signflip_p(primary),
        "elapsed_ms_delta_mean": mean([d["elapsed_ms_delta"] for d in deltas]) if deltas else None,
        "api_cost_delta_mean": mean([d["api_cost_delta"] for d in deltas]) if deltas else None,
        "tool_call_delta_mean": mean([d["tool_call_delta"] for d in deltas]) if deltas else None,
        "task_deltas": deltas,
    }
    return {"runs": scored, "arms": by_arm, "comparison": comparison}


def select_human_subsample(judgments: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Deterministic >=20% calibration sample with every task represented and verdict coverage."""
    ranked = sorted(judgments, key=lambda j: _sha(f"{j['task_id']}|{j['paper_id']}"))
    chosen: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    tasks = sorted({str(j["task_id"]) for j in ranked})
    # Task stratum first: one deterministic candidate from every task.
    for task_id in tasks:
        candidates = [j for j in ranked if j["task_id"] == task_id]
        if candidates:
            j = candidates[0]
            chosen[(str(j["task_id"]), str(j["paper_id"]))] = j
    # Verdict stratum second.
    for verdict in JUDGMENT_LABELS:
        if any(j["verdict"] == verdict for j in chosen.values()):
            continue
        for judgment in ranked:
            key = (str(judgment["task_id"]), str(judgment["paper_id"]))
            if judgment["verdict"] == verdict and key not in chosen:
                chosen[key] = judgment
                break
    target = max(math.ceil(0.2 * len(ranked)), len(chosen))
    # Fill remaining slots with deterministic order, preferring tasks that have fewer samples.
    while len(chosen) < target:
        counts = {tid: sum(1 for j in chosen.values() if j["task_id"] == tid) for tid in tasks}
        min_count = min(counts.values()) if counts else 0
        progressed = False
        for judgment in ranked:
            key = (str(judgment["task_id"]), str(judgment["paper_id"]))
            if key not in chosen and counts.get(str(judgment["task_id"]), 0) == min_count:
                chosen[key] = judgment
                progressed = True
                break
        if not progressed:
            for judgment in ranked:
                key = (str(judgment["task_id"]), str(judgment["paper_id"]))
                if key not in chosen:
                    chosen[key] = judgment
                    break
            else:
                break
    return list(chosen.values())


def run_audit(
    *,
    agentic_summary_path: Path,
    tasks_path: Path,
    output_dir: Path,
    cache_path: Path,
    judge_driver: str,
    model: Optional[str],
    workers: int,
    timeout_sec: float,
    resume: bool,
    max_candidates: Optional[int] = None,
) -> Dict[str, Any]:
    summary = json.loads(agentic_summary_path.read_text(encoding="utf-8"))
    tasks = load_tasks_from_file(tasks_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "pool_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    backend, backend_name = create_backend("live", cache_path=str(cache_path))
    packets: Dict[Tuple[str, str], Dict[str, Any]] = {}
    try:
        pool_pairs, pool_meta = extract_e4_pool(summary, backend)
        if max_candidates is not None:
            pool_pairs = pool_pairs[:max_candidates]
        for idx, (task_id, paper_id) in enumerate(pool_pairs, 1):
            packets[(task_id, paper_id)] = build_live_evidence_packet(backend, paper_id)
            if idx % 10 == 0 or idx == len(pool_pairs):
                print(f"[e4_audit evidence {idx}/{len(pool_pairs)}]", file=sys.stderr, flush=True)
    finally:
        backend.close()

    task_map = {t.task_id: t for t in tasks}
    judgments: Dict[Tuple[str, str], Dict[str, Any]] = {}
    lock = threading.Lock()
    done = [0]

    def judge_one(pair: Tuple[str, str]) -> Tuple[Tuple[str, str], Dict[str, Any]]:
        task_id, paper_id = pair
        safe = re.sub(r"[^A-Za-z0-9_.\-]", "_", paper_id)
        ckpt = ckpt_dir / f"{task_id}__{safe}.json"
        packet = packets[pair]
        evidence_hash = packet.get("evidence_sha256")
        if resume and ckpt.is_file():
            try:
                cached = json.loads(ckpt.read_text(encoding="utf-8"))
                if cached.get("verdict") in JUDGMENT_LABELS and cached.get("evidence_sha256") == evidence_hash:
                    return pair, cached
            except Exception:
                pass
        verdict_obj = invoke_airgapped_host_judge(
            task_map[task_id],
            packet,
            judge_driver=judge_driver,
            model=model,
            timeout_sec=timeout_sec,
            system_prompt=E4_BLIND_POOL_JUDGE_SYSTEM_PROMPT,
        )
        entry = {
            "task_id": task_id,
            "paper_id": paper_id,
            "title": packet.get("title"),
            "year": packet.get("year"),
            "venue": packet.get("venue"),
            "work_type": packet.get("work_type"),
            "text_scope": packet.get("text_scope"),
            "passage_count": packet.get("passage_count"),
            "prompt_body_truncated": packet.get("prompt_body_truncated"),
            "evidence_sha256": evidence_hash,
            "verdict": verdict_obj.get("verdict"),
            "is_survey_or_review": bool(verdict_obj.get("is_survey_or_review")),
            "condition_checks": verdict_obj.get("condition_checks") or [],
            "rationale": verdict_obj.get("rationale") or "",
            "judge_driver": verdict_obj.get("judge_driver"),
            "judge_model_id": verdict_obj.get("judge_model_id"),
            "judge_prompt_tokens": verdict_obj.get("judge_prompt_tokens"),
            "judge_completion_tokens": verdict_obj.get("judge_completion_tokens"),
            "metadata_error": packet.get("metadata_error"),
            "passage_error": packet.get("passage_error"),
        }
        ckpt.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        with lock:
            done[0] += 1
            print(f"[e4_audit judge {done[0]}/{len(pool_pairs)}] {task_id} | {paper_id} -> {entry['verdict']}", file=sys.stderr, flush=True)
        return pair, entry

    if workers <= 1:
        for pair in pool_pairs:
            key, val = judge_one(pair)
            judgments[key] = val
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(judge_one, pair) for pair in pool_pairs]
            for fut in as_completed(futs):
                key, val = fut.result()
                judgments[key] = val

    canonical_map = pool_meta["canonical_map"]
    scored = score_runs(summary, tasks, judgments, canonical_map)

    verdict_counts: Dict[str, int] = {}
    scope_counts: Dict[str, int] = {}
    for judgment in judgments.values():
        verdict_counts[judgment["verdict"]] = verdict_counts.get(judgment["verdict"], 0) + 1
        scope_counts[str(judgment.get("text_scope"))] = scope_counts.get(str(judgment.get("text_scope")), 0) + 1

    result = {
        "schema": "citelode-e4-pool-audit-v1",
        "backend": backend_name,
        "agentic_summary_path": str(agentic_summary_path),
        "tasks_path": str(tasks_path),
        "judge_driver": judge_driver,
        "judge_model": model,
        "workers": workers,
        "pool": pool_meta,
        "verdict_counts": verdict_counts,
        "text_scope_counts": scope_counts,
        "judgments": [judgments[p] for p in sorted(judgments)],
        "scored": scored,
        "limitations": [
            "relative pooled recall is only recall within the union of system recommendations, not corpus-level absolute recall",
            "single-model Codex adjudication is not human truth; human calibration subsample must be reviewed before strong confirmatory claims",
            "live fulltext availability differs by paper and is explicitly recorded as text_scope",
        ],
    }
    (output_dir / "pool_judgments.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    with (output_dir / "pool_audit_sheet.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["task_id","paper_id","title","year","venue","text_scope","passage_count","verdict","is_survey_or_review","rationale","judge_model_id"])
        writer.writeheader()
        for judgment in judgments.values():
            writer.writerow({k: judgment.get(k) for k in writer.fieldnames})
    with (output_dir / "e4_scored_runs.csv").open("w", encoding="utf-8", newline="") as fh:
        fields = ["task_id","arm","recommended_count","strict_valid_count","strict_precision","precision_at_5","misattribution_trap_rate","relative_pooled_recall","elapsed_ms","api_total_tokens","api_cost_usd","tool_call_count","mcp_tool_call_count","native_tool_call_count"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in scored["runs"]:
            writer.writerow({k: row.get(k) for k in fields})
    summary_json = {
        "verdict_counts": verdict_counts,
        "text_scope_counts": scope_counts,
        "arms": {arm: {k: v for k, v in data.items() if k != "task_rows"} for arm, data in scored["arms"].items()},
        "comparison": scored["comparison"],
    }
    (output_dir / "e4_pool_summary.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")

    chosen_rows = select_human_subsample(list(judgments.values()))
    with (output_dir / "human_subsample.csv").open("w", encoding="utf-8", newline="") as fh:
        fields = ["task_id","paper_id","title","verdict","judge_rationale","human_verdict","human_notes"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for judgment in chosen_rows:
            writer.writerow({
                "task_id": judgment["task_id"],
                "paper_id": judgment["paper_id"],
                "title": judgment["title"],
                "verdict": judgment["verdict"],
                "judge_rationale": judgment["rationale"],
                "human_verdict": "",
                "human_notes": "",
            })
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agentic-summary", type=Path, default=Path("outputs/e4_full/agentic_summary.json"))
    parser.add_argument("--tasks-file", type=Path, default=Path("eval/e4_naturalistic_tasks.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/e4_full/adjudication_codex"))
    parser.add_argument("--cache-path", type=Path, default=Path("data/cache/e4_live.sqlite3"))
    parser.add_argument("--judge-driver", choices=("claude", "codex"), default="codex")
    parser.add_argument("--model", default="gpt-6.1-terra")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout-sec", type=float, default=300.0)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    result = run_audit(
        agentic_summary_path=args.agentic_summary,
        tasks_path=args.tasks_file,
        output_dir=args.output_dir,
        cache_path=args.cache_path,
        judge_driver=args.judge_driver,
        model=args.model,
        workers=args.workers,
        timeout_sec=args.timeout_sec,
        resume=not args.no_resume,
        max_candidates=args.max_candidates,
    )
    print(json.dumps({
        "pool_pairs": result["pool"]["canonical_pair_count"],
        "verdict_counts": result["verdict_counts"],
        "text_scope_counts": result["text_scope_counts"],
        "comparison": result["scored"]["comparison"],
        "output_dir": str(args.output_dir),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
