"""
Zero-Dependency Local HTTP Server for CiteLode Trace & Graph Inspector (`inspector_ui/server.py`).

Usage:
    python3 -m inspector_ui.server --port 8765 --log-dir logs
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import unquote, urlparse

from src.trace_logger import read_trace_events

_UNAVAILABLE_ORIGINS: Set[str] = {
    "locate_evidence_unavailable",
    "raw_fulltext_unavailable",
}

_ARM_ORDER: Dict[str, int] = {
    "b0": 0,
    "b1": 1,
    "ours_no_sec_weight": 2,
    "ours_full": 3,
    "ours": 4,
    "custom": 5,
}

_ARM_LABELS: Dict[str, str] = {
    "b0": "B0 · Raw MCP",
    "b1": "B1 · Flat BM25",
    "ours_no_sec_weight": "Ours · NoSecW",
    "ours_full": "Ours · Full",
    "ours": "Ours · MCP",
    "custom": "Session",
}

_SESSION_ARM_RE = re.compile(
    r"^(?P<driver>scripted|llm|codex|claude)_(?P<arm>b0|b1|ours_no_sec_weight|ours_full)_(?P<task>.+?)(?:_r\d+)?$"
)
_M1_SESSION_RE = re.compile(r"^m1_(?P<backend>[A-Za-z0-9_\-]+?)_(?P<task>(?:fix|m1|lit|doris|q).+)$")
_EVIDENCE_PAPER_RE = re.compile(
    r"^\[(?P<pid>[^\]]+)\]\s+(?P<title>.+?)\s+\((?P<scope>fulltext|abstract-only)\)\s*\|\s*(?P<cells>[^|]+?)\s*\|\s*(?P<url>\S+)\s*$"
)
_EVIDENCE_QUOTE_RE = re.compile(
    r"^\s{2,}(?P<tags>C\d+(?:,\s*C\d+)*)(?:\s+\((?P<path>[^)]+)\))?\s+\"(?P<quote>.*)\"\s*$"
)
_COUPLING_CAND_RE = re.compile(
    r"^(?P<rank>\d+)\.\s+\[(?P<pid>[^\]]+)\]\s+(?P<title>.+?)\s+\((?P<year>[^,]+),\s*cited by (?P<cites>\d+)\)\s+—\s+(?P<rel>[^|]+?)\s*\|\s*(?P<ref>\S+)\s*$"
)


def parse_evidence_matrix(output_text: str) -> Dict[str, Any]:
    """Parse Tool 3 (`locate_evidence` / `plain_bm25`) formatted matrix text for UI display."""
    if not output_text or "=== Snippet matrix" not in output_text:
        return {}
    lines = output_text.splitlines()
    mode = "section-diversified BM25" if "section-diversified BM25" in lines[0] else "flat BM25"
    conditions: List[Dict[str, str]] = []
    papers: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    in_unavail = False

    for line in lines[1:]:
        if line.startswith("Conditions: "):
            for part in line[len("Conditions: ") :].split(" | "):
                if "=" in part:
                    lbl, raw_q = part.split("=", 1)
                    conditions.append({"label": lbl.strip(), "query": raw_q.strip(" `")})
            continue
        if line.startswith("## Unavailable Papers"):
            in_unavail = True
            current = None
            continue
        if in_unavail:
            continue
        m_paper = _EVIDENCE_PAPER_RE.match(line)
        if m_paper:
            cells = []
            for tok in m_paper.group("cells").strip().split("  "):
                parts = tok.strip().split()
                if len(parts) == 2:
                    cells.append({"label": parts[0], "status": parts[1]})
            current = {
                "paper_id": m_paper.group("pid"),
                "title": m_paper.group("title"),
                "scope": m_paper.group("scope"),
                "cells": cells,
                "paper_url": m_paper.group("url"),
                "quotes": [],
            }
            papers.append(current)
            continue
        if current is not None:
            m_quote = _EVIDENCE_QUOTE_RE.match(line)
            if m_quote:
                current["quotes"].append(
                    {
                        "tags": [t.strip() for t in m_quote.group("tags").split(",")],
                        "section_path": (m_quote.group("path") or "").strip(),
                        "quote": m_quote.group("quote"),
                    }
                )
    return {"mode": mode, "conditions": conditions, "papers": papers}


def parse_coupling_output(output_text: str) -> List[Dict[str, Any]]:
    """Parse Tool 2 (`expand_by_coupling`) formatted text to extract shared foundation titles."""
    if not output_text or "=== expand_by_coupling" not in output_text:
        return []
    items: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for line in output_text.splitlines():
        m_cand = _COUPLING_CAND_RE.match(line)
        if m_cand:
            rel = m_cand.group("rel").strip()
            current = {
                "rank": int(m_cand.group("rank")),
                "paper_id": m_cand.group("pid"),
                "title": m_cand.group("title"),
                "year": m_cand.group("year"),
                "cited_by_count": int(m_cand.group("cites")),
                "relation_text": rel,
                "is_coupling_only": "no direct citation link" in rel,
                "compact_ref": m_cand.group("ref"),
                "shared_foundations": "",
                "summary": "",
            }
            items.append(current)
            continue
        if current is not None:
            if line.startswith("   Shared foundations: "):
                current["shared_foundations"] = line[len("   Shared foundations: ") :].strip()
            elif line.startswith("   Summary: "):
                current["summary"] = line[len("   Summary: ") :].strip()
    return items


def infer_session_arm_and_task(
    session_id: str,
    backend_name: str,
    tools: Sequence[str],
) -> Tuple[str, str, str, str]:
    """
    Infer `(arm, arm_label, driver_prefix, task_key)` from `session_id`, `backend_name`,
    and observed tool names so `B0 / B1 / Ours` runs on the same task group together cleanly.
    """
    sid = (session_id or "").strip()
    m_arm = _SESSION_ARM_RE.match(sid)
    if m_arm:
        drv = m_arm.group("driver")
        arm = m_arm.group("arm")
        task_id = m_arm.group("task")
        return arm, _ARM_LABELS[arm], drv, f"{drv}:{task_id}"

    m_m1 = _M1_SESSION_RE.match(sid)
    if m_m1:
        task_id = m_m1.group("task")
        return "ours_full", _ARM_LABELS["ours_full"], "m1", f"m1:{task_id}"

    b_low = (backend_name or "").lower()
    tool_set = set(tools)
    if b_low.endswith("_b0") or "raw_fulltext" in tool_set:
        return "b0", _ARM_LABELS["b0"], "", sid
    if b_low.endswith("_b1") or "plain_bm25" in tool_set:
        return "b1", _ARM_LABELS["b1"], "", sid
    if {"search_and_cluster", "expand_by_coupling", "locate_evidence"} & tool_set:
        return "ours", _ARM_LABELS["ours"], "", sid
    return "custom", _ARM_LABELS["custom"], "", sid


def _summarize_events_metadata(
    filename: str,
    events: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract token, latency, unavailable-paper, error, coupling, and arm metadata from events."""
    exp_tokens = sum(
        int(e.get("payload_tokens", 0)) for e in events if e.get("phase") == "exploration"
    )
    ver_tokens = sum(
        int(e.get("payload_tokens", 0)) for e in events if e.get("phase") == "verification"
    )
    other_tokens = sum(
        int(e.get("payload_tokens", 0))
        for e in events
        if e.get("phase") not in ("exploration", "verification")
    )
    total_ms = round(sum(float(e.get("elapsed_ms", 0.0)) for e in events), 2)
    unique_nodes = {
        n.get("paper_id")
        for e in events
        for n in (e.get("nodes") or [])
        if n.get("paper_id")
    }
    unavailable_node_ids = sorted(
        {
            str(n.get("paper_id"))
            for e in events
            for n in (e.get("nodes") or [])
            if n.get("paper_id") and n.get("source_origin") in _UNAVAILABLE_ORIGINS
        }
    )
    unavail_from_summary = sum(
        int((e.get("status_summary") or {}).get("unavailable_papers", 0)) for e in events
    )
    unavailable_count = max(len(unavailable_node_ids), unavail_from_summary)
    paper_error_count = sum(
        int((e.get("status_summary") or {}).get("paper_errors", 0)) for e in events
    )
    error_messages = [str(e["error"]) for e in events if e.get("error")]

    coupling_edges = [
        ed
        for e in events
        for ed in (e.get("edges") or [])
        if ed.get("edge_type") == "bib_coupling"
    ]
    coupling_only_ids = sorted(
        {
            str(n.get("paper_id"))
            for e in events
            for n in (e.get("nodes") or [])
            if n.get("paper_id") and n.get("role") == "coupling_only"
        }
    )
    shared_refs = sorted(
        {str(ed["shared_via"]) for ed in coupling_edges if ed.get("shared_via")}
    )
    match_found_total = sum(
        int((e.get("status_summary") or {}).get("match_found", 0)) for e in events
    )

    tools = [str(e.get("tool_name", "")) for e in events]
    session_id = str(events[0].get("session_id", Path(filename).stem))
    backend_name = str(events[0].get("backend_name", "unknown"))
    arm, arm_label, driver_prefix, task_key = infer_session_arm_and_task(
        session_id, backend_name, tools
    )

    return {
        "filename": filename,
        "session_id": session_id,
        "backend_name": backend_name,
        "timestamp_utc": events[0].get("timestamp_utc", ""),
        "arm": arm,
        "arm_label": arm_label,
        "driver_prefix": driver_prefix,
        "task_key": task_key,
        "step_count": len(events),
        "tools": tools,
        "exploration_tokens": exp_tokens,
        "verification_tokens": ver_tokens,
        "total_payload_tokens": exp_tokens + ver_tokens + other_tokens,
        "total_elapsed_ms": total_ms,
        "unique_node_count": len(unique_nodes),
        "has_truncation": any(bool(e.get("truncated")) for e in events),
        "has_error": bool(error_messages),
        "error_messages": error_messages,
        "unavailable_paper_count": unavailable_count,
        "unavailable_paper_ids": unavailable_node_ids,
        "paper_error_count": paper_error_count,
        "coupling_edge_count": len(coupling_edges),
        "coupling_only_count": len(coupling_only_ids),
        "coupling_only_ids": coupling_only_ids,
        "shared_reference_ids": shared_refs,
        "match_found_count": match_found_total,
    }


_SUMMARY_CACHE: Dict[str, Tuple[Tuple[int, int], Dict[str, Any]]] = {}


def list_trace_summaries(log_dir: Path) -> List[Dict[str, Any]]:
    """Scan `log_dir` for `trace_*.jsonl` files and return summary metadata sorted newest-first."""
    if not log_dir.exists():
        return []

    summaries: List[Dict[str, Any]] = []
    for path in sorted(
        log_dir.glob("trace_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        stat = path.stat()
        fingerprint = (stat.st_mtime_ns, stat.st_size)
        cache_key = str(path.resolve())
        cached = _SUMMARY_CACHE.get(cache_key)
        if cached is not None and cached[0] == fingerprint:
            summaries.append(dict(cached[1]))
            continue
        events = read_trace_events(path)
        if not events:
            continue
        summary = _summarize_events_metadata(path.name, events)
        _SUMMARY_CACHE[cache_key] = (fingerprint, summary)
        summaries.append(dict(summary))
    return summaries


def group_trace_comparisons(summaries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Group trace summaries sharing the same `task_key` across multiple experiment arms
    (`b0 -> b1 -> ours_no_sec_weight -> ours_full`) for 1-click UI comparison.
    """
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for item in summaries:
        tkey = str(item.get("task_key") or "")
        arm = str(item.get("arm") or "custom")
        if not tkey:
            continue
        # Keep newest summary per (task_key, arm) since `summaries` is sorted newest-first
        if arm not in grouped[tkey]:
            grouped[tkey][arm] = item

    comparisons: List[Dict[str, Any]] = []
    for tkey, arm_map in grouped.items():
        if len(arm_map) < 2:
            continue
        ordered_arms = [
            arm_map[a]
            for a in sorted(arm_map.keys(), key=lambda x: (_ARM_ORDER.get(x, 99), x))
        ]
        b0_tok = arm_map["b0"]["total_payload_tokens"] if "b0" in arm_map else None
        comparisons.append(
            {
                "task_key": tkey,
                "task_display": tkey.split(":", 1)[-1],
                "baseline_b0_payload_tokens": b0_tok,
                "arms": ordered_arms,
            }
        )
    comparisons.sort(key=lambda c: c["task_key"])
    return comparisons


def load_trace_detail(log_dir: Path, filename: str) -> Dict[str, Any]:
    """
    Safely load all events, cumulative step-by-step graph snapshots, unavailable-paper flags,
    and per-step bibliographic coupling foundation summaries for `filename`.
    """
    clean_name = Path(filename).name
    if clean_name != filename or not clean_name.endswith(".jsonl") or ".." in filename:
        raise ValueError(f"Invalid trace filename: {filename!r}")

    target = (log_dir / clean_name).resolve()
    if target.parent != log_dir.resolve() or not target.exists():
        raise FileNotFoundError(f"Trace file not found: {clean_name}")

    events = read_trace_events(target)
    if not events:
        return {
            "filename": clean_name,
            "session_meta": {},
            "events": [],
            "step_coupling_details": [],
            "cumulative_graphs": [],
        }

    cum_nodes: Dict[str, Dict[str, Any]] = {}
    cum_edges: Dict[str, Dict[str, Any]] = {}
    node_shared_refs: Dict[str, Set[str]] = defaultdict(set)
    node_shared_titles: Dict[str, str] = {}
    step_graphs: List[Dict[str, Any]] = []
    step_coupling_details: List[Dict[str, Any]] = []
    step_evidence_matrices: List[Dict[str, Any]] = []

    role_priority = {
        "seed": 7,
        "coupling_only": 6,
        "bridge": 5,
        "cluster_anchor": 4,
        "cites_and_cited_by_seed": 3,
        "cites_seed": 2,
        "cited_by_seed": 2,
        "direct_hit": 2,
        "candidate": 1,
        "unspecified": 0,
    }

    for ev in events:
        step_idx = ev.get("step_index", 0)
        inputs = ev.get("inputs") or {}
        out_text = str(ev.get("output_text") or "")
        excl_set = {
            str(x) for x in (inputs.get("exclude_ids") or []) if isinstance(x, str) and x
        }
        parsed_cands = parse_coupling_output(out_text)
        for cand in parsed_cands:
            if cand.get("shared_foundations"):
                node_shared_titles[cand["paper_id"]] = cand["shared_foundations"]

        for n in ev.get("nodes") or []:
            pid = n.get("paper_id")
            if not pid:
                continue
            origin = str(n.get("source_origin") or "")
            is_unavail = origin in _UNAVAILABLE_ORIGINS
            is_excl = pid in excl_set
            if pid not in cum_nodes:
                cum_nodes[pid] = {
                    **n,
                    "first_seen_step": step_idx,
                    "last_updated_step": step_idx,
                    "unavailable": is_unavail,
                    "excluded_from_output": is_excl,
                    "shared_reference_ids": [],
                    "shared_foundations_text": node_shared_titles.get(pid, ""),
                }
            else:
                prev = cum_nodes[pid]
                new_role = n.get("role", "candidate")
                if role_priority.get(new_role, 0) >= role_priority.get(prev.get("role", ""), 0):
                    prev["role"] = new_role
                if n.get("cluster_id") is not None:
                    prev["cluster_id"] = n["cluster_id"]
                if n.get("score"):
                    prev["score"] = n["score"]
                if origin:
                    prev["source_origin"] = origin
                if is_unavail:
                    prev["unavailable"] = True
                if is_excl:
                    prev["excluded_from_output"] = True
                if pid in node_shared_titles:
                    prev["shared_foundations_text"] = node_shared_titles[pid]
                prev["last_updated_step"] = step_idx

        foundation_counts: Counter[str] = Counter()
        foundation_examples: Dict[str, List[str]] = defaultdict(list)

        for ed in ev.get("edges") or []:
            src = ed.get("source")
            tgt = ed.get("target")
            etype = ed.get("edge_type", "link")
            if not src or not tgt:
                continue
            via = ed.get("shared_via")
            if etype == "bib_coupling" and via:
                via_str = str(via)
                node_shared_refs[src].add(via_str)
                node_shared_refs[tgt].add(via_str)
                foundation_counts[via_str] += 1
                if len(foundation_examples[via_str]) < 3:
                    foundation_examples[via_str].append(f"{src} <-> {tgt}")
            ekey = f"{src}->{tgt}:{etype}"
            cum_edges[ekey] = {**ed, "step_index": step_idx}

        for pid, refs in node_shared_refs.items():
            if pid in cum_nodes:
                cum_nodes[pid]["shared_reference_ids"] = sorted(refs)
                cum_nodes[pid]["shared_reference_titles"] = [
                    (cum_nodes.get(r) or {}).get("title") or r for r in sorted(refs)
                ]

        step_coupling_details.append(
            {
                "step_index": step_idx,
                "candidates": parsed_cands,
                "shared_foundations": [
                    {
                        "reference_id": ref_id,
                        "reference_title": (cum_nodes.get(ref_id) or {}).get("title") or "",
                        "coupled_pair_count": cnt,
                        "example_pairs": foundation_examples[ref_id],
                    }
                    for ref_id, cnt in foundation_counts.most_common(12)
                ],
            }
        )
        step_evidence_matrices.append(parse_evidence_matrix(out_text))

        step_graphs.append(
            {
                "step_index": step_idx,
                "nodes": [dict(v) for v in cum_nodes.values()],
                "edges": [dict(v) for v in cum_edges.values()],
            }
        )

    return {
        "filename": clean_name,
        "session_meta": _summarize_events_metadata(clean_name, events),
        "events": events,
        "step_coupling_details": step_coupling_details,
        "step_evidence_matrices": step_evidence_matrices,
        "cumulative_graphs": step_graphs,
    }


def create_inspector_http_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    log_dir: Optional[Path] = None,
) -> ThreadingHTTPServer:
    resolved_log_dir = (log_dir or (Path(__file__).resolve().parents[1] / "logs")).resolve()
    ui_html_path = (Path(__file__).resolve().parent / "index.html").resolve()

    class _InspectorHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep console clean during tests/demos

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            route = unquote(parsed.path)

            if route in ("/", "/index.html"):
                html_bytes = ui_html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if route == "/api/traces":
                summaries = list_trace_summaries(resolved_log_dir)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "traces": summaries,
                        "comparisons": group_trace_comparisons(summaries),
                    },
                )
                return

            if route == "/api/comparisons":
                summaries = list_trace_summaries(resolved_log_dir)
                self._send_json(
                    HTTPStatus.OK,
                    {"comparisons": group_trace_comparisons(summaries)},
                )
                return

            if route.startswith("/api/traces/"):
                fname = route.split("/api/traces/", 1)[1]
                try:
                    detail = load_trace_detail(resolved_log_dir, fname)
                    self._send_json(HTTPStatus.OK, detail)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

    return ThreadingHTTPServer((host, port), _InspectorHandler)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Serve CiteLode Trace & Graph Inspector UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    srv = create_inspector_http_server(host=args.host, port=args.port, log_dir=args.log_dir)
    actual_port = srv.server_address[1]
    print(f"CiteLode Inspector UI running at http://{args.host}:{actual_port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
