"""
Zero-Dependency Local HTTP Server for CiteLode Trace & Graph Inspector (`inspector_ui/server.py`).

Usage:
    python3 -m inspector_ui.server --port 8765 --log-dir logs
"""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import unquote, urlparse

from src.trace_logger import read_trace_events


def list_trace_summaries(log_dir: Path) -> List[Dict[str, Any]]:
    """Scan `log_dir` for `trace_*.jsonl` files and return summary metadata sorted newest-first."""
    if not log_dir.exists():
        return []

    summaries: List[Dict[str, Any]] = []
    for path in sorted(log_dir.glob("trace_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        events = read_trace_events(path)
        if not events:
            continue
        exp_tokens = sum(int(e.get("payload_tokens", 0)) for e in events if e.get("phase") == "exploration")
        ver_tokens = sum(int(e.get("payload_tokens", 0)) for e in events if e.get("phase") == "verification")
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
        summaries.append(
            {
                "filename": path.name,
                "session_id": events[0].get("session_id", path.stem),
                "backend_name": events[0].get("backend_name", "unknown"),
                "timestamp_utc": events[0].get("timestamp_utc", ""),
                "step_count": len(events),
                "tools": [e.get("tool_name", "") for e in events],
                "exploration_tokens": exp_tokens,
                "verification_tokens": ver_tokens,
                "total_payload_tokens": exp_tokens + ver_tokens + other_tokens,
                "total_elapsed_ms": total_ms,
                "unique_node_count": len(unique_nodes),
                "has_truncation": any(bool(e.get("truncated")) for e in events),
                "has_error": any(bool(e.get("error")) for e in events),
            }
        )
    return summaries


def load_trace_detail(log_dir: Path, filename: str) -> Dict[str, Any]:
    """Safely load all events and cumulative step-by-step graph snapshots for `filename`."""
    clean_name = Path(filename).name
    if clean_name != filename or not clean_name.endswith(".jsonl") or ".." in filename:
        raise ValueError(f"Invalid trace filename: {filename!r}")

    target = (log_dir / clean_name).resolve()
    if target.parent != log_dir.resolve() or not target.exists():
        raise FileNotFoundError(f"Trace file not found: {clean_name}")

    events = read_trace_events(target)

    # Build cumulative graph state at each step k = 1..N for UI replay
    cum_nodes: Dict[str, Dict[str, Any]] = {}
    cum_edges: Dict[str, Dict[str, Any]] = {}
    step_graphs: List[Dict[str, Any]] = []

    role_priority = {
        "seed": 5,
        "bridge": 4,
        "cluster_anchor": 3,
        "direct_hit": 2,
        "candidate": 1,
    }

    for ev in events:
        step_idx = ev.get("step_index", 0)
        for n in ev.get("nodes") or []:
            pid = n.get("paper_id")
            if not pid:
                continue
            if pid not in cum_nodes:
                cum_nodes[pid] = {**n, "first_seen_step": step_idx, "last_updated_step": step_idx}
            else:
                prev = cum_nodes[pid]
                new_role = n.get("role", "candidate")
                if role_priority.get(new_role, 0) >= role_priority.get(prev.get("role", ""), 0):
                    prev["role"] = new_role
                if n.get("cluster_id") is not None:
                    prev["cluster_id"] = n["cluster_id"]
                if n.get("score"):
                    prev["score"] = n["score"]
                prev["last_updated_step"] = step_idx

        for ed in ev.get("edges") or []:
            src = ed.get("source")
            tgt = ed.get("target")
            etype = ed.get("edge_type", "link")
            if not src or not tgt:
                continue
            ekey = f"{src}->{tgt}:{etype}"
            cum_edges[ekey] = {**ed, "step_index": step_idx}

        step_graphs.append(
            {
                "step_index": step_idx,
                "nodes": [dict(v) for v in cum_nodes.values()],
                "edges": [dict(v) for v in cum_edges.values()],
            }
        )

    return {
        "filename": clean_name,
        "events": events,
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
                self._send_json(HTTPStatus.OK, {"traces": list_trace_summaries(resolved_log_dir)})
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
