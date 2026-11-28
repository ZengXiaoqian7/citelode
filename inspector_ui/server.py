"""
Lightweight Local HTTP Server for CiteLode Session Trace & Subgraph Growth Inspector.

Serves static UI assets (`index.html`, `demo_suite.js`) and raw JSONL trace events from
`logs/trace_*.jsonl`. All trace summarization, multi-arm comparison grouping, and
cumulative graph reconstruction live once in the frontend (`inspector_ui/index.html`).
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import unquote, urlparse

from src.config import default_log_dir
from src.trace_logger import read_trace_events

UI_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = UI_DIR / "index.html"
DEMO_SUITE_JS_PATH = UI_DIR / "demo_suite.js"
DEFAULT_LOG_DIR = default_log_dir()

_STATIC_ASSETS: Dict[str, Tuple[Path, str]] = {
    "/": (INDEX_HTML_PATH, "text/html; charset=utf-8"),
    "/index.html": (INDEX_HTML_PATH, "text/html; charset=utf-8"),
    "/demo_suite.js": (DEMO_SUITE_JS_PATH, "application/javascript; charset=utf-8"),
}

_MAX_SERVED_EVENT_EDGES = 600
_PRIORITY_ROLES = frozenset({"seed", "bridge", "coupling_only"})
_TRACE_CACHE: Dict[
    str, Tuple[Tuple[int, int], List[Dict[str, Any]], List[Dict[str, Any]]]
] = {}


def _bound_event_edges(
    edges: Sequence[Dict[str, Any]],
    nodes: Sequence[Dict[str, Any]],
    cap: int = _MAX_SERVED_EVENT_EDGES,
) -> List[Dict[str, Any]]:
    """Cap dense historical coupling edge lists while preserving cites and high-priority bridges."""
    if len(edges) <= cap:
        return list(edges)
    priority_ids = {
        str(n["paper_id"])
        for n in nodes
        if isinstance(n, dict) and n.get("paper_id") and n.get("role") in _PRIORITY_ROLES
    }
    cites = [e for e in edges if isinstance(e, dict) and e.get("edge_type") == "cites"]
    other = [e for e in edges if isinstance(e, dict) and e.get("edge_type") != "cites"]
    def _edge_priority_key(e: Dict[str, Any]) -> Tuple[int, float, str, str]:
        return (
            -(1 if (e.get("source") in priority_ids or e.get("target") in priority_ids) else 0),
            -float(e.get("weight") or 0.0),
            str(e.get("source") or ""),
            str(e.get("target") or ""),
        )

    other.sort(key=_edge_priority_key)
    coupling_keep = min(len(other), max(min(50, cap), cap - len(cites)))
    cites_keep = max(0, cap - coupling_keep)
    if len(cites) > cites_keep:
        cites.sort(key=_edge_priority_key)
    return [*cites[:cites_keep], *other[:coupling_keep]]


def _build_skeleton_event(ev: Dict[str, Any], include_session_header: bool) -> Dict[str, Any]:
    """Build a lightweight event skeleton for `/api/traces` (strips `edges` and `output_text`)."""
    raw_nodes = ev.get("nodes") or []
    slim_nodes: List[Dict[str, str]] = []
    for n in raw_nodes:
        if not isinstance(n, dict) or not n.get("paper_id"):
            continue
        slim_n: Dict[str, str] = {"paper_id": str(n["paper_id"])}
        if n.get("role"):
            slim_n["role"] = str(n["role"])
        if n.get("source_origin"):
            slim_n["source_origin"] = str(n["source_origin"])
        slim_nodes.append(slim_n)

    raw_edges = ev.get("edges") or []
    cpl_count = sum(
        1 for ed in raw_edges if isinstance(ed, dict) and ed.get("edge_type") == "bib_coupling"
    )
    skeleton: Dict[str, Any] = {
        "step_index": ev.get("step_index", 0),
        "tool_name": ev.get("tool_name", ""),
        "phase": ev.get("phase", ""),
        "payload_tokens": ev.get("payload_tokens", 0),
        "elapsed_ms": ev.get("elapsed_ms", 0.0),
        "truncated": bool(ev.get("truncated", False)),
        "error": ev.get("error"),
        "status_summary": ev.get("status_summary") or {},
        "nodes": slim_nodes,
    }
    if cpl_count:
        skeleton["bib_coupling_count"] = cpl_count
    if include_session_header:
        skeleton["session_id"] = ev.get("session_id", "")
        skeleton["backend_name"] = ev.get("backend_name", "")
        skeleton["timestamp_utc"] = ev.get("timestamp_utc", "")
    return skeleton


def _read_cached_trace(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    st = path.stat()
    sig = (st.st_mtime_ns, st.st_size)
    key = str(path.resolve())
    cached = _TRACE_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1], cached[2]
    raw_events = read_trace_events(path)
    bounded_events: List[Dict[str, Any]] = []
    skeleton_events: List[Dict[str, Any]] = []
    for idx, ev in enumerate(raw_events):
        raw_edges = ev.get("edges")
        if isinstance(raw_edges, list) and len(raw_edges) > _MAX_SERVED_EVENT_EDGES:
            ev = {
                **ev,
                "edges": _bound_event_edges(raw_edges, ev.get("nodes") or []),
            }
        bounded_events.append(ev)
        skeleton_events.append(_build_skeleton_event(ev, include_session_header=(idx == 0)))
    _TRACE_CACHE[key] = (sig, bounded_events, skeleton_events)
    return bounded_events, skeleton_events


def list_trace_files(log_dir: Path) -> List[Dict[str, Any]]:
    """Return lightweight `.jsonl` trace event skeletons in `log_dir`, newest first."""
    if not log_dir.exists() or not log_dir.is_dir():
        return []
    files = sorted(log_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    traces: List[Dict[str, Any]] = []
    for path in files:
        _full, skeletons = _read_cached_trace(path)
        if skeletons:
            traces.append({"filename": path.name, "events": skeletons})
    return traces


def load_trace_events(log_dir: Path, filename: str) -> Dict[str, Any]:
    """Read full bounded events for a single `.jsonl` trace file with path-traversal protection."""
    clean_name = Path(filename).name
    if clean_name != filename or not clean_name.endswith(".jsonl") or ".." in filename:
        raise ValueError(f"Invalid trace filename: {filename!r}")
    target = (log_dir / clean_name).resolve()
    if target.parent != log_dir.resolve() or not target.is_file():
        raise FileNotFoundError(f"Trace file not found: {clean_name}")
    full_events, _skeletons = _read_cached_trace(target)
    return {"filename": clean_name, "events": full_events}


def create_inspector_http_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    log_dir: Path = DEFAULT_LOG_DIR,
) -> ThreadingHTTPServer:
    resolved_log_dir = log_dir.resolve()

    class _InspectorHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def do_GET(self) -> None:  # noqa: N802
            route = urlparse(self.path).path
            if route in _STATIC_ASSETS:
                asset_path, content_type = _STATIC_ASSETS[route]
                if not asset_path.is_file():
                    self._send_json({"error": f"{asset_path.name} missing"}, status=500)
                    return
                self._send_bytes(asset_path.read_bytes(), content_type)
                return

            if route == "/api/traces":
                self._send_json({"traces": list_trace_files(resolved_log_dir)})
                return

            if route.startswith("/api/traces/"):
                fname = unquote(route[len("/api/traces/") :])
                try:
                    self._send_json(load_trace_events(resolved_log_dir, fname))
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                except FileNotFoundError as exc:
                    self._send_json({"error": str(exc)}, status=404)
                return

            self._send_json({"error": f"Unknown route: {route}"}, status=404)

    return ThreadingHTTPServer((host, port), _InspectorHandler)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Start CiteLode Trace & Graph Growth Inspector UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory containing trace_*.jsonl session logs",
    )
    args = parser.parse_args(argv)
    log_dir = Path(args.log_dir).expanduser().resolve() if args.log_dir else default_log_dir()
    server = create_inspector_http_server(host=args.host, port=args.port, log_dir=log_dir)
    actual_host, actual_port = server.server_address[:2]
    print(
        f"CiteLode Inspector UI running at http://{actual_host}:{actual_port} "
        f"(watching {log_dir})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down CiteLode Inspector UI.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
