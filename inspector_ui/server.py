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

from src.trace_logger import read_trace_events

UI_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = UI_DIR / "index.html"
DEMO_SUITE_JS_PATH = UI_DIR / "demo_suite.js"
DEFAULT_LOG_DIR = UI_DIR.parent / "logs"

_STATIC_ASSETS: Dict[str, Tuple[Path, str]] = {
    "/": (INDEX_HTML_PATH, "text/html; charset=utf-8"),
    "/index.html": (INDEX_HTML_PATH, "text/html; charset=utf-8"),
    "/demo_suite.js": (DEMO_SUITE_JS_PATH, "application/javascript; charset=utf-8"),
}

_TRACE_CACHE: Dict[str, Tuple[Tuple[int, int], List[Dict[str, Any]]]] = {}


def _read_cached_events(path: Path) -> List[Dict[str, Any]]:
    st = path.stat()
    sig = (st.st_mtime_ns, st.st_size)
    key = str(path.resolve())
    cached = _TRACE_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1]
    events = read_trace_events(path)
    _TRACE_CACHE[key] = (sig, events)
    return events


def list_trace_files(log_dir: Path) -> List[Dict[str, Any]]:
    """Return non-empty `.jsonl` trace payloads in `log_dir`, newest first."""
    if not log_dir.exists() or not log_dir.is_dir():
        return []
    files = sorted(log_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    traces: List[Dict[str, Any]] = []
    for path in files:
        events = _read_cached_events(path)
        if events:
            traces.append({"filename": path.name, "events": events})
    return traces


def load_trace_events(log_dir: Path, filename: str) -> Dict[str, Any]:
    """Read raw events for a single `.jsonl` trace file with path-traversal protection."""
    clean_name = Path(filename).name
    if clean_name != filename or not clean_name.endswith(".jsonl") or ".." in filename:
        raise ValueError(f"Invalid trace filename: {filename!r}")
    target = (log_dir / clean_name).resolve()
    if target.parent != log_dir.resolve() or not target.is_file():
        raise FileNotFoundError(f"Trace file not found: {clean_name}")
    return {"filename": clean_name, "events": _read_cached_events(target)}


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
        default=str(DEFAULT_LOG_DIR),
        help="Directory containing trace_*.jsonl session logs",
    )
    args = parser.parse_args(argv)
    log_dir = Path(args.log_dir).resolve()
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
