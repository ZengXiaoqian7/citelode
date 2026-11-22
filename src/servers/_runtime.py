"""
Shared MCP Server Runtime Helpers (`src/servers/_runtime.py`).

Provides:
1. Dynamic backend instantiation (`fixture`, `live`, `bench`) without hard-importing
   unmerged Track A modules until requested.
2. Compatibility across `mcp >= 2.0` (`MCPServer`), `mcp 1.x` (`FastMCP`), and a
   zero-dependency JSON-RPC 2.0 stdio fallback so unit tests and CLI tools work in
   both bare Python and full virtual environments.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.backends.fixture_backend import FixtureBackend
from src.contracts import CorpusBackend

try:
    from mcp.server.mcpserver import MCPServer as _SDKMCPServer  # type: ignore
except ImportError:
    try:
        from mcp.server.fastmcp import FastMCP as _SDKMCPServer  # type: ignore
    except ImportError:
        _SDKMCPServer = None


@dataclass
class RegisteredTool:
    name: str
    description: str
    parameters_schema: Dict[str, Any]
    handler: Callable[..., str]


def has_mcp_sdk() -> bool:
    return _SDKMCPServer is not None


def _instantiate_with_supported_kwargs(cls: type, kwargs: Dict[str, Any]) -> Any:
    sig = inspect.signature(cls.__init__)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    else:
        filtered = {
            k: v
            for k, v in kwargs.items()
            if k in sig.parameters and k != "self" and v is not None
        }
    return cls(**filtered)


def _find_backend_subclass(module: Any, preferred_names: Sequence[str]) -> type:
    for name in preferred_names:
        cand = getattr(module, name, None)
        if isinstance(cand, type) and issubclass(cand, CorpusBackend) and cand is not CorpusBackend:
            return cand
    for _name, obj in inspect.getmembers(module, inspect.isclass):
        if issubclass(obj, CorpusBackend) and obj is not CorpusBackend:
            return obj
    raise RuntimeError(f"No CorpusBackend subclass found in module {module.__name__}")


def create_backend(
    backend_spec: Optional[str] = None,
    **kwargs: Any,
) -> Tuple[CorpusBackend, str]:
    """
    Instantiate a `CorpusBackend` from spec string (`fixture` | `live` | `bench` | `litsearch` | `doris`).
    """
    spec = (backend_spec or os.environ.get("CITELODE_BACKEND", "fixture")).strip().lower()

    if spec == "fixture":
        cap_env = os.environ.get("CITELODE_FIXTURE_CITING_CAP")
        if cap_env and "default_citing_cap" not in kwargs:
            kwargs["default_citing_cap"] = int(cap_env)
        return _instantiate_with_supported_kwargs(FixtureBackend, kwargs), "fixture"

    if spec == "live":
        try:
            mod = importlib.import_module("src.backends.live_backend")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "LiveBackend (`src/backends/live_backend.py`) is not available in this branch yet. "
                "Merge Track A's `live_backend.py` or use `--backend fixture`."
            ) from exc
        cls = _find_backend_subclass(mod, ("LiveBackend",))
        env_kwargs = {
            "db_path": os.environ.get("CITELODE_SQLITE_PATH"),
            "cache_path": os.environ.get("CITELODE_SQLITE_PATH"),
            "mailto": os.environ.get("CITELODE_OPENALEX_MAILTO"),
            **kwargs,
        }
        return _instantiate_with_supported_kwargs(cls, env_kwargs), "live"

    if spec in ("bench", "litsearch", "doris", "doris-mae"):
        try:
            mod = importlib.import_module("src.backends.bench_backend")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "BenchBackend (`src/backends/bench_backend.py`) is not available in this branch yet. "
                "Merge Track A's `bench_backend.py` or use `--backend fixture`."
            ) from exc
        cls = _find_backend_subclass(mod, ("BenchBackend",))
        dataset_hint = "doris" if "doris" in spec else "litsearch"
        env_kwargs = {
            "dataset": kwargs.get("dataset") or (dataset_hint if spec != "bench" else None),
            "mode": kwargs.get("mode") or (dataset_hint if spec != "bench" else None),
            "data_dir": os.environ.get("CITELODE_DATA_DIR"),
            **kwargs,
        }
        return _instantiate_with_supported_kwargs(cls, env_kwargs), spec

    raise ValueError(f"Unsupported backend specification: {spec!r}. Expected fixture | live | bench.")


def build_sdk_mcp_server(
    server_name: str,
    description: str,
    tools: Sequence[RegisteredTool],
) -> Any:
    """Build an official `mcp` SDK server (`MCPServer` in v2 / `FastMCP` in v1) when installed."""
    if _SDKMCPServer is None:
        return None
    init_sig = inspect.signature(_SDKMCPServer.__init__)
    if "description" in init_sig.parameters:
        srv = _SDKMCPServer(name=server_name, description=description)
    else:
        srv = _SDKMCPServer(server_name)
    for t in tools:
        srv.tool(name=t.name, description=t.description)(t.handler)
    return srv


def handle_jsonrpc_message(
    req: Dict[str, Any],
    server_name: str,
    tools_by_name: Dict[str, RegisteredTool],
) -> Optional[Dict[str, Any]]:
    """
    Process a single MCP JSON-RPC 2.0 request dictionary (used by zero-dep stdio fallback
    and protocol unit tests). Returns `None` for notifications without `id`.
    """
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    if req_id is None:
        # JSON-RPC notification (e.g., notifications/initialized)
        return None

    if method == "initialize":
        client_proto = params.get("protocolVersion", "2024-11-05")
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": server_name, "version": "0.1.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        tool_entries = [
            {
                "name": t.name,
                "description": t.description,
                "inputSchema": t.parameters_schema,
            }
            for t in tools_by_name.values()
        ]
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tool_entries}}

    if method == "tools/call":
        t_name = params.get("name", "")
        t_args = params.get("arguments") or {}
        tool = tools_by_name.get(t_name)
        if tool is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {t_name}"},
            }
        try:
            text_out = tool.handler(**t_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": str(text_out)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Tool execution error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_mcp_stdio(
    server_name: str,
    description: str,
    tools: Sequence[RegisteredTool],
    force_fallback: bool = False,
) -> None:
    """Run MCP server over stdio via official `mcp` SDK if present, else zero-dep JSON-RPC loop."""
    if not force_fallback and _SDKMCPServer is not None:
        srv = build_sdk_mcp_server(server_name, description, tools)
        srv.run(transport="stdio")
        return

    tools_by_name = {t.name: t for t in tools}
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_jsonrpc_message(msg, server_name, tools_by_name)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
