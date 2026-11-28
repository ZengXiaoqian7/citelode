"""
Shared MCP Server Runtime Helpers (`src/servers/_runtime.py`).

Provides:
1. Unified backend instantiation (`fixture`, `snapshot`, `live`).
2. Shared traced tool execution wrapper and OpenAI/SDK schema builders for `OursMCPService`
   and `BaselineMCPService`.
3. Compatibility across `mcp >= 2.0` (`MCPServer`), `mcp 1.x` (`FastMCP`), and a
   zero-dependency JSON-RPC 2.0 stdio fallback.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from typing import Annotated, Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

from src.backends.fixture_backend import FixtureBackend
from src.backends.live_backend import LiveBackend
from src.backends.snapshot_backend import SnapshotBackend
from src.config import RuntimeSettings
from src.contracts import CorpusBackend
from src.trace_logger import TraceLogger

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


def create_backend(
    backend_spec: Optional[str] = None,
    *,
    settings: Optional[RuntimeSettings] = None,
    **kwargs: Any,
) -> Tuple[CorpusBackend, str]:
    """
    Instantiate a `CorpusBackend` (`fixture` | `snapshot` | `live`) explicitly.
    When `settings` (`RuntimeSettings` from `src.config.load_settings`) is supplied,
    reuses `RuntimeSettings.backend_kwargs()` without re-reading `os.environ` so
    `defaults < TOML < env < CLI` precedence stays authoritative.
    """
    if settings is not None:
        spec = (backend_spec or settings.backend.mode).strip().lower()
        if spec not in ("fixture", "snapshot", "live"):
            raise ValueError(
                f"Unsupported backend specification: {spec!r}. Expected fixture | snapshot | live."
            )
        effective = (
            settings
            if spec == settings.backend.mode
            else replace(settings, backend=replace(settings.backend, mode=spec))
        )
        base = effective.backend_kwargs()
    else:
        spec = (backend_spec or os.environ.get("CITELODE_BACKEND", "fixture")).strip().lower()
        if spec == "fixture":
            cap_env = os.environ.get("CITELODE_FIXTURE_CITING_CAP", "").strip()
            base = {"default_citing_cap": int(cap_env)} if cap_env else {}
        elif spec == "snapshot":
            base = {
                "snapshot_dir": os.environ.get("CITELODE_SNAPSHOT_DIR", "").strip() or None,
                "target_paper_id": os.environ.get("CITELODE_TARGET_PAPER_ID", "").strip() or None,
                "cutoff_date": os.environ.get("CITELODE_CUTOFF_DATE", "").strip() or None,
            }
        elif spec == "live":
            base = {
                "cache_path": os.environ.get("CITELODE_SQLITE_PATH", "").strip() or None,
                "mailto": os.environ.get("CITELODE_OPENALEX_MAILTO", "").strip() or None,
                "api_key": os.environ.get("OPENALEX_API_KEY", "").strip() or None,
            }
        else:
            raise ValueError(
                f"Unsupported backend specification: {spec!r}. Expected fixture | snapshot | live."
            )

    resolved_kwargs = {k: v for k, v in {**base, **kwargs}.items() if v is not None}
    if spec == "fixture":
        return FixtureBackend(**resolved_kwargs), "fixture"
    if spec == "snapshot":
        return SnapshotBackend(**resolved_kwargs), "snapshot"
    return LiveBackend(**resolved_kwargs), "live"


def run_traced_tool(
    logger: TraceLogger,
    *,
    tool_name: str,
    inputs: Dict[str, Any],
    phase: str,
    fn: Callable[[], Tuple[str, Dict[str, Any]]],
) -> str:
    """Execute a stateless MCP tool handler and append its `TraceEvent` atomically."""
    t0 = time.perf_counter()
    try:
        output_text, log_extra = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.log_call(
            tool_name=tool_name,
            inputs=inputs,
            output_text=output_text,
            elapsed_ms=elapsed_ms,
            phase=phase,
            **log_extra,
        )
        return output_text
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.log_call(
            tool_name=tool_name,
            inputs=inputs,
            output_text=f"Error in {tool_name}: {exc}",
            elapsed_ms=elapsed_ms,
            error=str(exc),
            phase=phase,
        )
        raise


def to_openai_tool_schemas(tools: Sequence[RegisteredTool]) -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters_schema,
            },
        }
        for t in tools
    ]


class MCPServiceBase:
    """Shared OpenAI schema & official SDK server helpers for CiteLode MCP services."""

    _server_name: str = ""
    _server_description: str = ""

    def registered_tools(self) -> List[RegisteredTool]:
        raise NotImplementedError

    def openai_tool_schemas(self) -> List[Dict[str, Any]]:
        return to_openai_tool_schemas(self.registered_tools())

    def build_sdk_server(self) -> Any:
        return build_sdk_mcp_server(
            server_name=self._server_name,
            description=self._server_description,
            tools=self.registered_tools(),
        )


def resolve_session_id(args_session_id: Optional[str], env_map: Mapping[str, str]) -> Optional[str]:
    return args_session_id or (env_map.get("CITELODE_SESSION_ID", "").strip() or None)


_JSON_SCALAR_TYPES: Dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
}


def _python_type_for_schema(prop: Dict[str, Any]) -> Any:
    """Map a small JSON-schema subset (scalars, enums, arrays of scalars) to a Python type."""
    enum = prop.get("enum")
    if isinstance(enum, list) and enum:
        return Literal[tuple(enum)]  # type: ignore[valid-type]
    json_type = prop.get("type")
    if json_type == "array":
        item_type = _python_type_for_schema(prop.get("items") or {"type": "string"})
        return List[item_type]  # type: ignore[valid-type]
    return _JSON_SCALAR_TYPES.get(json_type, Any)


def _schema_bound_handler(tool: RegisteredTool) -> Callable[..., str]:
    """
    Wrap `tool.handler` with a signature derived from `tool.parameters_schema`.

    SDK servers build their `inputSchema` from the Python signature; attaching
    `Annotated[..., Field(description=...)]` keeps the hand-written parameter
    descriptions and defaults visible to real MCP hosts.
    """
    from pydantic import Field  # pydantic ships with the mcp SDK

    schema = tool.parameters_schema or {}
    properties: Dict[str, Any] = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    params: List[inspect.Parameter] = []
    for name, prop in properties.items():
        annotation = Annotated[
            _python_type_for_schema(prop), Field(description=prop.get("description", ""))
        ]
        if name in required or "default" not in prop:
            default = inspect.Parameter.empty if name in required else None
        else:
            default = prop["default"]
        params.append(
            inspect.Parameter(
                name,
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=annotation,
            )
        )
    params.sort(key=lambda p: p.default is not inspect.Parameter.empty)
    handler = tool.handler

    def bound(**kwargs: Any) -> str:
        return handler(**{k: v for k, v in kwargs.items() if v is not None})

    bound.__name__ = tool.name
    bound.__doc__ = tool.description
    bound.__signature__ = inspect.Signature(params, return_annotation=str)  # type: ignore[attr-defined]
    return bound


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
        srv.tool(name=t.name, description=t.description)(_schema_bound_handler(t))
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
