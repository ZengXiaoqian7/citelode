"""
Shared Non-Intrusive Session Trace Logger (`src/trace_logger.py`).

Replaces stateful `graph_id` tool arguments:
- Automatically appends structured `TraceEvent` JSON lines to `logs/trace_<session_id>.jsonl`.
- Captures graph nodes, coupling/citation edges, cluster tags, pagination truncation flags,
  elapsed latency, and dual-category payload token accounting (`exploration` vs `verification`).
- Consumed identically by `eval/run_agentic.py` and `inspector_ui/`.
"""

from __future__ import annotations

import json
import math
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

ToolPhase = Literal["exploration", "verification", "other"]

try:
    import tiktoken  # type: ignore

    _ENCODING = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENCODING = None


def count_tokens(text: str) -> int:
    """Count tokens via `tiktoken` (`cl100k_base`) when available; fallback to conservative heuristic."""
    if not text:
        return 0
    if _ENCODING is not None:
        return len(_ENCODING.encode(text))
    # Fallback (~4 chars per token for English/JSON, ~1.5 chars for CJK)
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return max(1, math.ceil(ascii_chars / 3.8 + non_ascii / 1.6))


@dataclass
class TraceNodeSnapshot:
    paper_id: str
    title: str
    year: Optional[int] = None
    cited_by_count: int = 0
    cluster_id: Optional[int] = None
    role: str = "candidate"  # e.g. "seed", "direct_hit", "cluster_anchor", "bridge", "candidate"
    score: float = 0.0
    source_origin: str = ""  # e.g. "search", "two_hop_coupling", "co_citation"


@dataclass
class TraceEdgeSnapshot:
    source: str
    target: str
    edge_type: str  # e.g. "cites", "bib_coupling", "co_citation", "hybrid_sim"
    weight: float = 1.0
    shared_via: Optional[str] = None


@dataclass
class TraceEvent:
    session_id: str
    step_index: int
    timestamp_utc: str
    tool_name: str
    phase: ToolPhase
    backend_name: str
    inputs: Dict[str, Any]
    elapsed_ms: float
    payload_chars: int
    payload_tokens: int
    cumulative_payload_tokens: int
    output_text: str = ""
    truncated: bool = False
    truncation_notes: List[str] = field(default_factory=list)
    nodes: List[TraceNodeSnapshot] = field(default_factory=list)
    edges: List[TraceEdgeSnapshot] = field(default_factory=list)
    clusters: List[Dict[str, Any]] = field(default_factory=list)
    status_summary: Dict[str, int] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def infer_tool_phase(tool_name: str) -> ToolPhase:
    name = tool_name.lower()
    if any(k in name for k in ("evidence", "fulltext", "snippet", "passage")):
        return "verification"
    if any(k in name for k in ("search", "cluster", "coupling", "citation", "expand")):
        return "exploration"
    return "other"


class TraceLogger:
    """Thread-safe JSONL session trace logger."""

    def __init__(
        self,
        log_dir: Optional[Path] = None,
        session_id: Optional[str] = None,
        backend_name: str = "unknown",
    ) -> None:
        base_dir = log_dir or (Path(__file__).resolve().parents[1] / "logs")
        base_dir.mkdir(parents=True, exist_ok=True)
        ts_prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.session_id = session_id or f"{ts_prefix}_{uuid.uuid4().hex[:8]}"
        self.backend_name = backend_name
        self.trace_path = base_dir / f"trace_{self.session_id}.jsonl"
        self._lock = threading.Lock()
        self._step = 0
        self._cumulative_payload_tokens = 0
        self._phase_tokens: Dict[str, int] = {
            "exploration": 0,
            "verification": 0,
            "other": 0,
        }

    @property
    def phase_token_totals(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._phase_tokens)

    def log_call(
        self,
        tool_name: str,
        inputs: Dict[str, Any],
        output_text: str,
        elapsed_ms: float,
        truncated: bool = False,
        truncation_notes: Sequence[str] = (),
        nodes: Sequence[TraceNodeSnapshot] = (),
        edges: Sequence[TraceEdgeSnapshot] = (),
        clusters: Sequence[Dict[str, Any]] = (),
        status_summary: Optional[Dict[str, int]] = None,
        error: Optional[str] = None,
        phase: Optional[ToolPhase] = None,
    ) -> TraceEvent:
        resolved_phase: ToolPhase = phase or infer_tool_phase(tool_name)
        p_chars = len(output_text or "")
        p_tokens = count_tokens(output_text or "")

        with self._lock:
            self._step += 1
            self._cumulative_payload_tokens += p_tokens
            self._phase_tokens[resolved_phase] = (
                self._phase_tokens.get(resolved_phase, 0) + p_tokens
            )
            event = TraceEvent(
                session_id=self.session_id,
                step_index=self._step,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                tool_name=tool_name,
                phase=resolved_phase,
                backend_name=self.backend_name,
                inputs=dict(inputs),
                elapsed_ms=round(elapsed_ms, 2),
                payload_chars=p_chars,
                payload_tokens=p_tokens,
                cumulative_payload_tokens=self._cumulative_payload_tokens,
                output_text=output_text or "",
                truncated=truncated,
                truncation_notes=list(truncation_notes),
                nodes=list(nodes),
                edges=list(edges),
                clusters=list(clusters),
                status_summary=dict(status_summary or {}),
                error=error,
            )
            with open(self.trace_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        return event


def read_trace_events(trace_path: Path) -> List[Dict[str, Any]]:
    """Load all logged JSONL events from a session trace file."""
    events: List[Dict[str, Any]] = []
    if not trace_path.exists():
        return events
    with open(trace_path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                events.append(json.loads(stripped))
    return events
