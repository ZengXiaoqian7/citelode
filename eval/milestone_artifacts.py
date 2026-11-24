"""Attempt-local evidence for the fixed-order integration driver, without extra requests."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sqlite3
import subprocess
import sys
import uuid
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.contracts import CorpusBackend, PassageSourceScope
from src import trace_logger


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_manifest() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]

    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args],
                cwd=root,
                text=True,
                encoding="utf-8",
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    files = sorted(
        path
        for folder in ("src", "eval", "configs")
        for path in (root / folder).rglob("*")
        if path.is_file()
        and path.suffix in (".py", ".toml")
        and not path.name.startswith("local")
    )
    return {
        "git_head": git("rev-parse", "HEAD"),
        "git_parents": git("show", "-s", "--format=%P", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "git_status": git("status", "--porcelain"),
        "source_sha256": {
            path.relative_to(root).as_posix(): file_sha256(path) for path in files
        },
        "python": sys.version,
        "platform": platform.platform(),
        "payload_token_method": (
            "tiktoken:cl100k_base"
            if trace_logger._ENCODING is not None
            else "character_heuristic"
        ),
        "model_usage": None,
        "driver_transport": "direct_service_calls",
    }


class ObservedBackend(CorpusBackend):
    """Forward the six methods and retain the exact metadata and passage observations."""

    def __init__(self, backend: CorpusBackend):
        self.backend = backend
        self.nodes: dict[str, Any] = {}
        self.aliases: dict[str, str] = {}
        self.passages: dict[str, Any] = {}
        self.errors: dict[str, str] = {}

    def _remember(self, nodes):
        for node in nodes:
            self.nodes[node.paper_id] = deepcopy(node)
            for alias in [node.paper_id, *node.aliases]:
                self.aliases[alias] = node.paper_id

    def search_papers(self, query, limit=50, date_to=None):
        result = self.backend.search_papers(query, limit=limit, date_to=date_to)
        self._remember(result.items)
        return result

    def resolve_papers(self, identifiers):
        result = self.backend.resolve_papers(identifiers)
        self._remember(result.values())
        self.aliases.update({raw: node.paper_id for raw, node in result.items()})
        return result

    def get_papers_batch(self, paper_ids):
        result = self.backend.get_papers_batch(paper_ids)
        self._remember(result.values())
        self.aliases.update({raw: node.paper_id for raw, node in result.items()})
        return result

    def get_citing_papers(self, paper_ids, limit=100, date_to=None):
        result = self.backend.get_citing_papers(paper_ids, limit=limit, date_to=date_to)
        self._remember(result.items)
        return result

    def get_paper_passages(self, paper_id):
        canonical = self.aliases.get(paper_id, paper_id)
        try:
            result = self.backend.get_paper_passages(paper_id)
        except Exception as exc:
            self.errors[canonical] = str(exc)
            raise
        self.passages[canonical] = deepcopy(result)
        return result

    def register_alias_merge(self, canonical_id, merged_node):
        self.backend.register_alias_merge(canonical_id, merged_node)
        self._remember([merged_node])

    def text_scopes(self):
        verified, unavailable = [], []
        counts = {"fulltext": 0, "abstract_fallback": 0, "unavailable": 0}
        for paper_id, result in self.passages.items():
            nonempty = [p for p in result.items if p.text.strip()]
            if not nonempty:
                unavailable.append(paper_id)
                counts["unavailable"] += 1
            else:
                verified.append(paper_id)
                scope = (
                    "fulltext"
                    if any(
                        p.source_scope == PassageSourceScope.FULLTEXT for p in nonempty
                    )
                    else "abstract_fallback"
                )
                counts[scope] += 1
        for paper_id in self.errors:
            if paper_id not in unavailable:
                unavailable.append(paper_id)
                counts["unavailable"] += 1
        return (
            verified,
            unavailable,
            counts,
            [f"{pid}: {error}" for pid, error in self.errors.items()],
        )


class MilestoneArtifacts:
    def __init__(self, base_dir: Path, runtime: dict, tasks: list[dict]):
        self.run_id = (
            "m1_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")
            + uuid.uuid4().hex[:10]
        )
        self.directory = base_dir.expanduser().resolve() / self.run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        backend = runtime.get("backend", {})
        cache = Path(backend["cache_path"]) if backend.get("mode") == "live" else None
        self.manifest = {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "started_at": utc_now(),
            "state": "running",
            "runtime": runtime,
            "cache_before": (
                {
                    "path": str(cache),
                    "existed": cache.exists(),
                    "bytes": cache.stat().st_size if cache.is_file() else None,
                    "note": "File presence cannot establish wholly cold or hot requests; inspect source fetched_at",
                }
                if cache is not None
                else None
            ),
            "tasks": tasks,
            "code": code_manifest(),
            "sessions": [],
        }
        self.write_json("manifest.json", self.manifest)

    def write_json(self, relative: str | Path, value: Any) -> Path:
        target = self.directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(target)
        return target

    def task_path(self, index: int, task_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", task_id)[:64] or "task"
        digest = hashlib.sha256(task_id.encode()).hexdigest()[:8]
        return Path("tasks") / f"{index:02d}_{safe}_{digest}"

    def snapshot(self, observed: ObservedBackend, task_path: Path) -> list[str]:
        self.write_json(
            task_path / "papers.json",
            {pid: n.to_dict() for pid, n in observed.nodes.items()},
        )
        self.write_json(
            task_path / "passages.json",
            {
                pid: {
                    "items": [p.to_dict() for p in res.items],
                    "source_note": res.source_note,
                    "truncated": res.truncated,
                    "total_estimate": res.total_estimate,
                }
                for pid, res in observed.passages.items()
            },
        )
        backend = observed.backend
        errors = []
        source_reader = getattr(backend, "get_source_records", None)
        document_reader = getattr(backend, "get_document_record", None)
        sources, documents = {}, {}
        for paper_id in sorted(
            set(observed.nodes) | set(observed.passages) | set(observed.errors)
        ):
            try:
                if callable(source_reader):
                    sources[paper_id] = source_reader(paper_id)
                if callable(document_reader) and paper_id in observed.passages:
                    record = document_reader(paper_id)
                    if record is not None:
                        text = record["normalized_text"]
                        for passage in record["passages"]:
                            start = passage["char_offset"]
                            if (
                                text[start : start + len(passage["text"])]
                                != passage["text"]
                            ):
                                raise ValueError("Normalized document offset mismatch")
                        documents[paper_id] = record
            except Exception as exc:
                errors.append(f"{paper_id}: {exc}")
        self.write_json(task_path / "sources.json", sources)
        self.write_json(task_path / "documents.json", documents)
        store = getattr(backend, "store", None)
        if store is not None and isinstance(
            getattr(store, "connection", None), sqlite3.Connection
        ):
            # Consistent backup includes raw HTTP bytes; it does not copy request headers.
            destination = self.directory / task_path / "cache_snapshot.sqlite3"
            with store.lock, closing(sqlite3.connect(destination)) as backup:
                store.connection.backup(backup)
        self.write_json(
            task_path / "snapshot.json",
            {
                "source_helper_available": callable(source_reader),
                "document_helper_available": callable(document_reader),
                "errors": errors,
            },
        )
        return errors

    def finish(self, summary: dict) -> None:
        self.write_json("summary.json", summary)
        self.manifest.update(state="finished", finished_at=utc_now())
        self.write_json("manifest.json", self.manifest)
        checksums = {
            path.relative_to(self.directory).as_posix(): file_sha256(path)
            for path in sorted(self.directory.rglob("*"))
            if path.is_file() and path.name != "checksums.json"
        }
        self.write_json("checksums.json", checksums)
