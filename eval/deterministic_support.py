"""Validated evaluation inputs, replayed backend observations and attempt artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

from eval.deterministic_metrics import EvaluationError, unique_ids
from src.backends.bench_data import file_sha256, jsonl_records
from src.contracts import CorpusBackend


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def export(value):
    if is_dataclass(value):
        return export(asdict(value))
    if isinstance(value, dict):
        return {key: export(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [export(item) for item in value]
    return value


@dataclass(frozen=True)
class RetrievalQuery:
    query_id: str
    query: str
    search_queries: tuple[str, ...]
    conditions: tuple[str, ...]
    query_type: str = "unspecified"

    @classmethod
    def from_dict(cls, row):
        if set(row) - {
            "query_id",
            "query",
            "search_queries",
            "conditions",
            "query_type",
        }:
            raise EvaluationError("Query file contains unknown fields/labels")
        for key in ("query_id", "query"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise EvaluationError(f"Query {key} must be a nonempty string")
        searches = unique_ids(row.get("search_queries", [row["query"]]))
        conditions = unique_ids(row.get("conditions", [row["query"]]))
        if (
            not searches
            or not conditions
            or any(value != value.strip() for value in searches + conditions)
        ):
            raise EvaluationError(
                "Query searches/conditions must be nonempty, without surrounding whitespace"
            )
        kind = row.get("query_type", "unspecified")
        if kind not in ("inline", "author", "unspecified", "synthetic"):
            raise EvaluationError("Unsupported query_type")
        return cls(
            row["query_id"], row["query"], tuple(searches), tuple(conditions), kind
        )


@dataclass(frozen=True)
class Judgments:
    query_id: str
    relevant_ids: frozenset[str]
    judged_ids: frozenset[str] | None
    doc_aspects: dict[str, set[str]]
    required_aspects: frozenset[str]
    label_source: dict

    @classmethod
    def from_dict(cls, row):
        if set(row) - {
            "query_id",
            "relevant_ids",
            "judged_ids",
            "doc_aspects",
            "required_aspects",
            "label_source",
        }:
            raise EvaluationError(
                "Unknown judgment fields; binarize explicitly during preparation"
            )
        if not isinstance(row.get("query_id"), str) or not row["query_id"]:
            raise EvaluationError("Judgment query_id must be explicit")
        relevant = unique_ids(row.get("relevant_ids", []))
        if "relevant_ids" not in row:
            raise EvaluationError(
                "relevant_ids must be explicit, including a genuine empty set"
            )
        judged = (
            frozenset(unique_ids(row["judged_ids"])) if "judged_ids" in row else None
        )
        aspects = row.get("doc_aspects", {})
        if not isinstance(aspects, dict):
            raise EvaluationError(
                "doc_aspects must map IDs to explicit positive aspect lists"
            )
        normalized = {}
        for pid, values in aspects.items():
            unique_ids([pid])
            normalized[pid] = set(unique_ids(values))
        required = frozenset(unique_ids(row.get("required_aspects", [])))
        if any(not values <= required for values in normalized.values()):
            raise EvaluationError("Undeclared required aspect")
        source = row.get("label_source")
        if (
            not isinstance(source, dict)
            or set(source) != {"kind", "reference", "revision", "binarization"}
            or any(not isinstance(v, str) or not v.strip() for v in source.values())
        ):
            raise EvaluationError(
                "label_source requires kind/reference/revision/binarization"
            )
        if source["kind"] not in (
            "human",
            "llm",
            "mixed",
            "official_unspecified",
            "synthetic",
        ):
            raise EvaluationError("Unknown label source kind")
        if judged is not None and not set(relevant) <= judged:
            raise EvaluationError("Relevant IDs must be explicitly judged")
        return cls(
            row["query_id"],
            frozenset(relevant),
            judged,
            normalized,
            required,
            deepcopy(source),
        )


def load_inputs(query_path: Path, judgment_path: Path):
    queries, judgments = [], {}
    seen = set()
    for _, _, row, _ in jsonl_records(query_path):
        query = RetrievalQuery.from_dict(row)
        if query.query_id in seen:
            raise EvaluationError("Duplicate query_id")
        seen.add(query.query_id)
        queries.append(query)
    for _, _, row, _ in jsonl_records(judgment_path):
        item = Judgments.from_dict(row)
        if item.query_id in judgments:
            raise EvaluationError("Duplicate judgment query_id")
        judgments[item.query_id] = item
    if not queries:
        raise EvaluationError("Query file is empty")
    return queries, judgments


class FrozenObservations(CorpusBackend):
    """Capture real results once and replay copies for controlled ablations.

    Freeze only the coupling comparison, not unrelated later algorithms. Errors
    are cached too; a variant cannot gain a successful retry while its peer fails.
    """

    def __init__(self, backend):
        self.backend = backend
        self.citing_requires_resolved_targets = getattr(
            backend, "citing_requires_resolved_targets", False
        )
        self.cache, self.events = {}, []
        self.frozen = False

    def _call(self, name, *args, **kwargs):
        key = json.dumps([name, args, kwargs], ensure_ascii=False, sort_keys=True)
        cached = key in self.cache
        event = {
            "method": name,
            "args": deepcopy(args),
            "kwargs": deepcopy(kwargs),
            "replayed": cached,
        }
        try:
            if not cached:
                if self.frozen:
                    raise EvaluationError(
                        f"Coupling comparison requested a new observation: {name}"
                    )
                try:
                    self.cache[key] = (
                        deepcopy(getattr(self.backend, name)(*args, **kwargs)),
                        None,
                    )
                except Exception as exc:
                    self.cache[key] = (None, f"{type(exc).__name__}: {exc}")
            value, error = self.cache[key]
            if error:
                raise EvaluationError(error)
            event["result"] = export(deepcopy(value))
            return deepcopy(value)
        except Exception as exc:
            event["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.events.append(event)

    def search_papers(self, query, limit=50, date_to=None):
        return self._call("search_papers", query, limit=limit, date_to=date_to)

    def resolve_papers(self, identifiers):
        return self._call("resolve_papers", list(identifiers))

    def get_papers_batch(self, paper_ids):
        return self._call("get_papers_batch", list(paper_ids))

    def get_citing_papers(self, paper_ids, limit=100, date_to=None):
        return self._call(
            "get_citing_papers", list(paper_ids), limit=limit, date_to=date_to
        )

    def get_paper_passages(self, paper_id):
        return self._call("get_paper_passages", paper_id)

    def register_alias_merge(self, canonical_id, merged_node):
        if self.frozen:
            raise EvaluationError(
                "Cannot merge identities during a frozen coupling comparison"
            )
        self.backend.register_alias_merge(canonical_id, merged_node)
        self.cache.clear()
        self.events.append(
            {
                "method": "register_alias_merge",
                "canonical_id": canonical_id,
                "merged_node": merged_node.to_dict(),
            }
        )


def source_manifest() -> dict:
    root = Path(__file__).resolve().parents[1]

    def git(*args):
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

    paths = sorted(
        path
        for folder in ("src", "eval", "configs")
        for path in (root / folder).rglob("*")
        if path.is_file()
        and path.suffix in (".py", ".toml")
        and not path.name.startswith("local")
    )
    return {
        "git_head": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "git_status": git("status", "--porcelain"),
        "source_sha256": {
            path.relative_to(root).as_posix(): file_sha256(path) for path in paths
        },
        "python": sys.version,
        "platform": platform.platform(),
    }


class EvaluationArtifacts:
    def __init__(self, base_dir: Path, manifest: dict):
        self.run_id = (
            "det_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")
            + uuid.uuid4().hex[:10]
        )
        self.directory = base_dir.expanduser().resolve() / self.run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.manifest = {
            **manifest,
            "run_id": self.run_id,
            "started_at": utc_now(),
            "state": "running",
            "code": source_manifest(),
        }
        self.write("manifest.json", self.manifest)

    def write(self, relative, value):
        path = self.directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def finish(self, summary):
        self.manifest.update(state="finished", finished_at=utc_now())
        self.write("manifest.json", self.manifest)
        self.write("summary.json", summary)
        self.write(
            "checksums.json",
            {
                path.relative_to(self.directory).as_posix(): file_sha256(path)
                for path in sorted(self.directory.rglob("*.json"))
                if path.name != "checksums.json"
            },
        )
