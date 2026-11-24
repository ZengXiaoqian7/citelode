"""Frozen local benchmark corpus and query-bound DORIS candidate pools.

No downloads, environment lookup, label loading or implicit model invocation.
The bundle format and preparation boundary are documented in docs/bench_backend.md.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from copy import deepcopy
from dataclasses import fields
from datetime import date
from pathlib import Path
from typing import Optional, Sequence
from urllib.parse import unquote

from src.backends.bench_data import (
    DocumentStore,
    clean_text,
    file_sha256,
    jsonl_records,
    read_json,
)
from src.backends.bench_index import (
    BenchDataError,
    BenchIndexError,
    HybridIndex,
    QueryEncoder,
    document_text,
)
from src.contracts import (
    CorpusBackend,
    PagedResult,
    PaperNode,
    PassageSourceScope,
    SectionPassage,
    choose_canonical_id,
    extract_code_urls,
    merge_paper_nodes,
)


class BenchScopeError(BenchDataError):
    """A DORIS query/pool is missing or an operation would escape it."""


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BenchDataError("Expected a nonempty identifier")
    text = unquote(value.strip())
    text = re.sub(r"^https?://(?:www\.)?openalex\.org/", "oa:", text, flags=re.I)
    text = re.sub(
        r"^https?://api\.semanticscholar\.org/CorpusID:", "s2:", text, flags=re.I
    )
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "doi:", text, flags=re.I)
    text = re.sub(
        r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/", "arxiv:", text, flags=re.I
    )
    text = re.sub(r"\.pdf$", "", text, flags=re.I)
    if re.match(r"^(?:doi:)?10\.\d{4,9}/\S+$", text, re.I):
        return "doi:" + re.sub(r"^doi:", "", text, flags=re.I).casefold()
    arxiv = re.fullmatch(
        r"(?:arxiv:)?(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?", text, re.I
    )
    if arxiv:
        return "arxiv:" + arxiv[1].casefold()
    if re.fullmatch(r"(?:oa|s2|doris|arxiv):\S+", text, re.I):
        prefix, suffix = text.split(":", 1)
        if prefix.casefold() == "oa":
            suffix = suffix.upper()
        return prefix.casefold() + ":" + suffix
    return "title:" + " ".join(text.casefold().split())


def _inputs(values: Sequence[str]) -> None:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise BenchDataError("Expected a sequence of identifiers")
    for value in values:
        _identifier(value)


def _bounds(limit: int, date_to: Optional[str]) -> None:
    if type(limit) is not int or limit < 0:
        raise BenchDataError("limit must be a nonnegative integer")
    if date_to is not None:
        if not isinstance(date_to, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}", date_to
        ):
            raise BenchDataError("date_to must be YYYY-MM-DD")
        try:
            date.fromisoformat(date_to)
        except ValueError as exc:
            raise BenchDataError("Invalid date_to") from exc


def _paper(row: dict, *, merged: bool = False) -> PaperNode:
    names = {f.name for f in fields(PaperNode)}
    if set(row) - names or not {
        "paper_id",
        "title",
        "references",
        "cited_by_count",
    } <= set(row):
        raise BenchDataError(
            "Paper fields missing/unknown; labels must stay outside the corpus"
        )
    pid = row["paper_id"]
    if not isinstance(pid, str) or not re.fullmatch(r"(?:oa|s2|arxiv|doris):\S+", pid):
        raise BenchDataError("Expected a canonical namespaced paper_id")
    if not isinstance(row["title"], str) or not row["title"].strip():
        raise BenchDataError("Paper title must be nonempty")
    if type(row["cited_by_count"]) is not int or row["cited_by_count"] < 0:
        raise BenchDataError(
            "Explicit global cited_by_count is required; unknown is not zero"
        )
    for name in ("authors", "references", "aliases", "code_urls"):
        values = row.get(name, [])
        if not isinstance(values, list) or any(
            not isinstance(v, str) or not v.strip() for v in values
        ):
            raise BenchDataError(f"Invalid paper {name}")
        if name in ("references", "aliases"):
            if any(_identifier(v).startswith("title:") for v in values):
                raise BenchDataError(f"{name} must contain IDs, not titles")
    for name in ("abstract", "venue", "paper_url"):
        if not isinstance(row.get(name, ""), str):
            raise BenchDataError(f"Invalid paper {name}")
    if row.get("doi") is not None and (
        not isinstance(row["doi"], str)
        or not _identifier(row["doi"]).startswith("doi:")
    ):
        raise BenchDataError("Invalid DOI")
    if row.get("year") is not None and (
        type(row["year"]) is not int or not 1 <= row["year"] <= 9999
    ):
        raise BenchDataError("Invalid publication year")
    if row.get("pub_date") is not None:
        _bounds(0, row["pub_date"])
        if row.get("year") is not None and row["year"] != int(row["pub_date"][:4]):
            raise BenchDataError("Publication year and date disagree")
    score = row.get("raw_score", 0.0)
    if (
        type(score) not in (int, float)
        or not math.isfinite(score)
        or score < 0
        or (score and not merged)
    ):
        raise BenchDataError(
            "Corpus raw_score must be zero; retrieval scores are not labels"
        )
    node = PaperNode(**deepcopy(row))
    node.raw_score = 0.0
    node.references = sorted({_identifier(value) for value in node.references})
    node.aliases = sorted(set(node.aliases) - {pid})
    return node


class BenchBackend(CorpusBackend):
    def __init__(
        self,
        dataset: str = "litsearch",
        data_dir: str | Path = "data",
        query_id: Optional[str] = None,
        *,
        query_encoder: Optional[QueryEncoder] = None,
        alias_cache_path: Optional[str | Path] = None,
    ):
        if dataset == "doris-mae":
            dataset = "doris"
        if dataset not in ("litsearch", "doris"):
            raise BenchDataError("dataset must be litsearch or doris")
        if dataset == "doris" and (
            not isinstance(query_id, str) or not query_id.strip()
        ):
            raise BenchScopeError(
                "DORIS requires query_id bound to an official candidate pool"
            )
        if dataset == "litsearch" and query_id is not None:
            raise BenchScopeError(
                "LitSearch uses the full corpus, not query-specific pools"
            )
        self.dataset, self._query_id = dataset, query_id
        self.root = Path(data_dir).expanduser().resolve() / "processed" / dataset
        manifest_path = self.root / "manifest.json"
        self._manifest = read_json(manifest_path)
        self._bundle_hash = file_sha256(manifest_path)
        manifest = self._manifest
        expected = {
            "schema_version",
            "dataset",
            "scope",
            "citation_count_scope",
            "sources",
            "files",
            "index",
        }
        if not isinstance(manifest, dict) or set(manifest) != expected:
            raise BenchDataError("Unsupported benchmark manifest fields")
        scope = (
            "full_corpus"
            if dataset == "litsearch"
            else "official_labeled_candidate_pool_per_query"
        )
        if (
            manifest["schema_version"] != "1.0"
            or manifest["dataset"] != dataset
            or manifest["scope"] != scope
        ):
            raise BenchScopeError(
                "Dataset/schema/scope does not match requested benchmark"
            )
        if manifest["citation_count_scope"] != "global":
            raise BenchDataError(
                "Local incoming counts cannot be presented as global cited_by_count"
            )
        sources = manifest["sources"]
        if (
            not isinstance(sources, list)
            or not sources
            or any(
                not isinstance(s, dict)
                or set(s) != {"url", "revision", "license"}
                or any(not isinstance(v, str) or not v.strip() for v in s.values())
                or s["revision"].casefold() in ("main", "master", "latest", "head")
                for s in sources
            )
        ):
            raise BenchDataError(
                "Sources need explicit URL, frozen revision and license"
            )
        if not isinstance(manifest["files"], dict):
            raise BenchDataError("Manifest files must be an object")
        allowed_files = {
            "papers",
            "documents",
            "document_vectors",
            "query_vectors",
            "candidate_pools",
        }
        if set(manifest["files"]) - allowed_files or not {
            "papers",
            "document_vectors",
        } <= set(manifest["files"]):
            raise BenchDataError(
                "Unexpected/missing tool data files; do not include labels"
            )
        if ("candidate_pools" in manifest["files"]) != (dataset == "doris"):
            raise BenchScopeError("Only DORIS requires candidate_pools")
        self._files = {
            name: self._artifact(spec) for name, spec in manifest["files"].items()
        }
        self._papers = {}
        for _, _, row, _ in jsonl_records(self._files["papers"]):
            node = _paper(row)
            if node.paper_id in self._papers:
                raise BenchDataError("Duplicate corpus paper_id")
            self._papers[node.paper_id] = node
        if not self._papers:
            raise BenchDataError("Corpus must not be empty")
        self._base_ids = tuple(self._papers)
        self._redirects: dict[str, str] = {}
        self._identities = self._identity_map(self._papers)
        self._pool = set(self._base_ids)
        if dataset == "doris":
            pools = {}
            for _, _, row, _ in jsonl_records(self._files["candidate_pools"]):
                if (
                    set(row) != {"query_id", "paper_ids"}
                    or not isinstance(row["query_id"], str)
                    or not row["query_id"]
                ):
                    raise BenchScopeError("Candidate pools contain membership only")
                ids = row["paper_ids"]
                if (
                    not isinstance(ids, list)
                    or not ids
                    or any(
                        not isinstance(pid, str) or pid not in self._papers
                        for pid in ids
                    )
                ):
                    raise BenchScopeError(
                        "Candidate pool contains missing/noncanonical members"
                    )
                if row["query_id"] in pools or len(set(ids)) != len(ids):
                    raise BenchScopeError("Duplicate query or pool member")
                pools[row["query_id"]] = set(ids)
            if query_id not in pools:
                raise BenchScopeError(f"Unknown DORIS query_id: {query_id}")
            self._pool = pools[query_id]
        self._documents = DocumentStore(
            self._files.get("documents"), set(self._base_ids)
        )
        self._document_cache = {}
        query_vectors = {}
        if "query_vectors" in self._files:
            for _, _, row, _ in jsonl_records(self._files["query_vectors"]):
                if (
                    set(row) != {"query", "vector"}
                    or not isinstance(row["query"], str)
                    or not row["query"].strip()
                ):
                    raise BenchIndexError(
                        "Query vector records contain query/vector only"
                    )
                if row["query"] in query_vectors:
                    raise BenchIndexError("Duplicate frozen query vector")
                query_vectors[row["query"]] = row["vector"]
        index_spec = manifest["index"]
        if not isinstance(index_spec, dict) or set(index_spec) != {
            "encoder",
            "document_fingerprint",
        }:
            raise BenchIndexError("Expected explicit encoder and document_fingerprint")
        self.index = HybridIndex(
            [
                (pid, document_text(p.title, p.abstract))
                for pid, p in self._papers.items()
            ],
            self._files["document_vectors"],
            index_spec["encoder"],
            index_spec["document_fingerprint"],
            query_vectors,
            query_encoder,
        )
        self._state = None
        self._closed = False
        try:
            if alias_cache_path is not None:
                cache = Path(alias_cache_path).expanduser().resolve()
                if cache.is_relative_to(self.root):
                    raise BenchDataError(
                        "Alias cache must be outside the frozen bundle"
                    )
                cache.parent.mkdir(parents=True, exist_ok=True)
                self._state = sqlite3.connect(cache)
                self._state.execute(
                    "CREATE TABLE IF NOT EXISTS bench_merges (scope TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                self._state.commit()
            self._state_key = self._bundle_hash + ":" + (query_id or "full_corpus")
            self._merges = []
            if self._state is not None:
                stored = self._state.execute(
                    "SELECT value FROM bench_merges WHERE scope=?", (self._state_key,)
                ).fetchone()
                if stored:
                    self._merges = json.loads(stored[0])
                    if not isinstance(self._merges, list):
                        raise BenchDataError("Invalid alias cache")
                    for row in self._merges:
                        node = _paper(row, merged=True)
                        self._merge(node.paper_id, node)
        except Exception:
            self.close()
            raise

    @property
    def query_id(self) -> Optional[str]:
        return self._query_id

    def _artifact(self, spec: dict) -> Path:
        if (
            not isinstance(spec, dict)
            or set(spec) != {"path", "sha256"}
            or not isinstance(spec["path"], str)
        ):
            raise BenchDataError("Artifact requires relative path and sha256")
        path = (self.root / spec["path"]).resolve()
        if Path(spec["path"]).is_absolute() or not path.is_relative_to(
            self.root.resolve()
        ):
            raise BenchDataError("Artifact escapes frozen bundle")
        try:
            digest = file_sha256(path)
        except OSError as exc:
            raise BenchDataError(f"Missing benchmark artifact: {path}") from exc
        if digest != spec["sha256"]:
            raise BenchDataError(f"Artifact sha256 mismatch: {path.name}")
        return path

    @staticmethod
    def _identity_map(papers: dict[str, PaperNode]) -> dict[str, str]:
        identities = {}
        for pid, node in papers.items():
            for alias in [pid, *node.aliases, *([node.doi] if node.doi else [])]:
                key = _identifier(alias)
                if key in identities and identities[key] != pid:
                    raise BenchDataError(
                        "Conflicting identity aliases; prepare/merge identities explicitly"
                    )
                identities[key] = pid
        return identities

    def _check_open(self):
        if self._closed:
            raise BenchDataError("Backend is closed")

    def _canonical(self, raw: str) -> str:
        pid = self._identities.get(_identifier(raw), raw)
        while pid in self._redirects:
            pid = self._redirects[pid]
        return pid

    def _active(self) -> set[str]:
        return {self._canonical(pid) for pid in self._pool}

    def _node(self, pid: str) -> PaperNode:
        node = deepcopy(self._papers[pid])
        node.references = sorted({self._canonical(ref) for ref in node.references})
        return node

    def _scope_note(self) -> str:
        return (
            f"dataset={self.dataset}; scope={self._manifest['scope']}; query_id={self.query_id}; "
            "citation_count_scope=global; citing_scope=local_corpus_or_bound_pool; "
            "out_of_corpus_references_preserved; index_text=frozen_title_abstract_v1"
        )

    def _dated(self, ids: set[str], date_to: Optional[str]) -> tuple[set[str], str]:
        if date_to is None:
            return ids, ""
        unknown = sum(self._papers[pid].pub_date is None for pid in ids)
        return (
            {
                pid
                for pid in ids
                if self._papers[pid].pub_date is not None
                and self._papers[pid].pub_date <= date_to
            },
            f"; date_to={date_to}; unknown_dates_excluded={unknown}",
        )

    def search_papers(
        self, query: str, limit: int = 50, date_to: Optional[str] = None
    ) -> PagedResult[PaperNode]:
        self._check_open()
        _bounds(limit, date_to)
        if not isinstance(query, str) or not query.strip():
            raise BenchDataError("Search query must be nonempty")
        active, date_note = self._dated(self._active(), date_to)
        ranked = (
            self.index.search(query, active, self._canonical)
            if active and limit
            else []
        )
        items = []
        for pid, score in ranked[:limit]:
            node = self._node(pid)
            node.raw_score = score
            items.append(node)
        total = len(active)
        return PagedResult(
            items,
            len(items) < total,
            len(items),
            total,
            source_note=(
                self._scope_note()
                + date_note
                + "; retriever=bm25_cosine_rrf; rrf_k=60; total_is_dense_eligible_corpus"
                + ("; result_limit_reached" if len(items) < total else "")
            ),
        )

    def resolve_papers(self, identifiers: Sequence[str]) -> dict[str, PaperNode]:
        self._check_open()
        _inputs(identifiers)
        active, result = self._active(), {}
        for raw in identifiers:
            key = _identifier(raw)
            pid = self._canonical(raw)
            if key.startswith("title:"):
                matches = [
                    p
                    for p in sorted(active)
                    if _identifier(self._papers[p].title) == key
                ]
                if len(matches) > 1:
                    raise BenchDataError(
                        "Ambiguous exact title within this corpus/pool"
                    )
                pid = matches[0] if matches else ""
            if pid in active:
                result[raw] = self._node(pid)
        return result

    def get_papers_batch(self, paper_ids: Sequence[str]) -> dict[str, PaperNode]:
        self._check_open()
        _inputs(paper_ids)
        active = self._active()
        return {
            raw: self._node(self._canonical(raw))
            for raw in paper_ids
            if self._canonical(raw) in active
        }

    def get_citing_papers(
        self, paper_ids: Sequence[str], limit: int = 100, date_to: Optional[str] = None
    ) -> PagedResult[PaperNode]:
        self._check_open()
        _inputs(paper_ids)
        _bounds(limit, date_to)
        targets = {self._canonical(pid) for pid in paper_ids}
        active, date_note = self._dated(self._active(), date_to)
        nodes = [self._node(pid) for pid in sorted(active)]
        nodes = [node for node in nodes if targets.intersection(node.references)]
        nodes.sort(key=lambda node: (-node.cited_by_count, node.paper_id))
        total = len(nodes)
        return PagedResult(
            nodes[:limit],
            total > limit,
            min(total, limit),
            total,
            source_note=self._scope_note()
            + date_note
            + ("; result_limit_reached" if total > limit else ""),
        )

    def _document(self, pid: str) -> dict:
        if pid not in self._document_cache:
            document = None
            sources = sorted(
                key for key in self._base_ids if self._canonical(key) == pid
            )
            sources.sort(key=lambda key: key != pid)
            for source in sources:
                candidate = self._documents.get(source)
                if candidate and candidate["passages"]:
                    document = candidate
                    break
            if document is None:
                text = clean_text(self._papers[pid].abstract)
                passages = (
                    [
                        SectionPassage(
                            pid, "Abstract", text, PassageSourceScope.ABSTRACT_FALLBACK
                        ).to_dict()
                    ]
                    if text
                    else []
                )
                document = {
                    "normalized_text": text,
                    "passages": passages,
                    "source_paper_id": pid,
                    "source_sha256": None,
                }
            for passage in document["passages"]:
                passage["paper_id"] = pid
            document["source_note"] = self._scope_note()
            self._document_cache[pid] = document
            codes = extract_code_urls(document["normalized_text"])
            self._papers[pid].code_urls = sorted(
                set(self._papers[pid].code_urls) | set(codes)
            )
        return self._document_cache[pid]

    def get_document_record(self, paper_id: str) -> dict:
        self._check_open()
        _identifier(paper_id)
        pid = self._canonical(paper_id)
        if pid not in self._active():
            raise BenchScopeError("Paper unknown or outside the bound candidate pool")
        return deepcopy(self._document(pid))

    def get_paper_passages(self, paper_id: str) -> PagedResult[SectionPassage]:
        document = self.get_document_record(paper_id)
        items = [
            SectionPassage(
                **{**row, "source_scope": PassageSourceScope(row["source_scope"])}
            )
            for row in document["passages"]
        ]
        note = "no_text_available" if not items else items[0].source_scope.value
        return PagedResult(
            items,
            fetched_count=len(items),
            total_estimate=len(items),
            source_note=note + "; " + document["source_note"],
        )

    def _merge(self, canonical_id: str, merged_node: PaperNode):
        active = self._active()
        if canonical_id not in active or self._canonical(canonical_id) != canonical_id:
            raise BenchScopeError(
                "Merge canonical_id must be an existing in-scope canonical paper"
            )
        node = _paper(merged_node.to_dict(), merged=True)
        if node.paper_id != canonical_id:
            raise BenchDataError("merged_node.paper_id must equal canonical_id")
        absorbed = {
            self._canonical(alias) for alias in node.aliases
        } & self._papers.keys()
        if not absorbed <= active:
            raise BenchScopeError("Merge would absorb an out-of-pool paper")
        for pid in sorted(absorbed | {canonical_id}):
            if choose_canonical_id(canonical_id, pid)[0] != canonical_id:
                raise BenchDataError("Merge canonical ID violates namespace priority")
            other = self._node(pid)
            if pid != canonical_id:
                other.aliases = sorted(set(other.aliases) | {pid})
                other.paper_id = canonical_id
            node = merge_paper_nodes(node, other)
        papers = {
            pid: p
            for pid, p in self._papers.items()
            if pid not in absorbed - {canonical_id}
        }
        papers[canonical_id] = node
        identities = self._identity_map(papers)
        for pid in absorbed - {canonical_id}:
            self._redirects[pid] = canonical_id
        self._papers, self._identities = papers, identities
        self._document_cache.clear()

    def register_alias_merge(self, canonical_id: str, merged_node: PaperNode) -> None:
        self._check_open()
        if not isinstance(merged_node, PaperNode):
            raise BenchDataError("Expected a complete merged PaperNode")
        previous = deepcopy(
            (self._papers, self._redirects, self._identities, self._merges)
        )
        try:
            self._merge(canonical_id, merged_node)
            self._merges.append(self._papers[canonical_id].to_dict())
            if self._state is not None:
                with self._state:
                    self._state.execute(
                        "INSERT OR REPLACE INTO bench_merges VALUES(?,?)",
                        (self._state_key, json.dumps(self._merges, ensure_ascii=False)),
                    )
        except Exception:
            self._papers, self._redirects, self._identities, self._merges = previous
            self._document_cache.clear()
            raise

    def get_index_manifest(self) -> dict:
        self._check_open()
        return {
            "dataset": self.dataset,
            "query_id": self.query_id,
            "scope": self._manifest["scope"],
            "bundle_sha256": self._bundle_hash,
            "sources": deepcopy(self._manifest["sources"]),
            "files": deepcopy(self._manifest["files"]),
            "index": self.index.to_manifest(),
            "active_paper_count": len(self._active()),
            "alias_merge_count": len(self._merges),
            "citation_count_scope": "global",
            "citing_scope": "local_corpus_or_bound_pool",
            "model_usage": None,
        }

    def close(self):
        if not self._closed:
            self.index.close()
            if self._state is not None:
                self._state.close()
            self._closed = True

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *args):
        self.close()
