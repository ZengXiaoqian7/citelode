"""Bounded, read-only SQLite slices with one fail-closed temporal policy.

No network, pickle, whole-corpus materialization or historical citation estimates.
Unknown external reference IDs are retained for coupling denominators; nodes stay guarded.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import fields
from datetime import date
from pathlib import Path

from src.contracts import CorpusBackend, PagedResult, PaperNode, PassageSourceScope, SectionPassage

_SEARCH_FUNC_WORDS = frozenset(
    {"a", "an", "the", "of", "in", "on", "to", "for", "with", "by", "and", "or", "at", "from"}
)
_ARXIV_URL_OR_ID_RE = re.compile(
    r"^(?:https?://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|html)/|arxiv:)?(\d{4}\.\d{4,5}|[a-z][a-z.\-]*/\d{7})(?:v\d+)?(?:\.pdf)?$",
    re.I,
)


def _norm_title_key(text: str) -> str:
    return " ".join(re.findall(r"[0-9a-z]+", (text or "").casefold()))


class SnapshotBackend(CorpusBackend):
    citing_requires_resolved_targets = True

    def __init__(self, snapshot_dir, *, target_paper_id=None, cutoff_date=None):
        self.cutoff = date.fromisoformat(cutoff_date) if cutoff_date else None
        self._merges = {}
        self._aliases = {}
        self._canon_cache = {}
        self._raw_cache = {}
        self.snapshot_dir = Path(snapshot_dir).resolve()
        self.connection = sqlite3.connect(
            (self.snapshot_dir / "snapshot.sqlite3").as_uri() + "?mode=ro",
            uri=True,
            check_same_thread=False,
        )
        self.connection.execute("PRAGMA query_only=ON")
        self.connection.execute("PRAGMA cache_size=-65536")
        self.target = self._canonical(target_paper_id) if target_paper_id else None
        target_raw = self._raw(self.target) if self.target else {}
        self._target_ids = {
            self.target,
            target_paper_id,
            *(target_raw or {}).get("aliases", []),
        } - {None}
        self._target_ids.update(self._canonical(a) for a in list(self._target_ids))
        self._meta_index: dict[str, tuple[str, int | None, bool]] | None = None
        self._title_index: dict[str, str] | None = None

    def _ensure_indexes(self) -> None:
        if self._meta_index is not None:
            return
        meta: dict[str, tuple[str, int | None, bool]] = {}
        title_buckets: dict[str, list[str]] = {}
        rows = self.connection.execute(
            "SELECT id, "
            "json_extract(payload,'$.pub_date'), "
            "json_extract(payload,'$.year'), "
            "json_extract(payload,'$.title'), "
            "json_extract(payload,'$.aliases') "
            "FROM papers"
        )
        for pid, pub_date, year, title, aliases_json in rows:
            aliases = json.loads(aliases_json) if isinstance(aliases_json, str) else (aliases_json or [])
            has_target = (pid in self._target_ids) or bool(self._target_ids and (set(aliases) & self._target_ids))
            meta[pid] = (
                pub_date if isinstance(pub_date, str) else "",
                year if type(year) is int else None,
                has_target,
            )
            if isinstance(title, str) and title:
                tkey = _norm_title_key(title)
                if tkey:
                    title_buckets.setdefault(tkey, []).append(pid)
        self._meta_index = meta
        self._title_index = {k: min(pids) for k, pids in title_buckets.items()}

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _canonical(self, identifier):
        value = identifier.strip()
        if value in self._aliases:
            return self._aliases[value]
        if value in self._canon_cache:
            return self._canon_cache[value]
        # Fast path for canonical-form OpenAlex IDs (99%+ of graph reference edges)
        if len(value) > 4 and value.startswith("oa:W") and value[4:].isdigit():
            row = self.connection.execute(
                "SELECT paper_id FROM aliases WHERE alias=?", (value,)
            ).fetchone()
            if row:
                self._canon_cache[value] = row[0]
                return row[0]
            row = self.connection.execute("SELECT id FROM papers WHERE id=?", (value,)).fetchone()
            res = row[0] if row else value
            self._canon_cache[value] = res
            return res
        clean_doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", "", value, flags=re.I).strip()
        variants = [value]
        m_arxiv = _ARXIV_URL_OR_ID_RE.match(value)
        if m_arxiv:
            base_aid = m_arxiv.group(1).lower()
            variants.extend([f"arxiv:{base_aid}", base_aid])
        else:
            variants.append("arxiv:" + value)
        if re.match(r"^W\d+$", value, re.I):
            variants.append("oa:" + value.upper())
        elif value.lower().startswith("oa:w"):
            variants.append("oa:" + value[3:].upper())
        if clean_doi.startswith("10."):
            variants.extend(
                [
                    f"doi:{clean_doi}",
                    f"doi:{clean_doi.lower()}",
                    clean_doi,
                    clean_doi.lower(),
                    f"https://doi.org/{clean_doi}",
                    f"https://doi.org/{clean_doi.lower()}",
                ]
            )
        for alias in dict.fromkeys(variants):
            row = self.connection.execute(
                "SELECT paper_id FROM aliases WHERE alias=?", (alias,)
            ).fetchone()
            if row:
                self._canon_cache[value] = row[0]
                return row[0]
        for cand_id in dict.fromkeys([value, *(v for v in variants if v.startswith(("oa:", "arxiv:")))]):
            row = self.connection.execute("SELECT id FROM papers WHERE id=?", (cand_id,)).fetchone()
            if row:
                self._canon_cache[value] = row[0]
                return row[0]
        if not value.startswith(("oa:", "arxiv:", "doi:")) and not clean_doi.startswith("10."):
            base_title = value.rstrip(".!? ")
            for title_cand in dict.fromkeys([value, base_title, base_title + "."]):
                if not title_cand:
                    continue
                row = self.connection.execute(
                    "SELECT paper_id FROM aliases WHERE alias=?", (title_cand,)
                ).fetchone()
                if row:
                    self._canon_cache[value] = row[0]
                    return row[0]
            t_words = re.findall(r"[0-9a-z]+", value.casefold())
            if t_words:
                tkey = " ".join(t_words)
                self._ensure_indexes()
                if self._title_index is not None and tkey in self._title_index:
                    pid = self._title_index[tkey]
                    self._canon_cache[value] = pid
                    return pid
                low_base = base_title.casefold()
                row = self.connection.execute(
                    "SELECT paper_id FROM aliases WHERE lower(alias) IN (?, ?) ORDER BY paper_id LIMIT 1",
                    (low_base, low_base + "."),
                ).fetchone()
                if row:
                    self._canon_cache[value] = row[0]
                    return row[0]
            row = self.connection.execute(
                "SELECT id FROM papers WHERE json_extract(payload,'$.title')=? ORDER BY id LIMIT 1",
                (value,),
            ).fetchone()
            if row:
                self._canon_cache[value] = row[0]
                return row[0]
        self._canon_cache[value] = value
        return value

    def _raw(self, identifier):
        pid = self._canonical(identifier)
        if pid in self._merges:
            return self._merges[pid]
        if pid in self._raw_cache:
            return self._raw_cache[pid]
        row = self.connection.execute("SELECT payload FROM papers WHERE id=?", (pid,)).fetchone()
        parsed = json.loads(row[0]) if row else None
        self._raw_cache[pid] = parsed
        return parsed

    def _allowed_id(self, paper_id, boundary=None, *, inclusive=False):
        if not paper_id or paper_id in self._target_ids:
            return False
        if paper_id in self._merges:
            return self._allowed(self._merges[paper_id], boundary, inclusive=inclusive)
        if paper_id in self._raw_cache:
            return self._allowed(self._raw_cache[paper_id], boundary, inclusive=inclusive)
        self._ensure_indexes()
        assert self._meta_index is not None
        meta = self._meta_index.get(paper_id)
        if meta is None or meta[2]:
            return False
        pub_date, year, _ = meta
        return self._date_allowed(pub_date, year, boundary, inclusive=inclusive)

    def _date_allowed(self, pub_date, year, boundary=None, *, inclusive=False):
        def before(cut, include):
            if not cut:
                return True
            try:
                published = date.fromisoformat(pub_date or "")
                return published <= cut if include else published < cut
            except (ValueError, TypeError):
                return type(year) is int and year < cut.year

        return before(self.cutoff, False) and before(boundary, inclusive)

    def _allowed(self, raw, boundary=None, *, inclusive=False):
        if (
            not raw
            or raw["paper_id"] in self._target_ids
            or set(raw.get("aliases", [])) & self._target_ids
        ):
            return False
        return self._date_allowed(
            raw.get("pub_date") or "", raw.get("year"), boundary, inclusive=inclusive
        )

    def _node(self, raw):
        if not self._allowed(raw):
            return None
        values = {f.name: raw[f.name] for f in fields(PaperNode) if f.name in raw}
        if self.cutoff or self.target:
            references = set()
            for ref in raw.get("references", []):
                canonical = self._canonical(ref)
                if ref in self._target_ids or canonical in self._target_ids:
                    continue
                if self._meta_index is not None and canonical in self._meta_index and canonical not in self._merges:
                    if self._allowed_id(canonical):
                        references.add(canonical)
                else:
                    metadata = self._raw(canonical)
                    if metadata is None or self._allowed(metadata):
                        references.add(canonical)
            values["references"] = sorted(references)
        return PaperNode(**values)

    def _page(self, cursor, limit, boundary=None):
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a nonnegative integer")
        self._ensure_indexes()
        items = []
        seen = set()
        count = 0
        for (raw_pid,) in cursor:
            pid = self._aliases.get(raw_pid, raw_pid)
            if pid in seen:
                continue
            seen.add(pid)
            if self._allowed_id(pid, boundary, inclusive=True):
                count += 1
                if len(items) < limit:
                    items.append(self._node(self._raw(pid)))
        return PagedResult(
            items,
            truncated=count > limit,
            total_estimate=count,
            source_note="frozen observed slice; citations are snapshot cumulative counts",
        )

    def search_papers(self, query, limit=50, date_to=None):
        raw_terms = re.findall(r"\w+", query)
        if not raw_terms:
            return PagedResult([])
        content_terms = [t for t in raw_terms if t.casefold() not in _SEARCH_FUNC_WORDS]
        terms = content_terms or raw_terms
        expression = " OR ".join('"' + t + '"' for t in terms)
        cursor = self.connection.execute(
            "SELECT p.id FROM search s JOIN papers p ON p.id=s.paper_id WHERE search MATCH ? ORDER BY bm25(search),p.id",
            (expression,),
        )
        return self._page(cursor, limit, date.fromisoformat(date_to) if date_to else None)

    def get_papers_batch(self, paper_ids):
        result = {}
        for identifier in dict.fromkeys(paper_ids):
            node = self._node(self._raw(identifier))
            if node:
                result[identifier] = node
        return result

    def resolve_papers(self, identifiers):
        return self.get_papers_batch(identifiers)

    def get_citing_papers(self, paper_ids, limit=50, date_to=None):
        targets = [self._canonical(p) for p in paper_ids if self._allowed(self._raw(p))]
        if not targets:
            return PagedResult([])
        targets += [alias for alias, canonical in self._aliases.items() if canonical in targets]
        # All citation rows are derived from stored references; filter BOTH endpoints.
        marks = ",".join("?" for _ in targets)
        cursor = self.connection.execute(
            f"SELECT DISTINCT p.id FROM citations c JOIN papers p ON p.id=c.source WHERE c.target IN ({marks}) OR c.target IN (SELECT alias FROM aliases WHERE paper_id IN ({marks})) ORDER BY COALESCE(CAST(json_extract(p.payload,'$.cited_by_count') AS INTEGER),0) DESC, json_extract(p.payload,'$.pub_date') DESC, p.id ASC",
            targets + targets,
        )
        return self._page(cursor, limit, date.fromisoformat(date_to) if date_to else None)

    def get_paper_passages(self, paper_id):
        node = self._node(self._raw(paper_id))
        if not node:
            return PagedResult([], source_note="filtered_or_unavailable")
        identities = [node.paper_id] + [
            alias
            for alias, canonical in self._aliases.items()
            if canonical == node.paper_id and alias != node.paper_id
        ]
        items = []
        for identity in identities:
            rows = self.connection.execute(
                "SELECT payload FROM passages WHERE paper_id=? ORDER BY idx", (identity,)
            )
            items = []
            for (payload,) in rows:
                passage = json.loads(payload)
                passage["paper_id"] = node.paper_id
                passage["source_scope"] = PassageSourceScope(passage["source_scope"])
                items.append(SectionPassage(**passage))
            if items:
                break
        if not items and node.abstract:
            items = [
                SectionPassage(
                    node.paper_id,
                    "Abstract",
                    node.abstract,
                    PassageSourceScope.ABSTRACT_FALLBACK,
                    0,
                )
            ]
        return PagedResult(items, source_note="frozen_text" if items else "no_text_available")

    def register_alias_merge(self, canonical_id, merged_node):
        # Only a small per-session merge overlay; the frozen SQLite is never modified.
        if canonical_id != merged_node.paper_id or not self._allowed(self._raw(canonical_id)):
            raise ValueError("Cannot merge a filtered or unknown snapshot identity")
        if not self._allowed(merged_node.to_dict()):
            raise ValueError("Cannot merge a target identity")
        self._merges[canonical_id] = merged_node.to_dict()
        self._canon_cache.clear()
        self._raw_cache.pop(canonical_id, None)
        for alias in [canonical_id, *merged_node.aliases]:
            self._aliases[alias] = canonical_id
