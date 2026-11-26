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
        variants = [value, "arxiv:" + value, "doi:" + value.removeprefix("https://doi.org/")]
        for alias in variants:
            row = self.connection.execute(
                "SELECT paper_id FROM aliases WHERE alias=?", (alias,)
            ).fetchone()
            if row:
                self._canon_cache[value] = row[0]
                return row[0]
        row = self.connection.execute("SELECT id FROM papers WHERE id=?", (value,)).fetchone()
        if row:
            self._canon_cache[value] = row[0]
            return row[0]
        if not value.startswith(("oa:", "arxiv:", "doi:")):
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

    def _allowed(self, raw, boundary=None, *, inclusive=False):
        if (
            not raw
            or raw["paper_id"] in self._target_ids
            or set(raw.get("aliases", [])) & self._target_ids
        ):
            return False

        def before(cut, include):
            if not cut:
                return True
            try:
                published = date.fromisoformat(raw.get("pub_date") or "")
                return published <= cut if include else published < cut
            except (ValueError, TypeError):
                year = raw.get("year")
                return type(year) is int and year < cut.year

        return before(self.cutoff, False) and before(boundary, inclusive)

    def _node(self, raw):
        if not self._allowed(raw):
            return None
        values = {f.name: raw[f.name] for f in fields(PaperNode) if f.name in raw}
        if self.cutoff or self.target:
            references = set()
            for ref in raw.get("references", []):
                canonical = self._canonical(ref)
                metadata = self._raw(canonical)
                if (
                    ref not in self._target_ids
                    and canonical not in self._target_ids
                    and (metadata is None or self._allowed(metadata))
                ):
                    references.add(canonical)
            values["references"] = sorted(references)
        return PaperNode(**values)

    def _page(self, cursor, limit, boundary=None):
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a nonnegative integer")
        items = []
        seen = set()
        count = 0
        for (payload,) in cursor:
            raw = json.loads(payload)
            raw = self._raw(raw["paper_id"]) or raw
            if raw["paper_id"] in seen:
                continue
            seen.add(raw["paper_id"])
            if self._allowed(raw, boundary, inclusive=True):
                count += 1
                if len(items) < limit:
                    items.append(self._node(raw))
        return PagedResult(
            items,
            truncated=count > limit,
            total_estimate=count,
            source_note="frozen observed slice; citations are snapshot cumulative counts",
        )

    def search_papers(self, query, limit=50, date_to=None):
        terms = re.findall(r"\w+", query)
        if not terms:
            return PagedResult([])
        expression = " OR ".join('"' + t + '"' for t in terms)
        cursor = self.connection.execute(
            "SELECT p.payload FROM search s JOIN papers p ON p.id=s.paper_id WHERE search MATCH ? ORDER BY bm25(search),p.id",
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
            f"SELECT DISTINCT p.payload FROM citations c JOIN papers p ON p.id=c.source WHERE c.target IN ({marks}) OR c.target IN (SELECT alias FROM aliases WHERE paper_id IN ({marks})) ORDER BY COALESCE(CAST(json_extract(p.payload,'$.cited_by_count') AS INTEGER),0) DESC, json_extract(p.payload,'$.pub_date') DESC, p.id ASC",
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
