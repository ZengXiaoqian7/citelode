"""Prepare bounded reference-completion snapshots. --dry-run is strictly read-only.

Stored citation counts are cumulative at observation, NOT reconstructed at cutoff.
Citing pages are a fixed bounded observation shared by every offline variant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

from eval.acquisition import HTTPBudget, ReadOnlyCache
from src.backends.live_backend import (
    OPENALEX_WORK_SELECT,
    normalize_arxiv_html,
    parse_openalex_work,
)
from src.contracts import PaperNode, merge_paper_nodes

SCHEMA = """CREATE TABLE IF NOT EXISTS papers (id TEXT PRIMARY KEY,payload TEXT);
CREATE TABLE IF NOT EXISTS aliases (alias TEXT PRIMARY KEY,paper_id TEXT);
CREATE INDEX IF NOT EXISTS idx_aliases_paper_id ON aliases(paper_id);
CREATE TABLE IF NOT EXISTS passages (paper_id TEXT,idx INTEGER,payload TEXT,PRIMARY KEY(paper_id,idx));
CREATE TABLE IF NOT EXISTS citations (source TEXT,target TEXT,PRIMARY KEY(source,target));
CREATE INDEX IF NOT EXISTS idx_citations_target ON citations(target);
CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(paper_id UNINDEXED,title,abstract);
CREATE TABLE IF NOT EXISTS jobs (key TEXT PRIMARY KEY,payload TEXT);
CREATE TABLE IF NOT EXISTS observed_candidates (id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS protected_targets (id TEXT PRIMARY KEY);"""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _typed_identities(node: PaperNode) -> list[str]:
    items = [node.paper_id]
    for alias in node.aliases:
        if alias and alias.startswith(("oa:", "arxiv:", "doi:")):
            items.append(alias)
    if node.doi:
        items.append(node.doi)
        clean_doi = "doi:" + node.doi.removeprefix("https://doi.org/").lower()
        items.append(clean_doi)
    return list(dict.fromkeys(items))


class SnapshotWriter:
    def __init__(self, directory):
        import sqlite3

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.directory / "snapshot.sqlite3")
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.executescript(SCHEMA)
        self.repair_typed_duplicates()

    def repair_typed_duplicates(self):
        groups: dict[str, list[str]] = {}
        rows = self.connection.execute("SELECT id, payload FROM papers ORDER BY id").fetchall()
        by_id: dict[str, PaperNode] = {}
        for pid, payload in rows:
            node = PaperNode(**json.loads(payload))
            by_id[pid] = node
            for ident in _typed_identities(node):
                if ident != pid:
                    groups.setdefault(ident, []).append(pid)
        if not any(len(pids) > 1 for pids in groups.values()):
            return
        parent = {pid: pid for pid in by_id}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for pids in groups.values():
            if len(pids) > 1:
                root = find(pids[0])
                for other in pids[1:]:
                    parent[find(other)] = root
        clusters: dict[str, list[str]] = {}
        for pid in by_id:
            clusters.setdefault(find(pid), []).append(pid)
        protected = {
            r[0] for r in self.connection.execute("SELECT id FROM protected_targets").fetchall()
        }
        for members in clusters.values():
            if len(members) <= 1:
                continue
            prot = [m for m in members if m in protected]
            canonical = prot[0] if prot else sorted(members)[0]
            absorbed = [m for m in members if m != canonical]
            merged = by_id[canonical]
            for other_id in absorbed:
                other = by_id[other_id]
                other.aliases = sorted(set(other.aliases) | {other_id})
                other.paper_id = canonical
                merged = merge_paper_nodes(merged, other)
            merged.aliases = sorted((set(merged.aliases) | set(absorbed)) - {canonical})
            is_protected = canonical in protected
            was_searchable = not is_protected and bool(
                self.connection.execute(
                    f"SELECT 1 FROM search WHERE paper_id IN ({','.join('?' for _ in members)}) LIMIT 1",
                    members,
                ).fetchone()
            )
            was_candidate = not is_protected and bool(
                self.connection.execute(
                    f"SELECT 1 FROM observed_candidates WHERE id IN ({','.join('?' for _ in members)}) LIMIT 1",
                    members,
                ).fetchone()
            )
            with self.connection as c:
                for other_id in absorbed:
                    if not c.execute(
                        "SELECT 1 FROM passages WHERE paper_id=? LIMIT 1", (canonical,)
                    ).fetchone():
                        c.execute(
                            "UPDATE OR IGNORE passages SET paper_id=? WHERE paper_id=?",
                            (canonical, other_id),
                        )
                    c.execute("DELETE FROM passages WHERE paper_id=?", (other_id,))
                    c.execute("DELETE FROM search WHERE paper_id=?", (other_id,))
                    c.execute("DELETE FROM citations WHERE source=?", (other_id,))
                    c.execute("DELETE FROM observed_candidates WHERE id=?", (other_id,))
                    c.execute("DELETE FROM papers WHERE id=?", (other_id,))
                    c.execute("UPDATE aliases SET paper_id=? WHERE paper_id=?", (canonical, other_id))
            self.paper(
                merged,
                searchable=was_searchable,
                include_citations=not is_protected,
                candidate=was_candidate,
            )

    def protect_targets(self, identifiers):
        with self.connection as c:
            c.executemany(
                "INSERT OR IGNORE INTO protected_targets VALUES (?)", [(p,) for p in identifiers]
            )
            for pid in identifiers:
                c.execute("DELETE FROM search WHERE paper_id=?", (pid,))
                c.execute("DELETE FROM citations WHERE source=?", (pid,))
                c.execute("DELETE FROM observed_candidates WHERE id=?", (pid,))

    def paper(self, node, *, searchable=True, include_citations=True, candidate=True):
        with self.connection as c:
            typed = _typed_identities(node)
            matched = []
            for ident in typed:
                row = c.execute(
                    "SELECT paper_id FROM aliases WHERE alias=?", (ident,)
                ).fetchone()
                if row and c.execute("SELECT 1 FROM papers WHERE id=?", (row[0],)).fetchone():
                    if row[0] not in matched:
                        matched.append(row[0])
            protected_matches = [
                m
                for m in [node.paper_id, *matched]
                if c.execute("SELECT 1 FROM protected_targets WHERE id=?", (m,)).fetchone()
            ]
            canonical = (
                protected_matches[0]
                if protected_matches
                else (matched[0] if matched else node.paper_id)
            )
            absorbed = sorted((set(matched) | {node.paper_id}) - {canonical})
            merged = node
            if merged.paper_id != canonical:
                merged.aliases = sorted(set(merged.aliases) | {merged.paper_id})
                merged.paper_id = canonical
            for existing_id in [canonical, *absorbed]:
                row = c.execute("SELECT payload FROM papers WHERE id=?", (existing_id,)).fetchone()
                if row:
                    prev = PaperNode(**json.loads(row[0]))
                    if prev.paper_id != canonical:
                        prev.aliases = sorted(set(prev.aliases) | {prev.paper_id})
                        prev.paper_id = canonical
                    merged = merge_paper_nodes(prev, merged)
            merged.aliases = sorted((set(merged.aliases) | set(absorbed)) - {canonical})
            is_protected = bool(protected_matches)
            if absorbed and not is_protected:
                marks = ",".join("?" for _ in absorbed)
                if c.execute(
                    f"SELECT 1 FROM search WHERE paper_id IN ({marks}) LIMIT 1", absorbed
                ).fetchone():
                    searchable = True
                if c.execute(
                    f"SELECT 1 FROM observed_candidates WHERE id IN ({marks}) LIMIT 1", absorbed
                ).fetchone():
                    candidate = True
            for other_id in absorbed:
                if not c.execute(
                    "SELECT 1 FROM passages WHERE paper_id=? LIMIT 1", (canonical,)
                ).fetchone():
                    c.execute(
                        "UPDATE OR IGNORE passages SET paper_id=? WHERE paper_id=?",
                        (canonical, other_id),
                    )
                c.execute("DELETE FROM passages WHERE paper_id=?", (other_id,))
                c.execute("DELETE FROM search WHERE paper_id=?", (other_id,))
                c.execute("DELETE FROM citations WHERE source=?", (other_id,))
                c.execute("DELETE FROM observed_candidates WHERE id=?", (other_id,))
                c.execute("DELETE FROM papers WHERE id=?", (other_id,))
                c.execute("UPDATE aliases SET paper_id=? WHERE paper_id=?", (canonical, other_id))
            if is_protected:
                searchable = include_citations = candidate = False
                c.execute("DELETE FROM search WHERE paper_id=?", (canonical,))
                c.execute("DELETE FROM observed_candidates WHERE id=?", (canonical,))
            if candidate:
                c.execute("INSERT OR IGNORE INTO observed_candidates VALUES (?)", (canonical,))
            c.execute(
                "INSERT OR REPLACE INTO papers VALUES (?,?)",
                (canonical, json.dumps(merged.to_dict())),
            )
            if searchable:
                c.execute("DELETE FROM search WHERE paper_id=?", (canonical,))
                c.execute(
                    "INSERT INTO search VALUES (?,?,?)",
                    (canonical, merged.title, merged.abstract),
                )
            for alias in [
                canonical,
                merged.title,
                *merged.aliases,
                *([merged.doi] if merged.doi else []),
                *absorbed,
            ]:
                if alias:
                    c.execute("INSERT OR REPLACE INTO aliases VALUES (?,?)", (alias, canonical))
            c.execute("DELETE FROM citations WHERE source=?", (canonical,))
            if include_citations:
                c.executemany(
                    "INSERT OR IGNORE INTO citations VALUES (?,?)",
                    [(canonical, r) for r in merged.references],
                )

    def passages(self, pid, items):
        with self.connection as c:
            c.execute("DELETE FROM passages WHERE paper_id=?", (pid,))
            c.executemany(
                "INSERT INTO passages VALUES (?,?,?)",
                [
                    (pid, i, json.dumps(p.to_dict() if hasattr(p, "to_dict") else p))
                    for i, p in enumerate(items)
                ],
            )

    def close(self):
        try:
            self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self.connection.execute("PRAGMA journal_mode=DELETE")
        except Exception:
            pass
        self.connection.close()


def oa_url(params):
    return "https://api.openalex.org/works?" + urlencode(
        sorted({"select": OPENALEX_WORK_SELECT, **params}.items())
    )


def shared_metadata_ids(nodes, hub_cap=150):
    """Degree metadata affects edges only for shared non-hub references, never singleton refs."""
    counts = Counter()
    for node in nodes:
        counts.update(set(node.references) - {node.paper_id})
    return {ref for ref, count in counts.items() if 2 <= count <= hub_cap}


def target_candidates(cache, count=30):
    candidates = []
    for (key,) in cache.connection.execute(
        "SELECT key FROM live_cache WHERE namespace='documents' ORDER BY key"
    ):
        pid = key.split("|", 1)[0]
        node = cache.paper(pid)
        if not node or not 2024 <= (node.get("year") or 0) <= 2026 or not node.get("pub_date"):
            continue
        doc = cache.document(pid) or {}
        if "html" not in doc.get("normalization_version", "") or not any(
            a.startswith("arxiv:") for a in node.get("aliases", [])
        ):
            continue
        native = cache.native(pid) or {}
        topics = native.get("topics", [])
        area = topics[0].get("display_name") if topics else None
        candidates.append((area or "unclassified", pid))
    # Round robin across native subfields; no handcrafted target-specific queries.
    buckets = {}
    for area, pid in candidates:
        buckets.setdefault(area, []).append(pid)
    buckets = dict(sorted(buckets.items(), key=lambda item: (-len(item[1]), item[0]))[:6])
    selected = []
    while any(buckets.values()) and len(selected) < count:
        for area in sorted(buckets):
            if buckets[area] and len(selected) < count:
                selected.append(buckets[area].pop(0))
    return selected


def plan_snapshot(cache, targets, *, citing_limit=40):
    import random

    from eval.run_refcompletion import native_queries

    jobs = {}
    revealed = {}
    gaps = []
    gold_missing = set()
    public_missing = set()

    def add(kind, url, **extra):
        key = hashlib.sha256(url.encode()).hexdigest()
        response = cache.response(url)
        reusable = bool(response)
        if reusable and kind == "native":
            data = json.loads(response.body)
            reusable = "keywords" in data or "topics" in data
        jobs[key] = {
            "kind": kind,
            "url": url,
            "key": key,
            "cached": reusable,
            **extra,
        }

    def graph(seeds, cutoff):
        nodes = [cache.paper(s) for s in seeds]
        references = sorted({r for p in nodes if p for r in p.get("references", [])})
        observed = {p["paper_id"]: PaperNode(**p) for p in nodes if p}
        for ref in references:
            record = cache.paper(ref)
            if record:
                observed[record["paper_id"]] = PaperNode(**record)
        public_missing.update(
            r for r in shared_metadata_ids(observed.values()) if not cache.paper(r)
        )
        foundations = sorted(
            (r for r in references if cache.paper(r) and cache.paper(r)["cited_by_count"] <= 10000),
            key=lambda r: (cache.paper(r)["cited_by_count"], r),
        )[:10]
        for ids in [sorted(seeds), *[[r] for r in foundations]]:
            add(
                "citing",
                oa_url(
                    {
                        "filter": "cites:"
                        + "|".join(r.removeprefix("oa:") for r in ids)
                        + ",to_publication_date:"
                        + (cutoff - timedelta(days=1)).isoformat(),
                        "sort": "cited_by_count:desc,publication_date:desc",
                        "per_page": citing_limit,
                        "cursor": "*",
                    }
                ),
            )

    for pid in targets:
        node = cache.paper(pid)
        if not node:
            raise ValueError("Target metadata must be resolved before planning: " + pid)
        native = cache.native(pid)
        if not native:
            add("native", "https://api.openalex.org/works/" + pid.removeprefix("oa:"), paper_id=pid)
        refs = [cache.paper(r) for r in node.get("references", [])]
        gold_missing.update(r for r, p in zip(node.get("references", []), refs) if not p)
        cutoff = date.fromisoformat(node["pub_date"])

        def older(p):
            if not p:
                return False
            try:
                return date.fromisoformat(p.get("pub_date") or "") < cutoff
            except ValueError:
                return (p.get("year") or 9999) < cutoff.year

        eligible = sorted(
            {p["paper_id"] for p in refs if older(p) and p["cited_by_count"] <= 10000}
        )
        revealed[pid] = (
            [random.Random(seed).sample(eligible, 3) for seed in (42, 43)]
            if len(eligible) >= 3
            else []
        )
        if not revealed[pid]:
            gaps.append({"paper_id": pid, "reason": "seed_metadata_incomplete_or_insufficient"})
        for seeds in revealed[pid]:
            graph(seeds, cutoff)
        for query in native_queries(native or {}):
            add(
                "search",
                oa_url(
                    {
                        "search": query,
                        "filter": "to_publication_date:" + (cutoff - timedelta(days=1)).isoformat(),
                        "per_page": 50,
                        "cursor": "*",
                    }
                ),
            )
        doc = cache.document(pid) or {}
        if not doc.get("passages"):
            alias = next((a for a in node.get("aliases", []) if a.startswith("arxiv:")), None)
            if alias:
                add("html", "https://arxiv.org/html/" + alias[6:], paper_id=pid)
    for kind, missing in [
        ("metadata", sorted(public_missing)),
        ("gold_metadata", sorted(gold_missing - public_missing)),
    ]:
        for start in range(0, len(missing), 100):
            chunk = missing[start : start + 100]
            add(
                kind,
                oa_url(
                    {
                        "filter": "ids.openalex:" + "|".join(p.removeprefix("oa:") for p in chunk),
                        "per_page": len(chunk),
                    }
                ),
                ids=chunk,
            )
    return {
        "targets": targets,
        "target_count": len(targets),
        "native_topic_counts": {
            area: sum(
                ((cache.native(p) or {}).get("topics") or [{}])[0].get("display_name") == area
                for p in targets
            )
            for area in sorted(
                {
                    ((cache.native(p) or {}).get("topics") or [{}])[0].get(
                        "display_name", "unclassified"
                    )
                    for p in targets
                }
            )
        },
        "cached_native_count": sum(bool(cache.native(p)) for p in targets),
        "minimum_planned_http_attempts": sum(not j["cached"] for j in jobs.values()),
        "jobs": list(jobs.values()),
        "revealed_seed_sets": revealed,
        "gaps": gaps,
        "conditional_requests": "New shared non-hub reference metadata, missing native topics, and E1-B selected seed neighborhoods depend on new responses; unavailable offline.",
        "observation_policy": f"Native-query top50 public pool and revealed-seed top{citing_limit} citation neighborhoods; hidden bibliography metadata is evaluator-only.",
    }


def build_snapshot(cache, directory, targets, *, budget, api_key=None, citing_limit=40):
    from eval.run_refcompletion import native_queries
    from src.algorithms.search_cluster import search_and_cluster
    from src.backends.snapshot_backend import SnapshotBackend

    plan = plan_snapshot(cache, targets, citing_limit=citing_limit)
    writer = SnapshotWriter(directory)
    writer.protect_targets(targets)
    manifest_path = Path(directory) / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    previous_attempts = (
        old.get("http_attempts_total", 0)
        if manifest_path.exists()
        else sum(
            not json.loads(r[0]).get("cache_reuse", True)
            for r in writer.connection.execute("SELECT payload FROM jobs")
        )
    )
    budget.limit = max(0, budget.limit - previous_attempts)
    failures = []
    sources = []
    unresolved = set()
    attempted = set()
    from urllib.parse import parse_qs, urlsplit

    for (payload_str,) in writer.connection.execute("SELECT payload FROM jobs"):
        saved_job = json.loads(payload_str)
        filt = parse_qs(urlsplit(saved_job.get("url", "")).query).get("filter", [""])[0]
        if filt.startswith("ids.openalex:"):
            attempted.update("oa:" + x for x in filt.split(":", 1)[1].split("|") if x)
    queued = {j["key"] for j in plan["jobs"]}
    jobs = list(plan["jobs"])
    private_gold = {}
    natives = {p: cache.native(p) for p in targets}
    all_target_refs = {r for pid in targets for r in (cache.paper(pid) or {}).get("references", [])}
    evaluated_subgraphs: list[tuple[str, str, tuple[str, ...]]] = []

    def raw(pid):
        row = writer.connection.execute(
            "SELECT payload FROM papers WHERE id=? OR id=(SELECT paper_id FROM aliases WHERE alias=?)",
            (pid, pid),
        ).fetchone()
        return json.loads(row[0]) if row else (cache.paper(pid) or private_gold.get(pid))

    def remember_gold(record):
        identities = {record["paper_id"], *record.get("aliases", [])}
        if identities & all_target_refs:
            private_gold[record["paper_id"]] = record
            return True
        return False

    def public(pid, *, candidate=True):
        existing = writer.connection.execute(
            "SELECT id, payload FROM papers WHERE id=? OR id=(SELECT paper_id FROM aliases WHERE alias=?)",
            (pid, pid),
        ).fetchone()
        if existing:
            if candidate and not writer.connection.execute(
                "SELECT 1 FROM protected_targets WHERE id=?", (existing[0],)
            ).fetchone():
                with writer.connection as c:
                    c.execute("INSERT OR IGNORE INTO observed_candidates VALUES (?)", (existing[0],))
            return json.loads(existing[1])
        node = cache.paper(pid) or private_gold.get(pid)
        if node:
            writer.paper(PaperNode(**node), searchable=False, candidate=candidate)
        return node

    def enqueue(kind, params, **extra):
        url = oa_url(params)
        key = hashlib.sha256(url.encode()).hexdigest()
        if key not in queued:
            queued.add(key)
            jobs.append({"kind": kind, "url": url, "key": key, **extra})

    def graph(seeds, cutoff, target_pid=None):
        if target_pid:
            entry = (target_pid, cutoff, tuple(sorted(seeds)))
            if entry not in evaluated_subgraphs:
                evaluated_subgraphs.append(entry)
        nodes = [public(s) for s in seeds]
        refs = sorted({r for p in nodes if p for r in p["references"]})
        for r in refs:
            public(r, candidate=False)
        foundations = sorted(
            (r for r in refs if raw(r) and raw(r)["cited_by_count"] <= 10000),
            key=lambda r: (raw(r)["cited_by_count"], r),
        )[:10]
        for ids in [sorted(seeds), *[[r] for r in foundations]]:
            enqueue(
                "citing",
                {
                    "filter": "cites:"
                    + "|".join(r.removeprefix("oa:") for r in ids)
                    + ",to_publication_date:"
                    + (date.fromisoformat(cutoff) - timedelta(days=1)).isoformat(),
                    "sort": "cited_by_count:desc,publication_date:desc",
                    "per_page": citing_limit,
                    "cursor": "*",
                },
            )

    def native_searches(pid, native):

        cutoff = date.fromisoformat(cache.paper(pid)["pub_date"])
        for query in native_queries(native):
            enqueue(
                "search",
                {
                    "search": query,
                    "filter": "to_publication_date:" + (cutoff - timedelta(days=1)).isoformat(),
                    "per_page": 50,
                    "cursor": "*",
                },
            )

    for pid in targets:
        node = cache.paper(pid)
        # Full target text supports E2, but target bibliography never constructs the public pool.
        writer.paper(PaperNode(**node), searchable=False, include_citations=False)
        doc = cache.document(pid) or {}
        if doc.get("passages"):
            writer.passages(pid, doc["passages"])
        for r in node["references"]:
            p = cache.paper(r)
            if p:
                private_gold[p["paper_id"]] = p
        for seeds in plan["revealed_seed_sets"][pid]:
            graph(seeds, node["pub_date"], pid)
    for pid in targets:
        sources.append(cache.provenance("papers", pid))
        sources.append(cache.provenance("documents", pid + "|"))
        if pid in cache.native_provenance:
            sources.append(cache.native_provenance[pid])
    b_seed_sets = {}
    b_phase_done = False
    seed_phase_done = False
    from eval.run_refcompletion import OPTIONS
    from src.algorithms.coupling_ppr import _collect_corpus, _CountingBackend

    try:
        while True:
            if not jobs:
                if not seed_phase_done:
                    import random

                    seed_phase_done = True
                    for pid in targets:
                        node = cache.paper(pid)
                        cutoff = date.fromisoformat(node["pub_date"])
                        allowed = []
                        for ref in node["references"]:
                            p = raw(ref)
                            if not p or p["cited_by_count"] > 10000:
                                continue
                            try:
                                older = date.fromisoformat(p.get("pub_date") or "") < cutoff
                            except ValueError:
                                older = (p.get("year") or 9999) < cutoff.year
                            if older:
                                allowed.append(p["paper_id"])
                        allowed = sorted(set(allowed))
                        if len(allowed) >= 3:
                            for seed in (42, 43):
                                graph(
                                    random.Random(seed).sample(allowed, 3),
                                    node["pub_date"],
                                    pid,
                                )
                    if jobs:
                        continue
                if not b_phase_done:
                    b_phase_done = True
                    for pid in targets:
                        target = cache.paper(pid)
                        queries = native_queries(natives.get(pid) or {})
                        if not queries:
                            continue
                        with SnapshotBackend(
                            directory, target_paper_id=pid, cutoff_date=target["pub_date"]
                        ) as backend:
                            result = search_and_cluster(backend, queries, top_n_per_cluster=3)
                            flat = [r.node.paper_id for r in result.direct_hits[:3]]
                            cross = [
                                (c.anchor_relevant or c.anchor_central).node.paper_id
                                for c in result.clusters[:3]
                            ]
                            for seed in flat:
                                if len(cross) < 3 and seed not in cross:
                                    cross.append(seed)
                        b_seed_sets[pid] = {"flat_top3_seeds": flat, "cross_cluster_anchors": cross}
                        for seeds in (flat, cross):
                            if len(seeds) == 3:
                                graph(seeds, target["pub_date"], pid)
                    if jobs:
                        continue
                needed = set()
                by_target: dict[tuple[str, str], list[tuple[str, ...]]] = {}
                for target_pid, cutoff, seeds in evaluated_subgraphs:
                    by_target.setdefault((target_pid, cutoff), []).append(seeds)
                for (target_pid, cutoff), seed_groups in by_target.items():
                    with SnapshotBackend(
                        directory, target_paper_id=target_pid, cutoff_date=cutoff
                    ) as backend:
                        for seeds in seed_groups:
                            resolved = backend.resolve_papers(seeds)
                            if len(resolved) < len(seeds):
                                continue
                            corpus = _collect_corpus(_CountingBackend(backend), seeds, OPTIONS)
                            needed.update(shared_metadata_ids(corpus.papers.values()))
                unresolved.intersection_update(needed)
                for ref in needed:
                    if public(ref, candidate=False) or ref in attempted:
                        unresolved.discard(ref)
                    else:
                        unresolved.add(ref)
                pending = sorted(p for p in unresolved if p not in attempted)
                for start in range(0, len(pending), 100):
                    ids = pending[start : start + 100]
                    attempted.update(ids)
                    enqueue(
                        "metadata",
                        {
                            "filter": "ids.openalex:"
                            + "|".join(p.removeprefix("oa:") for p in ids),
                            "per_page": len(ids),
                        },
                        ids=ids,
                    )
                if not jobs:
                    break
            job = jobs.pop(0)
            if job["kind"] == "metadata":
                attempted.update(job.get("ids", []))
            previous_job = writer.connection.execute(
                "SELECT payload FROM jobs WHERE key=?", (job["key"],)
            ).fetchone()
            if previous_job:
                saved = json.loads(previous_job[0])
                sources.append(saved)
                if job["kind"] == "metadata":
                    unresolved.difference_update(job.get("ids", []))
                if saved.get("native"):
                    natives[job["paper_id"]] = saved["native"]
                    native_searches(job["paper_id"], saved["native"])
                if saved.get("gold"):
                    private_gold.update(saved["gold"])
                continue
            try:
                response = cache.response(job["url"])
                if response and job["kind"] == "native":
                    data = json.loads(response.body)
                    if "keywords" not in data and "topics" not in data:
                        response = None
                cached = bool(response)
                if response is None:
                    response = budget(
                        job["url"],
                        {"Authorization": "Bearer " + api_key}
                        if api_key and job["kind"] != "html"
                        else {},
                        20,
                    )
                if response.status != 200:
                    raise ValueError("non-200 HTTP response")
                saved = {
                    "key": job["key"],
                    "url": job["url"],
                    "cache_reuse": cached,
                    "saved_at": datetime.now(timezone.utc).isoformat(),
                    "source_observed_at": (cache.json("http_meta", job["key"]) or {}).get(
                        "fetched_at"
                    )
                    if cached
                    else datetime.now(timezone.utc).isoformat(),
                    "sha256": hashlib.sha256(response.body).hexdigest(),
                }
                if job["kind"] == "html":
                    passages, _ = normalize_arxiv_html(response.body, job["paper_id"])
                    writer.passages(job["paper_id"], passages)
                else:
                    data = json.loads(response.body)
                    works = data.get("results", []) if "results" in data else [data]
                    if job["kind"] == "citing":
                        works = works[:citing_limit]
                    if job["kind"] == "search":
                        works = works[:50]
                    if job["kind"] == "native":
                        node = parse_openalex_work(data)
                        if node.paper_id != job["paper_id"]:
                            raise ValueError("native identity mismatch")
                        saved["native"] = {k: data.get(k, []) for k in ("keywords", "topics")}
                        natives[job["paper_id"]] = saved["native"]
                        native_searches(job["paper_id"], saved["native"])
                    else:
                        for work in works:
                            node = parse_openalex_work(work)
                            node_dict = node.to_dict()
                            if job["kind"] == "gold_metadata":
                                private_gold[node.paper_id] = node_dict
                                saved.setdefault("gold", {})[node.paper_id] = node_dict
                            else:
                                writer.paper(
                                    node,
                                    searchable=job["kind"] == "search",
                                    candidate=job["kind"] == "citing",
                                )
                                unresolved.discard(node.paper_id)
                                unresolved.difference_update(node.aliases)
                                if remember_gold(node_dict):
                                    saved.setdefault("gold", {})[node.paper_id] = node_dict
                        if job["kind"] == "metadata":
                            unresolved.difference_update(job.get("ids", []))
                        saved["truncated"] = data.get("meta", {}).get("count", 0) > len(works)
                with writer.connection:
                    writer.connection.execute(
                        "INSERT OR REPLACE INTO jobs VALUES (?,?)", (job["key"], json.dumps(saved))
                    )
                sources.append(saved)
            except Exception as exc:
                failures.append(
                    {"key": job["key"], "kind": job["kind"], "error": type(exc).__name__}
                )
        # Attach any cached upgraded v2 passages for already-observed public papers (0 HTTP).
        existing_passage_ids = {
            row[0] for row in writer.connection.execute("SELECT DISTINCT paper_id FROM passages")
        }
        for (pid,) in writer.connection.execute("SELECT id FROM papers ORDER BY id"):
            if pid in existing_passage_ids:
                continue
            doc = cache.document(pid) or {}
            if doc.get("passages"):
                writer.passages(pid, doc["passages"])
                sources.append(cache.provenance("documents", pid + "|"))
        specs = []
        aliases = {
            alias: p
            for p in private_gold.values()
            for alias in [p["paper_id"], *p.get("aliases", [])]
        }
        for pid in targets:
            node = cache.paper(pid)
            native = natives.get(pid) or {}
            reference_metadata = {}
            for r in node["references"]:
                p = aliases.get(r) or raw(r)
                if p:
                    reference_metadata[p["paper_id"]] = p
            specs.append(
                {
                    "paper_id": pid,
                    "pub_date": node["pub_date"],
                    "references": node["references"],
                    "reference_metadata": list(reference_metadata.values()),
                    "e1b_seed_sets": b_seed_sets.get(pid, {}),
                    "keywords": native.get("keywords", []),
                    "topics": native.get("topics", []),
                }
            )
        (Path(directory) / "targets.jsonl").write_text(
            "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in specs)
        )
    finally:
        writer.close()
    checksums = {
        name: _sha256_file(Path(directory) / name)
        for name in ("snapshot.sqlite3", "targets.jsonl")
    }
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "citation_count_scope": "cumulative_at_snapshot_not_historical",
        "http_attempts_this_run": budget.attempts,
        "http_attempts_total": previous_attempts + budget.attempts,
        "http_log": old.get("http_log", []) + budget.records,
        "sources": sources,
        "failures": failures,
        "missing_reference_metadata": sorted(p for p in unresolved if not cache.paper(p)),
        "sha256": checksums,
        "target_count": len(targets),
        "observation_policy": plan["observation_policy"],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def plan_e3_snapshot(cache, tasks=None, *, citing_limit=40, html_per_task=28):
    from eval.run_agentic import MILESTONE_1_LIVE_QUERIES

    task_list = list(tasks or MILESTONE_1_LIVE_QUERIES)
    jobs = {}
    for task in task_list:
        for query in task.search_queries:
            url = oa_url({"search": query, "per_page": 50, "cursor": "*"})
            key = hashlib.sha256(url.encode()).hexdigest()
            jobs[key] = {
                "kind": "search",
                "url": url,
                "key": key,
                "cached": bool(cache.response(url)),
                "task_id": task.task_id,
            }
    cached_html = 0
    for (k,) in cache.connection.execute(
        "SELECT key FROM live_cache WHERE namespace='documents' ORDER BY key"
    ):
        pid = k.split("|", 1)[0]
        doc = cache.document(pid) or {}
        if "html" in (doc.get("normalization_version") or ""):
            cached_html += 1
    return {
        "mode": "e3",
        "task_ids": [t.task_id for t in task_list],
        "task_count": len(task_list),
        "cached_html_documents_reusable": cached_html,
        "minimum_planned_search_http_attempts": sum(not j["cached"] for j in jobs.values()),
        "estimated_expansion_citing_upper_bound": len(task_list) * 22,
        "html_per_task_cap": html_per_task,
        "jobs": list(jobs.values()),
        "conditional_requests": (
            "Symmetric B0/B1 raw_search + 1-hop raw_citations and Ours cluster-anchor citing pages, "
            "shared non-hub reference metadata batches, and symmetric interleaved arXiv/ar5iv HTML "
            f"fetches (up to {html_per_task} fulltext papers per task across B0/B1, Ours, surveys, and near-misses)."
        ),
    }


def _interleave_round_robin(weighted_queues: list[tuple[list[str], int]]) -> list[str]:
    """Deterministically interleave candidate ID queues according to per-cycle integer weights."""
    cursors = [0] * len(weighted_queues)
    out: list[str] = []
    seen: set[str] = set()
    while True:
        progressed = False
        for q_idx, (queue, weight) in enumerate(weighted_queues):
            taken = 0
            while cursors[q_idx] < len(queue) and taken < weight:
                cand = queue[cursors[q_idx]]
                cursors[q_idx] += 1
                progressed = True
                if cand and cand not in seen:
                    seen.add(cand)
                    out.append(cand)
                    taken += 1
        if not progressed:
            break
    return out


def _prefer_ar5iv_first(aid: str) -> bool:
    """Native arxiv.org/html launched Dec 2023 (`2312.*`); older papers live on ar5iv."""
    import re

    m = re.match(r"^(\d{4})\.", aid or "")
    if not m:
        return True
    return int(m.group(1)) < 2312


def build_e3_snapshot(
    cache,
    directory,
    tasks=None,
    *,
    budget,
    api_key=None,
    citing_limit=40,
    html_per_task=28,
    reuse_snapshot_dirs=None,
):
    import sqlite3
    from dataclasses import asdict

    from eval.run_agentic import MILESTONE_1_LIVE_QUERIES, extract_cluster_anchor_ids_from_text
    from src.algorithms.coupling_ppr import expand_by_coupling, is_survey_title
    from src.algorithms.search_cluster import search_and_cluster
    from src.backends.live_backend import arxiv_identifier
    from src.backends.snapshot_backend import SnapshotBackend

    task_list = list(tasks or MILESTONE_1_LIVE_QUERIES)
    writer = SnapshotWriter(directory)
    manifest_path = Path(directory) / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    previous_attempts = old.get("http_attempts_total", 0)
    budget.limit = max(0, budget.limit - previous_attempts)
    failures = []
    html_unavailable = []
    sources = []
    unresolved = set()
    attempted = set()
    queued = set()
    jobs = []

    def raw(pid):
        row = writer.connection.execute(
            "SELECT payload FROM papers WHERE id=? OR id=(SELECT paper_id FROM aliases WHERE alias=?)",
            (pid, pid),
        ).fetchone()
        return json.loads(row[0]) if row else cache.paper(pid)

    def public(pid, *, searchable=False, candidate=True):
        existing = writer.connection.execute(
            "SELECT id, payload FROM papers WHERE id=? OR id=(SELECT paper_id FROM aliases WHERE alias=?)",
            (pid, pid),
        ).fetchone()
        if existing and not searchable:
            if candidate:
                with writer.connection as c:
                    c.execute("INSERT OR IGNORE INTO observed_candidates VALUES (?)", (existing[0],))
            return json.loads(existing[1])
        node = json.loads(existing[1]) if existing else cache.paper(pid)
        if node:
            writer.paper(PaperNode(**node), searchable=searchable, candidate=candidate)
        return node

    def enqueue(kind, url, **extra):
        key = hashlib.sha256(url.encode()).hexdigest()
        if key not in queued:
            queued.add(key)
            jobs.append({"kind": kind, "url": url, "key": key, **extra})

    def enqueue_oa(kind, params, **extra):
        enqueue(kind, oa_url(params), **extra)

    def graph(seeds):
        clean_seeds = [s for s in seeds if s and str(s).startswith("oa:")]
        if not clean_seeds:
            return
        nodes = [public(s, searchable=True) for s in clean_seeds]
        refs = sorted({r for p in nodes if p for r in p["references"]})
        for r in refs:
            public(r, searchable=False)
        foundations = sorted(
            (
                r
                for r in refs
                if raw(r) and 0 < raw(r)["cited_by_count"] <= 10000
            ),
            key=lambda r: (raw(r)["cited_by_count"], r),
        )[:10]
        for ids in [sorted(clean_seeds), *[[r] for r in foundations]]:
            enqueue_oa(
                "citing",
                {
                    "filter": "cites:" + "|".join(r.removeprefix("oa:") for r in ids),
                    "sort": "cited_by_count:desc,publication_date:desc",
                    "per_page": citing_limit,
                    "cursor": "*",
                },
            )

    def run_job_queue():
        while jobs:
            job = jobs.pop(0)
            if job["kind"] == "metadata":
                attempted.update(job.get("ids", []))
            previous_job = writer.connection.execute(
                "SELECT payload FROM jobs WHERE key=?", (job["key"],)
            ).fetchone()
            if previous_job:
                sources.append(json.loads(previous_job[0]))
                if job["kind"] == "metadata":
                    unresolved.difference_update(job.get("ids", []))
                continue
            try:
                response = cache.response(job["url"])
                cached = bool(response)
                if response is None:
                    response = budget(
                        job["url"],
                        {"Authorization": "Bearer " + api_key}
                        if api_key and job["kind"] != "html"
                        else {},
                        20,
                    )
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}")
                saved = {
                    "key": job["key"],
                    "url": job["url"],
                    "kind": job["kind"],
                    "cache_reuse": cached,
                    "saved_at": datetime.now(timezone.utc).isoformat(),
                    "source_observed_at": (cache.json("http_meta", job["key"]) or {}).get(
                        "fetched_at"
                    )
                    if cached
                    else datetime.now(timezone.utc).isoformat(),
                    "sha256": hashlib.sha256(response.body).hexdigest(),
                }
                if job["kind"] == "html":
                    if "/abs/" in (response.url or ""):
                        raise ValueError("redirected_to_abs_no_html")
                    passages, _ = normalize_arxiv_html(response.body, job["paper_id"])
                    if not passages:
                        raise ValueError("empty_normalized_passages")
                    writer.passages(job["paper_id"], passages)
                else:
                    data = json.loads(response.body)
                    works = data.get("results", []) if "results" in data else [data]
                    if job["kind"] == "citing":
                        works = works[:citing_limit]
                    if job["kind"] == "search":
                        works = works[:50]
                    for work in works:
                        node = parse_openalex_work(work)
                        writer.paper(
                            node,
                            searchable=job["kind"] in ("search", "citing"),
                            candidate=job["kind"] == "citing",
                        )
                        unresolved.discard(node.paper_id)
                        unresolved.difference_update(node.aliases)
                    if job["kind"] == "metadata":
                        unresolved.difference_update(job.get("ids", []))
                    saved["truncated"] = data.get("meta", {}).get("count", 0) > len(works)
                with writer.connection:
                    writer.connection.execute(
                        "INSERT OR REPLACE INTO jobs VALUES (?,?)", (job["key"], json.dumps(saved))
                    )
                sources.append(saved)
            except Exception as exc:
                entry = {
                    "key": job["key"],
                    "kind": job["kind"],
                    "paper_id": job.get("paper_id"),
                    "error": type(exc).__name__,
                }
                if job["kind"] == "html":
                    html_unavailable.append({**entry, "url": job["url"]})
                else:
                    failures.append(entry)

    html_symmetry_stats = {}
    try:
        # 1. Seed all cached HTML papers (upgraded offline to citelode-html-v2) with 0 HTTP.
        for (doc_key,) in cache.connection.execute(
            "SELECT key FROM live_cache WHERE namespace='documents' ORDER BY key"
        ):
            pid = doc_key.split("|", 1)[0]
            doc = cache.document(pid) or {}
            node = cache.paper(pid)
            if node and doc.get("passages") and "html" in (doc.get("normalization_version") or ""):
                writer.paper(PaperNode(**node), searchable=True, candidate=True)
                writer.passages(pid, doc["passages"])
                sources.append(cache.provenance("papers", pid))
                sources.append(cache.provenance("documents", doc_key))

        # 1b. Optionally reuse fulltext passages already stored in prior local snapshots (0 HTTP).
        for snap_dir in reuse_snapshot_dirs or []:
            snap_db = Path(snap_dir) / "snapshot.sqlite3"
            if not snap_db.is_file() or snap_db.resolve() == (Path(directory) / "snapshot.sqlite3").resolve():
                continue
            src_conn = sqlite3.connect(snap_db.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                ft_pids = [
                    r[0]
                    for r in src_conn.execute(
                        "SELECT DISTINCT paper_id FROM passages ORDER BY paper_id"
                    ).fetchall()
                ]
                for pid in ft_pids:
                    p_row = src_conn.execute(
                        "SELECT payload FROM papers WHERE id=?", (pid,)
                    ).fetchone()
                    pass_rows = src_conn.execute(
                        "SELECT payload FROM passages WHERE paper_id=? ORDER BY idx", (pid,)
                    ).fetchall()
                    if not p_row or not pass_rows:
                        continue
                    parsed_passages = [json.loads(r[0]) for r in pass_rows]
                    if not any(p.get("source_scope") == "fulltext" for p in parsed_passages):
                        continue
                    node_obj = PaperNode(**json.loads(p_row[0]))
                    writer.paper(node_obj, searchable=True, candidate=True)
                    canon_row = writer.connection.execute(
                        "SELECT id FROM papers WHERE id=? OR id=(SELECT paper_id FROM aliases WHERE alias=?)",
                        (node_obj.paper_id, node_obj.paper_id),
                    ).fetchone()
                    canon_pid = canon_row[0] if canon_row else node_obj.paper_id
                    if not writer.connection.execute(
                        "SELECT 1 FROM passages WHERE paper_id=? LIMIT 1", (canon_pid,)
                    ).fetchone():
                        for p in parsed_passages:
                            p["paper_id"] = canon_pid
                        writer.passages(canon_pid, parsed_passages)
                        sources.append(
                            {"kind": "snapshot_fulltext_reuse", "source_snapshot": str(snap_dir), "paper_id": canon_pid, "cache_reuse": True}
                        )
            finally:
                src_conn.close()

        # 2. Run topic search queries (reuses cached OpenAlex responses).
        for task in task_list:
            for query in task.search_queries:
                enqueue_oa("search", {"search": query, "per_page": 50, "cursor": "*"})
        run_job_queue()

        # 3. Expand BOTH B0/B1 (`raw_search` top seeds) and Ours (`search_and_cluster` anchors).
        task_ours_seeds: dict[str, list[str]] = {}
        task_b_seeds: dict[str, list[str]] = {}
        seed_outgoing_refs: set[str] = set()
        for task in task_list:
            with SnapshotBackend(directory) as backend:
                s1 = search_and_cluster(backend, task.search_queries, top_n_per_cluster=5)
                ours_seeds = extract_cluster_anchor_ids_from_text(s1.formatted_text, max_seeds=3)
                raw_per_q = [
                    [p.paper_id for p in backend.search_papers(q, limit=10).items]
                    for q in task.search_queries
                ]
                b_interleaved = _interleave_round_robin([(lst, 1) for lst in raw_per_q])
                b_seeds = b_interleaved[:3]
            task_ours_seeds[task.task_id] = ours_seeds
            task_b_seeds[task.task_id] = b_seeds
            for seed_group in (ours_seeds, b_seeds):
                if seed_group:
                    graph(seed_group)
                    for sid in seed_group:
                        s_node = raw(sid)
                        if s_node:
                            seed_outgoing_refs.update(s_node.get("references") or [])
        run_job_queue()

        # 4. Resolve shared non-hub reference degrees + B0/B1 seed outgoing references metadata.
        from eval.run_refcompletion import OPTIONS
        from src.algorithms.coupling_ppr import _collect_corpus, _CountingBackend

        needed = set(seed_outgoing_refs)
        with SnapshotBackend(directory) as backend:
            for seed_group in [*task_ours_seeds.values(), *task_b_seeds.values()]:
                if seed_group and len(backend.resolve_papers(seed_group)) == len(seed_group):
                    corpus = _collect_corpus(
                        _CountingBackend(backend), tuple(sorted(seed_group)), OPTIONS
                    )
                    needed.update(shared_metadata_ids(corpus.papers.values()))
        for ref in needed:
            if ref.startswith("oa:") and not public(ref, searchable=False, candidate=False):
                unresolved.add(ref)
        pending = sorted(p for p in unresolved if p not in attempted and p.startswith("oa:"))
        for start in range(0, len(pending), 100):
            ids = pending[start : start + 100]
            attempted.update(ids)
            enqueue_oa(
                "metadata",
                {
                    "filter": "ids.openalex:" + "|".join(p.removeprefix("oa:") for p in ids),
                    "per_page": len(ids),
                },
                ids=ids,
            )
        run_job_queue()

        # 5. Attach any cached upgraded v2 passages for newly discovered papers (0 HTTP).
        has_ft = {
            row[0] for row in writer.connection.execute("SELECT DISTINCT paper_id FROM passages")
        }
        for (pid,) in writer.connection.execute("SELECT id FROM papers ORDER BY id"):
            if pid in has_ft:
                continue
            doc = cache.document(pid) or {}
            if doc.get("passages") and "html" in (doc.get("normalization_version") or ""):
                writer.passages(pid, doc["passages"])
                has_ft.add(pid)
                sources.append(cache.provenance("documents", pid + "|"))

        # 6. Symmetric unbiased arXiv/ar5iv HTML prefetch covering B0/B1, Ours, surveys, and near-misses.
        attempted_html_pids: set[str] = set()
        if html_per_task > 0:
            for task in task_list:
                with SnapshotBackend(directory) as backend:
                    # Path A: B0/B1 (`raw_search` top hits + 1-hop `raw_citations` in/out neighbors)
                    raw_lists = [
                        backend.search_papers(q, limit=30).items for q in task.search_queries
                    ]
                    b_search_top = _interleave_round_robin(
                        [([p.paper_id for p in lst[:15]], 1) for lst in raw_lists]
                    )
                    b_one_hop: list[str] = []
                    for sid in (task_b_seeds.get(task.task_id) or b_search_top[:3]):
                        citing = backend.get_citing_papers([sid], limit=20).items
                        b_one_hop.extend(c.paper_id for c in citing)
                        s_meta = backend.get_papers_batch([sid]).get(sid)
                        if s_meta and s_meta.references:
                            ref_map = backend.get_papers_batch(s_meta.references)
                            ref_sorted = sorted(
                                ref_map.values(), key=lambda x: (-x.cited_by_count, x.paper_id)
                            )
                            b_one_hop.extend(r.paper_id for r in ref_sorted[:20])
                    b_path_queue = _interleave_round_robin([(b_search_top, 2), (b_one_hop, 1)])

                    # Path B: Ours (`search_and_cluster` anchors/clusters + `expand_by_coupling` all & coupling_only)
                    s1 = search_and_cluster(backend, task.search_queries, top_n_per_cluster=5)
                    ours_s1_ids: list[str] = []
                    for cl in s1.clusters:
                        if cl.anchor_relevant:
                            ours_s1_ids.append(cl.anchor_relevant.node.paper_id)
                        if cl.anchor_central:
                            ours_s1_ids.append(cl.anchor_central.node.paper_id)
                    ours_s1_ids.extend(rp.node.paper_id for rp in s1.direct_hits[:10])
                    for cl in s1.clusters:
                        ours_s1_ids.extend(rp.node.paper_id for rp in cl.displayed_members[:4])
                    ours_cpl_ids: list[str] = []
                    o_seeds = task_ours_seeds.get(task.task_id) or []
                    if o_seeds:
                        c_all = expand_by_coupling(backend, o_seeds, limit=18)
                        c_only = expand_by_coupling(
                            backend, o_seeds, limit=14, relation_filter="coupling_only"
                        )
                        ours_cpl_ids = _interleave_round_robin(
                            [
                                ([i.node.paper_id for i in c_only.items], 1),
                                ([i.node.paper_id for i in c_all.items], 1),
                            ]
                        )
                    ours_path_queue = _interleave_round_robin(
                        [(ours_s1_ids, 1), (ours_cpl_ids, 2)]
                    )

                    # Path C: Surveys + Related-Work / Baselines contrast & near-miss works
                    survey_ids: list[str] = []
                    near_miss_ids: list[str] = []
                    seen_pool_nodes = {}
                    for lst in raw_lists:
                        for idx_in_q, p in enumerate(lst):
                            seen_pool_nodes[p.paper_id] = p
                            if idx_in_q >= 6:
                                near_miss_ids.append(p.paper_id)
                    for extra_pid in [*b_one_hop, *ours_cpl_ids]:
                        if extra_pid not in seen_pool_nodes:
                            got = backend.get_papers_batch([extra_pid]).get(extra_pid)
                            if got:
                                seen_pool_nodes[extra_pid] = got
                    for pid_cand, p_node in seen_pool_nodes.items():
                        if p_node.work_type == "review" or is_survey_title(p_node.title):
                            survey_ids.append(pid_cand)
                    contrast_queue = _interleave_round_robin(
                        [(survey_ids, 2), (near_miss_ids, 3)]
                    )

                interleaved = _interleave_round_robin(
                    [(b_path_queue, 2), (ours_path_queue, 2), (contrast_queue, 1)]
                )
                task_existing_ft = [pid for pid in interleaved if pid in has_ft]
                newly_acquired = 0
                # Ensure each task acquires up to `html_per_task` fulltexts across the symmetric pool.
                target_new = max(0, html_per_task - min(len(task_existing_ft), html_per_task // 3))
                for pid in interleaved:
                    if newly_acquired >= target_new or (len(task_existing_ft) + newly_acquired) >= int(html_per_task * 1.25) + 4:
                        break
                    if pid in has_ft or pid in attempted_html_pids or budget.attempts >= budget.limit:
                        continue
                    node = raw(pid) or {}
                    aid = next(
                        (
                            parsed[0]
                            for a in [pid, *node.get("aliases", [])]
                            if (parsed := arxiv_identifier(a))
                        ),
                        None,
                    )
                    if not aid:
                        continue
                    attempted_html_pids.add(pid)
                    urls = (
                        [
                            "https://ar5iv.labs.arxiv.org/html/" + aid,
                            "https://arxiv.org/html/" + aid,
                        ]
                        if _prefer_ar5iv_first(aid)
                        else [
                            "https://arxiv.org/html/" + aid,
                            "https://ar5iv.labs.arxiv.org/html/" + aid,
                        ]
                    )
                    for html_url in urls:
                        if budget.attempts >= budget.limit and not cache.response(html_url):
                            continue
                        enqueue("html", html_url, paper_id=pid)
                        run_job_queue()
                        if writer.connection.execute(
                            "SELECT 1 FROM passages WHERE paper_id=? LIMIT 1", (pid,)
                        ).fetchone():
                            has_ft.add(pid)
                            newly_acquired += 1
                            break

                b_set = set(b_path_queue)
                o_set = set(ours_path_queue)
                c_set = set(contrast_queue)
                s_set = set(survey_ids)
                html_symmetry_stats[task.task_id] = {
                    "b_path_fulltext_count": len(b_set & has_ft),
                    "ours_path_fulltext_count": len(o_set & has_ft),
                    "contrast_and_near_miss_fulltext_count": len(c_set & has_ft),
                    "survey_fulltext_count": len(s_set & has_ft),
                    "newly_fetched_html_count": newly_acquired,
                    "task_pool_total_fulltext": len((b_set | o_set | c_set) & has_ft),
                }
                if html_per_task >= 10:
                    import sys

                    print(
                        f"[e3_build] {task.task_id}: +{newly_acquired} new HTML "
                        f"(task_pool_ft={html_symmetry_stats[task.task_id]['task_pool_total_fulltext']}, "
                        f"global_ft={len(has_ft)}, http={budget.attempts}/{budget.limit})",
                        file=sys.stderr,
                        flush=True,
                    )

        (Path(directory) / "tasks.jsonl").write_text(
            "".join(json.dumps(asdict(t), ensure_ascii=False) + "\n" for t in task_list)
        )
        fulltext_count = writer.connection.execute(
            "SELECT count(DISTINCT paper_id) FROM passages"
        ).fetchone()[0]
        paper_count = writer.connection.execute("SELECT count(*) FROM papers").fetchone()[0]
    finally:
        writer.close()

    checksums = {
        name: _sha256_file(Path(directory) / name)
        for name in ("snapshot.sqlite3", "tasks.jsonl")
    }
    manifest = {
        "schema_version": 1,
        "mode": "e3_agentic",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "citation_count_scope": "cumulative_at_snapshot_not_historical",
        "http_attempts_this_run": budget.attempts,
        "http_attempts_total": previous_attempts + budget.attempts,
        "http_log": old.get("http_log", []) + budget.records,
        "sources": sources,
        "failures": failures,
        "html_unavailable_attempts": len(html_unavailable),
        "html_prefetch_symmetry": html_symmetry_stats,
        "missing_reference_metadata": sorted(p for p in unresolved if not cache.paper(p)),
        "sha256": checksums,
        "task_count": len(task_list),
        "paper_count": paper_count,
        "fulltext_paper_count": fulltext_count,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("refcompletion", "e3"), default="refcompletion")
    parser.add_argument("--cache", default="data/cache/live.sqlite3")
    parser.add_argument("--snapshot-dir", default="data/snapshots/refcompletion")
    parser.add_argument("--targets-file", type=Path)
    parser.add_argument("--tasks-file", type=Path, help="JSON/JSONL task suite for `--mode e3`.")
    parser.add_argument(
        "--reuse-snapshot-dirs",
        nargs="*",
        type=Path,
        default=None,
        help="Optional local snapshot directories whose existing citelode-html-v2 fulltexts can be reused (0 HTTP).",
    )
    parser.add_argument("--citing-limit", type=int, default=40)
    parser.add_argument("--target-count", type=int, default=30)
    parser.add_argument("--html-per-task", type=int, default=28)
    parser.add_argument("--http-limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    cache = ReadOnlyCache(args.cache)
    try:
        if args.mode == "e3":
            from eval.run_agentic import load_tasks_from_file

            e3_tasks = load_tasks_from_file(args.tasks_file) if args.tasks_file else None
            if args.dry_run:
                result = plan_e3_snapshot(
                    cache,
                    tasks=e3_tasks,
                    citing_limit=args.citing_limit,
                    html_per_task=args.html_per_task,
                )
                result["actual_http_attempts"] = 0
            else:
                import os

                result = build_e3_snapshot(
                    cache,
                    args.snapshot_dir,
                    tasks=e3_tasks,
                    budget=HTTPBudget(args.http_limit),
                    api_key=os.environ.get("OPENALEX_API_KEY"),
                    citing_limit=args.citing_limit,
                    html_per_task=args.html_per_task,
                    reuse_snapshot_dirs=args.reuse_snapshot_dirs,
                )
        else:
            targets = (
                json.loads(args.targets_file.read_text())
                if args.targets_file
                else target_candidates(cache, args.target_count)
            )
            if args.dry_run:
                result = plan_snapshot(cache, targets)
                result["requested_target_count"] = args.target_count
                result["target_shortfall"] = max(0, args.target_count - len(targets))
                result["actual_http_attempts"] = 0
                from eval.run_cold_start import estimate_requests

                result["cold_start"] = estimate_requests(cache)
                result["minimum_known_total"] = result["minimum_planned_http_attempts"] + sum(
                    r.get("planned_initial_and_foundation_attempts", 0) for r in result["cold_start"]
                )
            else:
                import os

                result = build_snapshot(
                    cache,
                    args.snapshot_dir,
                    targets,
                    budget=HTTPBudget(args.http_limit),
                    api_key=os.environ.get("OPENALEX_API_KEY"),
                )
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            args.output.write_text(text)
        print(text)
    finally:
        cache.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
