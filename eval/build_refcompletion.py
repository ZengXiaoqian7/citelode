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
from src.contracts import PaperNode

SCHEMA = """CREATE TABLE IF NOT EXISTS papers (id TEXT PRIMARY KEY,payload TEXT);
CREATE TABLE IF NOT EXISTS aliases (alias TEXT PRIMARY KEY,paper_id TEXT);
CREATE TABLE IF NOT EXISTS passages (paper_id TEXT,idx INTEGER,payload TEXT,PRIMARY KEY(paper_id,idx));
CREATE TABLE IF NOT EXISTS citations (source TEXT,target TEXT,PRIMARY KEY(source,target));
CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(paper_id UNINDEXED,title,abstract);
CREATE TABLE IF NOT EXISTS jobs (key TEXT PRIMARY KEY,payload TEXT);
CREATE TABLE IF NOT EXISTS observed_candidates (id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS protected_targets (id TEXT PRIMARY KEY);"""


class SnapshotWriter:
    def __init__(self, directory):
        import sqlite3

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.directory / "snapshot.sqlite3")
        self.connection.executescript(SCHEMA)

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
            if c.execute("SELECT 1 FROM protected_targets WHERE id=?", (node.paper_id,)).fetchone():
                searchable = include_citations = candidate = False
            if candidate:
                c.execute("INSERT OR IGNORE INTO observed_candidates VALUES (?)", (node.paper_id,))
            c.execute(
                "INSERT OR REPLACE INTO papers VALUES (?,?)",
                (node.paper_id, json.dumps(node.to_dict())),
            )
            if searchable:
                c.execute("DELETE FROM search WHERE paper_id=?", (node.paper_id,))
                c.execute(
                    "INSERT INTO search VALUES (?,?,?)", (node.paper_id, node.title, node.abstract)
                )
            for alias in [
                node.paper_id,
                node.title,
                *node.aliases,
                *([node.doi] if node.doi else []),
            ]:
                c.execute("INSERT OR REPLACE INTO aliases VALUES (?,?)", (alias, node.paper_id))
            c.execute("DELETE FROM citations WHERE source=?", (node.paper_id,))
            if include_citations:
                c.executemany(
                    "INSERT OR IGNORE INTO citations VALUES (?,?)",
                    [(node.paper_id, r) for r in node.references],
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
    previous_attempts = old.get("http_attempts_total", 0)
    budget.limit = max(0, budget.limit - previous_attempts)
    failures = []
    sources = []
    unresolved = set()
    attempted = set()
    queued = {j["key"] for j in plan["jobs"]}
    jobs = list(plan["jobs"])
    private_gold = {}
    natives = {p: cache.native(p) for p in targets}
    all_target_refs = {r for pid in targets for r in (cache.paper(pid) or {}).get("references", [])}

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
        node = raw(pid)
        if node:
            writer.paper(PaperNode(**node), searchable=False, candidate=candidate)
        return node

    def enqueue(kind, params, **extra):
        url = oa_url(params)
        key = hashlib.sha256(url.encode()).hexdigest()
        if key not in queued:
            queued.add(key)
            jobs.append({"kind": kind, "url": url, "key": key, **extra})

    def graph(seeds, cutoff):
        nodes = [public(s) for s in seeds]
        refs = sorted({r for p in nodes if p for r in p["references"]})
        for r in refs:
            public(r)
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
            graph(seeds, node["pub_date"])
    for pid in targets:
        sources.append(cache.provenance("papers", pid))
        sources.append(cache.provenance("documents", pid + "|"))
        if pid in cache.native_provenance:
            sources.append(cache.native_provenance[pid])
    b_seed_sets = {}
    b_phase_done = False
    seed_phase_done = False
    try:
        while True:
            if not jobs:
                observed = (
                    PaperNode(**json.loads(row[0]))
                    for row in writer.connection.execute(
                        "SELECT p.payload FROM papers p JOIN observed_candidates o ON p.id=o.id"
                    )
                )
                needed = shared_metadata_ids(observed)
                unresolved.intersection_update(needed)
                for ref in needed:
                    if public(ref, candidate=False):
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
                if not jobs and not seed_phase_done:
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
                                graph(random.Random(seed).sample(allowed, 3), node["pub_date"])
                    if jobs:
                        continue
                if not jobs and not b_phase_done:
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
                                graph(seeds, target["pub_date"])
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
                                    candidate=job["kind"] != "metadata",
                                )
                                unresolved.discard(node.paper_id)
                                if remember_gold(node_dict):
                                    saved.setdefault("gold", {})[node.paper_id] = node_dict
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
    checksums = {}
    for name in ("snapshot.sqlite3", "targets.jsonl"):
        with (Path(directory) / name).open("rb") as stream:
            checksums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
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


def plan_e3_snapshot(cache, tasks=None, *, citing_limit=40, html_per_task=5):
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
        "estimated_expansion_citing_upper_bound": len(task_list) * 11,
        "html_per_task_cap": html_per_task,
        "jobs": list(jobs.values()),
        "conditional_requests": (
            "Anchor-seed citing pages (<=11/task), shared non-hub reference metadata batches, "
            f"and up to {html_per_task} uncached arXiv/ar5iv HTML fetches per task."
        ),
    }


def build_e3_snapshot(
    cache,
    directory,
    tasks=None,
    *,
    budget,
    api_key=None,
    citing_limit=40,
    html_per_task=5,
):
    from dataclasses import asdict

    from eval.run_agentic import MILESTONE_1_LIVE_QUERIES, extract_cluster_anchor_ids_from_text
    from src.algorithms.coupling_ppr import expand_by_coupling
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
        node = raw(pid)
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
        nodes = [public(s, searchable=True) for s in seeds]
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
        for ids in [sorted(seeds), *[[r] for r in foundations]]:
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
                    passages, _ = normalize_arxiv_html(response.body, job["paper_id"])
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
                            candidate=job["kind"] != "metadata",
                        )
                        unresolved.discard(node.paper_id)
                    saved["truncated"] = data.get("meta", {}).get("count", 0) > len(works)
                with writer.connection:
                    writer.connection.execute(
                        "INSERT OR REPLACE INTO jobs VALUES (?,?)", (job["key"], json.dumps(saved))
                    )
                sources.append(saved)
            except Exception as exc:
                failures.append(
                    {
                        "key": job["key"],
                        "kind": job["kind"],
                        "paper_id": job.get("paper_id"),
                        "error": type(exc).__name__,
                    }
                )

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

        # 2. Run topic search queries (reuses cached OpenAlex responses).
        for task in task_list:
            for query in task.search_queries:
                enqueue_oa("search", {"search": query, "per_page": 50, "cursor": "*"})
        run_job_queue()

        # 3. Expand anchor seeds per task via search_and_cluster + citing neighborhoods.
        task_seeds = {}
        for task in task_list:
            with SnapshotBackend(directory) as backend:
                s1 = search_and_cluster(backend, task.search_queries, top_n_per_cluster=4)
                seeds = extract_cluster_anchor_ids_from_text(s1.formatted_text, max_seeds=3)
            task_seeds[task.task_id] = seeds
            if seeds:
                graph(seeds)
        run_job_queue()

        # 4. Resolve shared non-hub reference degrees across observed candidates.
        observed = (
            PaperNode(**json.loads(row[0]))
            for row in writer.connection.execute(
                "SELECT p.payload FROM papers p JOIN observed_candidates o ON p.id=o.id"
            )
        )
        needed = shared_metadata_ids(observed)
        for ref in needed:
            if not public(ref, searchable=False, candidate=False):
                unresolved.add(ref)
        pending = sorted(p for p in unresolved if p not in attempted)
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

        # 6. Fetch bounded arXiv/ar5iv HTML for top task candidates still lacking fulltext.
        if html_per_task > 0:
            for task in task_list:
                with SnapshotBackend(directory) as backend:
                    s1 = search_and_cluster(backend, task.search_queries, top_n_per_cluster=4)
                    cands = [rp.node.paper_id for rp in s1.direct_hits[:4]]
                    seeds = task_seeds.get(task.task_id) or []
                    if seeds:
                        c_all = expand_by_coupling(backend, seeds, limit=8)
                        c_only = expand_by_coupling(
                            backend, seeds, limit=6, relation_filter="coupling_only"
                        )
                        cands.extend(i.node.paper_id for i in c_only.items[:4])
                        cands.extend(i.node.paper_id for i in c_all.items[:6])
                picked = 0
                for pid in dict.fromkeys(cands):
                    if picked >= html_per_task or pid in has_ft:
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
                    picked += 1
                    before_failures = len(failures)
                    enqueue("html", "https://arxiv.org/html/" + aid, paper_id=pid)
                    run_job_queue()
                    has_now = writer.connection.execute(
                        "SELECT 1 FROM passages WHERE paper_id=? LIMIT 1", (pid,)
                    ).fetchone()
                    if has_now:
                        has_ft.add(pid)
                    elif len(failures) > before_failures and budget.attempts < budget.limit:
                        # Fallback once to ar5iv when native arXiv HTML is unavailable.
                        enqueue("html", "https://ar5iv.labs.arxiv.org/html/" + aid, paper_id=pid)
                        run_job_queue()
                        if writer.connection.execute(
                            "SELECT 1 FROM passages WHERE paper_id=? LIMIT 1", (pid,)
                        ).fetchone():
                            has_ft.add(pid)

        (Path(directory) / "tasks.jsonl").write_text(
            "".join(json.dumps(asdict(t), ensure_ascii=False) + "\n" for t in task_list)
        )
        fulltext_count = writer.connection.execute(
            "SELECT count(DISTINCT paper_id) FROM passages"
        ).fetchone()[0]
        paper_count = writer.connection.execute("SELECT count(*) FROM papers").fetchone()[0]
    finally:
        writer.close()

    checksums = {}
    for name in ("snapshot.sqlite3", "tasks.jsonl"):
        with (Path(directory) / name).open("rb") as stream:
            checksums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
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
    parser.add_argument("--target-count", type=int, default=30)
    parser.add_argument("--html-per-task", type=int, default=5)
    parser.add_argument("--http-limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    cache = ReadOnlyCache(args.cache)
    try:
        if args.mode == "e3":
            if args.dry_run:
                result = plan_e3_snapshot(cache, html_per_task=args.html_per_task)
                result["actual_http_attempts"] = 0
            else:
                import os

                result = build_e3_snapshot(
                    cache,
                    args.snapshot_dir,
                    budget=HTTPBudget(args.http_limit),
                    api_key=os.environ.get("OPENALEX_API_KEY"),
                    html_per_task=args.html_per_task,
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
