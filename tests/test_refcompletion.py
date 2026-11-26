import json
import sqlite3

import pytest

from eval.acquisition import HTTPBudget, ReadOnlyCache
from eval.build_refcompletion import SnapshotWriter, build_snapshot, plan_snapshot
from eval.run_refcompletion import VARIANTS, bootstrap, export, metrics, run
from src.backends.live_http import HTTPResponse
from src.contracts import PaperNode, PassageSourceScope, SectionPassage


def tiny_snapshot(tmp_path):
    writer = SnapshotWriter(tmp_path)
    refs = [f"oa:R{i}" for i in range(7)]
    for i, pid in enumerate(refs):
        node = PaperNode(
            pid,
            f"Graph curvature rewiring study {i}",
            year=2024,
            pub_date="2024-01-01",
            references=["oa:F", refs[(i + 1) % 7]],
            cited_by_count=10,
        )
        writer.paper(node)
        writer.passages(
            pid,
            [
                SectionPassage(
                    pid,
                    "3 Method",
                    "Our graph rewiring method improves curvature.",
                    PassageSourceScope.FULLTEXT,
                    0,
                )
            ],
        )
    writer.paper(PaperNode("oa:F", "Graph foundation", pub_date="2023-01-01", year=2023))
    writer.paper(
        PaperNode("oa:P", "Hidden target", pub_date="2025-01-01", year=2025, references=refs)
    )
    writer.close()
    target = {
        "paper_id": "oa:P",
        "pub_date": "2025-01-01",
        "references": refs,
        "keywords": [{"display_name": "graph curvature"}],
        "topics": [{"display_name": "graph rewiring"}],
    }
    (tmp_path / "targets.jsonl").write_text(json.dumps(target) + "\n")
    return tmp_path


def test_all_five_stages_and_native_query_closed_loop(tmp_path):
    path = tiny_snapshot(tmp_path)
    result = run(path, random_seeds=(42, 43), bootstrap_samples=30)
    assert len(result["e1a"]) == 10
    assert {r["variant"] for r in result["e1a"]} == set(VARIANTS)
    assert len(result["e1b"]) == 2
    assert all("oa:P" not in r["ranking"] for r in result["e1a"] + result["e1b"])
    assert result["protocol"]["options"]["min_coupling_share"] == 0
    assert result["protocol"]["options"]["time_budget_s"] is None
    export(result, tmp_path / "out")
    assert all((tmp_path / "out" / f"summary.{ext}").exists() for ext in ("json", "csv", "md"))
    assert result["paired_a"][0]["paired_target_count"] <= 1


def test_metrics_and_paired_target_unit():
    m = metrics(["a", "b"], {"a", "c"}, {"c"})
    assert m["Recall@20"] == 0.5 and m["Non-adjacent Recall@50"] == 0
    assert 0 < m["nDCG@20"] < 1
    rows = [
        {"query_id": "p", "variant": v, "status": "complete", "metrics": {"x": x}}
        for v, x in [("a", 0), ("a", 1), ("b", 1), ("b", 1)]
    ]
    r = bootstrap(rows, samples=20)[0]
    assert r["paired_target_count"] == 1 and r["mean_delta"] == 0.5 and r["ci95"] == [0.5, 0.5]


def cached_target(tmp_path):
    db = sqlite3.connect(tmp_path / "live.sqlite3")
    db.execute(
        "CREATE TABLE live_cache(namespace TEXT,key TEXT,value BLOB,expires_at REAL,updated_at REAL,PRIMARY KEY(namespace,key))"
    )
    paper = PaperNode(
        "oa:P",
        "Target",
        pub_date="2025-01-01",
        year=2025,
        references=["oa:R"],
        aliases=["arxiv:2501.00001"],
    )
    ref = PaperNode("oa:R", "Prior graph", pub_date="2024-01-01", year=2024)
    for node in (paper, ref):
        db.execute(
            "INSERT INTO live_cache VALUES (?,?,?,NULL,0)",
            ("papers", node.paper_id, json.dumps(node.to_dict()).encode()),
        )
    doc = {
        "passages": [
            SectionPassage(
                "oa:P", "3 Method", "Original target text.", PassageSourceScope.FULLTEXT, 0
            ).to_dict()
        ]
    }
    db.execute(
        "INSERT INTO live_cache VALUES (?,?,?,NULL,0)",
        ("documents", "oa:P|", json.dumps(doc).encode()),
    )
    db.commit()
    db.close()
    return tmp_path / "live.sqlite3"


def test_build_mock_resume_budget_and_readonly_source(tmp_path):
    cache = ReadOnlyCache(cached_target(tmp_path))
    calls = []

    def transport(url, headers, timeout):
        calls.append(url)
        if "/W" not in url and "filter=" in url:
            data = {"results": [], "meta": {"count": 0}}
        else:
            data = {
                "id": "https://openalex.org/P",
                "display_name": "Target",
                "publication_year": 2025,
                "publication_date": "2025-01-01",
                "cited_by_count": 0,
                "referenced_works": [],
                "authorships": [],
                "primary_location": {},
                "keywords": [{"display_name": "graph"}],
                "topics": [],
            }
        return HTTPResponse(200, json.dumps(data).encode(), {}, url)

    plan = plan_snapshot(cache, ["oa:P"])
    assert plan["minimum_planned_http_attempts"] == 1
    budget = HTTPBudget(2, transport=transport)
    # Parser requires canonical OpenAlex W IDs; failure must be explicit and resumable.
    result = build_snapshot(cache, tmp_path / "out", ["oa:P"], budget=budget)
    assert budget.attempts == 1
    assert result["failures"]
    with pytest.raises(sqlite3.OperationalError):
        cache.connection.execute("DELETE FROM live_cache")
    assert "Bearer" not in (tmp_path / "out" / "manifest.json").read_text()
    assert len(calls) == 1
    cache.close()


def test_http_budget_counts_redirects_failures_and_does_not_leak_secret():
    responses = [
        HTTPResponse(
            302, b"", {"Location": "https://other.org/path"}, "https://api.openalex.org/works"
        ),
        HTTPResponse(200, b"{}", {}, "https://other.org/path"),
    ]
    seen = []

    def transport(url, headers, timeout):
        seen.append(headers)
        return responses.pop(0)

    budget = HTTPBudget(2, transport=transport)
    budget("https://api.openalex.org/works", {"Authorization": "Bearer secret"}, 1)
    assert budget.attempts == 2 and "Authorization" not in seen[1]
    assert "secret" not in json.dumps(budget.records)
    with pytest.raises(RuntimeError):
        budget("https://other.org/path", {}, 1)


def test_private_gold_stays_in_denominator_and_alias_seeds_are_canonical(tmp_path):
    from eval.run_refcompletion import rankings
    from src.backends.snapshot_backend import SnapshotBackend

    path = tiny_snapshot(tmp_path)
    db = sqlite3.connect(path / "snapshot.sqlite3")
    db.execute("INSERT INTO aliases VALUES (?,?)", ("arxiv:2401.00001", "oa:R0"))
    db.commit()
    db.close()
    with SnapshotBackend(path, target_paper_id="oa:P", cutoff_date="2025-01-01") as backend:
        outputs, _ = rankings(backend, ["arxiv:2401.00001", "oa:R1", "oa:R2"])
        assert "oa:P" not in outputs["ours_salton"]
    spec = json.loads((path / "targets.jsonl").read_text())
    spec["reference_metadata"] = [
        PaperNode(f"oa:R{i}", f"Graph {i}", pub_date="2024-01-01", year=2024).to_dict()
        for i in range(7)
    ]
    spec["reference_metadata"].append(
        PaperNode(
            "oa:ABSENT",
            "Held-out missing public work",
            pub_date="2024-01-01",
            year=2024,
            cited_by_count=20001,
        ).to_dict()
    )
    spec["references"].append("oa:ABSENT")
    (path / "targets.jsonl").write_text(json.dumps(spec) + "\n")
    result = run(path, random_seeds=(42,), bootstrap_samples=20)
    assert all(r["gold_count"] == 5 for r in result["e1a"])
    assert all("oa:ABSENT" not in r["seeds"] for r in result["e1a"])


def test_build_success_resume_native_and_gold_only_not_searchable(tmp_path):
    cache_path = cached_target(tmp_path)
    db = sqlite3.connect(cache_path)
    # Use valid OpenAlex W identities in this success scenario.
    for namespace, key, value in list(db.execute("SELECT namespace,key,value FROM live_cache")):
        newkey = key.replace("oa:P", "oa:W1").replace("oa:R", "oa:W2")
        data = json.loads(value)
        text = json.dumps(data).replace("oa:P", "oa:W1").replace("oa:R", "oa:W2")
        db.execute("DELETE FROM live_cache WHERE namespace=? AND key=?", (namespace, key))
        db.execute(
            "INSERT INTO live_cache VALUES (?,?,?,NULL,0)", (namespace, newkey, text.encode())
        )
    db.commit()
    db.close()
    cache = ReadOnlyCache(cache_path)

    def transport(url, headers, timeout):
        if "/works/W1" in url:
            data = {
                "id": "https://openalex.org/W1",
                "display_name": "Target",
                "publication_date": "2025-01-01",
                "publication_year": 2025,
                "cited_by_count": 0,
                "referenced_works": ["https://openalex.org/W2"],
                "primary_location": {},
                "authorships": [],
                "keywords": [{"display_name": "graph"}],
                "topics": [],
            }
        else:
            data = {"results": [], "meta": {"count": 0}}
        return HTTPResponse(200, json.dumps(data).encode(), {}, url)

    out = tmp_path / "frozen"
    first = build_snapshot(cache, out, ["oa:W1"], budget=HTTPBudget(10, transport=transport))
    assert not first["failures"]
    second = build_snapshot(
        cache,
        out,
        ["oa:W1"],
        budget=HTTPBudget(
            10, transport=lambda *a: (_ for _ in ()).throw(AssertionError("resume network"))
        ),
    )
    assert second["http_attempts_this_run"] == 0
    from src.backends.snapshot_backend import SnapshotBackend

    with SnapshotBackend(out) as backend:
        assert not backend.search_papers("Prior").items
    spec = json.loads((out / "targets.jsonl").read_text())
    assert spec["reference_metadata"][0]["paper_id"] == "oa:W2" and spec["keywords"]
    cache.close()


def test_failed_native_search_resumes_and_graph_discoveries_do_not_change_query_pool(tmp_path):
    cache_path = cached_target(tmp_path)
    db = sqlite3.connect(cache_path)
    for namespace, key, value in list(db.execute("SELECT namespace,key,value FROM live_cache")):
        newkey = key.replace("oa:P", "oa:W1").replace("oa:R", "oa:W2")
        text = json.dumps(json.loads(value)).replace("oa:P", "oa:W1").replace("oa:R", "oa:W2")
        db.execute("DELETE FROM live_cache WHERE namespace=? AND key=?", (namespace, key))
        db.execute(
            "INSERT INTO live_cache VALUES (?,?,?,NULL,0)", (namespace, newkey, text.encode())
        )
    db.commit()
    db.close()
    cache = ReadOnlyCache(cache_path)

    def transport(url, headers, timeout):
        data = {
            "id": "https://openalex.org/W1",
            "display_name": "Target",
            "publication_date": "2025-01-01",
            "publication_year": 2025,
            "cited_by_count": 0,
            "referenced_works": [],
            "primary_location": {},
            "authorships": [],
            "keywords": [{"display_name": "graph"}],
            "topics": [],
        }
        if "/works/W1" not in url:
            data = {"results": [], "meta": {"count": 0}}
        return HTTPResponse(200, json.dumps(data).encode(), {}, url)

    out = tmp_path / "resume"
    first = build_snapshot(cache, out, ["oa:W1"], budget=HTTPBudget(1, transport=transport))
    assert first["failures"] and first["http_attempts_total"] == 1
    second = build_snapshot(cache, out, ["oa:W1"], budget=HTTPBudget(3, transport=transport))
    assert not second["failures"] and second["http_attempts_this_run"] == 1
    cache.close()
    writer = SnapshotWriter(tmp_path / "pool")
    writer.paper(PaperNode("oa:W10", "Graph query candidate", pub_date="2024-01-01"))
    from src.backends.snapshot_backend import SnapshotBackend

    with SnapshotBackend(tmp_path / "pool") as backend:
        before = [n.paper_id for n in backend.search_papers("Graph").items]
    writer.paper(PaperNode("oa:W20", "Graph", pub_date="2024-01-01"), searchable=False)
    writer.paper(
        PaperNode("oa:W10", "Graph query candidate", pub_date="2024-01-01"), searchable=False
    )
    writer.close()
    with SnapshotBackend(tmp_path / "pool") as backend:
        assert [n.paper_id for n in backend.search_papers("Graph").items] == before == ["oa:W10"]


def test_cache_reuses_larger_same_query_page_by_key(tmp_path):
    import hashlib

    from eval.build_refcompletion import oa_url

    path = cached_target(tmp_path)
    cached = oa_url({"filter": "cites:W2", "per_page": 100, "cursor": "*", "corpus": "all"})
    requested = oa_url({"filter": "cites:W2", "per_page": 40, "cursor": "*"})
    key = hashlib.sha256(cached.encode()).hexdigest()
    db = sqlite3.connect(path)
    for ns, value in [
        (
            "http_meta",
            json.dumps({"status": 200, "url": cached, "headers": {}, "fetched_at": 123}).encode(),
        ),
        ("http_body", b'{"results":[] }'),
    ]:
        db.execute("INSERT INTO live_cache VALUES (?,?,?,NULL,0)", (ns, key, value))
    db.commit()
    db.close()
    cache = ReadOnlyCache(path)
    assert cache.response(requested).status == 200
    assert cache.response_metadata[requested]["source_key"] == key
    cache.close()
