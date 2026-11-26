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
    assert len(result["e1a"]) == 2 * len(VARIANTS)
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


def test_bounded_expansion_notes_do_not_empty_summary_or_bootstrap(tmp_path):
    path = tiny_snapshot(tmp_path)
    writer = SnapshotWriter(path)
    for i in range(12):
        writer.paper(
            PaperNode(f"oa:X{i}", f"Older foundation {i}", pub_date="2023-01-01", year=2023)
        )
    for i in range(7):
        writer.paper(
            PaperNode(
                f"oa:R{i}",
                f"Graph curvature study {i}",
                pub_date="2024-01-01",
                year=2024,
                references=[f"oa:X{j}" for j in range(12)],
            )
        )
    writer.close()
    report = run(path, random_seeds=(42,), bootstrap_samples=20)
    assert any(
        "bridge_reference_limit" in note for row in report["e1a"] for note in row["source_notes"]
    )
    assert all(row["status"] == "complete" for row in report["e1a"])
    assert report["summary_a"]["ours_salton"]["metrics"]["Recall@20"]["defined_complete_count"] == 1
    pair = next(p for p in report["paired_a"] if p["metric"] == "Recall@20")
    assert pair["paired_target_count"] == 1 and pair["ci95"] is not None


def test_only_full_variant_applies_survey_penalty(tmp_path):
    from eval.run_refcompletion import rankings
    from src.backends.snapshot_backend import SnapshotBackend

    writer = SnapshotWriter(tmp_path)
    for i in range(3):
        writer.paper(PaperNode(f"oa:S{i}", f"Seed {i}", pub_date="2024-01-01", references=["oa:F"]))
    writer.paper(PaperNode("oa:F", "Foundation", pub_date="2023-01-01"))
    writer.paper(
        PaperNode(
            "oa:A", "Graph Review", pub_date="2024-01-01", references=["oa:F"], work_type="review"
        )
    )
    writer.paper(PaperNode("oa:B", "Graph Method", pub_date="2024-01-01", references=["oa:F"]))
    writer.close()
    with SnapshotBackend(tmp_path) as backend:
        result, _ = rankings(backend, ["oa:S0", "oa:S1", "oa:S2"])
    for variant in ("deg_ppr_sum", "deg_ppr_sqrt", "deg_ppr_salton"):
        assert result[variant].index("oa:A") < result[variant].index("oa:B")
    assert result["ours_salton"].index("oa:B") < result["ours_salton"].index("oa:A")


def test_citing_plans_use_target_cutoff_and_select(tmp_path):
    from urllib.parse import parse_qs, urlsplit

    path = cached_target(tmp_path)
    db = sqlite3.connect(path)
    seed_ids = [f"oa:W{i}" for i in (2, 3, 4)]
    target = PaperNode("oa:W1", "Target", pub_date="2025-01-01", year=2025, references=seed_ids)
    for node in [
        target,
        *[PaperNode(p, p, pub_date="2024-01-01", references=["oa:W10"]) for p in seed_ids],
        PaperNode("oa:W10", "F", pub_date="2023-01-01"),
    ]:
        db.execute(
            "INSERT OR REPLACE INTO live_cache VALUES (?,?,?,NULL,0)",
            ("papers", node.paper_id, json.dumps(node.to_dict()).encode()),
        )
    db.commit()
    db.close()
    cache = ReadOnlyCache(path)
    plan = plan_snapshot(cache, ["oa:W1"])
    for job in plan["jobs"]:
        params = parse_qs(urlsplit(job["url"]).query)
        if job["kind"] == "citing":
            assert "to_publication_date:2024-12-31" in params["filter"][0]
        if job["kind"] in ("citing", "search", "metadata", "gold_metadata"):
            assert "select" in params
        if job["kind"] == "native":
            assert "select" not in params
    cache.close()


def test_only_shared_nonhub_references_need_public_metadata():
    from eval.build_refcompletion import shared_metadata_ids

    nodes = [
        PaperNode(
            f"oa:P{i}", str(i), references=["oa:SHARED", "oa:HUB", f"oa:LONE{i}", "oa:P" + str(i)]
        )
        for i in range(4)
    ]
    # HUB alone appears in more than 150 observed candidates.
    nodes += [PaperNode(f"oa:H{i}", str(i), references=["oa:HUB"]) for i in range(151)]
    assert shared_metadata_ids(nodes) == {"oa:SHARED"}


def test_target_citation_protection_survives_later_writes(tmp_path):
    writer = SnapshotWriter(tmp_path)
    writer.protect_targets(["oa:P"])
    node = PaperNode("oa:P", "Target", references=["oa:R"])
    writer.paper(node, searchable=False, include_citations=False)
    writer.paper(node)
    assert (
        writer.connection.execute(
            "SELECT count(*) FROM citations WHERE source=?", ("oa:P",)
        ).fetchone()[0]
        == 0
    )
    assert (
        writer.connection.execute(
            "SELECT count(*) FROM search WHERE paper_id=?", ("oa:P",)
        ).fetchone()[0]
        == 0
    )
    writer.close()


def test_build_time_windows_and_shared_metadata_without_recursive_fetch(tmp_path):
    from contextlib import nullcontext
    from urllib.parse import parse_qs, urlsplit

    path = cached_target(tmp_path)
    targets = [
        PaperNode(
            "oa:W1",
            "Target 1",
            pub_date="2025-01-01",
            year=2025,
            references=["oa:W2", "oa:W3", "oa:W4"],
        ),
        PaperNode(
            "oa:W5",
            "Target 2",
            pub_date="2026-01-01",
            year=2026,
            references=["oa:W2", "oa:W3", "oa:W4"],
        ),
    ]
    db = sqlite3.connect(path)
    nodes = (
        targets
        + [
            PaperNode(
                f"oa:W{i}", f"Seed {i}", pub_date="2023-01-01", year=2023, references=["oa:W10"]
            )
            for i in (2, 3, 4)
        ]
        + [PaperNode("oa:W10", "Foundation", pub_date="2022-01-01", year=2022)]
    )
    for node in nodes:
        db.execute(
            "INSERT OR REPLACE INTO live_cache VALUES (?,?,?,NULL,0)",
            ("papers", node.paper_id, json.dumps(node.to_dict()).encode()),
        )
    for target in targets:
        doc = {
            "passages": [
                SectionPassage(
                    target.paper_id, "3 Method", "Target text.", PassageSourceScope.FULLTEXT, 0
                ).to_dict()
            ]
        }
        db.execute(
            "INSERT OR REPLACE INTO live_cache VALUES (?,?,?,NULL,0)",
            ("documents", target.paper_id + "|", json.dumps(doc).encode()),
        )
    db.commit()
    db.close()

    def work(pid, refs=()):
        return {
            "id": "https://openalex.org/" + pid,
            "display_name": "Work " + pid,
            "publication_date": "2024-01-01",
            "publication_year": 2024,
            "cited_by_count": 1,
            "referenced_works": ["https://openalex.org/" + p for p in refs],
            "primary_location": {},
            "authorships": [],
        }

    citing_filters = []
    metadata_ids = []

    def transport(url, headers, timeout):
        params = parse_qs(urlsplit(url).query)
        if "filter" not in params:
            pid = urlsplit(url).path.rsplit("/", 1)[-1]
            data = {**work(pid), "keywords": [], "topics": []}
        elif params["filter"][0].startswith("cites:"):
            citing_filters.append(params["filter"][0])
            assert "select" in params
            data = {
                "meta": {"count": 2},
                "results": [work("W20", ["W10", "W30", "W40"]), work("W21", ["W10", "W30", "W41"])],
            }
        else:
            identifiers = params["filter"][0].split(":", 1)[1].split("|")
            metadata_ids.extend(identifiers)
            data = {
                "meta": {"count": len(identifiers)},
                "results": [work(p, [f"W{n}" for n in range(100, 160)]) for p in identifiers],
            }
        return HTTPResponse(200, json.dumps(data).encode(), {}, url)

    cache = ReadOnlyCache(path)
    out = tmp_path / "frozen"
    result = build_snapshot(
        cache,
        out,
        [p.paper_id for p in targets],
        budget=HTTPBudget(30, transport=transport, slot=lambda u: nullcontext()),
    )
    assert not result["failures"]
    assert set(metadata_ids) == {"W30"}
    assert {f.split("to_publication_date:")[1] for f in citing_filters} == {
        "2024-12-31",
        "2025-12-31",
    }
    db = sqlite3.connect(out / "snapshot.sqlite3")
    assert (
        db.execute("SELECT count(*) FROM citations WHERE source IN ('oa:W1','oa:W5')").fetchone()[0]
        == 0
    )
    db.close()
    cache.close()


def test_real_acquisition_gaps_remain_partial_and_protocol_declares_variants(tmp_path):
    path = tiny_snapshot(tmp_path)
    (path / "manifest.json").write_text(json.dumps({"failures": [{"error": "RuntimeError"}]}))
    report = run(path, random_seeds=(42,), bootstrap_samples=20)
    assert all(r["status"] == "partial" for r in report["e1a"])
    assert all(p["paired_target_count"] == 0 for p in report["paired_a"])
    assert report["protocol"]["variants"]["deg_ppr_sum"]["survey_penalty"] == 1
    assert report["protocol"]["variants"]["deg_ppr_sqrt"]["survey_penalty"] == 1
    assert report["protocol"]["variants"]["ours_salton"]["survey_penalty"] == 0.5
    # Bounded auxiliary reference-degree metadata skips use observed_local_lower_bound
    # identically across all offline variants without invalidating complete pool/gold slices.
    (path / "manifest.json").write_text(
        json.dumps({"failures": [{"kind": "metadata", "error": "RuntimeError"}]})
    )
    report_meta = run(path, random_seeds=(42,), bootstrap_samples=20)
    assert all(r["status"] == "complete" for r in report_meta["e1a"])
    assert report_meta["source_acquisition_gaps"]["bounded_auxiliary_metadata_skips"] == 1


def test_unresolved_refs_cannot_starve_known_snapshot_foundations(tmp_path):
    from eval.run_refcompletion import rankings
    from src.backends.snapshot_backend import SnapshotBackend

    writer = SnapshotWriter(tmp_path)
    for i in range(3):
        writer.paper(
            PaperNode(
                f"oa:S{i}",
                f"Seed {i}",
                pub_date="2024-01-01",
                references=["oa:F", *[f"oa:UNKNOWN{i}_{j}" for j in range(11)]],
            )
        )
    writer.paper(PaperNode("oa:F", "Known foundation", pub_date="2023-01-01", cited_by_count=100))
    writer.paper(
        PaperNode("oa:C", "Available non-adjacent peer", pub_date="2024-01-01", references=["oa:F"])
    )
    writer.close()
    from eval.deterministic_support import FrozenObservations
    from eval.milestone_artifacts import ObservedBackend

    for wrap in (lambda b: b, FrozenObservations, ObservedBackend):
        with SnapshotBackend(tmp_path, cutoff_date="2025-01-01") as backend:
            assert len(backend.resolve_papers(["oa:S0"])["oa:S0"].references) == 12
            result, corpus = rankings(wrap(backend), ["oa:S0", "oa:S1", "oa:S2"])
            assert corpus.foundations == ("oa:F",)
            assert "oa:C" in result["ours_salton"]


def test_legacy_v1_html_upgrades_offline_to_hierarchical_v2_passages(tmp_path):
    import hashlib

    from src.backends.snapshot_backend import SnapshotBackend

    html = (
        b"<html><body><article class='ltx_document'>"
        b"<h2>1 Introduction</h2><p>Context paragraph.</p>"
        b"<h3>1.1 Our results</h3><p>Hierarchical quote in subsection.</p>"
        b"</article></body></html>"
    )
    url = "https://arxiv.org/html/2501.00001"
    url_key = hashlib.sha256(url.encode()).hexdigest()
    sha = hashlib.sha256(html).hexdigest()
    path = cached_target(tmp_path)
    db = sqlite3.connect(path)
    legacy_doc = {
        "paper_id": "oa:W1",
        "source_url": url,
        "sha256": sha,
        "normalization_version": "citelode-html-v1",
        "normalized_text": "Context paragraph.\n\nHierarchical quote in subsection.",
        "passages": [
            {
                "paper_id": "oa:W1",
                "section_title": "1 Introduction",
                "text": "Context paragraph.",
                "source_scope": "fulltext",
                "passage_index": 0,
                "char_offset": 0,
            },
            {
                "paper_id": "oa:W1",
                "section_title": "1.1 Our results",
                "text": "Hierarchical quote in subsection.",
                "source_scope": "fulltext",
                "passage_index": 1,
                "char_offset": 20,
            },
        ],
    }
    target = PaperNode(
        "oa:W1",
        "Target",
        pub_date="2025-01-01",
        year=2025,
        references=[],
        aliases=["arxiv:2501.00001"],
    )
    db.execute(
        "INSERT OR REPLACE INTO live_cache VALUES (?,?,?,NULL,0)",
        ("papers", "oa:W1", json.dumps(target.to_dict()).encode()),
    )
    db.execute(
        "INSERT OR REPLACE INTO live_cache VALUES (?,?,?,NULL,0)",
        ("documents", "oa:W1|", json.dumps(legacy_doc).encode()),
    )
    db.execute(
        "INSERT OR REPLACE INTO live_cache VALUES (?,?,?,NULL,0)",
        (
            "http_meta",
            url_key,
            json.dumps({"status": 200, "url": url, "headers": {}, "fetched_at": 1}).encode(),
        ),
    )
    db.execute(
        "INSERT OR REPLACE INTO live_cache VALUES (?,?,?,NULL,0)",
        ("http_body", url_key, html),
    )
    db.commit()
    db.close()

    cache = ReadOnlyCache(path)
    upgraded = cache.document("oa:W1")
    assert upgraded["normalization_version"] == "citelode-html-v2"
    assert upgraded["passages"][1]["section_title"] == "1 Introduction > 1.1 Our results"

    def transport(u, headers, timeout):
        return HTTPResponse(
            200,
            json.dumps(
                {
                    "id": "https://openalex.org/W1",
                    "display_name": "Target",
                    "publication_date": "2025-01-01",
                    "publication_year": 2025,
                    "cited_by_count": 0,
                    "referenced_works": [],
                    "primary_location": {},
                    "authorships": [],
                    "keywords": [],
                    "topics": [],
                }
            ).encode(),
            {},
            u,
        )

    out = tmp_path / "snap"
    build_snapshot(cache, out, ["oa:W1"], budget=HTTPBudget(5, transport=transport))
    cache.close()
    with SnapshotBackend(out) as backend:
        passages = backend.get_paper_passages("oa:W1").items
        assert passages[1].section_title == "1 Introduction > 1.1 Our results"


def test_shared_missing_gold_fetched_via_public_metadata_is_retained_in_denominator(tmp_path):
    from contextlib import nullcontext
    from urllib.parse import parse_qs, urlsplit

    path = cached_target(tmp_path)
    db = sqlite3.connect(path)
    # Target W1 cites W2, W3, W4 (cached seeds) AND W99 (uncached shared reference of seeds!).
    target = PaperNode(
        "oa:W1",
        "Target",
        pub_date="2025-01-01",
        year=2025,
        references=["oa:W2", "oa:W3", "oa:W4", "oa:W99"],
    )
    seeds = [
        PaperNode(
            f"oa:W{i}", f"Seed {i}", pub_date="2024-01-01", year=2024, references=["oa:W99"]
        )
        for i in (2, 3, 4)
    ]
    for node in [target, *seeds]:
        db.execute(
            "INSERT OR REPLACE INTO live_cache VALUES (?,?,?,NULL,0)",
            ("papers", node.paper_id, json.dumps(node.to_dict()).encode()),
        )
    db.commit()
    db.close()

    def work(pid, refs=()):
        return {
            "id": "https://openalex.org/" + pid,
            "display_name": "Work " + pid,
            "publication_date": "2023-06-01",
            "publication_year": 2023,
            "cited_by_count": 5,
            "referenced_works": ["https://openalex.org/" + r for r in refs],
            "primary_location": {},
            "authorships": [],
        }

    def transport(url, headers, timeout):
        params = parse_qs(urlsplit(url).query)
        if "filter" not in params:
            data = {**work("W1"), "keywords": [], "topics": []}
        elif params["filter"][0].startswith("cites:"):
            data = {"meta": {"count": 0}, "results": []}
        else:
            ids = params["filter"][0].split(":", 1)[1].split("|")
            data = {"meta": {"count": len(ids)}, "results": [work(i) for i in ids]}
        return HTTPResponse(200, json.dumps(data).encode(), {}, url)

    cache = ReadOnlyCache(path)
    plan = plan_snapshot(cache, ["oa:W1"])
    # W99 is scheduled under public 'metadata', NOT 'gold_metadata'
    assert not [j for j in plan["jobs"] if j["kind"] == "gold_metadata"]
    out = tmp_path / "out"
    build_snapshot(
        cache, out, ["oa:W1"], budget=HTTPBudget(20, transport=transport, slot=lambda u: nullcontext())
    )
    cache.close()
    spec = json.loads((out / "targets.jsonl").read_text())
    ref_ids = {p["paper_id"] for p in spec["reference_metadata"]}
    assert "oa:W99" in ref_ids
    report = run(out, random_seeds=(42,), bootstrap_samples=10)
    # 4 total pre-cutoff references minus 3 seeds = 1 gold (oa:W99 must not be dropped!)
    assert all(r["gold_count"] == 1 for r in report["e1a"])


def test_pure_coupling_salton_isolates_coupling_without_direct_citation_edges(tmp_path):
    from eval.run_refcompletion import rankings
    from src.backends.snapshot_backend import SnapshotBackend

    writer = SnapshotWriter(tmp_path)
    for i in range(3):
        writer.paper(PaperNode(f"oa:S{i}", f"Seed {i}", pub_date="2024-01-01", references=["oa:F"]))
    writer.paper(PaperNode("oa:F", "Foundation", pub_date="2023-01-01", cited_by_count=5))
    # Direct citer with ZERO shared references with seeds
    writer.paper(PaperNode("oa:DIRECT_ONLY", "Direct only", pub_date="2024-02-01", references=["oa:S0"]))
    # Pure coupling peer sharing oa:F with zero direct citation to seeds
    writer.paper(PaperNode("oa:COUPLED_PEER", "Coupled peer", pub_date="2024-02-01", references=["oa:F"]))
    writer.close()
    with SnapshotBackend(tmp_path) as backend:
        res, _ = rankings(backend, ["oa:S0", "oa:S1", "oa:S2"])
    assert "oa:DIRECT_ONLY" in res["ours_salton"]
    assert "oa:DIRECT_ONLY" not in res["pure_coupling_salton"]
    assert "oa:COUPLED_PEER" in res["pure_coupling_salton"]


def test_build_e3_snapshot_populates_searchable_pool_and_html_passages(tmp_path):
    from contextlib import nullcontext
    from urllib.parse import parse_qs, urlsplit

    from eval.build_refcompletion import build_e3_snapshot
    from eval.run_agentic import AgenticTaskSpec
    from src.backends.snapshot_backend import SnapshotBackend

    path = cached_target(tmp_path)
    cache = ReadOnlyCache(path)
    task = AgenticTaskSpec(
        task_id="t1",
        prompt="Find graph rewiring methods.",
        search_queries=["graph rewiring"],
        conditions=["curvature rewiring"],
    )
    html = (
        b"<html><body><article class='ltx_document'>"
        b"<h2>3 Method</h2><h3>3.1 Rewiring</h3><p>Our curvature rewiring algorithm works.</p>"
        b"</article></body></html>"
    )

    def transport(url, headers, timeout):
        if "arxiv.org/html/" in url:
            return HTTPResponse(200, html, {}, url)
        params = parse_qs(urlsplit(url).query)
        if "search" in params:
            work = {
                "id": "https://openalex.org/W10",
                "display_name": "Curvature Graph Rewiring",
                "publication_date": "2024-05-01",
                "publication_year": 2024,
                "cited_by_count": 12,
                "referenced_works": [],
                "primary_location": {"landing_page_url": "https://arxiv.org/abs/2405.00010"},
                "authorships": [],
            }
            return HTTPResponse(200, json.dumps({"meta": {"count": 1}, "results": [work]}).encode(), {}, url)
        return HTTPResponse(200, json.dumps({"meta": {"count": 0}, "results": []}).encode(), {}, url)

    out = tmp_path / "e3_snap"
    manifest = build_e3_snapshot(
        cache,
        out,
        [task],
        budget=HTTPBudget(10, transport=transport, slot=lambda u: nullcontext()),
        html_per_task=2,
    )
    cache.close()
    assert not manifest["failures"]
    assert manifest["fulltext_paper_count"] >= 1
    with SnapshotBackend(out) as backend:
        hits = backend.search_papers("rewiring").items
        assert [h.paper_id for h in hits] == ["oa:W10"]
        passages = backend.get_paper_passages("oa:W10").items
        assert passages[0].section_title == "3 Method > 3.1 Rewiring"


def test_duplicate_typed_aliases_coalesce_in_snapshot_and_protect_target_twins(tmp_path):
    from eval.run_refcompletion import rankings
    from src.backends.snapshot_backend import SnapshotBackend

    writer = SnapshotWriter(tmp_path)
    writer.protect_targets(["oa:TARGET_PUB"])
    writer.paper(
        PaperNode(
            "oa:TARGET_PUB",
            "Target Published",
            pub_date="2025-01-01",
            aliases=["arxiv:2412.99999"],
        ),
        searchable=False,
        include_citations=False,
    )
    # Preprint twin sharing the target's arXiv ID must be absorbed into protected target.
    writer.paper(
        PaperNode(
            "oa:TARGET_PRE",
            "Target Preprint",
            pub_date="2024-12-01",
            aliases=["arxiv:2412.99999"],
            references=["oa:F"],
        ),
        searchable=True,
    )
    for i in range(3):
        writer.paper(PaperNode(f"oa:S{i}", f"Seed {i}", pub_date="2024-01-01", references=["oa:F"]))
    writer.paper(PaperNode("oa:F", "Foundation", pub_date="2023-01-01", cited_by_count=20))
    # Two OpenAlex works sharing the same arXiv ID must coalesce so _collect_corpus succeeds.
    writer.paper(
        PaperNode(
            "oa:DUP1",
            "Online Matching Preprint",
            pub_date="2021-10-01",
            cited_by_count=2,
            aliases=["arxiv:2110.11439"],
            references=["oa:F"],
        )
    )
    writer.paper(
        PaperNode(
            "oa:DUP2",
            "Online Matching Published",
            pub_date="2022-06-01",
            cited_by_count=30,
            aliases=["arxiv:2110.11439"],
            references=["oa:F"],
        )
    )
    writer.close()
    with SnapshotBackend(tmp_path, target_paper_id="oa:TARGET_PUB", cutoff_date="2025-01-01") as backend:
        assert not backend.search_papers("Target").items
        result, _ = rankings(backend, ["oa:S0", "oa:S1", "oa:S2"])
        assert "oa:DUP1" in result["ours_salton"]
        assert "oa:DUP2" not in result["ours_salton"]
        assert "oa:TARGET_PRE" not in result["ours_salton"]
