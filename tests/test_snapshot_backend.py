import json
import sqlite3

import pytest

from src.backends.snapshot_backend import SnapshotBackend


def snapshot(tmp_path):
    db = sqlite3.connect(tmp_path / "snapshot.sqlite3")
    db.executescript("""CREATE TABLE papers (id TEXT PRIMARY KEY, payload TEXT);
    CREATE TABLE aliases (alias TEXT PRIMARY KEY, paper_id TEXT);
    CREATE TABLE passages (paper_id TEXT, idx INTEGER, payload TEXT);
    CREATE TABLE citations (source TEXT, target TEXT, PRIMARY KEY(source,target));
    CREATE VIRTUAL TABLE search USING fts5(paper_id UNINDEXED,title,abstract);""")
    records = [
        dict(
            paper_id="oa:P",
            title="Target graph",
            pub_date="2025-06-01",
            aliases=["arxiv:2506.00001"],
        ),
        dict(
            paper_id="oa:A",
            title="Older graph",
            pub_date="2024-01-01",
            references=["arxiv:2506.00001", "oa:B", "oa:C", "oa:D", "oa:E", "oa:MISSING"],
        ),
        dict(paper_id="oa:B", title="Same day graph", pub_date="2025-06-01", references=["oa:A"]),
        dict(paper_id="oa:C", title="Future graph", pub_date="2026-01-01", references=["oa:A"]),
        dict(paper_id="oa:D", title="Unknown day graph", year=2025, references=["oa:A"]),
        dict(paper_id="oa:E", title="Prior year graph", year=2024, references=["oa:A"]),
    ]
    for r in records:
        db.execute("INSERT INTO papers VALUES (?,?)", (r["paper_id"], json.dumps(r)))
        db.execute("INSERT INTO search VALUES (?,?,?)", (r["paper_id"], r["title"], ""))
        for alias in [r["paper_id"], *r.get("aliases", [])]:
            db.execute("INSERT INTO aliases VALUES (?,?)", (alias, r["paper_id"]))
        for ref in r.get("references", []):
            db.execute("INSERT INTO citations VALUES (?,?)", (r["paper_id"], ref))
    db.commit()
    db.close()
    return tmp_path


def test_every_interface_blocks_target_dates_aliases_and_future_edges(tmp_path):
    path = snapshot(tmp_path)
    with SnapshotBackend(path, target_paper_id="2506.00001", cutoff_date="2025-06-01") as b:
        allowed = {"oa:A", "oa:E"}
        assert {p.paper_id for p in b.search_papers("graph").items} == allowed
        assert set(b.get_papers_batch(["oa:P", "oa:A", "oa:B", "oa:C", "oa:D", "oa:E"])) == allowed
        assert not b.resolve_papers(["arxiv:2506.00001", "Target graph"])
        assert not b.get_paper_passages("oa:P").items
        assert {p.paper_id for p in b.get_citing_papers(["oa:A"]).items} == {"oa:E"}
        assert not b.get_citing_papers(["oa:P"]).items
        assert b.resolve_papers(["oa:A"])["oa:A"].references == ["oa:E", "oa:MISSING"]
        b.register_alias_merge("oa:A", b.resolve_papers(["oa:A"])["oa:A"])
        with pytest.raises(sqlite3.OperationalError):
            b.connection.execute("DELETE FROM papers")


def test_optional_guard_and_invalid_dates(tmp_path):
    path = snapshot(tmp_path)
    with SnapshotBackend(path) as b:
        assert len(b.search_papers("graph", limit=2).items) == 2
        assert b.search_papers("graph", limit=2).truncated
        assert b.resolve_papers(["2506.00001"])["2506.00001"].paper_id == "oa:P"
        assert {p.paper_id for p in b.search_papers("graph", date_to="2024-12-31").items} == {
            "oa:A"
        }
    with pytest.raises(ValueError):
        SnapshotBackend(path, cutoff_date="2025-99-01")


def test_alias_merge_keeps_search_citers_and_absorbed_passages(tmp_path):
    from eval.build_refcompletion import SnapshotWriter
    from src.contracts import PaperNode, PassageSourceScope, SectionPassage, merge_paper_nodes

    writer = SnapshotWriter(tmp_path)
    a = PaperNode("oa:A", "Graph version", pub_date="2024-01-01")
    b = PaperNode("arxiv:2401.00001", "Graph version", pub_date="2024-01-01")
    writer.paper(a)
    writer.paper(b)
    writer.paper(PaperNode("oa:C", "Citing graph", pub_date="2024-02-01", references=[b.paper_id]))
    writer.passages(
        b.paper_id,
        [SectionPassage(b.paper_id, "3 Method", "Original quote.", PassageSourceScope.FULLTEXT, 0)],
    )
    writer.close()
    with SnapshotBackend(tmp_path, cutoff_date="2025-01-01") as backend:
        backend.register_alias_merge("oa:A", merge_paper_nodes(a, b))
        assert {n.paper_id for n in backend.search_papers("Graph").items} == {"oa:A", "oa:C"}
        assert [
            n.paper_id for n in backend.get_citing_papers(["oa:A"], date_to="2024-12-31").items
        ] == ["oa:C"]
        assert backend.get_paper_passages("oa:A").items[0].paper_id == "oa:A"


def test_target_duplicate_namespace_cannot_escape_via_separate_alias_record(tmp_path):
    path = snapshot(tmp_path)
    db = sqlite3.connect(path / "snapshot.sqlite3")
    raw = {
        "paper_id": "arxiv:2506.00001",
        "title": "Target graph duplicate",
        "pub_date": "2024-01-01",
    }
    db.execute("INSERT INTO papers VALUES (?,?)", (raw["paper_id"], json.dumps(raw)))
    db.execute("INSERT OR REPLACE INTO aliases VALUES (?,?)", (raw["paper_id"], raw["paper_id"]))
    db.execute("INSERT INTO search VALUES (?,?,?)", (raw["paper_id"], raw["title"], ""))
    db.commit()
    db.close()
    with SnapshotBackend(path, target_paper_id="oa:P", cutoff_date="2025-06-01") as backend:
        assert not backend.resolve_papers(["arxiv:2506.00001"])
        assert not backend.search_papers("duplicate").items


def test_snapshot_mode_service_entry_points(tmp_path):
    from src.servers.baseline_mcp import build_baseline_service_from_argv
    from src.servers.ours_mcp import build_ours_service_from_argv

    path = snapshot(tmp_path)
    args = [
        "--backend",
        "snapshot",
        "--snapshot-dir",
        str(path),
        "--target-paper-id",
        "oa:P",
        "--cutoff-date",
        "2025-06-01",
        "--log-dir",
        str(tmp_path / "logs"),
    ]
    for factory in (build_ours_service_from_argv, build_baseline_service_from_argv):
        service, settings, _ = factory(args, environ={})
        assert settings.backend.mode == "snapshot"
        assert not service.backend.resolve_papers(["oa:P"])
        service.backend.close()


def test_unknown_external_references_preserve_salton_denominator(tmp_path):
    path = snapshot(tmp_path)
    with SnapshotBackend(path, target_paper_id="oa:P", cutoff_date="2025-06-01") as backend:
        node = backend.resolve_papers(["oa:A"])["oa:A"]
        assert node.references == ["oa:E", "oa:MISSING"]
        assert not backend.get_papers_batch(["oa:MISSING"])
        assert not backend.get_citing_papers(["oa:MISSING"]).items


def test_citing_limit_uses_live_citation_date_id_order(tmp_path):
    from eval.build_refcompletion import SnapshotWriter
    from src.contracts import PaperNode

    writer = SnapshotWriter(tmp_path)
    writer.paper(PaperNode("oa:S", "Seed", pub_date="2020-01-01"))
    for pid, degree, day in [
        ("oa:A", 1, "2024-01-01"),
        ("oa:Z", 10, "2024-01-01"),
        ("oa:C", 10, "2024-02-01"),
        ("oa:B", 10, "2024-02-01"),
    ]:
        writer.paper(PaperNode(pid, pid, pub_date=day, cited_by_count=degree, references=["oa:S"]))
    writer.close()
    with SnapshotBackend(tmp_path, cutoff_date="2025-01-01") as backend:
        result = backend.get_citing_papers(["oa:S"], limit=2)
        assert [p.paper_id for p in result.items] == ["oa:B", "oa:C"]
        assert result.truncated and result.total_estimate == 4


def test_normalized_title_doi_and_arxiv_url_resolution(tmp_path):
    from eval.build_refcompletion import SnapshotWriter
    from src.contracts import PaperNode

    writer = SnapshotWriter(tmp_path)
    writer.paper(
        PaperNode(
            "oa:W100",
            "Learning-Based Frequency Estimation Algorithms.",
            pub_date="2023-05-01",
            doi="10.18653/v1/2023.acl-long.10",
            aliases=["arxiv:2305.00100"],
        )
    )
    writer.close()
    with SnapshotBackend(tmp_path) as backend:
        for query in (
            "learning-based frequency estimation algorithms",
            "doi:10.18653/v1/2023.acl-long.10",
            "10.18653/v1/2023.acl-long.10",
            "https://arxiv.org/abs/2305.00100v2",
            "W100",
        ):
            resolved = backend.resolve_papers([query])
            assert resolved[query].paper_id == "oa:W100", query
