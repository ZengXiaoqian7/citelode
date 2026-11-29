"""Unit tests for `eval/backfill_e3_truth_fulltext.py` (judge-side truth refinement)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from eval.backfill_e3_truth_fulltext import (
    stage_output_dir,
    verify_title_overlap,
    write_snapshot_passages,
)
from eval.build_refcompletion import SnapshotWriter
from eval.run_e3_pool_audit import build_paper_evidence_packet
from src.backends.snapshot_backend import SnapshotBackend
from src.contracts import PaperNode, PassageSourceScope, SectionPassage


def _mini_snapshot(snap_dir: Path) -> None:
    writer = SnapshotWriter(snap_dir)
    writer.paper(
        PaperNode(
            "oa:W_ABS",
            "Abstract Only Candidate",
            year=2024,
            abstract="An abstract-only candidate mentioning heavy hitters.",
        )
    )
    writer.close()


def test_write_snapshot_passages_replaces_rows_and_aligns_payload_ids(tmp_path):
    snap = tmp_path / "snap"
    _mini_snapshot(snap)
    assert snap.joinpath("snapshot.sqlite3").is_file()

    ft = [
        SectionPassage(
            "arxiv:2401.99999",  # payload carries the fetch alias, not the canonical id
            "1 Introduction",
            "We propose heavy-hitter KV cache eviction with training-free inference.",
            PassageSourceScope.FULLTEXT,
            0,
        ).to_dict(),
        SectionPassage(
            "arxiv:2401.99999",
            "3 Method",
            "Our method achieves 2x wall-clock GPU decoding throughput.",
            PassageSourceScope.FULLTEXT,
            1,
        ).to_dict(),
    ]
    written = write_snapshot_passages(snap, {"oa:W_ABS": ft})
    assert written == {"oa:W_ABS": 2}

    rows = sqlite3.connect(snap / "snapshot.sqlite3").execute(
        "SELECT payload FROM passages WHERE paper_id=? ORDER BY idx", ("oa:W_ABS",)
    ).fetchall()
    assert len(rows) == 2
    # Payload ids are aligned with the snapshot-canonical row key
    assert all(json.loads(r[0])["paper_id"] == "oa:W_ABS" for r in rows)

    # Replacement semantics: a second write leaves no residue of the first
    write_snapshot_passages(snap, {"oa:W_ABS": ft[:1]})
    rows = sqlite3.connect(snap / "snapshot.sqlite3").execute(
        "SELECT payload FROM passages WHERE paper_id=?", ("oa:W_ABS",)
    ).fetchall()
    assert len(rows) == 1

    with SnapshotBackend(snap) as backend:
        packet = build_paper_evidence_packet(backend, "oa:W_ABS")
    assert packet["text_scope"] == "fulltext"
    assert packet["passage_count"] == 1
    assert "heavy-hitter KV cache eviction" in packet["rendered_sections_text"]
    assert "wall-clock GPU decoding throughput" not in packet["rendered_sections_text"]


def test_verify_title_overlap_requires_majority_of_leading_words():
    passages = [
        SectionPassage(
            "oa:X",
            "1 Introduction",
            "Learning fine-grained grounded citations for attributed generation systems.",
            PassageSourceScope.FULLTEXT,
            0,
        )
    ]
    assert verify_title_overlap(passages, "Learning Fine-Grained Grounded Citations for Attributed LLMs")
    assert not verify_title_overlap(passages, "Completely Unrelated Monograph on Graph Rewiring")
    assert not verify_title_overlap([], "Any Title")


def test_stage_output_dir_drops_only_evidenced_checkpoints(tmp_path):
    src = tmp_path / "orig" / "pool_ckpt"
    src.mkdir(parents=True)
    for name in (
        "e3_q1__oa_W111.json",
        "e3_q1__oa_W222.json",
        "e3_q2__oa_W111.json",
    ):
        src.joinpath(name).write_text(json.dumps({"verdict": "STRICT_VALID"}))
    dest = tmp_path / "refined"
    copied, dropped = stage_output_dir(tmp_path / "orig", dest, ["oa:W111"])
    assert (copied, dropped) == (1, 2)
    staged = sorted(p.name for p in dest.joinpath("pool_ckpt").glob("*.json"))
    assert staged == ["e3_q1__oa_W222.json"]
