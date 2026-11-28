"""Unit tests for `eval/run_e3_pool_audit.py` (TREC Pooled Blind Full-Text Cranfield Audit)."""

from __future__ import annotations

import csv
from pathlib import Path

from eval.build_refcompletion import SnapshotWriter
from eval.run_agentic import AgenticTaskSpec
from eval.run_e3_pool_audit import (
    build_paper_evidence_packet,
    compute_task_keyword_seeds_and_one_hop,
    evaluate_pooled_e3_runs,
    extract_blind_candidate_pool,
)
from src.backends.snapshot_backend import SnapshotBackend
from src.contracts import PaperNode, PassageSourceScope, SectionPassage


def _build_mini_e3_snapshot(snap_dir: Path) -> None:
    writer = SnapshotWriter(snap_dir)
    # Seed paper returned by keyword search
    seed = PaperNode(
        "oa:W_SEED",
        "Heavy-Hitter KV Cache Eviction Seed",
        year=2024,
        pub_date="2024-02-01",
        abstract="Training-free heavy-hitter KV cache eviction with GPU throughput speedup.",
        cited_by_count=80,
        references=["oa:W_FOUNDATION"],
        aliases=["arxiv:2402.00001"],
    )
    fnd = PaperNode(
        "oa:W_FOUNDATION",
        "Foundational Randomized Hashing Theory",
        year=2018,
        pub_date="2018-05-01",
        cited_by_count=500,
    )
    # 1-hop direct citer of seed (adjacent valid)
    adj_valid = PaperNode(
        "oa:W_ADJ_VALID",
        "Direct Follow-Up LSH KV Eviction",
        year=2024,
        pub_date="2024-07-01",
        abstract="Extends Heavy-Hitter KV Cache Eviction with LSH and GPU latency speedup.",
        cited_by_count=12,
        references=["oa:W_SEED", "oa:W_FOUNDATION"],
        aliases=["arxiv:2407.00002", "doi:10.48550/arxiv.2407.00002"],
    )
    # Non-adjacent blind-spot valid paper (shares oa:W_FOUNDATION, zero direct citation to seed!)
    blind_valid = PaperNode(
        "oa:W_BLIND_VALID",
        "Polytope LSH Sparse Attention Without Training",
        year=2025,
        pub_date="2025-01-15",
        abstract="Training-free polytope LSH sparse attention achieving 2.4x GPU decoding throughput.",
        cited_by_count=4,
        references=["oa:W_FOUNDATION"],
        aliases=["arxiv:2501.00003"],
    )
    # Misattribution trap (survey / baseline mention)
    trap_survey = PaperNode(
        "oa:W_SURVEY_TRAP",
        "A Comprehensive Survey of KV Cache Compression",
        year=2025,
        pub_date="2025-02-01",
        abstract="This survey reviews heavy-hitter eviction, LSH sparse attention, and GPU throughput.",
        cited_by_count=45,
        work_type="review",
        references=["oa:W_SEED"],
    )
    # Abstract-only unverifiable candidate
    abs_only = PaperNode(
        "oa:W_ABS_ONLY",
        "Hash Routing Note",
        year=2024,
        pub_date="2024-09-01",
        abstract="We study hash routing for transformers.",
        cited_by_count=2,
        references=["oa:W_SEED"],
    )

    for node in (seed, fnd, adj_valid, blind_valid, trap_survey, abs_only):
        writer.paper(node, searchable=True, candidate=True)

    for pid, sec, txt in [
        (
            "oa:W_SEED",
            "3 Method",
            "Our method is training-free and uses heavy-hitter eviction with 2.1x GPU throughput.",
        ),
        (
            "oa:W_ADJ_VALID",
            "4 Experiments > 4.2 Throughput",
            "Without fine-tuning, our LSH KV eviction achieves 1.9x wall-clock GPU decoding speedup.",
        ),
        (
            "oa:W_BLIND_VALID",
            "3 Polytope LSH > 3.2 GPU Kernel",
            "Strictly training-free LSH selection yields 2.4x GPU decoding throughput.",
        ),
        (
            "oa:W_SURVEY_TRAP",
            "2 Taxonomy of Prior Methods",
            "Prior works such as H2O report GPU decoding throughput without training.",
        ),
    ]:
        writer.passages(
            pid,
            [SectionPassage(pid, sec, txt, PassageSourceScope.FULLTEXT, 0)],
        )
    writer.close()


def test_pooled_blind_audit_canonicalizes_aliases_detects_blind_spots_and_scores_repeats(tmp_path):
    snap_dir = tmp_path / "snap"
    _build_mini_e3_snapshot(snap_dir)

    task = AgenticTaskSpec(
        task_id="t_kv",
        prompt="Find training-free LSH/heavy-hitter KV cache methods with GPU throughput.",
        search_queries=["Heavy-Hitter KV Cache Eviction"],
        conditions=["training-free", "LSH or heavy-hitter", "GPU decoding throughput"],
    )

    # Construct synthetic 4-arm x 2-repeat agentic_summary (using mixed aliases `arxiv:` & `doi:`)
    runs = []
    arm_recs = {
        "b0": [
            (["oa:W_SURVEY_TRAP", "oa:W_ABS_ONLY"], 120_000, False),
            (["oa:W_SURVEY_TRAP"], 110_000, True),
        ],
        "b1": [
            (["oa:W_SEED", "oa:W_SURVEY_TRAP"], 95_000, True),
            (["arxiv:2402.00001", "oa:W_ABS_ONLY"], 90_000, True),
        ],
        "ours_no_sec_weight": [
            (["oa:W_SEED", "arxiv:2501.00003", "oa:W_SURVEY_TRAP"], 55_000, True),
            (["oa:W_SEED", "oa:W_BLIND_VALID", "oa:W_SURVEY_TRAP"], 53_000, True),
        ],
        "ours_full": [
            (["oa:W_SEED", "doi:10.48550/arxiv.2407.00002", "arxiv:2501.00003"], 48_000, True),
            (["oa:W_SEED", "oa:W_ADJ_VALID", "oa:W_BLIND_VALID"], 50_000, True),
        ],
    }
    for arm, rep_specs in arm_recs.items():
        for rep_idx, (rec_ids, api_tok, comp) in enumerate(rep_specs):
            runs.append(
                {
                    "task_id": "t_kv",
                    "arm": arm,
                    "repeat_index": rep_idx,
                    "completed": comp,
                    "turns": 8,
                    "elapsed_ms": 1200.0,
                    "payload_tokens_total": 9000,
                    "payload_tokens_exploration": 5000,
                    "payload_tokens_verification": 4000,
                    "api_total_tokens": api_tok,
                    "recommended_ids": rec_ids,
                }
            )
    agentic_summary = {"runs": runs}

    # 1. Pool extraction canonicalizes aliases and deduplicates across all 8 runs -> exact 5 unique papers
    pool = extract_blind_candidate_pool(agentic_summary, snap_dir)
    assert pool == [
        ("t_kv", "oa:W_ABS_ONLY"),
        ("t_kv", "oa:W_ADJ_VALID"),
        ("t_kv", "oa:W_BLIND_VALID"),
        ("t_kv", "oa:W_SEED"),
        ("t_kv", "oa:W_SURVEY_TRAP"),
    ]

    # 2. Verify evidence packet & 1-hop blind-spot geometry
    with SnapshotBackend(snap_dir) as backend:
        kw_seeds, adj = compute_task_keyword_seeds_and_one_hop(backend, task, top_k_seeds=1)
        assert kw_seeds == ["oa:W_SEED"]
        assert "oa:W_ADJ_VALID" in adj
        assert "oa:W_BLIND_VALID" not in adj
        pkt_ft = build_paper_evidence_packet(backend, "oa:W_BLIND_VALID")
        pkt_abs = build_paper_evidence_packet(backend, "oa:W_ABS_ONLY")
        assert pkt_ft["text_scope"] == "fulltext"
        assert pkt_abs["text_scope"] == "abstract_only"

    # 3. Verify blind judge never sees arm names and is called exactly once per unique pooled pair
    seen_calls = []

    def fake_blind_judge(t_spec, pkt):
        assert "arm" not in pkt
        seen_calls.append(pkt["paper_id"])
        verdict_map = {
            "oa:W_SEED": "STRICT_VALID",
            "oa:W_ADJ_VALID": "STRICT_VALID",
            "oa:W_BLIND_VALID": "STRICT_VALID",
            "oa:W_SURVEY_TRAP": "MISATTRIBUTION_TRAP",
            "oa:W_ABS_ONLY": "UNVERIFIABLE_ABS_ONLY",
        }
        v = verdict_map[pkt["paper_id"]]
        return {
            "verdict": v,
            "is_survey_or_review": v == "MISATTRIBUTION_TRAP",
            "condition_checks": [
                {
                    "condition": "C1",
                    "status": "MET_OWN_WORK" if v == "STRICT_VALID" else "VIOLATED_OR_ABSENT",
                    "section_title": "3 Method",
                    "verbatim_quote": "sample verbatim quote",
                }
            ],
            "rationale": f"Deterministic test verdict {v}",
            "judge_model_id": "mock-judge",
        }

    out_dir = tmp_path / "pool_out"
    res = evaluate_pooled_e3_runs(
        agentic_summary,
        [task],
        snap_dir,
        out_dir,
        judge_fn=fake_blind_judge,
        workers=2,
    )
    assert sorted(seen_calls) == [
        "oa:W_ABS_ONLY",
        "oa:W_ADJ_VALID",
        "oa:W_BLIND_VALID",
        "oa:W_SEED",
        "oa:W_SURVEY_TRAP",
    ]

    arms = res["arm_summary"]
    assert arms["b0"]["strict_precision"]["mean"] == 0.0
    assert arms["b0"]["misattribution_trap_rate"]["mean"] == 0.75
    assert arms["ours_no_sec_weight"]["strict_precision"]["mean"] == round(2 / 3, 4)
    assert arms["ours_no_sec_weight"]["misattribution_trap_rate"]["mean"] == round(1 / 3, 4)
    assert arms["ours_full"]["strict_precision"]["mean"] == 1.0
    assert arms["ours_full"]["misattribution_trap_rate"]["mean"] == 0.0
    assert arms["ours_full"]["pooled_recall"]["mean"] == 1.0
    assert arms["ours_full"]["blind_spot_recall"]["mean"] == 1.0
    assert arms["ours_full"]["api_tokens_per_strict_valid_paper"]["mean"] == round(49_000 / 3, 4)

    # Checkpoint resume must perform 0 new judge calls
    seen_calls.clear()
    evaluate_pooled_e3_runs(
        agentic_summary,
        [task],
        snap_dir,
        out_dir,
        judge_fn=fake_blind_judge,
        workers=1,
        resume=True,
    )
    assert seen_calls == []

    assert (out_dir / "pool_judgments.json").is_file()
    assert (out_dir / "pool_audit_sheet.csv").is_file()
    assert (out_dir / "e3_v2_summary.md").is_file()
    with (out_dir / "pool_audit_sheet.csv").open(newline="", encoding="utf-8") as fh:
        sheet_rows = list(csv.DictReader(fh))
    assert len(sheet_rows) == 5
