import csv
import json

import pytest

from eval.build_refcompletion import SnapshotWriter
from eval.run_evidence_audit import export_audit, score
from src.contracts import PaperNode, PassageSourceScope, SectionPassage


def test_blind_export_keeps_paths_quotes_and_scores_only_labels(tmp_path):
    writer = SnapshotWriter(tmp_path / "snapshot")
    writer.paper(PaperNode("oa:A", "Title", pub_date="2024-01-01"))
    quote = "Prior work [12] uses training-free inference, but we do not."
    writer.passages(
        "oa:A",
        [
            SectionPassage(
                "oa:A", "4 Experiments > 4.1 Baselines", quote, PassageSourceScope.FULLTEXT, 0
            )
        ],
    )
    writer.close()
    out = tmp_path / "audit"
    assert (
        export_audit(
            tmp_path / "snapshot",
            [{"paper_id": "oa:A", "conditions": ["training-free", "privacy"]}],
            out,
        )
        == 6
    )
    with (out / "blind.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert "arm" not in rows[0] and all(r["paper_label"] == "Paper-001" for r in rows)
    # labels + labels_diversity rows carry the heading path; the flat row does not
    assert sum("4 Experiments > 4.1 Baselines" in r["display_text"] for r in rows) == 2
    assert sum(quote in r["display_text"] for r in rows) == 3
    for row in rows:
        row["own_section_hit_at_2"] = "0" if row["condition"] == "training-free" else ""
        row["context_ambiguity_trap"] = "1" if row["display_text"] == quote else "0"

    def write():
        with (out / "reviewed.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)

    write()
    result = score(out / "reviewed.csv", out / "key.json")
    assert result["flat"]["Own-Section Hit@2"]["valid_denominator"] == 1
    assert result["flat"]["Context Ambiguity Trap Rate"]["value"] == 0.5
    assert result["labels_diversity"]["Context Ambiguity Trap Rate"]["value"] == 0
    rows[0]["display_text"] += " tampering"
    write()
    with pytest.raises(ValueError, match="modified"):
        score(out / "reviewed.csv", out / "key.json")
    assert json.loads((out / "key.json").read_text())["schema_version"] == 1


def test_blind_title_is_visible_and_tamper_checked(tmp_path):
    writer = SnapshotWriter(tmp_path / "snapshot")
    writer.paper(PaperNode("oa:A", "Full paper title"))
    writer.close()
    out = tmp_path / "audit"
    export_audit(tmp_path / "snapshot", [{"paper_id": "oa:A", "conditions": ["condition"]}], out)
    with (out / "blind.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert all(r["paper_title"] == "Full paper title" and "arm" not in r for r in rows)
    rows[0]["paper_title"] = "Tampered title"
    with (out / "edited.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="modified"):
        score(out / "edited.csv", out / "key.json")


def test_paired_bootstrap_mcnemar_and_stratified_human_subset(tmp_path):
    from eval.run_evidence_audit import export_human_subset, score_paired_inference

    writer = SnapshotWriter(tmp_path / "snapshot")
    cells = []
    for i in range(6):
        pid = f"oa:W{100 + i}"
        writer.paper(PaperNode(pid, f"Method Paper {i}", pub_date="2024-03-01"))
        writer.passages(
            pid,
            [
                SectionPassage(
                    pid,
                    "5 Experiments > 5.1 Baselines",
                    "Baseline X uses training-free routing and GPU latency speedup.",
                    PassageSourceScope.FULLTEXT,
                    0,
                )
            ],
        )
        cells.append({"paper_id": pid, "conditions": ["training-free routing", "GPU latency"]})
    writer.close()

    out = tmp_path / "audit_v2"
    total_rows = export_audit(tmp_path / "snapshot", cells, out, seed=7)
    assert total_rows == 36

    sub_csv = out / "human_subset_blind.csv"
    sub_key = out / "human_subset_key.json"
    sub_rows_n = export_human_subset(out / "blind.csv", out / "key.json", sub_csv, sub_key, pair_count=4)
    assert sub_rows_n == 12
    with sub_csv.open(newline="") as f:
        s_rows = list(csv.DictReader(f))
    assert all(r["own_section_hit_at_2"] == "" and r["context_ambiguity_trap"] == "" for r in s_rows)

    key_items = json.loads((out / "key.json").read_text())["items"]
    with (out / "blind.csv").open(newline="") as f:
        b_rows = list(csv.DictReader(f))
    for r in b_rows:
        arm = key_items[r["item_id"]]["arm"]
        r["own_section_hit_at_2"] = "0"
        r["context_ambiguity_trap"] = "1" if arm == "flat" else "0"
    judged = out / "judged.csv"
    with judged.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=b_rows[0])
        w.writeheader()
        w.writerows(b_rows)

    paired = score_paired_inference(judged, out / "key.json", bootstrap_samples=200, seed=7)
    trap_stats = paired["Context Ambiguity Trap Rate [labels_diversity_minus_flat]"]
    assert trap_stats["paired_units"] == 12
    assert trap_stats["mean_delta"] == -1.0
    assert trap_stats["mcnemar_contingency"]["flat_only"] == 12
    assert trap_stats["mcnemar_exact_p"] < 0.001
    # Mechanism-isolating comparisons are present and consistent with the composite
    label_effect = paired["Context Ambiguity Trap Rate [labels_minus_flat]"]
    div_effect = paired["Context Ambiguity Trap Rate [labels_diversity_minus_labels]"]
    assert label_effect["paired_units"] == 12 and div_effect["paired_units"] == 12
    assert abs((label_effect["mean_delta"] + div_effect["mean_delta"]) - trap_stats["mean_delta"]) < 1e-9
