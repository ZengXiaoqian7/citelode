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
        == 4
    )
    with (out / "blind.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert "arm" not in rows[0] and all(r["paper_label"] == "Paper-001" for r in rows)
    assert sum("4 Experiments > 4.1 Baselines" in r["display_text"] for r in rows) == 1
    assert sum(quote in r["display_text"] for r in rows) == 2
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
    assert result["b1"]["Own-Section Hit@2"]["valid_denominator"] == 1
    assert result["b1"]["Context Ambiguity Trap Rate"]["value"] == 0.5
    assert result["ours_full"]["Context Ambiguity Trap Rate"]["value"] == 0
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
