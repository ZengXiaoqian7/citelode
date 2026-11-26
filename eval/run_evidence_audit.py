"""Independent E2 blinded quote audit; two human labels, no automatic semantic verdicts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from src.algorithms.section_locator import locate_evidence
from src.backends.snapshot_backend import SnapshotBackend

LABELS = ("own_section_hit_at_2", "context_ambiguity_trap")
FIELDS = ("item_id", "paper_label", "paper_title", "condition", "coverage", "display_text", *LABELS)


def fingerprint(row):
    return hashlib.sha256(
        json.dumps(
            {k: row[k] for k in FIELDS if k not in LABELS}, sort_keys=True, ensure_ascii=False
        ).encode()
    ).hexdigest()


def export_audit(snapshot_dir, cells, output_dir, *, seed=42):
    """cells: [{paper_id, conditions:[...] }]; the caller freezes conditions before seeing arms."""
    rows = []
    key = {}
    rng = random.Random(seed)
    ids = list(range(1, sum(len(c["conditions"]) for c in cells) * 2 + 1))
    rng.shuffle(ids)
    with SnapshotBackend(snapshot_dir) as backend:
        for pidx, cell in enumerate(cells, 1):
            for arm, structured in [("b1", False), ("ours_full", True)]:
                output = locate_evidence(
                    backend, [cell["paper_id"]], cell["conditions"], structure_aware=structured
                )
                bycond = {r.condition: r for r in output.results}
                for condition in cell["conditions"]:
                    result = bycond.get(condition)
                    snippets = result.snippets if result else []
                    # No path shortening, quote cropping, bracket substitutions or semantic labels.
                    text = "\n\n".join(
                        (f"({s.section_title})\n" if s.section_title else "") + s.text
                        for s in snippets
                    )
                    scope = result.source_scope.value if result else "no_text"
                    coverage = (
                        f"{scope}: {result.status.value}" if result else "no_text: unavailable"
                    )
                    row = {
                        "item_id": f"E{ids.pop():04}",
                        "paper_label": f"Paper-{pidx:03}",
                        "paper_title": result.paper_title
                        if result
                        else next(
                            (p.paper_title for p in output.unavailable_papers), cell["paper_id"]
                        ),
                        "condition": condition,
                        "coverage": coverage,
                        "display_text": text,
                        **{label: "" for label in LABELS},
                    }
                    rows.append(row)
                    key[row["item_id"]] = {
                        "arm": arm,
                        "paper_id": cell["paper_id"],
                        "condition": condition,
                        "sha256": fingerprint(row),
                    }
    rng.shuffle(rows)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "blind.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (directory / "key.json").write_text(
        json.dumps({"schema_version": 1, "seed": seed, "items": key}, ensure_ascii=False, indent=2)
    )
    (directory / "protocol.txt").write_text(
        "Single-reviewer blind audit; do not report inter-rater agreement.\n"
        "Fill only own_section_hit_at_2 and context_ambiguity_trap with 1/0; leave unknown blank.\n"
        "own_section_hit_at_2: direct evidence for the paper itself occurs in the shown Top-2. "
        "Baseline descriptions and survey inventories are not direct own-work evidence.\n"
        "context_ambiguity_trap: the PRESENTED text could be mistaken for this paper due to "
        "missing parent context or repetitive prior-work hits. Read full quotes; do not use lexical hits as truth.\n"
        "No text is unevaluable. Blanking a judgment excludes it from its metric denominator.\n"
    )
    return len(rows)


def score(csv_path, key_path):
    key = json.loads(Path(key_path).read_text())["items"]
    with Path(csv_path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    groups = {arm: {label: [] for label in LABELS} for arm in ("b1", "ours_full")}
    totals = {arm: 0 for arm in groups}
    for row in rows:
        identifier = row["item_id"]
        if identifier not in key or identifier in seen:
            raise ValueError("unknown or duplicate item_id")
        seen.add(identifier)
        info = key[identifier]
        if fingerprint(row) != info["sha256"]:
            raise ValueError("displayed evidence was modified")
        totals[info["arm"]] += 1
        for label in LABELS:
            value = row[label].strip().lower()
            if value not in ("", "0", "1", "true", "false"):
                raise ValueError("judgments must be 0/1 or blank")
            if value and not row["coverage"].startswith("no_text"):
                groups[info["arm"]][label].append(int(value in ("1", "true")))
    if seen != set(key):
        raise ValueError("missing blind audit rows")
    names = dict(zip(LABELS, ("Own-Section Hit@2", "Context Ambiguity Trap Rate")))
    return {
        arm: {
            names[label]: {
                "value": sum(values) / len(values) if values else None,
                "positive": sum(values),
                "valid_denominator": len(values),
                "total_items": totals[arm],
                "unevaluated": totals[arm] - len(values),
            }
            for label, values in labels.items()
        }
        for arm, labels in groups.items()
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot-dir")
    p.add_argument("--cells", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--score", type=Path, metavar="REVIEWED_CSV")
    p.add_argument("--key", type=Path)
    args = p.parse_args(argv)
    if args.score:
        if not args.key:
            p.error("--score requires --key")
        result = score(args.score, args.key)
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "scores.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    else:
        if not all((args.snapshot_dir, args.cells, args.output_dir)):
            p.error("export requires snapshot-dir, cells and output-dir")
        print(
            export_audit(
                args.snapshot_dir,
                json.loads(args.cells.read_text()),
                args.output_dir,
                seed=args.seed,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
