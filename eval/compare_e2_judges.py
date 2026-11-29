"""Inter-judge agreement and cross-version consistency analysis for the E2 v3 three-arm audit.

Compares two independent blind judges over the same v3 blind.csv (Cohen's kappa and raw
agreement per label), and checks judge stability by contrasting v3 judgments with the
E2 v2 codex judgments on byte-identical outer-arm display texts.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _load_judged(csv_path, key_items):
    rows = list(csv.DictReader(open(csv_path, newline="")))
    out = {}
    for r in rows:
        info = key_items[r["item_id"]]
        out[(info["paper_id"], info["condition"], info["arm"])] = {
            "hit": r["own_section_hit_at_2"].strip(),
            "trap": r["context_ambiguity_trap"].strip(),
            "coverage": r["coverage"],
        }
    return out


def _kappa(pairs):
    """Cohen's kappa over binary 0/1 judgment pairs, blanks excluded by caller."""
    n = len(pairs)
    if n == 0:
        return None, 0, 0.0
    agree = sum(1 for a, b in pairs if a == b)
    pa = agree / n
    a1 = sum(1 for a, _ in pairs if a == "1") / n
    b1 = sum(1 for _, b in pairs if b == "1") / n
    pe = a1 * b1 + (1 - a1) * (1 - b1)
    kappa = (pa - pe) / (1 - pe) if pe < 1 else 1.0
    return kappa, n, pa


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v3-dir", type=Path, required=True)
    p.add_argument("--v2-dir", type=Path, default=None)
    p.add_argument("--judge-a", default="codex")
    p.add_argument("--judge-b", default="claude")
    args = p.parse_args()

    key = json.loads((args.v3_dir / "key.json").read_text())["items"]
    ja = _load_judged(args.v3_dir / f"blind_judged_{args.judge_a}.csv", key)
    jb = _load_judged(args.v3_dir / f"blind_judged_{args.judge_b}.csv", key)

    print(f"## Inter-judge agreement: {args.judge_a} vs {args.judge_b} (v3, {len(ja)} rows)\n")
    for label, friendly in (("hit", "own_section_hit_at_2"), ("trap", "context_ambiguity_trap")):
        pairs = []
        for k in ja:
            va, vb = ja[k][label], jb[k][label]
            if va in ("0", "1") and vb in ("0", "1") and not ja[k]["coverage"].startswith("no_text"):
                pairs.append((va, vb))
        kappa, n, pa = _kappa(pairs)
        disagree = sum(1 for a, b in pairs if a != b)
        print(f"- `{friendly}`: raw agreement {pa:.1%} ({n - disagree}/{n}), Cohen's kappa {kappa:.3f}")
    print()

    if args.v2_dir:
        v2key = json.loads((args.v2_dir / "key.json").read_text())["items"]
        v2 = _load_judged(args.v2_dir / "blind_llm_judged.csv", v2key)
        arm_map = {"b1": "flat", "ours_full": "labels_diversity"}
        print(f"## Cross-version judge stability: v2-codex vs v3-{args.judge_a} on byte-identical texts\n")
        for label, friendly in (("hit", "own_section_hit_at_2"), ("trap", "context_ambiguity_trap")):
            pairs = []
            for (pid, cond, arm2), vals in v2.items():
                k3 = (pid, cond, arm_map[arm2])
                if k3 not in ja:
                    continue
                va, vb = vals[label], ja[k3][label]
                if va in ("0", "1") and vb in ("0", "1") and not vals["coverage"].startswith("no_text"):
                    pairs.append((va, vb))
            kappa, n, pa = _kappa(pairs)
            print(f"- `{friendly}`: raw agreement {pa:.1%} (n={n}), Cohen's kappa {kappa:.3f}")


if __name__ == "__main__":
    main()
