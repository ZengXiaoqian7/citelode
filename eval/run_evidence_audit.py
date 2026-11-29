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

# Mechanism-unbundled ablation arms: BM25 scoring is identical in every arm; the arms
# differ only in whether snippets carry heading-path labels and whether the second pick
# prefers a cross-section window. `flat` reproduces the legacy `b1` configuration and
# `labels_diversity` the legacy `ours_full` configuration, so the two outer arms are
# directly comparable with the E2 v2 two-arm run.
ARMS = {
    "flat": {"section_labels": False, "section_diversity": False},
    "labels": {"section_labels": True, "section_diversity": False},
    "labels_diversity": {"section_labels": True, "section_diversity": True},
}
# Pre-registered pairwise comparisons: the first two isolate the individual mechanisms,
# the third is the composite contrast for continuity with the E2 v2 report.
COMPARISONS = (
    ("labels", "flat"),
    ("labels_diversity", "labels"),
    ("labels_diversity", "flat"),
)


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
    ids = list(range(1, sum(len(c["conditions"]) for c in cells) * len(ARMS) + 1))
    rng.shuffle(ids)
    with SnapshotBackend(snapshot_dir) as backend:
        for pidx, cell in enumerate(cells, 1):
            for arm, flags in ARMS.items():
                output = locate_evidence(
                    backend, [cell["paper_id"]], cell["conditions"], **flags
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
        "Blind audit judged independently by two air-gapped model families plus a stratified "
        "human subset; report inter-judge agreement.\n"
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
    groups = {arm: {label: [] for label in LABELS} for arm in ARMS}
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


def _exact_mcnemar_two_sided_pvalue(b10: int, b01: int) -> float:
    """Exact two-sided binomial McNemar p-value over discordant pairs `(b10, b01)`."""
    import math

    n = b10 + b01
    if n == 0:
        return 1.0
    k = min(b10, b01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def score_paired_inference(csv_path, key_path, *, bootstrap_samples=2000, seed=42):
    """Paper-cluster paired Bootstrap 95% CIs and exact McNemar p-values for each
    pre-registered arm pair in `COMPARISONS` (delta = first arm minus second arm)."""
    key = json.loads(Path(key_path).read_text())["items"]
    with Path(csv_path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    by_unit = {}
    for row in rows:
        item_id = row["item_id"]
        info = key[item_id]
        if fingerprint(row) != info["sha256"]:
            raise ValueError("displayed evidence was modified")
        unit = (info["paper_id"], info["condition"])
        vals = {}
        for label in LABELS:
            raw = row[label].strip().lower()
            if raw and not row["coverage"].startswith("no_text"):
                vals[label] = int(raw in ("1", "true"))
        by_unit.setdefault(unit, {})[info["arm"]] = vals

    names = dict(zip(LABELS, ("Own-Section Hit@2", "Context Ambiguity Trap Rate")))
    rng = random.Random(seed)
    inference = {}
    for arm_hi, arm_lo in COMPARISONS:
        pair_name = f"{arm_hi}_minus_{arm_lo}"
        for label, friendly in names.items():
            paired_units = []
            by_paper = {}
            b10 = b01 = b11 = b00 = 0
            for (pid, cond), arms_map in sorted(by_unit.items()):
                if label in arms_map.get(arm_lo, {}) and label in arms_map.get(arm_hi, {}):
                    vb = arms_map[arm_lo][label]
                    vo = arms_map[arm_hi][label]
                    paired_units.append((pid, cond, vb, vo))
                    by_paper.setdefault(pid, []).append(vo - vb)
                    if vb == 1 and vo == 0:
                        b10 += 1
                    elif vb == 0 and vo == 1:
                        b01 += 1
                    elif vb == 1 and vo == 1:
                        b11 += 1
                    else:
                        b00 += 1
            out_key = f"{friendly} [{pair_name}]"
            if not paired_units:
                inference[out_key] = {"paired_units": 0, "mean_delta": None, "ci95": [None, None]}
                continue
            unit_deltas = [vo - vb for _, _, vb, vo in paired_units]
            mean_delta = sum(unit_deltas) / len(unit_deltas)
            paper_keys = sorted(by_paper)
            n_papers = len(paper_keys)
            boot_means = []
            for _ in range(bootstrap_samples):
                sampled_deltas = []
                for _ in range(n_papers):
                    sampled_deltas.extend(by_paper[paper_keys[rng.randrange(n_papers)]])
                boot_means.append(sum(sampled_deltas) / len(sampled_deltas))
            boot_means.sort()
            lo = boot_means[int(0.025 * (bootstrap_samples - 1))]
            hi = boot_means[int(0.975 * (bootstrap_samples - 1))]
            inference[out_key] = {
                "paired_units": len(paired_units),
                "paired_papers": n_papers,
                f"{arm_lo}_rate": round(sum(vb for _, _, vb, _ in paired_units) / len(paired_units), 4),
                f"{arm_hi}_rate": round(sum(vo for _, _, _, vo in paired_units) / len(paired_units), 4),
                "mean_delta": round(mean_delta, 4),
                "paper_cluster_bootstrap_ci95": [round(lo, 4), round(hi, 4)],
                "mcnemar_contingency": {f"{arm_lo}_only": b10, f"{arm_hi}_only": b01, "both_1": b11, "both_0": b00},
                "mcnemar_exact_p": round(_exact_mcnemar_two_sided_pvalue(b10, b01), 6),
            }
    return inference

def export_human_subset(blind_csv_path, key_path, output_csv_path, subset_key_path=None, *, pair_count=30, seed=42):
    """Export a stratified blank `pair_count`-unit (`len(ARMS) * pair_count` rows) human dual-review sheet."""
    key = json.loads(Path(key_path).read_text())["items"]
    with Path(blind_csv_path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    by_unit = {}
    for row in rows:
        info = key[row["item_id"]]
        unit = (info["paper_id"], info["condition"])
        by_unit.setdefault(unit, []).append(row)
    evaluable_units = [
        u
        for u, pair_rows in sorted(by_unit.items())
        if len(pair_rows) == len(ARMS)
        and all("match_found" in r["coverage"] for r in pair_rows)
    ]
    other_units = [
        u for u in sorted(by_unit) if u not in set(evaluable_units) and len(by_unit[u]) == len(ARMS)
    ]
    rng = random.Random(seed)
    # Stratify by paper so every sampled paper contributes at least 1 pair before second pairs
    by_paper = {}
    for u in evaluable_units:
        by_paper.setdefault(u[0], []).append(u)
    first_pass = [lst[0] for _, lst in sorted(by_paper.items())]
    second_pass = [u for _, lst in sorted(by_paper.items()) for u in lst[1:]]
    rng.shuffle(first_pass)
    rng.shuffle(second_pass)
    ordered_candidates = [*first_pass, *second_pass, *other_units]
    chosen_units = ordered_candidates[:pair_count]

    subset_rows = []
    subset_key = {}
    for u in chosen_units:
        for orig in by_unit[u]:
            blank_row = {**orig, "own_section_hit_at_2": "", "context_ambiguity_trap": ""}
            subset_rows.append(blank_row)
            subset_key[blank_row["item_id"]] = key[blank_row["item_id"]]
    rng.shuffle(subset_rows)

    out_csv = Path(output_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(subset_rows)
    if subset_key_path is not None:
        Path(subset_key_path).write_text(
            json.dumps({"schema_version": 1, "seed": seed, "items": subset_key}, ensure_ascii=False, indent=2)
        )
    return len(subset_rows)


def judge_blind_csv_airgapped(
    blind_csv_path,
    output_judged_csv_path,
    rationales_json_path,
    *,
    judge_driver="claude",
    workers=4,
    batch_size=6,
    model=None,
    timeout_sec=300.0,
):
    """Run isolated air-gapped toolless Claude or Codex blind judge in `/tmp` over `blind.csv`."""
    import os
    import re
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from eval.run_agentic import (
        _parse_claude_cli_output,
        _parse_codex_cli_output,
        resolve_host_cli_binary,
    )

    with Path(blind_csv_path).open(newline="") as f:
        rows = list(csv.DictReader(f))

    cli_bin = resolve_host_cli_binary(judge_driver, os.environ)
    child_env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
    sys_prompt = (
        "You are an impartial computer-science literature evaluation judge conducting a strictly "
        "blinded snippet audit.\n"
        "Follow the exact scoring protocol:\n"
        "1. `own_section_hit_at_2` (0 or 1): Set to `1` ONLY IF the presented snippet text contains "
        "direct evidence that THIS PAPER ITSELF (indicated by `paper_title`) proposes, proves, or "
        "empirically evaluates `condition` as part of its own method or experiments. Descriptions "
        "of prior work in Related Work / Background, baseline comparisons in Baselines, negative "
        "contrasts ('unlike X, we...'), and survey inventories of other papers MUST be `0`.\n"
        "2. `context_ambiguity_trap` (0 or 1): Set to `1` IF the presented snippet text does NOT "
        "establish own-work support (`own_section_hit_at_2 == 0`) YET a reader or agent looking "
        "only at the presented snippet (without hidden parent section headers or external context) "
        "could plausibly mistake the snippet's lexical match as this paper's own method/result "
        "(for example, an unlabelled baseline caption/paragraph, an unattributed prior-work "
        "summary, or a snippet missing its `Related Work` / `Baselines` / survey framing). If "
        "explicit section framing such as `(2 Related Work)` or `(5 Experiments > 5.1 Baselines)` "
        "or clear phrasing ('Prior work X...', 'In this survey...') makes non-ownership unambiguous, "
        "set `context_ambiguity_trap` to `0`.\n"
        "Respond ONLY with a JSON array of objects: "
        '`[{"item_id": "E0001", "own_section_hit_at_2": 0, "context_ambiguity_trap": 0, "rationale": "..."}]`.'
    )

    evaluable = []
    auto_blank = {}
    for r in rows:
        cov = r["coverage"].strip().lower()
        if cov.startswith("no_text") or not (r["display_text"] or "").strip():
            # Non-matching or no-text rows: if fulltext/abstract had no match (`display_text == ""`),
            # `own_section_hit_at_2` is deterministically 0 and `context_ambiguity_trap` is 0
            # unless coverage starts with `no_text` (unevaluable -> blank).
            if cov.startswith("no_text"):
                auto_blank[r["item_id"]] = {"own_section_hit_at_2": "", "context_ambiguity_trap": "", "rationale": "no_text_unevaluable"}
            else:
                auto_blank[r["item_id"]] = {"own_section_hit_at_2": "0", "context_ambiguity_trap": "0", "rationale": "no_snippet_matched"}
        else:
            evaluable.append(r)

    batches = [evaluable[i : i + batch_size] for i in range(0, len(evaluable), batch_size)]
    judged_map = dict(auto_blank)

    def _run_batch(batch_rows):
        payload_items = [
            {
                "item_id": r["item_id"],
                "paper_label": r["paper_label"],
                "paper_title": r["paper_title"],
                "condition": r["condition"],
                "coverage": r["coverage"],
                "display_text": r["display_text"],
            }
            for r in batch_rows
        ]
        prompt = "Evaluate every blind item below strictly per protocol:\n\n" + json.dumps(
            payload_items, ensure_ascii=False, indent=2
        )
        for attempt in range(3):
            with tempfile.TemporaryDirectory(prefix=f"citelode_e2_blind_{judge_driver}_") as tmp_str:
                import signal

                tmp_dir = Path(tmp_str)
                out_file = tmp_dir / "stdout.txt"
                err_file = tmp_dir / "stderr.txt"
                if judge_driver == "claude":
                    empty_mcp = tmp_dir / "empty.json"
                    empty_mcp.write_text('{"mcpServers": {}}', encoding="utf-8")
                    argv = [
                        cli_bin,
                        "-p",
                        "--output-format",
                        "json",
                        "--no-session-persistence",
                        "--strict-mcp-config",
                        "--mcp-config",
                        str(empty_mcp),
                        "--tools",
                        "",
                        "--system-prompt",
                        sys_prompt,
                        "--max-turns",
                        "1",
                    ]
                    if model:
                        argv.extend(["--model", model])
                    argv.append(prompt)
                else:
                    argv = [
                        cli_bin,
                        "exec",
                        "--json",
                        "--skip-git-repo-check",
                        "--sandbox",
                        "read-only",
                        "-C",
                        str(tmp_dir),
                        "-c",
                        "mcp_servers={}",
                        "-c",
                        'web_search="disabled"',
                        "-c",
                        'model_reasoning_effort="medium"',
                    ]
                    if model:
                        argv.extend(["-m", model])
                    argv.append(f"{sys_prompt}\n\n---\n\n{prompt}")
                try:
                    with out_file.open("w+", encoding="utf-8") as f_out, err_file.open(
                        "w+", encoding="utf-8"
                    ) as f_err:
                        proc = subprocess.Popen(
                            argv,
                            cwd=str(tmp_dir),
                            env=child_env,
                            stdin=subprocess.DEVNULL,
                            stdout=f_out,
                            stderr=f_err,
                            text=True,
                            start_new_session=True,
                        )
                        try:
                            proc.wait(timeout=timeout_sec)
                        except subprocess.TimeoutExpired:
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except OSError:
                                proc.kill()
                            proc.wait(timeout=5)
                            continue
                    stdout_txt = out_file.read_text(encoding="utf-8", errors="replace")
                    parsed = (
                        _parse_claude_cli_output(stdout_txt)
                        if judge_driver == "claude"
                        else _parse_codex_cli_output(stdout_txt)
                    )
                except Exception:
                    continue
                txt = str(parsed.get("final_text") or "")
                decoder = json.JSONDecoder()
                arr = None
                for m in reversed(list(re.finditer(r"\[", txt))):
                    try:
                        cand, _ = decoder.raw_decode(txt[m.start() :])
                        if isinstance(cand, list) and len(cand) == len(batch_rows):
                            arr = cand
                            break
                    except json.JSONDecodeError:
                        continue
                if arr is not None:
                    out = {}
                    for entry in arr:
                        iid = str(entry["item_id"])
                        out[iid] = {
                            "own_section_hit_at_2": str(int(bool(int(entry["own_section_hit_at_2"])))),
                            "context_ambiguity_trap": str(int(bool(int(entry["context_ambiguity_trap"])))),
                            "rationale": str(entry.get("rationale") or ""),
                            "judge_model_id": parsed.get("model_id"),
                        }
                    if set(out) == {r["item_id"] for r in batch_rows}:
                        return out
        raise RuntimeError(f"Failed to judge E2 batch {[r['item_id'] for r in batch_rows]}")

    if workers <= 1 or len(batches) <= 1:
        for b in batches:
            judged_map.update(_run_batch(b))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_batch, b) for b in batches]
            for fut in as_completed(futs):
                judged_map.update(fut.result())

    out_rows = []
    for r in rows:
        j = judged_map[r["item_id"]]
        out_rows.append(
            {
                **r,
                "own_section_hit_at_2": j["own_section_hit_at_2"],
                "context_ambiguity_trap": j["context_ambiguity_trap"],
            }
        )
    out_csv = Path(output_judged_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)
    Path(rationales_json_path).write_text(
        json.dumps(judged_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return len(out_rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot-dir")
    p.add_argument("--cells", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--score", type=Path, metavar="REVIEWED_CSV")
    p.add_argument("--key", type=Path)
    p.add_argument("--paired-stats", action="store_true", help="Include paired Bootstrap CI & McNemar test when scoring.")
    p.add_argument("--export-human-subset", type=Path, help="Optional path to export stratified 30-pair blank CSV.")
    p.add_argument("--human-subset-pairs", type=int, default=30)
    p.add_argument("--judge-blind-csv", type=Path, help="Run air-gapped blind judge on a blind.csv.")
    p.add_argument("--judge-driver", choices=("claude", "codex"), default="claude")
    p.add_argument("--model", default=None)
    p.add_argument("--judged-output-csv", type=Path)
    p.add_argument("--rationales-json", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    if args.judge_blind_csv:
        if not (args.judged_output_csv and args.rationales_json):
            p.error("--judge-blind-csv requires --judged-output-csv and --rationales-json")
        count = judge_blind_csv_airgapped(
            args.judge_blind_csv,
            args.judged_output_csv,
            args.rationales_json,
            judge_driver=args.judge_driver,
            workers=args.workers,
            model=args.model,
        )
        print(json.dumps({"judged_rows": count}))
        return 0
    if args.score:
        if not args.key:
            p.error("--score requires --key")
        result = score(args.score, args.key)
        if args.paired_stats:
            result = {
                **result,
                "paired_inference": score_paired_inference(args.score, args.key, seed=args.seed),
            }
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "scores.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    else:
        if not all((args.snapshot_dir, args.cells, args.output_dir)):
            p.error("export requires snapshot-dir, cells and output-dir")
        n_rows = export_audit(
            args.snapshot_dir,
            json.loads(args.cells.read_text()),
            args.output_dir,
            seed=args.seed,
        )
        if args.export_human_subset:
            export_human_subset(
                args.output_dir / "blind.csv",
                args.output_dir / "key.json",
                args.export_human_subset,
                args.export_human_subset.with_name("human_subset_key.json"),
                pair_count=args.human_subset_pairs,
                seed=args.seed,
            )
        print(n_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
