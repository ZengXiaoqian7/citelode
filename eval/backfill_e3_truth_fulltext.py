"""Judge-side truth-audit fulltext backfill for pooled E3 candidates.

The pooled blind audit can only verify candidates whose full text exists in the snapshot.
Papers surfaced by hosts beyond the symmetric prefetch budget enter the pool with
`text_scope=abstract_only`, forcing `UNVERIFIABLE_ABS_ONLY` verdicts that are measurement
artifacts rather than truth. This pipeline eliminates them where possible:

1. Extract `UNVERIFIABLE_ABS_ONLY` candidates from an existing `pool_judgments.json`.
2. Fetch arXiv HTML full text through `LiveBackend` into the shared live cache, falling
   back to an exact-normalized-title arXiv API match when OpenAlex carries no arXiv alias
   (accepted only when leading title words overlap the normalized text).
3. Copy the frozen snapshot and write the normalized passages into the copy, keyed by the
   snapshot-canonical paper id, annotating provenance in the copy's manifest.
4. Stage an output directory with per-candidate judge checkpoints copied from the original
   audit minus the entries whose evidence changed, so re-running `eval.run_e3_pool_audit`
   re-judges exactly the backfilled candidates and recomputes all statistics deterministically.

The agent-side E3 sessions are immutable historical records; the copied snapshot is used
exclusively for judge-side truth refinement and never for agent measurement.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.backends.live_backend import LiveBackend
from src.backends.snapshot_backend import SnapshotBackend
from src.contracts import PassageSourceScope


def _norm_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def arxiv_exact_title_match(title: str, *, pause_s: float = 3.0) -> str | None:
    """Query the arXiv API by title; accept only exact normalized-title matches."""
    query = urllib.parse.quote(f'ti:"{title[:80]}"')
    url = f"http://export.arxiv.org/api/query?search_query={query}&max_results=3"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            body = resp.read().decode()
    except Exception:
        return None
    finally:
        time.sleep(pause_s)
    entries = re.findall(r"<id>http://arxiv.org/abs/([^<]+)</id>.*?<title>([^<]+)</title>", body, re.S)
    for arxiv_id, entry_title in entries:
        if _norm_title(entry_title) == _norm_title(title):
            return "arxiv:" + arxiv_id.split("v")[0]
    return None


def fetch_fulltext(backend: LiveBackend, paper_id: str) -> dict:
    """Fetch passages for one paper through the live backend (populating the cache)."""
    try:
        node = backend._resolve(paper_id)
        result = backend.get_paper_passages(paper_id)
        n_ft = sum(1 for p in result.items if p.source_scope == PassageSourceScope.FULLTEXT)
        return {
            "live_canonical": node.paper_id if node else None,
            "n_passages": len(result.items),
            "n_fulltext": n_ft,
            "status": "fulltext" if n_ft else "abstract_only",
        }
    except Exception as exc:  # network or parse failure: record and continue
        return {"live_canonical": None, "n_passages": 0, "n_fulltext": 0,
                "status": "error", "error": f"{type(exc).__name__}: {str(exc)[:150]}"}


def verify_title_overlap(passages, title: str) -> bool:
    joined = " ".join(p.text for p in passages[:6]).lower()
    words = [w for w in re.findall(r"[a-z]{4,}", (title or "").lower())[:6]]
    return sum(1 for w in words if w in joined) >= max(2, len(words) // 2)


def write_snapshot_passages(dest_snapshot: Path, paper_passages: dict) -> dict:
    """Replace each paper's passage rows in the snapshot copy with the supplied dicts.

    Payload `paper_id` fields are aligned with the snapshot-canonical row key so downstream readers
    see consistent identifiers regardless of which alias the live fetch resolved through.
    """
    conn = sqlite3.connect(dest_snapshot / "snapshot.sqlite3")
    conn.execute("PRAGMA journal_mode=WAL")
    written = {}
    for pid, dicts in sorted(paper_passages.items()):
        aligned = []
        for d in dicts:
            row = dict(d)
            if row.get("paper_id") != pid:
                row["paper_id"] = pid
            aligned.append(row)
        with conn:
            conn.execute("DELETE FROM passages WHERE paper_id=?", (pid,))
            conn.executemany(
                "INSERT INTO passages VALUES (?,?,?)",
                [(pid, i, json.dumps(d)) for i, d in enumerate(aligned)],
            )
        written[pid] = len(aligned)
    conn.close()
    return written


def backfill_snapshot(
    source_snapshot: Path,
    dest_snapshot: Path,
    fetch_report: dict,
    titles: dict,
    cache_path: Path,
) -> dict:
    """Copy the frozen snapshot and write backfilled passages into the copy."""
    dest_snapshot.mkdir(parents=True, exist_ok=True)
    for name in ("snapshot.sqlite3", "manifest.json", "tasks.jsonl"):
        src = source_snapshot / name
        if src.is_file() and not (dest_snapshot / name).exists():
            shutil.copy2(src, dest_snapshot / name)

    success = {p: v for p, v in fetch_report.items() if v["status"] == "fulltext"}
    backend = LiveBackend(cache_path=cache_path)
    paper_passages = {}
    for pid, info in sorted(success.items()):
        fetch_id = info.get("via_arxiv_id", pid)
        result = backend.get_paper_passages(fetch_id)  # cache hit: no network
        paper_passages[pid] = [
            p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in result.items
        ]
    backend.close()
    written = write_snapshot_passages(dest_snapshot, paper_passages)

    manifest_path = dest_snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    import datetime
    manifest["judge_backfill"] = {
        "purpose": "Judge-side truth-audit refinement only: attach arXiv HTML fulltext passages "
        "for pooled candidates that were abstract-only in the original snapshot. Agent-side "
        "sessions are untouched historical records; this copy is never used for agent measurement.",
        "created": datetime.date.today().isoformat(),
        "source_snapshot": str(source_snapshot),
        "backfilled_papers": sorted(success),
        "backfilled_count": len(success),
        "still_abstract_only": sorted(p for p, v in fetch_report.items() if v["status"] != "fulltext"),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return written


def stage_output_dir(original_output: Path, dest_output: Path, rejudged_papers: list[str]) -> tuple[int, int]:
    """Copy judge checkpoints except those whose evidence changed, forcing selective re-judging."""
    src_ckpt = original_output / "pool_ckpt"
    dst_ckpt = dest_output / "pool_ckpt"
    dst_ckpt.mkdir(parents=True, exist_ok=True)
    copied = dropped = 0
    for path in sorted(src_ckpt.glob("*.json")):
        if any(re.sub(r"[^A-Za-z0-9_.\-]", "_", pid) in path.name for pid in rejudged_papers):
            dropped += 1
            continue
        shutil.copy2(path, dst_ckpt / path.name)
        copied += 1
    return copied, dropped


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-judgments", type=Path, required=True,
                        help="Original audit pool_judgments.json to extract abstract-only candidates from.")
    parser.add_argument("--snapshot-dir", type=Path, required=True, help="Frozen source snapshot.")
    parser.add_argument("--output-snapshot-dir", type=Path, required=True, help="Backfilled snapshot copy.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Refined audit output dir (checkpoints staged for selective re-judging).")
    parser.add_argument("--original-output-dir", type=Path, required=True,
                        help="Original audit output dir holding pool_ckpt.")
    parser.add_argument("--cache", type=Path, default=Path("data/cache/live.sqlite3"))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--fetch-report", type=Path, default=None)
    args = parser.parse_args(argv)

    pool = json.loads(args.pool_judgments.read_text(encoding="utf-8"))
    titles = {x["paper_id"]: x["title"] for x in pool["judgments"]}
    pids = sorted({x["paper_id"] for x in pool["judgments"] if x["verdict"] == "UNVERIFIABLE_ABS_ONLY"})
    print(f"[backfill] {len(pids)} abstract-only candidates", file=sys.stderr)

    backend = LiveBackend(cache_path=args.cache)
    report: dict = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool_exec:
        futures = {pool_exec.submit(fetch_fulltext, backend, pid): pid for pid in pids}
        for fut in as_completed(futures):
            pid, info = fut.result()
            report[pid] = info
            print(f"[backfill] {pid}: {info['status']} ft={info['n_fulltext']}", file=sys.stderr)

    # Exact-title arXiv fallback for papers OpenAlex carries no arXiv alias for.
    for pid in sorted(p for p, v in report.items() if v["status"] == "abstract_only"):
        arxiv_id = arxiv_exact_title_match((titles.get(pid) or "").rstrip("."))
        if not arxiv_id:
            continue
        result = backend.get_paper_passages(arxiv_id)
        ft = [p for p in result.items if p.source_scope == PassageSourceScope.FULLTEXT]
        if ft and verify_title_overlap(result.items, titles.get(pid) or ""):
            report[pid] = {"live_canonical": pid, "n_passages": len(result.items),
                           "n_fulltext": len(ft), "status": "fulltext", "via_arxiv_id": arxiv_id}
            print(f"[backfill] {pid}: fulltext via exact-title {arxiv_id}", file=sys.stderr)
    backend.close()

    n_ft = sum(1 for v in report.values() if v["status"] == "fulltext")
    print(f"[backfill] fulltext secured for {n_ft}/{len(pids)} candidates", file=sys.stderr)
    if args.fetch_report:
        args.fetch_report.write_text(json.dumps(report, indent=1), encoding="utf-8")

    written = backfill_snapshot(args.snapshot_dir, args.output_snapshot_dir, report, titles, args.cache)
    print(f"[backfill] wrote {sum(written.values())} passage rows across {len(written)} papers", file=sys.stderr)

    # Validate readability of the copied snapshot before staging re-judgment.
    from eval.run_e3_pool_audit import build_paper_evidence_packet
    with SnapshotBackend(args.output_snapshot_dir) as snap:
        bad = [pid for pid in written if build_paper_evidence_packet(snap, pid)["text_scope"] != "fulltext"]
    if bad:
        raise RuntimeError(f"Backfilled papers not readable as fulltext: {bad}")

    copied, dropped = stage_output_dir(args.original_output_dir, args.output_dir, sorted(written))
    print(f"[backfill] staged {copied} checkpoints, dropped {dropped} for re-judging", file=sys.stderr)
    print("[backfill] next: re-run eval.run_e3_pool_audit with --snapshot-dir "
          f"{args.output_snapshot_dir} --output-dir {args.output_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
