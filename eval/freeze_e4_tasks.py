"""Validate and freeze the E4 naturalistic task suite.

The freezer is deliberately conservative: it checks provenance, schema, prompt
immutability metadata, task-set diversity, and lexical separation from E3 before
writing a deterministic manifest. It does not judge scientific truth; pooled
truth audit remains a downstream E4 step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

FREEZE_SCHEMA_VERSION = 1
REQUIRED_SOURCE_FIELDS = {
    "benchmark",
    "benchmark_version",
    "query_set",
    "row_index",
    "specificity",
    "quality",
    "gold_corpusids",
}
REQUIRED_FIELDS = {
    "task_id",
    "task_type",
    "source",
    "prompt",
    "search_queries",
    "conditions",
    "dataset",
}
_STOPWORDS = {
    "a", "an", "the", "are", "there", "any", "of", "in", "on", "for", "to",
    "and", "or", "that", "with", "paper", "papers", "research", "study", "studies",
    "method", "methods", "using", "use", "used", "which", "what", "is", "can", "could",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.casefold())
        if tok not in _STOPWORDS
    }


def _jaccard(left: str, right: str) -> float:
    a, b = _tokens(left), _tokens(right)
    return len(a & b) / len(a | b) if a or b else 0.0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno}: task row must be a JSON object")
        rows.append(obj)
    return rows


def validate_tasks(
    tasks: Sequence[Mapping[str, Any]],
    *,
    e3_prompts: Sequence[str] = (),
    expected_count: int = 16,
    max_e3_jaccard: float = 0.35,
) -> list[str]:
    """Return validation errors; an empty list means the suite is freezable."""
    errors: list[str] = []
    if len(tasks) != expected_count:
        errors.append(f"expected exactly {expected_count} tasks, got {len(tasks)}")

    seen_ids: set[str] = set()
    query_sets: set[str] = set()
    row_keys: set[tuple[str, int]] = set()
    for idx, task in enumerate(tasks, 1):
        tid = str(task.get("task_id") or f"row_{idx}")
        missing = sorted(REQUIRED_FIELDS - set(task))
        if missing:
            errors.append(f"{tid}: missing required fields {missing}")
            continue
        if tid in seen_ids:
            errors.append(f"{tid}: duplicate task_id")
        seen_ids.add(tid)
        if task.get("task_type") != "naturalistic_lookup":
            errors.append(f"{tid}: task_type must be naturalistic_lookup")
        if task.get("dataset") != "e4_naturalistic_v1":
            errors.append(f"{tid}: dataset must be e4_naturalistic_v1")

        prompt = str(task.get("prompt") or "").strip()
        if len(prompt) < 40:
            errors.append(f"{tid}: prompt is too short to be a realistic literature query")
        source = task.get("source")
        if not isinstance(source, Mapping):
            errors.append(f"{tid}: source must be an object")
            source = {}
        missing_src = sorted(REQUIRED_SOURCE_FIELDS - set(source))
        if missing_src:
            errors.append(f"{tid}: source missing fields {missing_src}")
        if source.get("benchmark") != "LitSearch":
            errors.append(f"{tid}: only LitSearch-provenance tasks are admitted in this freeze")
        if source.get("quality") != 2 or source.get("specificity") != 1:
            errors.append(f"{tid}: source quality must be 2 and specificity must be 1")
        query_set = str(source.get("query_set") or "")
        query_sets.add(query_set)
        try:
            row_key = (query_set, int(source.get("row_index")))
            if row_key in row_keys:
                errors.append(f"{tid}: duplicate upstream row {row_key}")
            row_keys.add(row_key)
        except (TypeError, ValueError):
            errors.append(f"{tid}: source row_index must be an integer")

        search_queries = task.get("search_queries")
        if (
            not isinstance(search_queries, list)
            or not search_queries
            or any(not isinstance(q, str) or not q.strip() for q in search_queries)
        ):
            errors.append(f"{tid}: search_queries must be a non-empty string list")
        elif search_queries[0].strip() != prompt:
            errors.append(f"{tid}: first search query must be the exact user prompt")

        conditions = task.get("conditions")
        if (
            not isinstance(conditions, list)
            or not 2 <= len(conditions) <= 4
            or any(not isinstance(c, str) or not c.strip() for c in conditions)
        ):
            errors.append(f"{tid}: conditions must contain 2-4 non-empty strings")
        else:
            for cond in conditions:
                words = re.findall(r"[A-Za-z0-9]+", cond)
                if not 3 <= len(words) <= 14:
                    errors.append(f"{tid}: condition is not atomic enough: {cond!r}")

        for e3_idx, e3_prompt in enumerate(e3_prompts, 1):
            overlap = _jaccard(prompt, e3_prompt)
            if overlap > max_e3_jaccard:
                errors.append(
                    f"{tid}: token Jaccard overlap with E3 q{e3_idx} is {overlap:.3f} > {max_e3_jaccard}"
                )

    if len(query_sets) < 4:
        errors.append(f"task suite must cover at least 4 LitSearch query_set strata, got {len(query_sets)}")
    strata_counts = Counter(
        str(task.get("source", {}).get("query_set") or "")
        for task in tasks
        if isinstance(task.get("source"), Mapping)
    )
    for query_set in sorted(query_sets):
        if strata_counts[query_set] != 4:
            errors.append(f"query_set {query_set!r} must contribute exactly 4 tasks, got {strata_counts[query_set]}")
    return errors


def build_manifest(
    tasks_path: Path,
    tasks: Sequence[Mapping[str, Any]],
    system_prompt_path: Path | None = Path("eval/e4_system_prompt.txt"),
) -> dict[str, Any]:
    raw = tasks_path.read_bytes()
    per_task = []
    for task in tasks:
        per_task.append(
            {
                "task_id": task["task_id"],
                "prompt_sha256": hashlib.sha256(str(task["prompt"]).encode("utf-8")).hexdigest(),
                "canonical_row_sha256": _sha256_bytes(_canonical_json(task).encode("utf-8")),
                "upstream": {
                    "query_set": task["source"]["query_set"],
                    "row_index": task["source"]["row_index"],
                    "gold_corpusids": task["source"]["gold_corpusids"],
                },
            }
        )
    manifest: dict[str, Any] = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "freeze_date": "2026-11-29",
        "tasks_file": str(tasks_path),
        "tasks_file_sha256": _sha256_bytes(raw),
        "task_count": len(tasks),
        "selection_protocol": (
            "LitSearch query config rows with quality=2 and specificity=1; four tasks per "
            "query_set stratum (manual_acl, manual_iclr, inline_acl, inline_nonacl); exact user "
            "prompt preserved; E3-overlap screen token Jaccard <= 0.35."
        ),
        "tasks": per_task,
    }
    if system_prompt_path is not None:
        if not system_prompt_path.is_file():
            raise ValueError(f"system prompt file does not exist: {system_prompt_path}")
        manifest["system_prompt_file"] = str(system_prompt_path)
        manifest["system_prompt_sha256"] = _sha256_bytes(system_prompt_path.read_bytes())
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("eval/e4_naturalistic_tasks.jsonl"))
    parser.add_argument("--e3-tasks", type=Path, default=Path("eval/e3_v2_tasks.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("eval/e4_freeze_manifest.json"))
    parser.add_argument("--system-prompt", type=Path, default=Path("eval/e4_system_prompt.txt"))
    parser.add_argument("--check", action="store_true", help="validate without rewriting the manifest")
    args = parser.parse_args(argv)

    tasks = load_jsonl(args.tasks)
    e3_prompts = [str(row.get("prompt") or "") for row in load_jsonl(args.e3_tasks)]
    errors = validate_tasks(tasks, e3_prompts=e3_prompts)
    if errors:
        for err in errors:
            print(f"ERROR: {err}")
        return 1

    manifest = build_manifest(args.tasks, tasks, args.system_prompt)
    if args.check:
        if args.manifest.exists():
            existing = json.loads(args.manifest.read_text(encoding="utf-8"))
            if existing != manifest:
                print("ERROR: manifest is stale; rerun eval.freeze_e4_tasks without --check")
                return 1
        print(json.dumps({"status": "valid", "task_count": len(tasks)}, indent=2))
        return 0

    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "frozen", "task_count": len(tasks), "manifest": str(args.manifest)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
