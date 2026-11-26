"""Offline reference completion: fixed observations, hidden target, paired query bootstrap."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from eval.deterministic_metrics import ndcg_at_k, recall_at_k, summarize
from src.algorithms.coupling_ppr import (
    CouplingOptions,
    _collect_corpus,
    _CountingBackend,
    aggregate_ppr_scores,
    build_coupling_graph,
    is_duplicate_of_seed,
    is_survey_title,
    personalized_pagerank,
)
from src.algorithms.search_cluster import search_and_cluster
from src.backends.snapshot_backend import SnapshotBackend

VARIANTS = (
    "one_hop",
    "raw_coupling",
    "deg_ppr_sum",
    "deg_ppr_sqrt",
    "deg_ppr_salton",
    "ours_salton",
    "pure_coupling_salton",
)
# Match the frozen snapshot's pre-acquired citing slice (`build_refcompletion.py:plan_snapshot`).
OPTIONS = CouplingOptions(
    min_coupling_share=0.0,
    time_budget_s=None,
    max_shared_degree_lookups=None,
    prioritize_shared_foundations=False,
    group_page_by_relation=False,
    collapse_sibling_chapters=False,
)


VARIANT_CONTROLS = {
    "one_hop": {
        "ranking": "direct_neighbors_by_citations",
        "degree_penalty": False,
        "aggregation": None,
        "normalization": "none",
        "hub_ref_max_candidates": None,
        "survey_penalty": 1.0,
        "include_direct_citations": True,
    },
    "raw_coupling": {
        "ranking": "shared_reference_count",
        "degree_penalty": False,
        "aggregation": None,
        "normalization": "none",
        "hub_ref_max_candidates": None,
        "survey_penalty": 1.0,
        "include_direct_citations": True,
    },
    "deg_ppr_sum": {
        "ranking": "ppr",
        "degree_penalty": True,
        "aggregation": "sum",
        "normalization": "none",
        "hub_ref_max_candidates": None,
        "survey_penalty": 1.0,
        "include_direct_citations": True,
    },
    "deg_ppr_sqrt": {
        "ranking": "ppr",
        "degree_penalty": True,
        "aggregation": "sqrt_sum_squared",
        "normalization": "none",
        "hub_ref_max_candidates": None,
        "survey_penalty": 1.0,
        "include_direct_citations": True,
    },
    "deg_ppr_salton": {
        "ranking": "ppr",
        "degree_penalty": True,
        "aggregation": "sqrt_sum_squared",
        "normalization": "salton",
        "hub_ref_max_candidates": 150,
        "survey_penalty": 1.0,
        "include_direct_citations": True,
    },
    "ours_salton": {
        "ranking": "ppr",
        "degree_penalty": True,
        "aggregation": "sqrt_sum_squared",
        "normalization": "salton",
        "hub_ref_max_candidates": 150,
        "survey_penalty": OPTIONS.survey_penalty,
        "include_direct_citations": True,
    },
    "pure_coupling_salton": {
        "ranking": "ppr",
        "degree_penalty": True,
        "aggregation": "sqrt_sum_squared",
        "normalization": "salton",
        "hub_ref_max_candidates": 150,
        "survey_penalty": OPTIONS.survey_penalty,
        "include_direct_citations": False,
    },
}


def native_queries(target):
    names = []
    for entry in [*target.get("keywords", []), *target.get("topics", [])]:
        name = entry.get("display_name", "")
        if name and name not in names:
            names.append(name)
    return names[:4]


def rankings(backend, seeds):
    corpus = _collect_corpus(_CountingBackend(backend), tuple(sorted(seeds)), OPTIONS)
    nodes = corpus.papers
    seeds = list(corpus.seeds)
    seedset = set(seeds)
    candidates = {
        pid: p
        for pid, p in nodes.items()
        if pid not in seedset and not any(is_duplicate_of_seed(p, nodes[s]) for s in seeds)
    }
    refs = {pid: set(p.references) for pid, p in nodes.items()}
    direct = set().union(*(refs[s] for s in seeds)) | {
        pid for pid, r in refs.items() if r & seedset
    }
    outputs = {
        "one_hop": sorted(set(candidates) & direct, key=lambda p: (-nodes[p].cited_by_count, p))
    }
    raw = {pid: sum(len(refs[s] & refs[pid]) for s in seeds) for pid in candidates}
    outputs["raw_coupling"] = sorted((p for p in raw if raw[p] > 0), key=lambda p: (-raw[p], p))
    ppr_cache: dict[tuple, list[dict[str, float]]] = {}
    for name in VARIANTS[2:]:
        controls = VARIANT_CONTROLS[name]
        graph_key = (
            controls["degree_penalty"],
            controls["normalization"],
            controls["hub_ref_max_candidates"],
            controls["include_direct_citations"],
        )
        if graph_key not in ppr_cache:
            graph = build_coupling_graph(
                nodes,
                corpus.degrees,
                degree_penalty=controls["degree_penalty"],
                normalization=controls["normalization"],
                hub_ref_max_candidates=controls["hub_ref_max_candidates"],
                include_direct_citations=controls["include_direct_citations"],
            )
            ppr_cache[graph_key] = [personalized_pagerank(graph.adjacency, s) for s in seeds]
        vectors = ppr_cache[graph_key]
        scores = aggregate_ppr_scores(vectors, controls["aggregation"])
        for pid, p in candidates.items():
            if p.work_type == "review" or is_survey_title(p.title):
                scores[pid] *= controls["survey_penalty"]
        outputs[name] = sorted(
            (p for p in candidates if scores[p] > 0), key=lambda p: (-scores[p], p)
        )
    return outputs, corpus


def metrics(ranking, gold, nonadjacent):
    return {
        "Recall@20": recall_at_k(ranking, gold, 20),
        "Recall@50": recall_at_k(ranking, gold, 50),
        "nDCG@20": ndcg_at_k(ranking, gold, 20),
        "Non-adjacent Recall@20": recall_at_k(ranking, nonadjacent, 20),
        "Non-adjacent Recall@50": recall_at_k(ranking, nonadjacent, 50),
    }


def evaluate_seeds(backend, target, seeds, eligible, variant_names, *, data_incomplete=False):
    outputs, corpus = rankings(backend, seeds)
    seeds = list(corpus.seeds)
    eligible = {n.paper_id: n for n in eligible.values()}
    aliases = {alias: p for p, n in eligible.items() for alias in [p, *n.aliases]}

    def canonical(pid):
        return aliases.get(pid, pid)

    seedrefs = set()
    for seed in seeds:
        # Direct-neighbour truth comes from evaluator metadata, including gold absent from public pool.
        node = eligible.get(seed)
        refs = node.references if node else (backend._raw(seed) or {}).get("references", [])
        seedrefs.update(canonical(r) for r in refs)
    gold = set(eligible) - set(seeds)
    direct = seedrefs | {
        p for p, node in eligible.items() if {canonical(r) for r in node.references} & set(seeds)
    }
    nonadjacent = gold - direct
    return [
        {
            "variant": v,
            "status": "partial" if data_incomplete else "complete",
            "metrics": metrics(outputs[v], gold, nonadjacent),
            "ranking": outputs[v],
            "gold_count": len(gold),
            "nonadjacent_gold_count": len(nonadjacent),
            "seeds": seeds,
            "source_notes": [*corpus.notes, *corpus.info_notes],
            "excluded_target_references": sorted(set(target["references"]) - set(eligible)),
        }
        for v in variant_names
    ]


def query_means(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["query_id"], r["variant"]), []).append(r)
    result = []
    for (qid, variant), group in groups.items():
        keys = {k for r in group for k in r.get("metrics", {})}
        values = {
            k: [r["metrics"][k] for r in group if r.get("metrics", {}).get(k) is not None]
            for k in keys
        }
        result.append(
            {
                "query_id": qid,
                "variant": variant,
                "status": "complete"
                if all(r["status"] == "complete" for r in group)
                else "partial",
                "metrics": {k: mean(v) if v else None for k, v in values.items()},
            }
        )
    return result


def bootstrap(rows, *, samples=2000, seed=42):
    """Average repeats within target first; resample paired targets, never seed runs."""
    means = query_means(rows)
    variants = sorted({r["variant"] for r in means})
    result = []
    for a, b in combinations(variants, 2):
        pairs = {}
        for row in means:
            pairs.setdefault(row["query_id"], {})[row["variant"]] = row
        keys = {k for row in means for k in row["metrics"]}
        for key in sorted(keys):
            deltas = []
            for pair in pairs.values():
                if all(
                    v in pair
                    and pair[v]["status"] == "complete"
                    and pair[v]["metrics"].get(key) is not None
                    for v in (a, b)
                ):
                    deltas.append(pair[b]["metrics"][key] - pair[a]["metrics"][key])
            rng = random.Random(seed)
            draws = (
                sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(samples))
                if deltas
                else []
            )
            result.append(
                {
                    "left": a,
                    "right": b,
                    "metric": key,
                    "paired_target_count": len(deltas),
                    "excluded_target_count": len(pairs) - len(deltas),
                    "mean_delta": mean(deltas) if deltas else None,
                    "ci95": [draws[int(0.025 * (samples - 1))], draws[int(0.975 * (samples - 1))]]
                    if draws
                    else None,
                }
            )
    return result


def run(snapshot_dir, *, random_seeds=(42, 43), bootstrap_samples=2000):
    manifest_path = Path(snapshot_dir) / "manifest.json"
    acquisition = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    all_failures = acquisition.get("failures", [])
    pool_or_gold_failures = [f for f in all_failures if f.get("kind") != "metadata"]
    metadata_skips = [f for f in all_failures if f.get("kind") == "metadata"]
    data_incomplete = bool(pool_or_gold_failures)
    rows = []
    brows = []
    gaps = []
    with (Path(snapshot_dir) / "targets.jsonl").open() as stream:
        for line in stream:
            target = json.loads(line)
            with SnapshotBackend(
                snapshot_dir, target_paper_id=target["paper_id"], cutoff_date=target["pub_date"]
            ) as backend:
                refs = backend.get_papers_batch(target["references"])
                eligible = {n.paper_id: n for n in refs.values()}
                if "reference_metadata" in target:
                    from src.contracts import PaperNode

                    eligible = {
                        p["paper_id"]: PaperNode(**p)
                        for p in target["reference_metadata"]
                        if backend._allowed(p)
                    }
                seed_pool = {p: n for p, n in eligible.items() if n.cited_by_count <= 10000}
                if len(seed_pool) < 3:
                    gaps.append(
                        {
                            "paper_id": target["paper_id"],
                            "reason": "fewer_than_three_eligible_seeds",
                            "eligible": len(seed_pool),
                        }
                    )
                    continue
                for seed in random_seeds:
                    seeds = random.Random(seed).sample(sorted(seed_pool), 3)
                    for row in evaluate_seeds(
                        backend, target, seeds, eligible, VARIANTS, data_incomplete=data_incomplete
                    ):
                        rows.append({**row, "query_id": target["paper_id"], "random_seed": seed})
                queries = native_queries(target)
                if not queries:
                    gaps.append(
                        {"paper_id": target["paper_id"], "reason": "native_keywords_topics_missing"}
                    )
                    continue
                directory = search_and_cluster(backend, queries, top_n_per_cluster=3)
                flat = [r.node.paper_id for r in directory.direct_hits[:3]]
                cross = []
                for cluster in directory.clusters:
                    anchor = cluster.anchor_relevant or cluster.anchor_central
                    if anchor:
                        cross.append(anchor.node.paper_id)
                    if len(cross) == 3:
                        break
                for pid in flat:
                    if len(cross) < 3 and pid not in cross:
                        cross.append(pid)
                for name, seeds in [("flat_top3_seeds", flat), ("cross_cluster_anchors", cross)]:
                    expected = target.get("e1b_seed_sets", {}).get(name)
                    if expected is not None and seeds != expected:
                        gaps.append(
                            {
                                "paper_id": target["paper_id"],
                                "reason": "selection_changed_since_acquisition",
                                "variant": name,
                            }
                        )
                        continue
                    if len(seeds) < 3:
                        gaps.append(
                            {
                                "paper_id": target["paper_id"],
                                "reason": "insufficient_search_seeds",
                                "variant": name,
                            }
                        )
                        continue
                    result = evaluate_seeds(
                        backend,
                        target,
                        seeds,
                        eligible,
                        ["ours_salton"],
                        data_incomplete=data_incomplete,
                    )[0]
                    brows.append(
                        {
                            **result,
                            "variant": name,
                            "query_id": target["paper_id"],
                            "queries": queries,
                        }
                    )
    return {
        "source_acquisition_gaps": {
            "failures": pool_or_gold_failures,
            "bounded_auxiliary_metadata_skips": len(metadata_skips),
            "missing_reference_metadata_count": len(acquisition.get("missing_reference_metadata", [])),
        },
        "protocol": {
            "options": asdict(OPTIONS),
            "variants": VARIANT_CONTROLS,
            "citation_counts": "snapshot cumulative; not historical",
            "gold_scope": "all observed pre-cutoff target references minus seeds; <=10000 applies to E1-A seed sampling only",
            "bootstrap_unit": "target (random-seed results averaged first)",
            "e1b": "same native-query RRF candidate pool; flat direct hits vs cross-cluster anchors",
        },
        "e1a": rows,
        "e1b": brows,
        "gaps": gaps,
        "summary_a": summarize(query_means(rows), VARIANTS),
        "summary_b": summarize(query_means(brows), ("flat_top3_seeds", "cross_cluster_anchors")),
        "paired_a": bootstrap(rows, samples=bootstrap_samples),
        "paired_b": bootstrap(brows, samples=bootstrap_samples),
    }


def export(report, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    records = []
    for experiment, key in [("E1-A", "summary_a"), ("E1-B", "summary_b")]:
        for variant, summary in report[key].items():
            for metric, s in summary["metrics"].items():
                records.append(
                    {"experiment": experiment, "variant": variant, "metric": metric, **s}
                )
    fields = [
        "experiment",
        "variant",
        "metric",
        "mean_complete",
        "defined_complete_count",
        "total_attempt_count",
        "undefined_or_incomplete_count",
    ]
    with (directory / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    lines = ["| Experiment | Variant | Metric | Mean | Valid targets |", "|---|---|---|---:|---:|"]
    lines += [
        f"| {r['experiment']} | {r['variant']} | {r['metric']} | {r['mean_complete']} | {r['defined_complete_count']} |"
        for r in records
    ]
    lines += [
        "",
        "Paired target Bootstrap 95% intervals (right minus left):",
        "",
        "| Pair | Metric | Mean delta | 95% CI | Valid pairs |",
        "|---|---|---:|---|---:|",
    ]
    for r in report["paired_a"] + report["paired_b"]:
        lines.append(
            f"| {r['left']} → {r['right']} | {r['metric']} | {r['mean_delta']} | {r['ci95']} | {r['paired_target_count']} |"
        )
    (directory / "summary.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--random-seeds", nargs="+", type=int, default=[42, 43])
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    args = p.parse_args(argv)
    if args.bootstrap_samples < 2:
        p.error("bootstrap samples must be >=2")
    export(
        run(
            args.snapshot_dir,
            random_seeds=args.random_seeds,
            bootstrap_samples=args.bootstrap_samples,
        ),
        args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
