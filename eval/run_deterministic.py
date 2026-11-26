"""First-level offline retrieval, section and diversity evaluation (no Agent/LLM).

Use prepared BenchBackend bundles and frozen query vectors. Query inputs and
judgments are separate; algorithms finish predictions before judgment-side scoring.
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional, Sequence

from eval.deterministic_metrics import (
    EvaluationError,
    alpha_ndcg_at_k,
    aspect_coverage_at_k,
    conductance,
    paired_comparisons,
    recall_at_k,
    reciprocal_rank,
    summarize,
    unique_ids,
)
from eval.deterministic_support import (
    EvaluationArtifacts,
    FrozenObservations,
    digest,
    load_inputs,
)
from src.algorithms.coupling_ppr import CouplingExpander, CouplingOptions
from src.backends.bench_backend import BenchBackend
from src.backends.bench_data import file_sha256, jsonl_records
from src.config import (
    ConfigError,
    EvaluationSettings,
    RuntimeSettings,
    load_evaluation,
    load_settings,
)


@dataclass(frozen=True)
class DeterministicOptions:
    suites: tuple[str, ...] = ("expansion",)
    ks: tuple[int, ...] = (10, 20)
    retrieval_limit: int = 50
    seed_count: int = 3
    candidate_limit: int = 200
    alpha: float = 0.5
    louvain_seed: int = 42
    top_n_per_cluster: int = 5
    split: str = "dev"

    def __post_init__(self):
        if (
            not self.suites
            or len(set(self.suites)) != len(self.suites)
            or set(self.suites) - {"expansion", "section", "diversity"}
        ):
            raise EvaluationError("Select nonduplicate supported suites")
        if not self.ks or len(set(self.ks)) != len(self.ks):
            raise EvaluationError("Select nonduplicate metric cutoffs")
        for value in (
            *self.ks,
            self.retrieval_limit,
            self.seed_count,
            self.candidate_limit,
            self.top_n_per_cluster,
        ):
            if type(value) is not int or value < 1:
                raise EvaluationError("Cutoffs and budgets must be positive integers")
        if (
            self.candidate_limit < max(self.ks)
            or self.seed_count > self.retrieval_limit
        ):
            raise EvaluationError(
                "candidate_limit must cover K; seed_count must fit retrieval_limit"
            )
        if type(self.alpha) not in (int, float) or not 0 <= self.alpha < 1:
            raise EvaluationError("alpha must be in [0,1)")
        if type(self.louvain_seed) is not int or self.split not in ("dev", "test"):
            raise EvaluationError("Invalid seed or split")


def _initial(backend, query, options):
    scores, details, notes = defaultdict(float), [], []
    for text in query.search_queries:
        page = backend.search_papers(text, limit=options.retrieval_limit)
        seen = set()
        for rank, node in enumerate(page.items, 1):
            if node.paper_id not in seen:
                scores[node.paper_id] += 1 / (60 + rank)
                seen.add(node.paper_id)
        details.append({"query": text, "result": asdict(page)})
        if page.truncated:
            notes.append(page.source_note or "initial retrieval limit")
    initial = sorted(scores, key=lambda pid: (-scores[pid], pid))
    if not initial:
        raise EvaluationError("Initial retrieval returned no candidates")
    return (
        initial,
        initial[: options.seed_count],
        {"queries": details, "truncation_notes": notes},
    )


def _ranking(seeds, proposals, initial, limit):
    return unique_ids([*seeds, *proposals, *initial])[:limit]


def _one_hop(backend, seeds, options):
    nodes = backend.get_papers_batch(seeds)
    references = sorted({ref for node in nodes.values() for ref in node.references})
    resolved = backend.get_papers_batch(references)
    candidates = {node.paper_id: node for node in resolved.values()}
    citing = backend.get_citing_papers(seeds, limit=options.citing_limit)
    candidates.update({node.paper_id: node for node in citing.items})
    proposals = sorted(
        set(candidates) - set(seeds),
        key=lambda pid: (-candidates[pid].cited_by_count, pid),
    )
    return proposals, {
        "ordering": "global_cited_by_count_desc_then_paper_id",
        "candidate_ids": proposals,
        "unresolved_reference_ids": sorted(set(references) - set(resolved)),
        "citing": asdict(citing),
    }


def _row(suite, variant, ranking, details, elapsed, error=None, partial=False):
    return {
        "suite": suite,
        "variant": variant,
        "ranking": ranking,
        "status": "failed" if error else ("partial" if partial else "complete"),
        "prediction_elapsed_ms": round(elapsed * 1000, 3),
        "details": details,
        "error": error,
        "metrics": {},
    }


def predict_expansion(backend, initial, seeds, options, variants, coupling_options):
    rows, topology = [], None
    for variant in variants:
        t0, details, ranking, error = time.perf_counter(), {}, [], None
        try:
            if variant == "no_expansion":
                proposals = []
            elif variant == "one_hop":
                proposals, details = _one_hop(backend, seeds, coupling_options)
            else:
                settings = replace(
                    coupling_options,
                    degree_penalty=variant != "coupling_no_degree_penalty_ppr_sum",
                    aggregation=(
                        "sqrt_sum_squared"
                        if variant == "coupling_degree_penalty_sqrt_sum_squared"
                        else "sum"
                    ),
                )
                try:
                    backend.frozen = topology is not None
                    result = CouplingExpander(backend, settings).expand(
                        seeds, limit=options.candidate_limit
                    )
                finally:
                    backend.frozen = False
                proposals = [item.node.paper_id for item in result.items]
                current = digest(
                    {
                        "nodes": sorted(
                            (n.paper_id, n.role, n.cited_by_count)
                            for n in result.trace_nodes
                        ),
                        "edges": sorted(
                            (e.source, e.target, e.edge_type, e.shared_via)
                            for e in result.trace_edges
                        ),
                    }
                )
                if topology is not None and current != topology:
                    raise EvaluationError(
                        "Coupling variants changed the observed candidate graph"
                    )
                topology = current
                details = {
                    "options": asdict(settings),
                    "topology_sha256": current,
                    "result": result.to_dict(),
                }
            ranking = _ranking(seeds, proposals, initial, options.candidate_limit)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        rows.append(
            _row(
                "expansion", variant, ranking, details, time.perf_counter() - t0, error
            )
        )
    return rows


def _module(name):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise EvaluationError(
            f"Required Track B module/dependency unavailable: {name}: {exc}"
        ) from exc


def predict_sections(backend, query, initial, options, variants):
    module = _module("src.algorithms.section_locator")
    if query.query_type != "inline":
        raise EvaluationError(
            "Section reranking requires an explicitly identified inline query"
        )
    candidates, rows = initial[: options.candidate_limit], []
    for variant in variants:
        started, ranking, error, details, partial = (
            time.perf_counter(),
            [],
            None,
            {},
            False,
        )
        try:
            output = module.locate_evidence(
                backend,
                candidates,
                query.conditions,
                enable_section_weights=variant == "on",
            )
            by_paper = defaultdict(list)
            for result in output.results:
                by_paper[result.paper_id].append(result)
            scores = {
                pid: module.score_paper_by_evidence(results)
                for pid, results in by_paper.items()
            }
            base_positions = {pid: i for i, pid in enumerate(candidates)}
            ranking = sorted(
                candidates,
                key=lambda pid: (
                    pid not in scores,
                    -scores.get(pid, 0),
                    base_positions[pid],
                ),
            )
            details = {
                "candidate_ids": candidates,
                "comparison_scope": "structure_only; document scores identical by design, not an evidence-quality metric",
                "scores": {pid: scores.get(pid) for pid in candidates},
                "unavailable_policy": "retain_at_tail_with_null_score_and_original_order",
                "output": asdict(output),
            }
            partial = bool(output.unavailable_papers or output.partial_error)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        rows.append(
            _row(
                "section",
                "section_" + variant,
                ranking,
                details,
                time.perf_counter() - started,
                error,
                partial,
            )
        )
    return rows


def _cluster_selection(output, initial, limit):
    initial_set = set(initial)
    direct = [p.node.paper_id for p in output.direct_hits]
    queues = []
    for cluster in sorted(output.clusters, key=lambda c: c.cluster_id):
        choices = [
            p
            for p in (cluster.anchor_central, cluster.anchor_relevant)
            if p is not None
        ]
        choices += list(cluster.displayed_members)
        queues.append(unique_ids([p.node.paper_id for p in choices]))
    selected = list(direct)
    for offset in range(max((len(q) for q in queues), default=0)):
        selected += [q[offset] for q in queues if offset < len(q)]
    if set(selected) - initial_set:
        raise EvaluationError(
            "Cluster organization introduced a new candidate/identity; cannot compare a fixed pool"
        )
    return unique_ids([*selected, *initial])[:limit]


def predict_diversity(backend, query, initial, options):
    module = _module("src.algorithms.search_cluster")
    t0 = time.perf_counter()
    output = module.search_and_cluster(
        backend,
        query.search_queries,
        top_n_per_cluster=options.top_n_per_cluster,
        per_query_limit=options.retrieval_limit,
        louvain_seed=options.louvain_seed,
    )
    ranking = _cluster_selection(output, initial, options.candidate_limit)
    all_ids = {n.paper_id for n in output.trace_nodes}
    clusters = []
    for cluster in output.clusters:
        phi = conductance(
            {p.node.paper_id for p in cluster.members},
            all_ids,
            [(e.source, e.target, e.weight) for e in output.trace_edges],
        )
        clusters.append(
            {
                "cluster_id": cluster.cluster_id,
                "member_ids": [p.node.paper_id for p in cluster.members],
                "conductance": phi,
                "conductance_note": (
                    "recomputed_from_observed_B_trace"
                    if phi is not None
                    else "undefined_empty_volume_or_whole_observed_graph"
                ),
            }
        )
    return [
        _row(
            "diversity", "diversity_original", initial[: options.candidate_limit], {}, 0
        ),
        _row(
            "diversity",
            "diversity_organized",
            ranking,
            {
                "selection_policy": "direct_hits_then_cluster_id_round_robin_anchors_directory_then_original_fill",
                "output": asdict(output),
                "clusters": clusters,
            },
            time.perf_counter() - t0,
        ),
    ]


def _pool(backend, dataset, query_id):
    if dataset != "doris":
        return None
    spec = backend.get_index_manifest()["files"]["candidate_pools"]
    for _, _, row, _ in jsonl_records(backend.root / spec["path"]):
        if row["query_id"] == query_id:
            return set(row["paper_ids"])
    raise EvaluationError("Missing bound DORIS candidate pool")


def _score_rows(backend, rows, judgment, pool, options, dataset):
    if judgment is None:
        raise EvaluationError("No judgments supplied for this query")
    relevant = set(judgment.relevant_ids)
    if dataset == "doris":
        if judgment.judged_ids is None or set(judgment.judged_ids) != pool:
            raise EvaluationError(
                "DORIS requires explicit judgments for every official pool member"
            )
        if not relevant <= pool:
            raise EvaluationError("DORIS relevant IDs escaped the official pool")
        if set(judgment.doc_aspects) != pool:
            raise EvaluationError(
                "DORIS needs explicit aspect lists, including empty lists, for every member"
            )
        if pool and len(
            {node.paper_id for node in backend.resolve_papers(sorted(pool)).values()}
        ) != len(pool):
            raise EvaluationError(
                "Pool identities were merged; cannot silently combine distinct judgments"
            )
    # Judgment-side metadata validation only AFTER predictions, outside the observed tool wrapper.
    resolved = backend.resolve_papers(sorted(relevant))
    if set(resolved) != relevant:
        raise EvaluationError(
            "Relevant IDs missing from benchmark; do not shrink the recall denominator"
        )
    relevant = {node.paper_id for node in resolved.values()}
    for row in rows:
        if row["status"] == "failed":
            continue
        ids = row["ranking"]
        if pool is not None and not set(ids) <= pool:
            raise EvaluationError(
                "Out-of-pool predictions cannot be scored as negatives"
            )
        metrics = {f"recall@{k}": recall_at_k(ids, relevant, k) for k in options.ks}
        metrics["reciprocal_rank"] = reciprocal_rank(ids, relevant)
        if pool is not None:
            for k in options.ks:
                metrics[f"aspect_coverage@{k}"] = aspect_coverage_at_k(
                    ids,
                    judgment.doc_aspects,
                    set(judgment.required_aspects),
                    k,
                    official_pool=pool,
                )
                diagnostic = alpha_ndcg_at_k(
                    ids,
                    judgment.doc_aspects,
                    set(judgment.required_aspects),
                    k,
                    official_pool=pool,
                    alpha=options.alpha,
                )
                metrics[f"alpha_ndcg_greedy@{k}"] = diagnostic["value"]
                row.setdefault("alpha_ndcg_diagnostics", {})[str(k)] = diagnostic
        row.update(
            metrics=metrics,
            label_source=judgment.label_source,
            relevant_count=len(relevant),
        )


def run_deterministic(
    query_path: Path,
    judgment_path: Path,
    *,
    settings: RuntimeSettings,
    evaluation: EvaluationSettings,
    output_dir: Path,
    options: Optional[DeterministicOptions] = None,
    coupling_options: Optional[CouplingOptions] = None,
    backend_factory=None,
) -> dict:
    options, coupling_options = (
        options or DeterministicOptions(),
        coupling_options or CouplingOptions(),
    )
    mode = settings.backend.mode
    if mode not in ("bench", "litsearch", "doris", "doris-mae"):
        raise EvaluationError(
            "Deterministic evaluation requires offline BenchBackend; live/fixture are not selected implicitly"
        )
    dataset = "doris" if mode in ("doris", "doris-mae") else "litsearch"
    if "diversity" in options.suites and dataset != "doris":
        raise EvaluationError(
            "Diversity evaluation requires DORIS official candidate pools"
        )
    if "section" in options.suites and dataset != "litsearch":
        raise EvaluationError(
            "Section reranking is defined for LitSearch inline queries"
        )
    queries, judgments = load_inputs(Path(query_path), Path(judgment_path))
    factory = backend_factory or BenchBackend
    variants = {
        "expansion": list(evaluation.deterministic["expansion_variants"]),
        "section": [
            "section_" + v for v in evaluation.deterministic["section_weight_variants"]
        ],
        "diversity": ["diversity_original", "diversity_organized"],
    }
    expected = [v for suite in options.suites for v in variants[suite]]
    protocol = asdict(evaluation)
    protocol["config_path"] = str(evaluation.config_path)
    artifacts = EvaluationArtifacts(
        output_dir,
        {
            "schema_version": "1.0",
            "mode": "deterministic_offline",
            "dataset": dataset,
            "runtime": settings.to_manifest(),
            "runtime_config_sha256": file_sha256(settings.config_path),
            "options": asdict(options),
            "coupling_options": asdict(coupling_options),
            "variants": expected,
            "evaluation_config": {
                "path": str(evaluation.config_path),
                "sha256": file_sha256(evaluation.config_path),
                "protocol": protocol,
            },
            "inputs": {
                "queries_path": str(Path(query_path).resolve()),
                "judgments_path": str(Path(judgment_path).resolve()),
                "queries_sha256": file_sha256(Path(query_path)),
                "judgments_sha256": file_sha256(Path(judgment_path)),
            },
            "model_usage": None,
            "query_encoding_policy": "precomputed_only",
            "cache_policy": "fresh_backend_per_query_and_suite; coupling_observations_replayed",
            "ranking_policies": {
                "expansion": "seeds_then_expansion_proposals_then_original_fill; canonical_unique; fixed_K",
                "section": "available_score_desc_then_original_rank; unavailable_at_tail_with_null_score",
                "diversity": "direct_hits_then_cluster_id_round_robin_anchors_directory_then_original_fill",
            },
            "rr_depth": options.candidate_limit,
            "metric_definitions": {
                "recall": "unique retrieved positives / all provided relevant IDs",
                "reciprocal_rank": "RR at candidate_limit; complete-query mean is MRR at that depth",
                "alpha_ndcg": "binary aspects; greedy ideal denominator; not clipped to [0,1]",
                "undefined": "null for no positives/no required aspects/no ideal gain",
            },
            "metric_note": "complete-only means disclose denominators; failures retained; no evidence-support accuracy",
        },
    )
    all_rows = []
    for number, query in enumerate(queries, 1):
        for suite in options.suites:
            relative = (
                Path("tasks") / f"{number:04d}_{digest(query.query_id)[:10]}" / suite
            )
            artifacts.write(relative / "query.json", asdict(query))
            backend, observed, rows, index_manifest = None, None, [], None
            started = time.perf_counter()
            try:
                backend = factory(
                    dataset=dataset,
                    data_dir=settings.backend.data_dir,
                    query_id=query.query_id if dataset == "doris" else None,
                )
                index_manifest = backend.get_index_manifest()
                if index_manifest["index"]["query_provider"] != "frozen_query_vectors":
                    raise EvaluationError(
                        "This runner requires precomputed query vectors; model encoding is a separate approved preparation step"
                    )
                observed = FrozenObservations(backend)
                initial, seeds, retrieval = _initial(observed, query, options)
                artifacts.write(
                    relative / "initial_retrieval.json",
                    {"ranking": initial, "seeds": seeds, **retrieval},
                )
                if suite == "expansion":
                    rows = predict_expansion(
                        observed,
                        initial,
                        seeds,
                        options,
                        variants[suite],
                        coupling_options,
                    )
                elif suite == "section":
                    rows = predict_sections(
                        observed,
                        query,
                        initial,
                        options,
                        evaluation.deterministic["section_weight_variants"],
                    )
                else:
                    rows = predict_diversity(observed, query, initial, options)
                artifacts.write(relative / "predictions.json", rows)
                _score_rows(
                    backend,
                    rows,
                    judgments.get(query.query_id),
                    _pool(backend, dataset, query.query_id),
                    options,
                    dataset,
                )
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if not rows:
                    rows = [
                        _row(suite, variant, [], {}, 0, message)
                        for variant in variants[suite]
                    ]
                else:
                    for row in rows:
                        row.update(status="failed", error=message, metrics={})
            finally:
                if backend is not None:
                    try:
                        backend.close()
                    except Exception as exc:
                        for row in rows:
                            row.update(
                                status="failed",
                                error=f"backend_close: {exc}",
                                metrics={},
                            )
            artifact_rows = []
            for row in rows:
                row.update(
                    query_id=query.query_id,
                    metric_scope=(
                        "official_pool_only" if dataset == "doris" else "full_corpus"
                    ),
                    artifact_path=relative.as_posix(),
                )
                artifact_rows.append(row)
            artifacts.write(
                relative / "observations.json", observed.events if observed else []
            )
            artifacts.write(
                relative / "context.json",
                {
                    "index": index_manifest,
                    "context_elapsed_ms": round(
                        (time.perf_counter() - started) * 1000, 3
                    ),
                },
            )
            artifacts.write(relative / "results.json", artifact_rows)
            all_rows.extend(artifact_rows)
            artifacts.write("attempts.json", all_rows)
    comparisons = [
        ("no_expansion", "one_hop"),
        ("coupling_no_degree_penalty_ppr_sum", "coupling_degree_penalty_ppr_sum"),
        ("coupling_degree_penalty_ppr_sum", "coupling_degree_penalty_sqrt_sum_squared"),
        ("section_off", "section_on"),
        ("diversity_original", "diversity_organized"),
    ]
    summary = {
        "run_id": artifacts.run_id,
        "artifact_directory": str(artifacts.directory),
        "dataset": dataset,
        "num_queries": len(queries),
        "num_attempts": len(all_rows),
        "complete_count": sum(r["status"] == "complete" for r in all_rows),
        "partial_count": sum(r["status"] == "partial" for r in all_rows),
        "failed_count": sum(r["status"] == "failed" for r in all_rows),
        "variants": summarize(all_rows, expected),
        "paired_comparisons": paired_comparisons(
            all_rows, [pair for pair in comparisons if set(pair) <= set(expected)]
        ),
        "failure_cases": [r for r in all_rows if r["status"] != "complete"],
    }
    summary["all_complete"] = summary["complete_count"] == summary["num_attempts"]
    artifacts.finish(summary)
    return summary


def main(argv: Optional[Sequence[str]] = None, *, environ=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--evaluation-config")
    parser.add_argument("--dataset", choices=("litsearch", "doris"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/deterministic")
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=("expansion", "section", "diversity"),
        default=["expansion"],
    )
    parser.add_argument("--ks", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--retrieval-limit", type=int, default=50)
    parser.add_argument("--seed-count", type=int, default=3)
    parser.add_argument("--candidate-limit", type=int, default=200)
    parser.add_argument("--bridge-reference-limit", type=int, default=15)
    parser.add_argument("--citing-limit", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--louvain-seed", type=int, default=42)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args(argv)
    try:
        settings = load_settings(
            args.config,
            environ=environ,
            overrides={
                "backend.mode": args.dataset,
                "backend.data_dir": str(args.data_dir) if args.data_dir else None,
            },
        )
        evaluation = load_evaluation(args.evaluation_config, environ=environ)
        result = run_deterministic(
            args.queries,
            args.judgments,
            settings=settings,
            evaluation=evaluation,
            output_dir=args.output_dir,
            options=DeterministicOptions(
                tuple(args.suites),
                tuple(args.ks),
                args.retrieval_limit,
                args.seed_count,
                args.candidate_limit,
                args.alpha,
                args.louvain_seed,
                split=args.split,
            ),
            coupling_options=CouplingOptions(
                bridge_reference_limit=args.bridge_reference_limit,
                citing_limit=args.citing_limit,
            ),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["all_complete"] else 1
    except (ValueError, OSError, ConfigError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
