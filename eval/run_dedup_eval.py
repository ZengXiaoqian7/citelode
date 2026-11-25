"""
Track B Multi-Source Deduplication Evaluation & Candidate-Pair Audit Exporter
(`eval/run_dedup_eval.py`).

Implements the deduplication evaluation protocol in `docs/evaluation.md` §3:
- Strictly separates controlled ground-truth stress benchmarks (`--mode stress`) from
  30-query real multi-source OpenAlex/arXiv live sampling (`--mode live`), never mixing
  synthetic and live numbers into one metric.
- Fixes explicit denominators in `dedup_manifest.json`, distinguishing:
  1. Candidate-Pair False Merge Rate (`FP_pairs / merged_pairs` and `FP_pairs / nondup_lsh_pairs`)
  2. Merged Entity Cluster Error Rate (`impure_or_split_clusters / total_ground_truth_entities`)
- Compares 3 single-variable deduplication variants:
  `naive_lsh_union` -> `lsh_plus_4shingle_no_guard` -> `citelode_full_verified`
- Exports `dedup_candidate_pairs_audit.jsonl` / `.csv` for two-person human identity review,
  plus presentation-ready `dedup_summary.md` / `.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from src.algorithms.search_cluster import (
    char_k_shingles,
    generate_lsh_candidate_pairs,
    has_conflicting_version_or_part,
    is_verified_duplicate,
    normalize_title_content_compact,
    normalize_title_raw,
    shares_explicit_identity,
    shingle_jaccard,
)
from src.config import ConfigError, load_settings
from src.contracts import CorpusBackend, PaperNode, choose_canonical_id, merge_paper_nodes
from src.servers._runtime import create_backend


@dataclass(frozen=True)
class DedupQueryTopic:
    topic_id: str
    queries: Tuple[str, ...]


# 30 Diverse AI / Data Mining / Systems Topics for Multi-Source Live Deduplication Sampling
LIVE_30_DEDUP_TOPICS: Tuple[DedupQueryTopic, ...] = (
    DedupQueryTopic("live_d01_h2o_kv", ("Heavy-Hitter Oracle KV cache eviction", "H2O generative inference KV cache")),
    DedupQueryTopic("live_d02_streaming_llm", ("StreamingLLM attention sinks infinite length", "efficient streaming language models attention sinks")),
    DedupQueryTopic("live_d03_kivi_quant", ("KIVI tuning-free asymmetric 2bit KV cache quantization", "2-bit quantization KV cache LLM inference")),
    DedupQueryTopic("live_d04_kvquant", ("KVQuant 10 million context KV cache quantization", "per-channel key quantization long context LLM")),
    DedupQueryTopic("live_d05_magicpig_lsh", ("MagicPIG LSH sampling efficient LLM generation", "locality sensitive hashing KV cache sparse attention")),
    DedupQueryTopic("live_d06_flashattention", ("FlashAttention fast memory-efficient exact attention IO-awareness", "FlashAttention-2 faster attention better parallelism")),
    DedupQueryTopic("live_d07_pagedattention", ("Efficient memory management large language model serving PagedAttention", "vLLM PagedAttention KV cache serving")),
    DedupQueryTopic("live_d08_speculative_dec", ("Fast inference from transformers via speculative decoding", "accelerating large language model decoding speculative sampling")),
    DedupQueryTopic("live_d09_medusa_heads", ("Medusa simple LLM inference acceleration multiple decoding heads", "tree attention draftless speculative decoding")),
    DedupQueryTopic("live_d10_lookahead_jacobi", ("Break the sequential dependency LLM inference lookahead decoding", "Jacobi decoding parallel token generation")),
    DedupQueryTopic("live_d11_lora_adapters", ("LoRA low-rank adaptation large language models", "QLoRA efficient finetuning quantized LLMs")),
    DedupQueryTopic("live_d12_dpo_alignment", ("Direct Preference Optimization language model secret reward model", "DPO preference alignment without RLHF")),
    DedupQueryTopic("live_d13_rag_attribution", ("Enabling large language models generate text with citations ALCE", "citation attribution evaluation retrieval augmented generation")),
    DedupQueryTopic("live_d14_self_rag", ("Self-RAG learning to retrieve generate critique self-reflection", "corrective retrieval augmented generation CRAG")),
    DedupQueryTopic("live_d15_graphrag", ("From local to global GraphRAG query-focused summarization", "knowledge graph retrieval augmented generation LLM")),
    DedupQueryTopic("live_d16_gnn_oversquashing", ("Understanding over-squashing bottleneck graph neural networks curvature", "Ollivier-Ricci curvature graph rewiring GNN")),
    DedupQueryTopic("live_d17_graph_gps", ("Recipe for a general powerful scalable graph transformer GraphGPS", "positional structural encodings graph transformers")),
    DedupQueryTopic("live_d18_louvain_leiden", ("From Louvain to Leiden guaranteeing well-connected communities", "fast unfolding communities large networks modularity")),
    DedupQueryTopic("live_d19_ppr_gnn", ("Predict then propagate graph neural networks personalized PageRank APPNP", "approximate personalized PageRank local graph clustering")),
    DedupQueryTopic("live_d20_learned_bloom", ("The case for learned index structures Bloom filters", "learned Count-Min Sketch frequency estimation data streams")),
    DedupQueryTopic("live_d21_simhash_minhash", ("One permutation hashing fast similaritz estimation MinHash", "b-bit minwise hashing large-scale learning")),
    DedupQueryTopic("live_d22_hnsw_ann", ("Efficient robust approximate nearest neighbor search Hierarchical Navigable Small World", "HNSW graph vector search high dimensional")),
    DedupQueryTopic("live_d23_scann_pq", ("Accelerating large-scale inference anisotropic vector quantization ScaNN", "product quantization nearest neighbor search")),
    DedupQueryTopic("live_d24_colbert_late", ("ColBERT efficient effective passage search contextualized late interaction", "ColBERTv2 lightweight late interaction retrieval")),
    DedupQueryTopic("live_d25_bge_dense", ("C-Pack packaged resources general Chinese embeddings BGE", "dense passage retrieval open domain question answering")),
    DedupQueryTopic("live_d26_mamba_ssm", ("Mamba linear-time sequence modeling selective state spaces", "structured state space sequence models S4")),
    DedupQueryTopic("live_d27_rope_context", ("RoFormer enhanced transformer Rotary Position Embedding", "YaRN efficient context window extension large language models")),
    DedupQueryTopic("live_d28_moe_routing", ("Mixtral of Experts sparse mixture of experts language model", "Switch Transformers scaling to trillion parameter models")),
    DedupQueryTopic("live_d29_deepseek_mla", ("DeepSeek-V2 strong economical efficient mixture-of-experts Multi-head Latent Attention", "Multi-head Latent Attention KV cache compression")),
    DedupQueryTopic("live_d30_swe_agent", ("SWE-bench can language models resolve real-world GitHub issues", "agent-computer interface autonomous software engineering")),
)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            if ri < rj:
                self.parent[rj] = ri
            else:
                self.parent[ri] = rj


def _classify_merge_reason(node_a: PaperNode, node_b: PaperNode) -> Tuple[bool, str, float, float, bool]:
    """
    Return `(merged, reason, jaccard_raw, jaccard_compact, guard_rejected)` mirroring the exact
    `search_cluster.is_verified_duplicate` order: explicit ID/alias or DOI identity is checked
    first; the version/part guard can only reject pairs WITHOUT explicit identity.
    `guard_rejected` is True only when the version/part guard is what rejected the pair.
    """
    j_raw = round(
        shingle_jaccard(
            char_k_shingles(normalize_title_raw(node_a.title), k=4),
            char_k_shingles(normalize_title_raw(node_b.title), k=4),
        ),
        4,
    )
    j_comp = round(
        shingle_jaccard(
            char_k_shingles(normalize_title_content_compact(node_a.title), k=4),
            char_k_shingles(normalize_title_content_compact(node_b.title), k=4),
        ),
        4,
    )

    identity = shares_explicit_identity(node_a, node_b)
    if identity == "id":
        return True, "matched_canonical_or_alias_id", j_raw, j_comp, False
    if identity == "doi":
        return True, "matched_exact_doi", j_raw, j_comp, False

    if has_conflicting_version_or_part(node_a.title, node_b.title):
        return False, "rejected_version_or_part_conflict", j_raw, j_comp, True

    verified = is_verified_duplicate(node_a, node_b, jaccard_threshold=0.80)
    if verified:
        return True, "matched_4shingle_and_author_year_gate", j_raw, j_comp, False
    if max(j_raw, j_comp) >= 0.80:
        return False, "rejected_author_or_year_mismatch", j_raw, j_comp, False
    return False, "rejected_below_4shingle_threshold", j_raw, j_comp, False


def _pairwise_cluster_metrics(
    roots: Sequence[int], gt_labels: Sequence[str]
) -> Tuple[int, int, int, int, int]:
    """
    Transitive-closure metrics for one pool given predicted roots and ground-truth labels.
    Returns `(pred_same_pairs, true_same_pairs, correct_same_pairs, eliminated_true_dups, over_merged_records)`:
    - eliminated_true_dups: sum over true entities e of (n_e - #predicted clusters holding e's records),
      i.e. redundant copies actually collapsed into a sibling of the same work (bounded by n_e - 1).
    - over_merged_records: sum over predicted clusters of (size - largest single-entity share),
      i.e. records absorbed into a different work.
    """
    n = len(roots)
    pred_same = true_same = correct_same = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_pred = roots[i] == roots[j]
            same_true = gt_labels[i] == gt_labels[j]
            pred_same += same_pred
            true_same += same_true
            correct_same += same_pred and same_true
    entity_to_roots: Dict[str, Set[int]] = defaultdict(set)
    entity_size: Dict[str, int] = defaultdict(int)
    cluster_entities: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for idx in range(n):
        entity_to_roots[gt_labels[idx]].add(roots[idx])
        entity_size[gt_labels[idx]] += 1
        cluster_entities[roots[idx]][gt_labels[idx]] += 1
    eliminated = sum(entity_size[e] - len(r) for e, r in entity_to_roots.items())
    over_merged = sum(sum(c.values()) - max(c.values()) for c in cluster_entities.values())
    return pred_same, true_same, correct_same, eliminated, over_merged


def build_30_stress_dedup_cases() -> List[Tuple[str, List[Tuple[PaperNode, str]]]]:
    """
    Construct 30 controlled multi-source retrieval pools with ground-truth work entity IDs.
    Includes cross-source duplicates (`oa:` + `arxiv:` + `s2:` with subtitle/article/case drift)
    AND hard near-duplicate traps (`v1` vs `v2`, `Part I` vs `Part II`, `Llama 2` vs `Llama 3`,
    `Alpha` vs `Beta`, distinct authors with identical short titles).
    """
    cases: List[Tuple[str, List[Tuple[PaperNode, str]]]] = []
    base_templates = [
        (
            "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models",
            "Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models",
            ["Zhenyu Zhang", "Ying Sheng"],
            2023,
            "10.48550/arXiv.2306.14048",
        ),
        (
            "MagicPIG: LSH Sampling for Efficient LLM Generation",
            "MagicPIG — LSH Sampling for Efficient Large Language Model Generation",
            [" Zhuoming Chen", "Ranajoy Sadhukhan"],
            2024,
            None,
        ),
        (
            "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache",
            "KIVI: Tuning-Free Asymmetric 2bit Quantization for the KV Cache",
            ["Zirui Liu", "Jiayi Yuan"],
            2024,
            None,
        ),
        (
            "StreamingLLM: Efficient Streaming Language Models with Attention Sinks",
            "Efficient Streaming Language Models with Attention Sinks (StreamingLLM)",
            ["Guangxuan Xiao", "Yuandong Tian"],
            2023,
            None,
        ),
        (
            "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
            "FlashAttention: Fast and Memory Efficient Exact Attention with IO Awareness",
            ["Tri Dao", "Daniel Y. Fu"],
            2022,
            None,
        ),
    ]

    for idx in range(30):
        t_full, t_alt, authors, yr, doi = base_templates[idx % len(base_templates)]
        topic_tag = f"stress_q{idx + 1:02d}"
        ent_main = f"{topic_tag}_work_main"

        oa_node = PaperNode(
            paper_id=f"oa:W900{idx:03d}1",
            title=f"{t_full} ({topic_tag.upper()})" if idx >= 5 else t_full,
            authors=list(authors),
            year=yr,
            cited_by_count=120 + idx,
            references=["oa:W_BASE_1"],
            aliases=[],
            doi=doi,
        )
        arxiv_dup = PaperNode(
            paper_id=f"arxiv:240{idx % 9 + 1}.10{idx:03d}",
            title=f"{t_alt} ({topic_tag.upper()})" if idx >= 5 else t_alt,
            authors=[authors[0]],
            year=yr,
            cited_by_count=15,
            references=["oa:W_BASE_2"],
            aliases=[f"oa:W900{idx:03d}1"] if idx % 3 == 0 else [],
            doi=doi if idx % 4 == 0 else None,
        )

        # Hard non-duplicate trap tailored per modulo class
        trap_mod = idx % 5
        if trap_mod == 0:
            # v1 vs v2 trap
            trap_a = PaperNode(
                paper_id=f"oa:W910{idx:03d}1",
                title=f"FlashKV v1: Fast Sparse Attention Kernel for Long Contexts {idx + 10}",
                authors=["Lin Chen", "Wei Wu"],
                year=2024,
            )
            trap_b = PaperNode(
                paper_id=f"oa:W910{idx:03d}2",
                title=f"FlashKV v2: Fast Sparse Attention Kernel for Long Contexts {idx + 10}",
                authors=["Lin Chen", "Wei Wu"],
                year=2025,
            )
        elif trap_mod == 1:
            # Roman numeral Part I vs Part II trap
            trap_a = PaperNode(
                paper_id=f"oa:W910{idx:03d}1",
                title="A Comprehensive Survey of KV Cache Compression: Part I",
                authors=["Hao Wang", "Jing Li"],
                year=2024,
            )
            trap_b = PaperNode(
                paper_id=f"oa:W910{idx:03d}2",
                title="A Comprehensive Survey of KV Cache Compression: Part II",
                authors=["Hao Wang", "Jing Li"],
                year=2024,
            )
        elif trap_mod == 2:
            # Model generation number trap (Llama 2 vs Llama 3)
            trap_a = PaperNode(
                paper_id=f"oa:W910{idx:03d}1",
                title="Benchmarking Sublinear Speculative Decoding on Llama 2 Models",
                authors=["Sarah Kim"],
                year=2023,
            )
            trap_b = PaperNode(
                paper_id=f"oa:W910{idx:03d}2",
                title="Benchmarking Sublinear Speculative Decoding on Llama 3 Models",
                authors=["Sarah Kim"],
                year=2024,
            )
        elif trap_mod == 3:
            # Ordinal edition trap (Alpha vs Beta)
            trap_a = PaperNode(
                paper_id=f"oa:W910{idx:03d}1",
                title="Polytope Key Routing Architecture Alpha Edition for Long Contexts",
                authors=["Alex Rivera"],
                year=2025,
            )
            trap_b = PaperNode(
                paper_id=f"oa:W910{idx:03d}2",
                title="Polytope Key Routing Architecture Beta Edition for Long Contexts",
                authors=["Alex Rivera"],
                year=2025,
            )
        else:
            # Identical normalized title but completely disjoint authors & distant years
            trap_a = PaperNode(
                paper_id=f"oa:W910{idx:03d}1",
                title="Adaptive Sketching for High Dimensional Data Streams",
                authors=[" Michael Mitzenmacher"],
                year=2018,
            )
            trap_b = PaperNode(
                paper_id=f"arxiv:2509.88{idx:03d}",
                title="Adaptive Sketching in High-Dimensional Data Streams",
                authors=["Elena Petrova", "Kenji Takahashi"],
                year=2025,
            )

        # Loose lexical neighbor (shares prefix tokens to collide in >=1 LSH band, but Jaccard < 0.65)
        neighbor_c = PaperNode(
            paper_id=f"oa:W920{idx:03d}3",
            title=f"{trap_a.title.split(':')[0]}: Hardware Memory Bandwidth Analysis",
            authors=["Priya Nair"],
            year=2024,
        )

        pool = [
            (oa_node, ent_main),
            (arxiv_dup, ent_main),
            (trap_a, f"{topic_tag}_trap_a"),
            (trap_b, f"{topic_tag}_trap_b"),
            (neighbor_c, f"{topic_tag}_neighbor_c"),
        ]
        cases.append((topic_tag, pool))
    return cases


def evaluate_stress_deduplication(output_dir: Path) -> Dict[str, Any]:
    """
    Evaluate 3 single-variable deduplication variants on 30 controlled multi-source cases
    with exact ground-truth entity labels and fixed denominators.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = build_30_stress_dedup_cases()

    variants = ("naive_lsh_union", "lsh_plus_4shingle_no_guard", "citelode_full_verified")
    variant_metrics: Dict[str, Any] = {}
    audit_rows: List[Dict[str, Any]] = []

    for variant in variants:
        total_raw_records = 0
        total_true_entities = 0
        total_true_dup_pairs = 0
        total_lsh_pairs = 0
        total_lsh_true_dup_pairs = 0
        total_lsh_nondup_pairs = 0
        merged_pairs = 0
        tp_pairs = 0
        fp_pairs = 0
        impure_entity_clusters = 0
        split_entity_clusters = 0
        post_merge_clusters = 0
        synthetic_id_violations = 0
        closure_pred_pairs = 0
        closure_correct_pairs = 0
        eliminated_true_dups = 0
        over_merged_records = 0

        for topic_id, labeled_pool in cases:
            nodes = [p for p, _ in labeled_pool]
            gt_labels = [lbl for _, lbl in labeled_pool]
            n = len(nodes)
            total_raw_records += n
            unique_gt = set(gt_labels)
            total_true_entities += len(unique_gt)

            true_pairs = {
                (i, j)
                for i in range(n)
                for j in range(i + 1, n)
                if gt_labels[i] == gt_labels[j]
            }
            total_true_dup_pairs += len(true_pairs)

            cand_pairs = sorted(generate_lsh_candidate_pairs(nodes))
            total_lsh_pairs += len(cand_pairs)
            uf = _UnionFind(n)

            for i, j in cand_pairs:
                is_same_gt = gt_labels[i] == gt_labels[j]
                if is_same_gt:
                    total_lsh_true_dup_pairs += 1
                else:
                    total_lsh_nondup_pairs += 1

                full_dec, reason, j_raw, j_comp, ver_conf = _classify_merge_reason(
                    nodes[i], nodes[j]
                )
                if variant == "naive_lsh_union":
                    do_merge = True
                elif variant == "lsh_plus_4shingle_no_guard":
                    do_merge = max(j_raw, j_comp) >= 0.80
                else:
                    do_merge = full_dec

                if do_merge:
                    merged_pairs += 1
                    uf.union(i, j)
                    if is_same_gt:
                        tp_pairs += 1
                    else:
                        fp_pairs += 1

                if variant == "citelode_full_verified":
                    canon_id, _ = choose_canonical_id(nodes[i].paper_id, nodes[j].paper_id)
                    merged_preview = merge_paper_nodes(nodes[i], nodes[j]) if do_merge else None
                    if merged_preview and merged_preview.paper_id not in (
                        nodes[i].paper_id,
                        nodes[j].paper_id,
                    ):
                        synthetic_id_violations += 1
                    audit_rows.append(
                        {
                            "mode": "stress_ground_truth",
                            "topic_id": topic_id,
                            "id_a": nodes[i].paper_id,
                            "title_a": nodes[i].title,
                            "authors_a": "; ".join(nodes[i].authors),
                            "year_a": nodes[i].year or "",
                            "id_b": nodes[j].paper_id,
                            "title_b": nodes[j].title,
                            "authors_b": "; ".join(nodes[j].authors),
                            "year_b": nodes[j].year or "",
                            "jaccard_4shingle_raw": j_raw,
                            "jaccard_4shingle_compact": j_comp,
                            "version_or_part_conflict": ver_conf,
                            "merge_decision": "merged" if do_merge else "kept_separate",
                            "merge_reason": reason,
                            "canonical_id_if_merged": canon_id if do_merge else "",
                            "ground_truth_same_work": "yes" if is_same_gt else "no",
                            "human_same_work": "",
                            "human_notes": "",
                        }
                    )

            clusters: Dict[int, List[int]] = defaultdict(list)
            for idx in range(n):
                clusters[uf.find(idx)].append(idx)
            post_merge_clusters += len(clusters)
            p_same, _t_same, c_same, elim, over = _pairwise_cluster_metrics(
                [uf.find(idx) for idx in range(n)], gt_labels
            )
            closure_pred_pairs += p_same
            closure_correct_pairs += c_same
            eliminated_true_dups += elim
            over_merged_records += over

            # Entity-level audit: separate impure clusters (false merge) from split entities (missed merge)
            gt_to_pred_roots: Dict[str, Set[int]] = defaultdict(set)
            for root, member_indices in clusters.items():
                member_gts = {gt_labels[m] for m in member_indices}
                if len(member_gts) > 1:
                    impure_entity_clusters += 1
                for m in member_indices:
                    gt_to_pred_roots[gt_labels[m]].add(root)
            for _gt, roots in gt_to_pred_roots.items():
                if len(roots) > 1:
                    split_entity_clusters += 1

        true_redundant = total_raw_records - total_true_entities
        closure_precision = closure_correct_pairs / max(1, closure_pred_pairs)
        closure_recall = closure_correct_pairs / max(1, total_true_dup_pairs)
        variant_metrics[variant] = {
            "num_topics": len(cases),
            "denominators": {
                "total_raw_records": total_raw_records,
                "total_true_entities": total_true_entities,
                "true_redundant_records": true_redundant,
                "total_true_duplicate_pairs": total_true_dup_pairs,
                "lsh_candidate_pairs": total_lsh_pairs,
                "lsh_nonduplicate_candidate_pairs": total_lsh_nondup_pairs,
                "merge_decisions": merged_pairs,
                "merged_pairs": merged_pairs,
                "predicted_same_work_pairs_after_closure": closure_pred_pairs,
                "post_merge_entity_clusters": post_merge_clusters,
            },
            "lsh_pair_recall": round(
                total_lsh_true_dup_pairs / max(1, total_true_dup_pairs), 4
            ),
            # Edge-level: fraction of individual merge decisions that joined two records of one work
            "merge_decision_precision": round(tp_pairs / max(1, merged_pairs), 4),
            # Pairwise over the transitive closure (what the user actually sees after union-find)
            "pair_merge_precision": round(closure_precision, 4),
            "pair_merge_recall": round(closure_recall, 4),
            "pair_merge_f1": round(
                2 * closure_precision * closure_recall / max(1e-12, closure_precision + closure_recall), 4
            ),
            "pair_false_merge_rate_over_merges": round(fp_pairs / max(1, merged_pairs), 4),
            "pair_false_merge_rate_over_lsh_nondups": round(
                fp_pairs / max(1, total_lsh_nondup_pairs), 4
            ),
            "impure_entity_cluster_count": impure_entity_clusters,
            "split_entity_cluster_count": split_entity_clusters,
            "entity_cluster_false_merge_rate": round(
                impure_entity_clusters / max(1, post_merge_clusters), 4
            ),
            # Bounded in [0, 1]: redundant copies collapsed into a sibling of the SAME work /
            # all redundant copies. Over-merging cannot inflate it; it is reported separately.
            "duplicate_elimination_rate": round(eliminated_true_dups / max(1, true_redundant), 4),
            "eliminated_true_duplicates": eliminated_true_dups,
            "over_merged_records": over_merged_records,
            "over_merged_record_rate": round(over_merged_records / max(1, total_raw_records), 4),
            "synthetic_id_violations": synthetic_id_violations,
        }

    _write_dedup_exports(output_dir, "stress", variant_metrics, audit_rows)
    return {
        "mode": "stress",
        "num_topics": len(cases),
        "variants": variant_metrics,
        "audit_pair_count": len(audit_rows),
        "output_dir": str(output_dir),
    }


def evaluate_live_30_deduplication(
    output_dir: Path,
    *,
    topics: Sequence[DedupQueryTopic] = LIVE_30_DEDUP_TOPICS,
    per_query_limit: int = 18,
    config_path: Optional[str | Path] = None,
    environ: Optional[Mapping[str, str]] = None,
    backend_override: Optional[CorpusBackend] = None,
) -> Dict[str, Any]:
    """
    Run 30 multi-query topics against `LiveBackend` (never mixed with synthetic stress numbers),
    logging every LSH candidate pair, exact 4-shingle Jaccard, anti-false-merge guard trigger,
    and canonical ID merge decision for human identity verification.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    env_map = os.environ if environ is None else environ
    settings = load_settings(
        config_path,
        environ=env_map,
        overrides={"backend.mode": "live" if backend_override is None else None},
    )
    backend, b_name = (
        (backend_override, "live_injected")
        if backend_override is not None
        else create_backend(settings=settings)
    )

    audit_rows: List[Dict[str, Any]] = []
    topic_records: List[Dict[str, Any]] = []
    failed_topics: List[Dict[str, Any]] = []

    total_raw_mentions = 0
    total_unique_pre_dedup = 0
    total_post_dedup_entities = 0
    total_lsh_pairs = 0
    total_merged_pairs = 0
    total_guard_rejections = 0

    try:
        for topic in topics:
            raw_pool: List[PaperNode] = []
            query_errors: List[str] = []
            for q in topic.queries:
                try:
                    page = backend.search_papers(q, limit=per_query_limit)
                    raw_pool.extend(page.items)
                except Exception as exc:
                    query_errors.append(f"{q!r}: {exc}")

            if not raw_pool:
                rec = {
                    "topic_id": topic.topic_id,
                    "completed": False,
                    "errors": query_errors,
                }
                topic_records.append(rec)
                failed_topics.append(rec)
                continue

            total_raw_mentions += len(raw_pool)
            # Keep distinct paper_id records (cross-query exact paper_id hits collapse first;
            # LSH + exact gate then tests cross-record / cross-alias / near-title duplicates)
            by_pid: Dict[str, PaperNode] = {}
            for node in raw_pool:
                if node.paper_id in by_pid:
                    by_pid[node.paper_id] = merge_paper_nodes(by_pid[node.paper_id], node)
                else:
                    by_pid[node.paper_id] = node
            distinct_nodes = list(by_pid.values())
            n = len(distinct_nodes)
            total_unique_pre_dedup += n

            cand_pairs = sorted(generate_lsh_candidate_pairs(distinct_nodes))
            total_lsh_pairs += len(cand_pairs)
            uf = _UnionFind(n)
            topic_merges = 0
            topic_guard_blocks = 0

            for i, j in cand_pairs:
                do_merge, reason, j_raw, j_comp, ver_conf = _classify_merge_reason(
                    distinct_nodes[i], distinct_nodes[j]
                )
                if ver_conf:
                    topic_guard_blocks += 1
                    total_guard_rejections += 1
                canon_id = ""
                if do_merge:
                    uf.union(i, j)
                    topic_merges += 1
                    total_merged_pairs += 1
                    canon_id, _ = choose_canonical_id(
                        distinct_nodes[i].paper_id, distinct_nodes[j].paper_id
                    )
                audit_rows.append(
                    {
                        "mode": "live_multi_query",
                        "topic_id": topic.topic_id,
                        "id_a": distinct_nodes[i].paper_id,
                        "title_a": distinct_nodes[i].title,
                        "authors_a": "; ".join(distinct_nodes[i].authors[:4]),
                        "year_a": distinct_nodes[i].year or "",
                        "id_b": distinct_nodes[j].paper_id,
                        "title_b": distinct_nodes[j].title,
                        "authors_b": "; ".join(distinct_nodes[j].authors[:4]),
                        "year_b": distinct_nodes[j].year or "",
                        "jaccard_4shingle_raw": j_raw,
                        "jaccard_4shingle_compact": j_comp,
                        "version_or_part_conflict": ver_conf,
                        "merge_decision": "merged" if do_merge else "kept_separate",
                        "merge_reason": reason,
                        "canonical_id_if_merged": canon_id,
                        "ground_truth_same_work": "unlabeled_live",
                        "human_same_work": "",
                        "human_notes": "",
                    }
                )

            clusters = {uf.find(idx) for idx in range(n)}
            total_post_dedup_entities += len(clusters)
            topic_records.append(
                {
                    "topic_id": topic.topic_id,
                    "completed": True,
                    "partial_query_errors": query_errors,
                    "raw_mentions": len(raw_pool),
                    "distinct_records_pre_lsh": n,
                    "lsh_candidate_pairs": len(cand_pairs),
                    "verified_merges": topic_merges,
                    "version_guard_rejections": topic_guard_blocks,
                    "post_dedup_entities": len(clusters),
                }
            )
    finally:
        if backend_override is None and callable(getattr(backend, "close", None)):
            backend.close()  # type: ignore[attr-defined]

    live_summary = {
        "citelode_full_verified_live": {
            "backend": b_name,
            "num_topics_requested": len(topics),
            "num_topics_completed": sum(1 for r in topic_records if r.get("completed")),
            "num_topics_failed": len(failed_topics),
            "denominators": {
                "raw_multi_query_mentions": total_raw_mentions,
                "distinct_records_pre_lsh": total_unique_pre_dedup,
                "lsh_candidate_pairs_inspected": total_lsh_pairs,
                "verified_merged_pairs": total_merged_pairs,
                "version_or_part_guard_rejections": total_guard_rejections,
                "post_dedup_entities": total_post_dedup_entities,
            },
            "cross_query_and_lsh_reduction_ratio": round(
                (total_raw_mentions - total_post_dedup_entities) / max(1, total_raw_mentions),
                4,
            ),
        }
    }
    _write_dedup_exports(
        output_dir,
        "live",
        live_summary,
        audit_rows,
        extra_manifest={"topics": topic_records, "failed_topics": failed_topics},
    )
    return {
        "mode": "live",
        "summary": live_summary["citelode_full_verified_live"],
        "audit_pair_count": len(audit_rows),
        "failed_topics": failed_topics,
        "output_dir": str(output_dir),
    }


DEDUP_AUDIT_FIELDS: Tuple[str, ...] = (
    "mode",
    "topic_id",
    "id_a",
    "title_a",
    "authors_a",
    "year_a",
    "id_b",
    "title_b",
    "authors_b",
    "year_b",
    "jaccard_4shingle_raw",
    "jaccard_4shingle_compact",
    "version_or_part_conflict",
    "merge_decision",
    "merge_reason",
    "canonical_id_if_merged",
    "ground_truth_same_work",
    "human_same_work",
    "human_notes",
)


def _write_dedup_exports(
    output_dir: Path,
    tag: str,
    variant_metrics: Mapping[str, Any],
    audit_rows: Sequence[Mapping[str, Any]],
    *,
    extra_manifest: Optional[Mapping[str, Any]] = None,
) -> None:
    manifest_path = output_dir / f"dedup_{tag}_manifest.json"
    jsonl_path = output_dir / f"dedup_{tag}_candidate_pairs_audit.jsonl"
    csv_path = output_dir / f"dedup_{tag}_candidate_pairs_audit.csv"
    md_path = output_dir / f"dedup_{tag}_summary.md"

    payload = {"mode": tag, "variants": dict(variant_metrics), **(dict(extra_manifest or {}))}
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for row in audit_rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(DEDUP_AUDIT_FIELDS), extrasaction="ignore")
        writer.writeheader()
        for row in audit_rows:
            writer.writerow(row)

    lines = [f"# CiteLode Deduplication Evaluation (`mode={tag}`)", ""]
    if tag == "stress":
        lines.extend(
            [
                "| Variant | LSH Pair Recall | Merge Decision Precision | Pairwise Precision | Pairwise Recall | "
                "False Merge Rate (per decision) | Impure Entity Clusters | Dup Elimination | Over-merged Records | Synthetic IDs |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for vname, m in variant_metrics.items():
            lines.append(
                f"| `{vname}` | {m['lsh_pair_recall'] * 100:.1f}% | "
                f"{m['merge_decision_precision'] * 100:.1f}% | "
                f"{m['pair_merge_precision'] * 100:.1f}% | "
                f"{m['pair_merge_recall'] * 100:.1f}% | "
                f"{m['pair_false_merge_rate_over_merges'] * 100:.1f}% | "
                f"{m['entity_cluster_false_merge_rate'] * 100:.1f}% | "
                f"{m['duplicate_elimination_rate'] * 100:.1f}% | "
                f"{m['over_merged_records']} | "
                f"{m['synthetic_id_violations']} |"
            )
        lines.extend(
            [
                "",
                "- Pairwise precision/recall are computed on the transitive closure of merges "
                "(record pairs placed in the same entity vs. ground-truth same-work pairs).",
                "- Dup Elimination = redundant copies collapsed into a sibling of the same work / "
                "all redundant copies (bounded in [0, 1]); over-merging is reported separately.",
            ]
        )
    else:
        m = next(iter(variant_metrics.values()))
        d = m["denominators"]
        lines.extend(
            [
                f"- **Topics Completed**: `{m['num_topics_completed']} / {m['num_topics_requested']}` "
                f"(failed: `{m['num_topics_failed']}`)",
                f"- **Raw Multi-Query Mentions**: `{d['raw_multi_query_mentions']}` -> "
                f"**Distinct Pre-LSH Records**: `{d['distinct_records_pre_lsh']}` -> "
                f"**Post-Dedup Entities**: `{d['post_dedup_entities']}`",
                f"- **LSH Candidate Pairs Inspected**: `{d['lsh_candidate_pairs_inspected']}` "
                f"(Verified Merges: `{d['verified_merged_pairs']}`, "
                f"Version/Part Guard Rejections: `{d['version_or_part_guard_rejections']}`)",
                "- **Note**: Live candidate pairs are exported to "
                f"`{csv_path.name}` for independent two-person identity verification.",
            ]
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="CiteLode Multi-Source Deduplication Evaluation & Audit Exporter."
    )
    parser.add_argument(
        "--mode",
        choices=("stress", "live", "both"),
        default="stress",
        help="Evaluation mode: stress (30-case ground-truth ablation) | live (30-topic LiveBackend) | both.",
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--per-query-limit", type=int, default=15)
    parser.add_argument("--max-topics", type=int, default=30)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/dedup_eval"),
    )
    args = parser.parse_args(argv)

    out: Dict[str, Any] = {}
    try:
        if args.mode in ("stress", "both"):
            out["stress"] = evaluate_stress_deduplication(args.output_dir)
        if args.mode in ("live", "both"):
            sliced_topics = LIVE_30_DEDUP_TOPICS[: max(1, args.max_topics)]
            out["live"] = evaluate_live_30_deduplication(
                args.output_dir,
                topics=sliced_topics,
                per_query_limit=args.per_query_limit,
                config_path=args.config,
            )
    except ConfigError as exc:
        parser.error(str(exc))

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
