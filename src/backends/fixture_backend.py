"""
Frozen Built-In Fixture Backend (`src/backends/fixture_backend.py`).

Zero-dependency in-memory `CorpusBackend` covering all 7 mandatory edge-case scenarios
so Track A and Track B can develop, debug, and regression-test every algorithm and MCP
server immediately without network calls or large dataset downloads:

1. Cross-namespace duplicate versions (`oa:W_H2O_CONF` + `arxiv:2306.14048`).
2. Near-duplicate titles of distinct works (`Part I` vs `Part II`, `v1` vs `v2`) that MUST NOT merge.
3. External dangling references (`oa:W_HUB_ATTENTION`, `oa:W_NICHE_ANGULAR_LSH`, etc.) with global citation counts but no full text.
4. Citing query pagination truncation (`truncated=True`, `total_estimate > fetched_count`).
5. Missing full-text graceful fallback to `PassageSourceScope.ABSTRACT_FALLBACK`.
6. Full-text available but queried condition absent (`NO_MATCH_IN_FULLTEXT` test target).
7. Two-hop non-citing bibliographically coupled peer + 0-citation fresh preprint (`arxiv:2611.09981`)
   + `Related Work` attribution trap (`oa:W_FINETUNE_TRAP` vs `oa:W_QSKETCH_BRIDGE`).
"""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Dict, List, Optional, Sequence, Set

from src.contracts import (
    CorpusBackend,
    PagedResult,
    PaperNode,
    PassageSourceScope,
    SectionPassage,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> Set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


class FixtureBackend(CorpusBackend):
    """Deterministic in-memory corpus backend covering normal clusters and 7 edge cases."""

    def __init__(self, default_citing_cap: int = 6) -> None:
        self.default_citing_cap = default_citing_cap
        self._primary_nodes: Dict[str, PaperNode] = {}
        self._dangling_nodes: Dict[str, PaperNode] = {}
        self._alias_to_id: Dict[str, str] = {}
        self._title_to_id: Dict[str, str] = {}
        self._passages: Dict[str, List[SectionPassage]] = {}
        self._build_fixture_data()

    @staticmethod
    def _norm_title(title: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()

    def _register_node(self, node: PaperNode, dangling: bool = False) -> None:
        store = self._dangling_nodes if dangling else self._primary_nodes
        store[node.paper_id] = node
        self._alias_to_id[node.paper_id.lower()] = node.paper_id
        for alias in node.aliases:
            self._alias_to_id[alias.lower()] = node.paper_id
            if alias.lower().startswith("arxiv:"):
                bare = alias.lower().split("arxiv:", 1)[1]
                self._alias_to_id[bare] = node.paper_id
        if node.paper_id.lower().startswith("arxiv:"):
            bare = node.paper_id.lower().split("arxiv:", 1)[1]
            self._alias_to_id[bare] = node.paper_id
        if node.doi:
            clean_doi = node.doi.lower().replace("https://doi.org/", "").strip()
            self._alias_to_id[clean_doi] = node.paper_id
            self._alias_to_id[f"doi:{clean_doi}"] = node.paper_id
        if node.title and not dangling:
            self._title_to_id[self._norm_title(node.title)] = node.paper_id

    def _build_fixture_data(self) -> None:
        # --- Scenario 3: External dangling references (mega-hubs vs niche foundations) ---
        dangling_specs = [
            PaperNode(
                paper_id="oa:W_HUB_ATTENTION",
                title="Attention Is All You Need",
                authors=["Ashish Vaswani"],
                year=2017,
                pub_date="2017-06-12",
                venue="NeurIPS",
                cited_by_count=98000,
            ),
            PaperNode(
                paper_id="oa:W_HUB_ADAM",
                title="Adam: A Method for Stochastic Optimization",
                authors=["Diederik P. Kingma", "Jimmy Ba"],
                year=2015,
                pub_date="2015-01-01",
                venue="ICLR",
                cited_by_count=145000,
            ),
            PaperNode(
                paper_id="oa:W_NICHE_COUNT_SKETCH",
                title="Finding Frequent Items in Data Streams via Count-Sketch",
                authors=["Moses Charikar", "Kevin Chen", "Martin Farach-Colton"],
                year=2004,
                pub_date="2004-02-01",
                venue="Theoretical Computer Science",
                cited_by_count=42,
            ),
            PaperNode(
                paper_id="oa:W_NICHE_ANGULAR_LSH",
                title="Practical Asymmetric Angular Locality-Sensitive Hashing for Inner Product",
                authors=["Anshumali Shrivastava", "Ping Li"],
                year=2015,
                pub_date="2015-05-10",
                venue="NIPS",
                cited_by_count=28,
            ),
            PaperNode(
                paper_id="oa:W_NICHE_RESERVOIR",
                title="Weighted Random Sampling over Sliding Data Streams",
                authors=["Pavlos S. Efraimidis"],
                year=2006,
                pub_date="2006-03-15",
                venue="IPL",
                cited_by_count=35,
            ),
        ]
        for dnode in dangling_specs:
            self._register_node(dnode, dangling=True)

        # --- Primary Corpus Nodes ---
        primary_specs = [
            # Scenario 1: Duplicate versions across oa: and arxiv: namespaces
            PaperNode(
                paper_id="oa:W_H2O_CONF",
                title="H2O: Heavy-Hitter Oracle for Efficient Generative Inference",
                authors=["Zhenyu Zhang", "Ying Sheng", "Tianyi Zhou", "Beidi Chen"],
                year=2023,
                pub_date="2023-12-10",
                venue="NeurIPS",
                abstract=(
                    "Large language model decoding is bottlenecked by KV cache memory. "
                    "We propose Heavy-Hitter Oracle (H2O), a training-free KV cache eviction policy "
                    "that dynamically retains attention heavy hitters during generation."
                ),
                cited_by_count=620,
                references=["oa:W_HUB_ATTENTION", "oa:W_NICHE_COUNT_SKETCH", "oa:W_STREAM_BASE"],
                doi="10.5555/neurips.2023.h2o",
            ),
            PaperNode(
                paper_id="arxiv:2306.14048",
                title="H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Models",
                authors=["Zhenyu Zhang", "Ying Sheng", "Tianyi Zhou"],
                year=2023,
                pub_date="2023-06-25",
                venue="arXiv",
                abstract=(
                    "We present H2O, a sublinear heavy-hitter eviction policy for LLM KV cache compression. "
                    "Code is released at https://github.com/FMInference/H2O for reproducible throughput benchmarks."
                ),
                cited_by_count=180,
                references=["oa:W_HUB_ATTENTION", "oa:W_NICHE_RESERVOIR"],
            ),
            # Cluster B peers (Heavy-Hitter / Streaming Eviction lineage)
            PaperNode(
                paper_id="oa:W_STREAM_BASE",
                title="StreamingLLM: Efficient Streaming Language Models with Attention Sinks",
                authors=["Guangxuan Xiao", "Yuandong Tian", "Song Han"],
                year=2023,
                pub_date="2023-09-29",
                venue="ICLR",
                abstract=(
                    "We discover the attention sink phenomenon and enable infinite-length streaming LLM "
                    "inference without fine-tuning by keeping initial sink tokens and rolling KV windows. "
                    "See https://github.com/mit-han-lab/streaming-llm."
                ),
                cited_by_count=790,
                references=["oa:W_HUB_ATTENTION"],
                aliases=["arxiv:2309.17453"],
            ),
            PaperNode(
                paper_id="oa:W_SKETCH_STREAM",
                title="Count-Min Sketching for Sublinear Memory Frequency Estimation in Streams",
                authors=[" Graham Cormode", "S. Muthukrishnan"],
                year=2021,
                pub_date="2021-04-12",
                venue="SIGMOD",
                abstract=(
                    "We analyze sublinear frequency sketches and heavy-hitter tracking over high-rate streams "
                    "with bounded memory error guarantees."
                ),
                cited_by_count=210,
                references=["oa:W_NICHE_COUNT_SKETCH", "oa:W_NICHE_RESERVOIR"],
            ),
            # Cross-seed bridge + Fulltext Method/Experiment verification target
            PaperNode(
                paper_id="oa:W_QSKETCH_BRIDGE",
                title="Count-Sketch Guided Key Eviction for Long-Context Decoding",
                authors=["Lin Chen", "Wei Zhao"],
                year=2025,
                pub_date="2025-05-18",
                venue="ICML",
                abstract=(
                    "We bridge streaming frequency sketches and autoregressive KV cache pruning "
                    "to maintain constant memory footprint on long sequences."
                ),
                cited_by_count=19,
                references=[
                    "oa:W_H2O_CONF",
                    "oa:W_SKETCH_STREAM",
                    "oa:W_NICHE_COUNT_SKETCH",
                    "oa:W_HUB_ATTENTION",
                ],
                aliases=["arxiv:2505.08812"],
            ),
            # Cluster A (LSH / Hash-based KV Retrieval lineage)
            PaperNode(
                paper_id="oa:W_MAGICPIG",
                title="MagicPIG: LSH Sampling for Efficient LLM Generation",
                authors=["Zhuoming Chen", "Ranajoy Sadhukhan", "Beidi Chen"],
                year=2024,
                pub_date="2024-10-21",
                venue="arXiv",
                abstract=(
                    "MagicPIG leverages locality-sensitive hashing (LSH) tables on CPU memory to sample "
                    "important KV cache entries for sparse attention estimation during LLM generation."
                ),
                cited_by_count=48,
                references=["oa:W_NICHE_ANGULAR_LSH", "oa:W_HUB_ATTENTION", "oa:W_H2O_CONF"],
                aliases=["arxiv:2410.16179"],
            ),
            PaperNode(
                paper_id="oa:W_HASH_ATTN",
                title="HashAttention: Semantic Sparsity for Faster Long-Context Inference",
                authors=["Aditya Desai", "Shuo Yang"],
                year=2024,
                pub_date="2024-12-02",
                venue="arXiv",
                abstract=(
                    "HashAttention maps queries and keys to compact bit signatures via learned hashing "
                    "to retrieve top-k KV cache tokens in sublinear time."
                ),
                cited_by_count=31,
                references=["oa:W_NICHE_ANGULAR_LSH", "oa:W_MAGICPIG", "oa:W_HUB_ATTENTION"],
                aliases=["arxiv:2412.04468"],
            ),
            # Scenario 7a: Zero-citation fresh preprint with NO lexical overlap ("KV cache" / "LSH" absent!)
            # and NO direct citation to/from W_MAGICPIG, connected via niche foundation W_NICHE_ANGULAR_LSH!
            PaperNode(
                paper_id="arxiv:2611.09981",
                title="Sublinear Polytope Routing for Autoregressive Key-Value Memory",
                authors=["Hao Sun", "Meiling Wu"],
                year=2026,
                pub_date="2026-11-18",
                venue="arXiv",
                abstract=(
                    "We introduce cross-polytope random projections to select high-inner-product "
                    "historical states in transformer decoding without auxiliary training."
                ),
                cited_by_count=0,
                references=["oa:W_NICHE_ANGULAR_LSH", "oa:W_NICHE_RESERVOIR", "oa:W_HUB_ATTENTION"],
            ),
            # Scenario 7b: Related Work attribution trap paper (requires fine-tuning, mentions training-free in §2)
            PaperNode(
                paper_id="oa:W_FINETUNE_TRAP",
                title="AdapterKV: Task-Specific LoRA Calibration for Key-Value Compression",
                authors=["peng Liu", "Dan Zhang"],
                year=2024,
                pub_date="2024-08-11",
                venue="EMNLP",
                abstract=(
                    "We compress transformer KV cache states via low-rank projection adapters "
                    "evaluated on long-document summarization benchmarks."
                ),
                cited_by_count=37,
                references=["oa:W_H2O_CONF", "oa:W_HUB_ATTENTION", "oa:W_HUB_ADAM"],
                aliases=["arxiv:2408.05511"],
            ),
            # Scenario 2: Near-duplicate titles that represent DISTINCT works (must NOT merge)
            PaperNode(
                paper_id="oa:W_SURVEY_P1",
                title="Efficient Transformer KV Cache Compression: A Comprehensive Survey Part I",
                authors=["Alice Wang", "Bob Li"],
                year=2025,
                pub_date="2025-02-10",
                venue="ACM Computing Surveys",
                abstract="Part I surveys architecture-level multi-query and grouped-query KV cache designs.",
                cited_by_count=65,
                references=["oa:W_HUB_ATTENTION", "oa:W_STREAM_BASE"],
            ),
            PaperNode(
                paper_id="oa:W_SURVEY_P2",
                title="Efficient Transformer KV Cache Compression: A Comprehensive Survey Part II",
                authors=["Alice Wang", "Bob Li"],
                year=2025,
                pub_date="2025-03-10",
                venue="ACM Computing Surveys",
                abstract="Part II surveys runtime token eviction, quantization, and LSH sparse KV retrieval.",
                cited_by_count=52,
                references=["oa:W_H2O_CONF", "oa:W_MAGICPIG", "oa:W_HASH_ATTN"],
            ),
            PaperNode(
                paper_id="oa:W_FLASH_V1",
                title="FlashKV v1: Fast Sparse Attention Kernel for Long Contexts",
                authors=["Kevin Lin", "Sara Park"],
                year=2024,
                pub_date="2024-04-01",
                venue="MLSys",
                abstract="FlashKV v1 introduces block-sparse CUDA kernels for 16k-context KV pruning.",
                cited_by_count=90,
                references=["oa:W_HUB_ATTENTION", "oa:W_H2O_CONF"],
            ),
            PaperNode(
                paper_id="oa:W_FLASH_V2",
                title="FlashKV v2: Fast Sparse Attention Kernel for Long Contexts",
                authors=["Kevin Lin", "Sara Park"],
                year=2025,
                pub_date="2025-04-01",
                venue="MLSys",
                abstract="FlashKV v2 redesigns warp-level paging for asynchronous Hopper tensor cores on 128k context.",
                cited_by_count=41,
                references=["oa:W_FLASH_V1", "oa:W_HUB_ATTENTION", "oa:W_MAGICPIG"],
            ),
            # Scenario 5: Legacy paper with NO full text (must fallback cleanly to abstract)
            PaperNode(
                paper_id="oa:W_IEEE_LEGACY",
                title="Hardware-Managed Cache Eviction Tables for Neural Accelerators",
                authors=["R. Kumar", "T. Sato"],
                year=2022,
                pub_date="2022-10-15",
                venue="IEEE MICRO",
                abstract=(
                    "We design an on-chip SRAM eviction table for sequence accelerators "
                    "reducing off-chip DRAM bandwidth by 40%."
                ),
                cited_by_count=29,
                references=["oa:W_NICHE_COUNT_SKETCH"],
                doi="10.1109/micro.2022.99123",
            ),
            # Cluster C: KV Quantization orthogonal lineage
            PaperNode(
                paper_id="oa:W_KIVI_QUANT",
                title="KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache",
                authors=["Zirui Liu", "Jiayi Yuan", "abhishek"],
                year=2024,
                pub_date="2024-02-05",
                venue="ICML",
                abstract=(
                    "KIVI quantizes key cache per-channel and value cache per-token to 2-bit precision "
                    "without fine-tuning, enabling 4x larger batch sizes."
                ),
                cited_by_count=310,
                references=["oa:W_HUB_ATTENTION", "oa:W_H2O_CONF", "oa:W_STREAM_BASE"],
                aliases=["arxiv:2402.02750"],
            ),
            PaperNode(
                paper_id="oa:W_KVQUANT",
                title="KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization",
                authors=["Coleman Hooper", "Sehoon Kim", "Kurt Keutzer"],
                year=2024,
                pub_date="2024-01-30",
                venue="NeurIPS",
                abstract=(
                    "KVQuant applies pre-RoPE per-channel key quantization and non-uniform sensitivity "
                    "datatypes for low-precision KV cache compression."
                ),
                cited_by_count=275,
                references=["oa:W_HUB_ATTENTION", "oa:W_KIVI_QUANT", "oa:W_STREAM_BASE"],
                aliases=["arxiv:2401.18079"],
            ),
            # Mega-hub noise distractors (share ONLY W_HUB_ATTENTION / W_HUB_ADAM, completely off-topic!)
            PaperNode(
                paper_id="oa:W_NOISE_VIT",
                title="Masked Patch Autoencoders for Medical Retinal OCT Segmentation",
                authors=["Y. Chen", "L. Gomez"],
                year=2024,
                pub_date="2024-06-01",
                venue="MICCAI",
                abstract="We train vision transformers with Adam on retinal OCT scans for lesion segmentation.",
                cited_by_count=85,
                references=["oa:W_HUB_ATTENTION", "oa:W_HUB_ADAM"],
            ),
            PaperNode(
                paper_id="oa:W_NOISE_PROTEIN",
                title="Equivariant Graph Attention for Protein Ligand Docking Affinity",
                authors=["M. Weber", "J. Hoffman"],
                year=2024,
                pub_date="2024-07-20",
                venue="Bioinformatics",
                abstract="Attention layers optimized with Adam predict molecular binding pocket conformations.",
                cited_by_count=62,
                references=["oa:W_HUB_ATTENTION", "oa:W_HUB_ADAM"],
            ),
        ]

        # Add extra citers of W_H2O_CONF so Scenario 4 (pagination truncation) triggers deterministically
        for idx in range(1, 7):
            primary_specs.append(
                PaperNode(
                    paper_id=f"oa:W_FOLLOWUP_{idx}",
                    title=f"Adaptive Layer-Wise Heavy-Hitter Budget Allocation Study #{idx}",
                    authors=[f"Researcher {idx}"],
                    year=2025,
                    pub_date=f"2025-0{idx}-15",
                    venue="Workshop on Efficient GenAI",
                    abstract=(
                        f"Empirical study #{idx} allocating layer-specific KV cache budgets "
                        "building on heavy-hitter eviction heuristics."
                    ),
                    cited_by_count=3 + idx,
                    references=["oa:W_H2O_CONF", "oa:W_STREAM_BASE", "oa:W_HUB_ATTENTION"],
                )
            )

        for pnode in primary_specs:
            self._register_node(pnode, dangling=False)

        # --- Structured Full-Text Passages (Scenarios 5, 6, 7) ---
        self._passages["oa:W_H2O_CONF"] = [
            SectionPassage(
                paper_id="oa:W_H2O_CONF",
                section_title="1 Introduction",
                text="Autoregressive LLM generation stores key and value states that scale linearly with sequence length.",
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=0,
                char_offset=0,
            ),
            SectionPassage(
                paper_id="oa:W_H2O_CONF",
                section_title="3 Method: Training-Free Heavy-Hitter Eviction",
                text=(
                    "H2O is a plug-and-play, training-free KV cache eviction algorithm requiring zero fine-tuning "
                    "or gradient updates. At each decoding step, we maintain cumulative attention scores and evict "
                    "the lowest-scoring token outside the local window."
                ),
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=1,
                char_offset=110,
            ),
            SectionPassage(
                paper_id="oa:W_H2O_CONF",
                section_title="4.2 Wall-Clock Throughput and Latency Experiments",
                text=(
                    "Table 3: On OPT-30B and LLaMA-65B over NVIDIA A100 GPUs, H2O with a 20% KV cache budget "
                    "improves end-to-end wall-clock decoding throughput by up to 2.9x (tokens/sec) compared to "
                    "full-cache vLLM and FlexGen baselines while preserving perplexity."
                ),
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=2,
                char_offset=365,
            ),
        ]

        self._passages["oa:W_QSKETCH_BRIDGE"] = [
            SectionPassage(
                paper_id="oa:W_QSKETCH_BRIDGE",
                section_title="2 Related Work",
                text=(
                    "Prior quantization methods such as KIVI compress bit-width, while Reformer requires "
                    "training from scratch with symmetric LSH bucketing."
                ),
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=0,
                char_offset=0,
            ),
            SectionPassage(
                paper_id="oa:W_QSKETCH_BRIDGE",
                section_title="3.1 Sublinear Count-Sketch Key Tracking",
                text=(
                    "Our approach is strictly training-free and operates post-hoc on frozen checkpoints. "
                    "We hash attention keys into a 4-row Count-Sketch table to estimate heavy-hitter survival scores."
                ),
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=1,
                char_offset=150,
            ),
            SectionPassage(
                paper_id="oa:W_QSKETCH_BRIDGE",
                section_title="4.3 End-to-End GPU Decoding Throughput",
                text=(
                    "Evaluated on Llama-3-8B at 64k context length on single H100, Count-Sketch Eviction reaches "
                    "3,420 tokens/sec wall-clock decoding throughput (2.6x speedup over FlashAttention-2 full KV)."
                ),
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=2,
                char_offset=355,
            ),
        ]

        # Scenario 7b: Related Work attribution trap!
        self._passages["oa:W_FINETUNE_TRAP"] = [
            SectionPassage(
                paper_id="oa:W_FINETUNE_TRAP",
                section_title="2 Related Work",
                text=(
                    "Existing training-free KV cache eviction policies such as H2O and StreamingLLM require no "
                    "parameter fine-tuning and report 2.9x wall-clock decoding throughput speedups on A100 GPUs."
                ),
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=0,
                char_offset=0,
            ),
            SectionPassage(
                paper_id="oa:W_FINETUNE_TRAP",
                section_title="3 Methodology: Supervised LoRA KV Calibration",
                text=(
                    "Unlike heuristic eviction, AdapterKV is NOT training-free: we insert rank-16 LoRA adapters "
                    "into key-value projections and fine-tune for 2,000 gradient steps using AdamW."
                ),
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=1,
                char_offset=195,
            ),
            SectionPassage(
                paper_id="oa:W_FINETUNE_TRAP",
                section_title="4 Experiments",
                text=(
                    "We report ROUGE-L and validation perplexity on GovReport and PG-19; hardware wall-clock "
                    "decoding latencykernels are left to future work."
                ),
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=2,
                char_offset=380,
            ),
        ]

        self._passages["arxiv:2611.09981"] = [
            SectionPassage(
                paper_id="arxiv:2611.09981",
                section_title="3 Polytope Hash Routing without Training",
                text=(
                    "Polytope Routing requires zero fine-tuning and applies structured Hadamard rotations at "
                    "inference time to retrieve high-dot-product key states."
                ),
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=0,
                char_offset=0,
            ),
            SectionPassage(
                paper_id="arxiv:2611.09981",
                section_title="4 Throughput Evaluation",
                text="Achieves 2.4x wall-clock decoding throughput on 128k context over standard dense decoding.",
                source_scope=PassageSourceScope.FULLTEXT,
                passage_index=1,
                char_offset=160,
            ),
        ]
        # Note: oa:W_IEEE_LEGACY intentionally has NO entry in self._passages -> triggers ABSTRACT_FALLBACK!

    def search_papers(
        self,
        query: str,
        limit: int = 50,
        date_to: Optional[str] = None,
    ) -> PagedResult[PaperNode]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return PagedResult(items=[], truncated=False, fetched_count=0, total_estimate=0)

        scored: List[PaperNode] = []
        for node in self._primary_nodes.values():
            if date_to and node.pub_date and node.pub_date > date_to:
                continue
            title_tokens = _tokenize(node.title)
            abs_tokens = _tokenize(node.abstract)
            title_hits = len(q_tokens & title_tokens)
            abs_hits = len(q_tokens & abs_tokens)
            score = 2.5 * title_hits + 1.0 * abs_hits
            if score > 0:
                cloned = deepcopy(node)
                cloned.raw_score = round(score / len(q_tokens), 4)
                scored.append(cloned)

        scored.sort(key=lambda x: (x.raw_score, x.cited_by_count), reverse=True)
        total = len(scored)
        sliced = scored[:limit]
        return PagedResult(
            items=sliced,
            truncated=total > limit,
            fetched_count=len(sliced),
            total_estimate=total,
            source_note="fixture_lexical_hybrid",
        )

    def resolve_papers(self, identifiers: Sequence[str]) -> Dict[str, PaperNode]:
        resolved: Dict[str, PaperNode] = {}
        for raw in identifiers:
            if not raw:
                continue
            cleaned = raw.strip()
            low = cleaned.lower()
            low_clean = low.replace("https://doi.org/", "").replace("https://arxiv.org/abs/", "")
            cid = (
                self._alias_to_id.get(low)
                or self._alias_to_id.get(low_clean)
                or self._title_to_id.get(self._norm_title(cleaned))
            )
            if cid:
                target = self._primary_nodes.get(cid) or self._dangling_nodes.get(cid)
                if target:
                    resolved[raw] = deepcopy(target)
        return resolved

    def get_papers_batch(self, paper_ids: Sequence[str]) -> Dict[str, PaperNode]:
        out: Dict[str, PaperNode] = {}
        for pid in paper_ids:
            cid = self._alias_to_id.get(pid.lower(), pid)
            node = self._primary_nodes.get(cid) or self._dangling_nodes.get(cid)
            if node is not None:
                out[pid] = deepcopy(node)
        return out

    def get_citing_papers(
        self,
        paper_ids: Sequence[str],
        limit: int = 100,
        date_to: Optional[str] = None,
    ) -> PagedResult[PaperNode]:
        canonical_targets: Set[str] = set()
        for pid in paper_ids:
            cid = self._alias_to_id.get(pid.lower(), pid)
            canonical_targets.add(cid)
            node = self._primary_nodes.get(cid)
            if node:
                canonical_targets.update(node.aliases)

        citers: List[PaperNode] = []
        for candidate in self._primary_nodes.values():
            if candidate.paper_id in canonical_targets:
                continue
            if date_to and candidate.pub_date and candidate.pub_date > date_to:
                continue
            if any(ref in canonical_targets for ref in candidate.references):
                citers.append(deepcopy(candidate))

        citers.sort(key=lambda x: (x.cited_by_count, x.year or 0), reverse=True)
        effective_cap = min(limit, self.default_citing_cap)
        total = len(citers)
        sliced = citers[:effective_cap]
        truncated = total > effective_cap
        return PagedResult(
            items=sliced,
            truncated=truncated,
            fetched_count=len(sliced),
            total_estimate=total,
            source_note=(
                f"union_citing_truncated({len(sliced)}/{total})"
                if truncated
                else f"union_citing_complete({total})"
            ),
        )

    def get_paper_passages(self, paper_id: str) -> PagedResult[SectionPassage]:
        cid = self._alias_to_id.get(paper_id.lower(), paper_id)
        if cid in self._passages:
            items = deepcopy(self._passages[cid])
            return PagedResult(
                items=items,
                truncated=False,
                fetched_count=len(items),
                total_estimate=len(items),
                source_note="fulltext_passages",
            )

        node = self._primary_nodes.get(cid)
        if node and node.abstract:
            fallback = SectionPassage(
                paper_id=node.paper_id,
                section_title="Abstract",
                text=node.abstract,
                source_scope=PassageSourceScope.ABSTRACT_FALLBACK,
                passage_index=0,
                char_offset=0,
            )
            return PagedResult(
                items=[fallback],
                truncated=False,
                fetched_count=1,
                total_estimate=1,
                source_note="abstract_fallback",
            )

        return PagedResult(
            items=[],
            truncated=False,
            fetched_count=0,
            total_estimate=0,
            source_note="no_text_available",
        )

    def register_alias_merge(self, canonical_id: str, merged_node: PaperNode) -> None:
        merged_copy = deepcopy(merged_node)
        merged_copy.paper_id = canonical_id

        # Remove any absorbed secondary records from primary search pool so future lookups unify cleanly
        for alias in merged_copy.aliases:
            if alias != canonical_id and alias in self._primary_nodes:
                if alias in self._passages and canonical_id not in self._passages:
                    self._passages[canonical_id] = self._passages.pop(alias)
                del self._primary_nodes[alias]

        self._register_node(merged_copy, dangling=False)
