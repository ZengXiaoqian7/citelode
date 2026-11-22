"""
Tool 1 Algorithm: Multi-Query Post-RRF Retrieval, MinHash-LSH + Exact-Verified Deduplication,
Hybrid Citation/Lexical Graph Construction, Fixed-Seed Louvain Clustering, Conductance Diagnosis,
and Dual-Channel Anti-Miss Output (`src/algorithms/search_cluster.py`).

Design Red Lines Enforced:
- NO artificial `token_budget` cap: output size is governed solely by post-RRF relevance floor,
  verified duplicate merging, conductance-based loose-noise stripping, top-6 direct hits, and
  `top_n_per_cluster` compact directory pagination.
- NO synthetic IDs: duplicates are merged strictly via `merge_paper_nodes` (`oa: > s2: > doris: > arxiv:`)
  and persisted back to `backend.register_alias_merge(canonical_id, merged_node)`.
- LSH buckets ONLY generate candidate pairs; every merge must pass exact 4-shingle Jaccard >= 0.80
  plus strict numeric/version/Roman-numeral/part and author/year consistency checks.
"""

from __future__ import annotations

import math
import random
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.contracts import CorpusBackend, PaperNode, merge_paper_nodes
from src.trace_logger import TraceEdgeSnapshot, TraceNodeSnapshot

# --- Constants for Deterministic 64-Dim MinHash (16 bands x 4 rows) ---
_MINHASH_DIM: int = 64
_LSH_BANDS: int = 16
_LSH_ROWS_PER_BAND: int = 4
_MERSENNE_PRIME: int = (1 << 61) - 1
_MAX_HASH: int = _MERSENNE_PRIME


def _init_minhash_coeffs(seed: int = 42) -> List[Tuple[int, int]]:
    rng = random.Random(seed)
    return [
        (rng.randint(1, _MERSENNE_PRIME - 1), rng.randint(0, _MERSENNE_PRIME - 1))
        for _ in range(_MINHASH_DIM)
    ]


_MINHASH_COEFFS: List[Tuple[int, int]] = _init_minhash_coeffs(42)

# Stopwords for title content normalization vs lexical TF-IDF / Lift phrase extraction
_TITLE_FUNC_WORDS: Set[str] = {
    "a",
    "an",
    "the",
    "of",
    "for",
    "in",
    "on",
    "to",
    "with",
    "by",
    "at",
    "from",
    "towards",
    "toward",
    "into",
    "via",
}

_LEXICAL_STOPWORDS: Set[str] = {
    *_TITLE_FUNC_WORDS,
    "and",
    "or",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "we",
    "our",
    "us",
    "this",
    "that",
    "these",
    "those",
    "which",
    "who",
    "whom",
    "whose",
    "can",
    "may",
    "might",
    "could",
    "would",
    "should",
    "will",
    "shall",
    "do",
    "does",
    "did",
    "have",
    "has",
    "had",
    "having",
    "it",
    "its",
    "they",
    "their",
    "them",
    "such",
    "as",
    "than",
    "then",
    "also",
    "both",
    "each",
    "more",
    "most",
    "other",
    "some",
    "any",
    "all",
    "over",
    "under",
    "between",
    "during",
    "while",
    "where",
    "when",
    "how",
    "what",
    "why",
    "up",
    "down",
    "out",
    "off",
    "above",
    "below",
    "through",
    "about",
    "after",
    "before",
    "without",
    "within",
    "propose",
    "proposed",
    "present",
    "introduce",
    "show",
    "demonstrate",
    "paper",
    "work",
    "study",
    "method",
    "methods",
    "approach",
    "approaches",
    "model",
    "models",
    "large",
    "based",
    "using",
    "used",
    "use",
    "new",
    "novel",
    "efficient",
    "effective",
    "fast",
    "faster",
    "high",
    "low",
    "enable",
    "enabling",
    "achieve",
    "achieves",
}

_WORD_RE = re.compile(r"[a-z0-9]+")
_DIGIT_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_ROMAN_TOKEN_RE = re.compile(r"\b(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\b")
_ORDINAL_TOKEN_RE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|one|two|three|four|five|alpha|beta)\b"
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


# --- Dataclasses for Structured Algorithm Output ---


@dataclass
class RankedPaper:
    node: PaperNode
    rrf_score: float
    matched_queries: List[int] = field(default_factory=list)
    best_rank: int = 9999
    centrality_score: float = 0.0


@dataclass
class PaperCluster:
    cluster_id: int
    lift_phrases: List[str]
    conductance: float
    anchor_central: Optional[RankedPaper]
    anchor_relevant: Optional[RankedPaper]
    members: List[RankedPaper]
    displayed_members: List[RankedPaper]
    remaining_count: int = 0


@dataclass
class SearchClusterOutput:
    queries: List[str]
    top_n_per_cluster: int
    direct_hits: List[RankedPaper]
    clusters: List[PaperCluster]
    stripped_noise: List[RankedPaper]
    dedup_merges: List[Tuple[str, str]]  # (canonical_id, absorbed_id)
    lsh_candidate_pairs_checked: int
    truncated: bool
    truncation_notes: List[str]
    formatted_text: str
    trace_nodes: List[TraceNodeSnapshot] = field(default_factory=list)
    trace_edges: List[TraceEdgeSnapshot] = field(default_factory=list)
    trace_clusters: List[Dict[str, Any]] = field(default_factory=list)


# --- Shingling, MinHash-LSH & Exact Duplicate Verification ---


def normalize_title_raw(title: str) -> str:
    """Lowercase alphanumeric title with single spaces."""
    return " ".join(_WORD_RE.findall((title or "").lower()))


def normalize_title_content_compact(title: str) -> str:
    """
    Strip English articles/prepositions and collapse whitespace/punctuation for
    standard character k-shingling (Leskovec-Rajaraman-Ullman Ch. 3).
    """
    tokens = [t for t in _WORD_RE.findall((title or "").lower()) if t not in _TITLE_FUNC_WORDS]
    if not tokens:
        tokens = _WORD_RE.findall((title or "").lower())
    return "".join(tokens)


def char_k_shingles(text: str, k: int = 4) -> Set[str]:
    """Extract character k-shingles from pre-normalized string."""
    if not text:
        return set()
    if len(text) <= k:
        return {text}
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def shingle_jaccard(set_a: Set[str], set_b: Set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union else 0.0


def compute_minhash_signature(shingles: Set[str]) -> Tuple[int, ...]:
    """Compute deterministic 64-dimensional MinHash signature."""
    if not shingles:
        return tuple(_MAX_HASH for _ in range(_MINHASH_DIM))
    base_hashes = [zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF for s in shingles]
    sig: List[int] = []
    for a, b in _MINHASH_COEFFS:
        min_val = _MAX_HASH
        for h in base_hashes:
            val = (a * h + b) % _MERSENNE_PRIME
            if val < min_val:
                min_val = val
        sig.append(min_val)
    return tuple(sig)


def generate_lsh_candidate_pairs(nodes: Sequence[PaperNode]) -> Set[Tuple[int, int]]:
    """
    Generate candidate duplicate index pairs (i < j) via 16x4 MinHash-LSH banding
    plus explicit shared DOI/alias keys. Buckets NEVER auto-merge without exact verification.
    """
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = defaultdict(list)
    id_or_doi_map: Dict[str, List[int]] = defaultdict(list)

    for idx, node in enumerate(nodes):
        shingles = char_k_shingles(normalize_title_content_compact(node.title), k=4)
        sig = compute_minhash_signature(shingles)
        for band_idx in range(_LSH_BANDS):
            start = band_idx * _LSH_ROWS_PER_BAND
            band_tuple = sig[start : start + _LSH_ROWS_PER_BAND]
            buckets[(band_idx, band_tuple)].append(idx)

        for ident in [node.paper_id, *node.aliases]:
            if ident:
                id_or_doi_map[f"id:{ident.lower()}"].append(idx)
        if node.doi:
            clean_doi = node.doi.lower().replace("https://doi.org/", "").strip()
            if clean_doi:
                id_or_doi_map[f"doi:{clean_doi}"].append(idx)

    candidate_pairs: Set[Tuple[int, int]] = set()
    for group in (*buckets.values(), *id_or_doi_map.values()):
        if len(group) > 1:
            for a_pos in range(len(group)):
                for b_pos in range(a_pos + 1, len(group)):
                    i, j = group[a_pos], group[b_pos]
                    candidate_pairs.add((min(i, j), max(i, j)))
    return candidate_pairs


def has_conflicting_version_or_part(title_a: str, title_b: str) -> bool:
    """
    Strict anti-false-merge guard preventing distinct works with near-identical titles
    from ever merging:
    - Numeric/version differences: `v1` vs `v2`, `Llama 2` vs `Llama 3`, `Study #1` vs `Study #2`
    - Roman numeral part differences: `Part I` vs `Part II`, `I` vs `II`
    - Word ordinals/editions: `First` vs `Second`, `One` vs `Two`, `Alpha` vs `Beta`
    """
    low_a = (title_a or "").lower()
    low_b = (title_b or "").lower()

    nums_a = _DIGIT_TOKEN_RE.findall(low_a)
    nums_b = _DIGIT_TOKEN_RE.findall(low_b)
    if nums_a != nums_b:
        return True

    romans_a = _ROMAN_TOKEN_RE.findall(low_a)
    romans_b = _ROMAN_TOKEN_RE.findall(low_b)
    if romans_a != romans_b:
        return True

    ord_a = _ORDINAL_TOKEN_RE.findall(low_a)
    ord_b = _ORDINAL_TOKEN_RE.findall(low_b)
    if ord_a != ord_b:
        return True

    return False


def _author_surnames(authors: Sequence[str]) -> Set[str]:
    surnames: Set[str] = set()
    for author in authors:
        parts = _WORD_RE.findall((author or "").lower())
        if parts:
            surnames.add(parts[-1])
    return surnames


def is_verified_duplicate(node_a: PaperNode, node_b: PaperNode, jaccard_threshold: float = 0.80) -> bool:
    """
    Exact post-LSH verification gate:
    1. Reject immediately on any numeric, version, Roman numeral, or ordinal suffix discrepancy.
    2. If explicit canonical ID / alias / DOI identity matches, accept.
    3. Require author surname overlap (when both author lists present) and year gap <= 2 (when both years present).
    4. Require exact character 4-shingle Jaccard >= 0.80 on raw or content-compact normalized title.
    """
    if has_conflicting_version_or_part(node_a.title, node_b.title):
        return False

    ids_a = {x.lower() for x in [node_a.paper_id, *node_a.aliases] if x}
    ids_b = {x.lower() for x in [node_b.paper_id, *node_b.aliases] if x}
    if ids_a & ids_b:
        return True

    if node_a.doi and node_b.doi:
        doi_a = node_a.doi.lower().replace("https://doi.org/", "").strip()
        doi_b = node_b.doi.lower().replace("https://doi.org/", "").strip()
        if doi_a and doi_a == doi_b:
            return True

    if node_a.authors and node_b.authors:
        if not (_author_surnames(node_a.authors) & _author_surnames(node_b.authors)):
            return False

    if node_a.year is not None and node_b.year is not None:
        if abs(node_a.year - node_b.year) > 2:
            return False

    sh_raw_a = char_k_shingles(normalize_title_raw(node_a.title), k=4)
    sh_raw_b = char_k_shingles(normalize_title_raw(node_b.title), k=4)
    j_raw = shingle_jaccard(sh_raw_a, sh_raw_b)
    if j_raw >= jaccard_threshold:
        return True

    sh_comp_a = char_k_shingles(normalize_title_content_compact(node_a.title), k=4)
    sh_comp_b = char_k_shingles(normalize_title_content_compact(node_b.title), k=4)
    j_comp = shingle_jaccard(sh_comp_a, sh_comp_b)
    return j_comp >= jaccard_threshold


# --- Hybrid Similarity Graph, Fixed-Seed Louvain & Conductance ---


def _lexical_tokens(text: str) -> List[str]:
    return [
        tok
        for tok in _WORD_RE.findall((text or "").lower())
        if len(tok) >= 2 and tok not in _LEXICAL_STOPWORDS and not tok.isdigit()
    ]


def _build_tfidf_vectors(nodes: Sequence[PaperNode]) -> List[Dict[str, float]]:
    n_docs = len(nodes)
    if n_docs == 0:
        return []
    doc_term_counts: List[Counter[str]] = []
    df: Counter[str] = Counter()
    for node in nodes:
        counts: Counter[str] = Counter()
        for t in _lexical_tokens(node.title):
            counts[t] += 2  # Upweight title terms
        for t in _lexical_tokens(node.abstract):
            counts[t] += 1
        doc_term_counts.append(counts)
        for term in counts:
            df[term] += 1

    vecs: List[Dict[str, float]] = []
    for counts in doc_term_counts:
        vec: Dict[str, float] = {}
        norm_sq = 0.0
        for term, tf in counts.items():
            # Ignore ubiquitous corpus terms when pool is reasonably sized
            if n_docs >= 8 and df[term] > 0.75 * n_docs:
                continue
            idf = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0
            w = (1.0 + math.log(tf)) * idf
            vec[term] = w
            norm_sq += w * w
        norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        vecs.append({t: w / norm for t, w in vec.items()})
    return vecs


def _sparse_cosine(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b.get(k, 0.0) for k, val in vec_a.items())


def _build_citation_idf_vectors(
    nodes: Sequence[PaperNode],
    backend: CorpusBackend,
    mega_hub_citation_cap: int = 20000,
) -> List[Dict[str, float]]:
    """
    Represent each paper u by its lineage bag `{u.paper_id, *u.aliases} U set(u.references)`
    so BOTH direct citations (u -> v) and shared reference coupling (u -> r <- v) unify cleanly.
    Queries `backend.get_papers_batch` ONLY on shared references (df >= 2) to apply global hub suppression.
    """
    n_docs = len(nodes)
    if n_docs == 0:
        return []

    alias_to_canon: Dict[str, str] = {}
    local_citations: Dict[str, int] = {}
    for node in nodes:
        local_citations[node.paper_id] = node.cited_by_count
        alias_to_canon[node.paper_id] = node.paper_id
        for alias in node.aliases:
            alias_to_canon[alias] = node.paper_id

    bags: List[Set[str]] = []
    ref_df: Counter[str] = Counter()
    for node in nodes:
        bag: Set[str] = {node.paper_id}
        for ref in node.references:
            canon_ref = alias_to_canon.get(ref, ref)
            bag.add(canon_ref)
        bags.append(bag)
        for item in bag:
            ref_df[item] += 1

    # Only references appearing in >= 2 bags can ever contribute to pairwise similarity
    external_shared_refs = [
        r for r, count in ref_df.items() if count >= 2 and r not in local_citations
    ][:120]
    if external_shared_refs:
        fetched = backend.get_papers_batch(external_shared_refs)
        for ref_id, ref_node in fetched.items():
            canon_key = alias_to_canon.get(ref_id, ref_id)
            local_citations[canon_key] = ref_node.cited_by_count
            local_citations[ref_node.paper_id] = ref_node.cited_by_count

    vecs: List[Dict[str, float]] = []
    for bag in bags:
        vec: Dict[str, float] = {}
        norm_sq = 0.0
        for item in bag:
            # Only shared items affect inner products; keeping singletons in norm prevents spurious 1.0 scores
            global_cites = local_citations.get(item, 0)
            if global_cites >= mega_hub_citation_cap:
                # Suppress universal mega-hubs (e.g., Attention Is All You Need, Adam)
                continue
            if n_docs >= 8 and ref_df[item] > 0.65 * n_docs and item not in alias_to_canon:
                continue
            pool_idf = math.log(1.0 + n_docs / max(1, ref_df[item]))
            hub_penalty = 1.0 / math.log(math.e + max(0, global_cites))
            # Direct pool paper links receive slightly higher structural weight
            in_pool_boost = 1.35 if item in alias_to_canon else 1.0
            w = pool_idf * hub_penalty * in_pool_boost
            vec[item] = w
            norm_sq += w * w
        norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        vecs.append({k: v / norm for k, v in vec.items()})
    return vecs


def build_hybrid_similarity_graph(
    nodes: Sequence[PaperNode],
    backend: CorpusBackend,
    knn_k: int = 8,
) -> Tuple[Dict[int, Dict[int, float]], List[TraceEdgeSnapshot]]:
    """
    Build sparse undirected hybrid similarity graph combining reference-IDF coupling/citation
    similarity and Title+Abstract TF-IDF cosine similarity.
    """
    n = len(nodes)
    adj: Dict[int, Dict[int, float]] = {i: {} for i in range(n)}
    if n <= 1:
        return adj, []

    lex_vecs = _build_tfidf_vectors(nodes)
    cit_vecs = _build_citation_idf_vectors(nodes, backend)
    any_refs = any(bool(node.references) for node in nodes)

    raw_neighbors: Dict[int, List[Tuple[int, float, str]]] = defaultdict(list)
    for i in range(n):
        for j in range(i + 1, n):
            s_lex = _sparse_cosine(lex_vecs[i], lex_vecs[j])
            s_cit = _sparse_cosine(cit_vecs[i], cit_vecs[j]) if any_refs else 0.0

            # Require meaningful lexical OR citation signal to prevent weak noise bridges
            if s_cit < 0.12 and s_lex < 0.14:
                continue

            if any_refs and (cit_vecs[i] or cit_vecs[j]):
                w = 0.55 * s_cit + 0.45 * s_lex
            else:
                w = s_lex

            if w < 0.09:
                continue

            dominant_type = "bib_coupling" if s_cit >= s_lex and s_cit >= 0.12 else "hybrid_sim"
            # Mark direct citation explicitly if i cites j or j cites i
            ids_i = {nodes[i].paper_id, *nodes[i].aliases}
            ids_j = {nodes[j].paper_id, *nodes[j].aliases}
            if (set(nodes[i].references) & ids_j) or (set(nodes[j].references) & ids_i):
                dominant_type = "cites"

            raw_neighbors[i].append((j, w, dominant_type))
            raw_neighbors[j].append((i, w, dominant_type))

    kept_pairs: Dict[Tuple[int, int], Tuple[float, str]] = {}
    for i, nbrs in raw_neighbors.items():
        nbrs.sort(key=lambda x: x[1], reverse=True)
        for j, w, etype in nbrs[:knn_k]:
            pair = (min(i, j), max(i, j))
            if pair not in kept_pairs or w > kept_pairs[pair][0]:
                kept_pairs[pair] = (w, etype)

    trace_edges: List[TraceEdgeSnapshot] = []
    for (i, j), (w, etype) in sorted(kept_pairs.items()):
        adj[i][j] = w
        adj[j][i] = w
        trace_edges.append(
            TraceEdgeSnapshot(
                source=nodes[i].paper_id,
                target=nodes[j].paper_id,
                edge_type=etype,
                weight=round(w, 4),
            )
        )
    return adj, trace_edges


def louvain_communities(
    adj: Dict[int, Dict[int, float]],
    seed: int = 42,
    resolution: float = 1.0,
) -> Dict[int, int]:
    """
    Deterministic two-phase Blondel et al. (2008) Louvain modularity optimization
    with fixed random seed (`seed=42`). Zero external graph-library dependencies.
    Returns `{node_idx: cluster_id}` for all nodes in `adj`.
    """
    all_nodes = sorted(adj.keys())
    if not all_nodes:
        return {}

    total_two_m = sum(sum(nbrs.values()) for nbrs in adj.values())
    if total_two_m <= 1e-12:
        return {u: idx for idx, u in enumerate(all_nodes)}

    rng = random.Random(seed)

    # Current hierarchy level graph: supernode -> {supernode: weight} (includes self-loops)
    curr_adj: Dict[int, Dict[int, float]] = {
        u: dict(nbrs) for u, nbrs in adj.items()
    }
    # Membership mapping original node -> current supernode
    orig_to_super: Dict[int, int] = {u: u for u in all_nodes}

    for _level in range(10):
        super_nodes = sorted(curr_adj.keys())
        if len(super_nodes) <= 1:
            break

        node_to_comm: Dict[int, int] = {u: u for u in super_nodes}
        degrees: Dict[int, float] = {
            u: sum(curr_adj[u].values()) for u in super_nodes
        }
        comm_tot: Dict[int, float] = {u: degrees[u] for u in super_nodes}

        improved_any = False
        for _pass in range(30):
            order = list(super_nodes)
            rng.shuffle(order)
            moved_in_pass = False

            for u in order:
                k_u = degrees[u]
                if k_u <= 1e-12:
                    continue
                old_c = node_to_comm[u]
                self_loop = curr_adj[u].get(u, 0.0)

                # Weight from u to each neighboring community (excluding u itself)
                comm_weights: Dict[int, float] = defaultdict(float)
                for v, w in curr_adj[u].items():
                    if v == u:
                        continue
                    comm_weights[node_to_comm[v]] += w

                # Temporarily remove u from old_c
                comm_tot[old_c] -= k_u
                w_to_old = comm_weights.get(old_c, 0.0)

                # Baseline delta against staying in old_c
                base_gain = w_to_old - resolution * comm_tot[old_c] * k_u / total_two_m
                best_c = old_c
                best_gain = base_gain

                candidate_comms = sorted(set(comm_weights.keys()) | {old_c})
                for cand_c in candidate_comms:
                    w_to_cand = comm_weights.get(cand_c, 0.0)
                    gain = w_to_cand - resolution * comm_tot[cand_c] * k_u / total_two_m
                    if gain > best_gain + 1e-9 or (
                        abs(gain - best_gain) <= 1e-9 and cand_c < best_c
                    ):
                        best_gain = gain
                        best_c = cand_c

                node_to_comm[u] = best_c
                comm_tot[best_c] += k_u
                if best_c != old_c:
                    moved_in_pass = True
                    improved_any = True

            if not moved_in_pass:
                break

        if not improved_any:
            break

        # Renumber active communities compactly 0..C-1
        unique_comms = sorted(set(node_to_comm.values()))
        if len(unique_comms) == len(super_nodes):
            break
        comm_remap = {c: idx for idx, c in enumerate(unique_comms)}

        for orig_u, sup_u in orig_to_super.items():
            orig_to_super[orig_u] = comm_remap[node_to_comm[sup_u]]

        # Aggregate graph into new supernodes (preserving 2m invariant via self-loops)
        next_adj: Dict[int, Dict[int, float]] = {idx: defaultdict(float) for idx in range(len(unique_comms))}
        for u in super_nodes:
            cu = comm_remap[node_to_comm[u]]
            for v, w in curr_adj[u].items():
                cv = comm_remap[node_to_comm[v]]
                next_adj[cu][cv] += w
        curr_adj = {cu: dict(nbrs) for cu, nbrs in next_adj.items()}
        _ = self_loop  # silence lint

    # Deterministic final re-indexing
    final_comms: Dict[int, List[int]] = defaultdict(list)
    for u, c in orig_to_super.items():
        final_comms[c].append(u)
    ordered_groups = sorted(final_comms.values(), key=lambda g: (-len(g), min(g)))
    result: Dict[int, int] = {}
    for cid, members in enumerate(ordered_groups):
        for u in members:
            result[u] = cid
    return result


def compute_conductance(cluster_nodes: Set[int], adj: Dict[int, Dict[int, float]]) -> float:
    """
    Compute graph conductance:
        phi(C) = cut(C, V\\C) / min(vol(C), vol(V\\C))
    Returns 0.0 when C spans the entire connected component with internal cohesion,
    and 1.0 for isolated zero-volume singletons.
    """
    if not cluster_nodes:
        return 1.0
    total_vol = sum(sum(nbrs.values()) for nbrs in adj.values())
    vol_c = sum(sum(adj[u].values()) for u in cluster_nodes)
    if vol_c <= 1e-12:
        return 1.0
    cut = 0.0
    for u in cluster_nodes:
        for v, w in adj[u].items():
            if v not in cluster_nodes:
                cut += w
    vol_comp = max(0.0, total_vol - vol_c)
    denom = min(vol_c, vol_comp)
    if denom <= 1e-12:
        return 0.0
    return min(1.0, max(0.0, cut / denom))


def _peel_loose_boundary_and_noise(
    comm_map: Dict[int, int],
    adj: Dict[int, Dict[int, float]],
    ranked_papers: Sequence[RankedPaper],
    enable_cross_cluster_merge: bool = False,
) -> Tuple[List[Set[int]], List[int]]:
    """
    Use conductance phi(C) to:
    1. Peel peripheral boundary nodes whose removal substantially reduces cluster conductance.
    2. Optionally merge high-conductance split clusters (`enable_cross_cluster_merge=True`).
    3. Strip zero-degree isolated tail noise (while preserving top query hits if the entire pool is sparse).
    """
    clusters_by_id: Dict[int, Set[int]] = defaultdict(set)
    for u, cid in comm_map.items():
        clusters_by_id[cid].add(u)

    stripped: List[int] = []
    active_clusters: List[Set[int]] = []

    has_real_clusters = any(
        len(members) >= 2 and sum(sum(adj[u].values()) for u in members) > 0
        for members in clusters_by_id.values()
    )
    top_rrf = ranked_papers[0].rrf_score if ranked_papers else 0.0

    for members in clusters_by_id.values():
        c_set = set(members)
        # Peel weakly attached boundary nodes in clusters of size >= 3
        while len(c_set) >= 3:
            curr_phi = compute_conductance(c_set, adj)
            if curr_phi <= 0.35:
                break
            worst_u: Optional[int] = None
            best_new_phi = curr_phi
            for u in sorted(c_set):
                deg_u = sum(adj[u].values())
                in_u = sum(w for v, w in adj[u].items() if v in c_set and v != u)
                if deg_u > 0 and (in_u / deg_u) < 0.30:
                    cand_phi = compute_conductance(c_set - {u}, adj)
                    if cand_phi < best_new_phi - 0.03:
                        best_new_phi = cand_phi
                        worst_u = u
            if worst_u is not None:
                c_set.remove(worst_u)
                stripped.append(worst_u)
            else:
                break

        if len(c_set) == 1:
            only_u = next(iter(c_set))
            deg_u = sum(adj[only_u].values())
            # Strip isolated nodes as noise unless no real clusters exist or it is a strong direct hit
            if deg_u <= 1e-12 and has_real_clusters and ranked_papers[only_u].rrf_score < 0.72 * top_rrf:
                stripped.append(only_u)
                continue

        active_clusters.append(c_set)

    if enable_cross_cluster_merge and len(active_clusters) >= 2:
        merged_flag = True
        while merged_flag and len(active_clusters) >= 2:
            merged_flag = False
            for i in range(len(active_clusters)):
                for j in range(i + 1, len(active_clusters)):
                    phi_i = compute_conductance(active_clusters[i], adj)
                    phi_j = compute_conductance(active_clusters[j], adj)
                    if max(phi_i, phi_j) > 0.48:
                        union_set = active_clusters[i] | active_clusters[j]
                        phi_u = compute_conductance(union_set, adj)
                        if phi_u < min(phi_i, phi_j) - 0.05:
                            active_clusters[i] = union_set
                            del active_clusters[j]
                            merged_flag = True
                            break
                if merged_flag:
                    break

    return active_clusters, sorted(set(stripped))


# --- High-Lift Phrase Extraction & Summary Helper ---


def extract_lift_phrases(
    cluster_indices: Set[int],
    all_nodes: Sequence[PaperNode],
    top_k: int = 3,
) -> List[str]:
    """
    Compute discriminative cluster phrases via Lift = P(term | C) / P(term | V),
    weighted by cluster document coverage to prevent single-document outlier words.
    """
    n_total = len(all_nodes)
    n_cluster = len(cluster_indices)
    if n_total == 0 or n_cluster == 0:
        return []

    pool_df: Counter[str] = Counter()
    cluster_df: Counter[str] = Counter()

    for idx, node in enumerate(all_nodes):
        doc_terms: Set[str] = set()
        # Extract unigrams and bigrams strictly within each text segment (no cross-boundary wrap)
        for seg in (node.title, *_SENT_SPLIT_RE.split(node.abstract or "")):
            toks = _lexical_tokens(seg)
            doc_terms.update(toks)
            for k in range(len(toks) - 1):
                if toks[k] != toks[k + 1]:
                    doc_terms.add(f"{toks[k]} {toks[k + 1]}")
        for term in doc_terms:
            pool_df[term] += 1
            if idx in cluster_indices:
                cluster_df[term] += 1

    scored_terms: List[Tuple[float, str]] = []
    min_df = 2 if n_cluster >= 3 else 1
    for term, c_df in cluster_df.items():
        if c_df < min_df:
            continue
        p_in_c = c_df / n_cluster
        p_global = pool_df[term] / n_total
        lift = p_in_c / max(p_global, 1e-9)
        bigram_bonus = 1.25 if " " in term else 1.0
        # Coverage-weighted log-lift balances specificity (Lift) with cluster consensus (P(t|C))
        score = p_in_c * math.log(1.0 + lift) * bigram_bonus
        scored_terms.append((score, term))

    # Fallback if cluster of >=3 papers has disjoint vocabulary
    if not scored_terms and min_df > 1:
        for term, c_df in cluster_df.items():
            p_in_c = c_df / n_cluster
            p_global = pool_df[term] / n_total
            lift = p_in_c / max(p_global, 1e-9)
            scored_terms.append((p_in_c * math.log(1.0 + lift), term))

    scored_terms.sort(key=lambda x: (-x[0], -len(x[1]), x[1]))

    selected: List[str] = []
    covered_words: Set[str] = set()
    for _score, phrase in scored_terms:
        words = set(phrase.split())
        # Avoid redundant sub-unigram/super-bigram overlap so all 3 Lift terms carry distinct signal
        if words & covered_words:
            continue
        selected.append(phrase)
        covered_words.update(words)
        if len(selected) >= top_k:
            break
    return selected


def one_sentence_summary(abstract: str) -> str:
    """Extract a clean single-sentence core summary from abstract without arbitrary token caps."""
    clean = " ".join((abstract or "").split())
    if not clean:
        return "(No abstract available.)"
    sentences = _SENT_SPLIT_RE.split(clean)
    if len(sentences) >= 2 and len(sentences[0]) < 85:
        # Often Sentence 1 is problem context and Sentence 2 states "We propose ..."
        for sent in sentences[1:3]:
            low = sent.lower()
            if any(cue in low for cue in ("we ", "this paper", "present", "propose", "introduce", "discover")):
                return sent.strip()
    return sentences[0].strip()


# --- Main Entry Point for Tool 1 ---


def search_and_cluster(
    backend: CorpusBackend,
    queries: Sequence[str],
    top_n_per_cluster: int = 5,
    *,
    per_query_limit: int = 50,
    rrf_k: int = 60,
    single_query_rank_cap: int = 35,
    louvain_seed: int = 42,
    enable_cross_cluster_merge: bool = False,
) -> SearchClusterOutput:
    """
    Execute Tool 1 (`search_and_cluster`):
    1. Retrieve per-query candidates from `backend.search_papers`, fuse via cross-channel RRF,
       and prune tail noise strictly on post-RRF fused score.
    2. Run 4-shingle + 64-dim MinHash + 16x4 LSH candidate generation followed by exact
       Jaccard >= 0.80 + version/Roman/part/author verification; merge via `merge_paper_nodes`
       and persist via `backend.register_alias_merge` (zero synthetic IDs).
    3. Build hybrid citation-IDF + lexical TF-IDF similarity graph, partition deterministically
       with fixed-seed Louvain (`seed=42`), compute cluster conductance `phi(C)`, and strip
       loose high-conductance / isolated noise.
    4. Format Dual-Channel Anti-Miss output: Top-6 Direct Hits + Clustered Landscape Overview.
    """
    effective_top_n = max(1, int(top_n_per_cluster))
    cleaned_queries: List[str] = []
    seen_q: Set[str] = set()
    for q in queries or []:
        sq = (q or "").strip()
        if sq and sq.lower() not in seen_q:
            cleaned_queries.append(sq)
            seen_q.add(sq.lower())

    if not cleaned_queries:
        msg = "No non-empty search queries provided."
        return SearchClusterOutput(
            queries=[],
            top_n_per_cluster=effective_top_n,
            direct_hits=[],
            clusters=[],
            stripped_noise=[],
            dedup_merges=[],
            lsh_candidate_pairs_checked=0,
            truncated=False,
            truncation_notes=[],
            formatted_text=msg,
        )

    # --- Step 1: Multi-Query Retrieval & Post-RRF Tail Filtering ---
    raw_nodes_by_id: Dict[str, PaperNode] = {}
    ranks_by_id: Dict[str, Dict[int, int]] = defaultdict(dict)
    truncated_any = False
    truncation_notes: List[str] = []

    for q_idx, q_str in enumerate(cleaned_queries):
        res = backend.search_papers(q_str, limit=per_query_limit)
        if res.truncated:
            truncated_any = True
            est_str = str(res.total_estimate) if res.total_estimate is not None else "?"
            truncation_notes.append(f"search({q_str!r}): fetched {res.fetched_count}/{est_str}")

        for rank_idx, pnode in enumerate(res.items, start=1):
            pid = pnode.paper_id
            if pid in raw_nodes_by_id:
                raw_nodes_by_id[pid] = merge_paper_nodes(raw_nodes_by_id[pid], pnode)
            else:
                raw_nodes_by_id[pid] = pnode
            prev_rank = ranks_by_id[pid].get(q_idx, rank_idx)
            ranks_by_id[pid][q_idx] = min(prev_rank, rank_idx)

    if not raw_nodes_by_id:
        msg = f"No candidate papers found for queries: {cleaned_queries}"
        return SearchClusterOutput(
            queries=cleaned_queries,
            top_n_per_cluster=effective_top_n,
            direct_hits=[],
            clusters=[],
            stripped_noise=[],
            dedup_merges=[],
            lsh_candidate_pairs_checked=0,
            truncated=truncated_any,
            truncation_notes=truncation_notes,
            formatted_text=msg,
        )

    rrf_floor = 1.0 / (rrf_k + single_query_rank_cap)
    pre_dedup_ids: List[str] = []
    for pid, q_ranks in ranks_by_id.items():
        score = sum(1.0 / (rrf_k + r) for r in q_ranks.values())
        if score >= rrf_floor - 1e-12:
            pre_dedup_ids.append(pid)

    # Sort deterministically before LSH deduplication
    pre_dedup_ids.sort(
        key=lambda pid: (
            -sum(1.0 / (rrf_k + r) for r in ranks_by_id[pid].values()),
            -raw_nodes_by_id[pid].cited_by_count,
            pid,
        )
    )
    pool_nodes = [raw_nodes_by_id[pid] for pid in pre_dedup_ids]

    # --- Step 2: MinHash-LSH Candidate Generation + Exact Verification Merge ---
    lsh_pairs = generate_lsh_candidate_pairs(pool_nodes)
    parent = list(range(len(pool_nodes)))
    rep_nodes: Dict[int, PaperNode] = {i: pool_nodes[i] for i in range(len(pool_nodes))}
    rep_ranks: Dict[int, Dict[int, int]] = {
        i: dict(ranks_by_id[pool_nodes[i].paper_id]) for i in range(len(pool_nodes))
    }
    dedup_merges: List[Tuple[str, str]] = []

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in sorted(lsh_pairs):
        ri, rj = _find(i), _find(j)
        if ri == rj:
            continue
        node_u, node_v = rep_nodes[ri], rep_nodes[rj]
        if is_verified_duplicate(node_u, node_v):
            merged_node = merge_paper_nodes(node_u, node_v)
            absorbed_id = (
                node_v.paper_id if merged_node.paper_id == node_u.paper_id else node_u.paper_id
            )
            backend.register_alias_merge(merged_node.paper_id, merged_node)
            dedup_merges.append((merged_node.paper_id, absorbed_id))

            # Union under smaller index for deterministic tracking
            keep, drop = (ri, rj) if ri < rj else (rj, ri)
            parent[drop] = keep
            rep_nodes[keep] = merged_node
            combined_ranks = dict(rep_ranks[keep])
            for q_idx, r_val in rep_ranks[drop].items():
                combined_ranks[q_idx] = min(combined_ranks.get(q_idx, r_val), r_val)
            rep_ranks[keep] = combined_ranks
            del rep_nodes[drop]
            del rep_ranks[drop]

    ranked_papers: List[RankedPaper] = []
    for rep_idx in sorted(rep_nodes.keys()):
        node = rep_nodes[rep_idx]
        q_ranks = rep_ranks[rep_idx]
        rrf_val = sum(1.0 / (rrf_k + r) for r in q_ranks.values())
        ranked_papers.append(
            RankedPaper(
                node=node,
                rrf_score=round(rrf_val, 6),
                matched_queries=sorted(q_ranks.keys()),
                best_rank=min(q_ranks.values()) if q_ranks else 9999,
            )
        )

    ranked_papers.sort(
        key=lambda rp: (-rp.rrf_score, -rp.node.cited_by_count, rp.node.paper_id)
    )

    # --- Step 3: Hybrid Similarity Graph, Fixed-Seed Louvain & Conductance Diagnosis ---
    deduped_nodes = [rp.node for rp in ranked_papers]
    adj, trace_edges = build_hybrid_similarity_graph(deduped_nodes, backend)
    raw_comm_map = louvain_communities(adj, seed=louvain_seed)
    cluster_index_sets, stripped_indices = _peel_loose_boundary_and_noise(
        raw_comm_map,
        adj,
        ranked_papers,
        enable_cross_cluster_merge=enable_cross_cluster_merge,
    )

    # Order clusters by top-3 cumulative RRF relevance
    def _cluster_sort_key(c_indices: Set[int]) -> Tuple[float, int, int]:
        top_scores = sorted((ranked_papers[idx].rrf_score for idx in c_indices), reverse=True)[:3]
        return (-sum(top_scores), -len(c_indices), min(c_indices))

    cluster_index_sets.sort(key=_cluster_sort_key)

    clusters_out: List[PaperCluster] = []
    node_to_cluster_id: Dict[str, int] = {}
    anchor_ids: Set[str] = set()

    for cid_zero, c_indices in enumerate(cluster_index_sets, start=1):
        phi = round(compute_conductance(c_indices, adj), 4)
        phrases = extract_lift_phrases(c_indices, deduped_nodes, top_k=3)

        max_cite_log = max(
            (math.log1p(max(0, ranked_papers[idx].node.cited_by_count)) for idx in c_indices),
            default=1.0,
        ) or 1.0
        max_in_deg = max(
            (
                sum(w for v, w in adj[idx].items() if v in c_indices and v != idx)
                for idx in c_indices
            ),
            default=0.0,
        ) or 1.0

        for idx in c_indices:
            in_deg = sum(w for v, w in adj[idx].items() if v in c_indices and v != idx)
            cite_norm = math.log1p(max(0, ranked_papers[idx].node.cited_by_count)) / max_cite_log
            ranked_papers[idx].centrality_score = round(0.65 * (in_deg / max_in_deg) + 0.35 * cite_norm, 4)

        members_by_central = sorted(
            (ranked_papers[idx] for idx in c_indices),
            key=lambda rp: (-rp.centrality_score, -rp.node.cited_by_count, -rp.rrf_score, rp.node.paper_id),
        )
        anchor_central = members_by_central[0] if members_by_central else None

        members_by_rrf = sorted(
            (ranked_papers[idx] for idx in c_indices),
            key=lambda rp: (-rp.rrf_score, -rp.centrality_score, -rp.node.cited_by_count, rp.node.paper_id),
        )
        anchor_relevant: Optional[RankedPaper] = None
        for cand in members_by_rrf:
            if anchor_central is None or cand.node.paper_id != anchor_central.node.paper_id:
                anchor_relevant = cand
                break

        displayed = members_by_rrf[:effective_top_n]
        remaining = max(0, len(members_by_rrf) - len(displayed))
        if remaining > 0:
            truncated_any = True
            truncation_notes.append(
                f"cluster_{cid_zero}_directory: showing {len(displayed)}/{len(members_by_rrf)} (top_n_per_cluster={effective_top_n})"
            )

        for rp in members_by_rrf:
            node_to_cluster_id[rp.node.paper_id] = cid_zero
        if anchor_central is not None:
            anchor_ids.add(anchor_central.node.paper_id)
        if anchor_relevant is not None:
            anchor_ids.add(anchor_relevant.node.paper_id)

        clusters_out.append(
            PaperCluster(
                cluster_id=cid_zero,
                lift_phrases=phrases,
                conductance=phi,
                anchor_central=anchor_central,
                anchor_relevant=anchor_relevant,
                members=members_by_rrf,
                displayed_members=displayed,
                remaining_count=remaining,
            )
        )

    stripped_noise = [ranked_papers[idx] for idx in stripped_indices]
    direct_hits = ranked_papers[: min(6, len(ranked_papers))]
    direct_hit_ids = {rp.node.paper_id for rp in direct_hits}

    # --- Build Trace Snapshots ---
    trace_nodes: List[TraceNodeSnapshot] = []
    for rp in ranked_papers:
        pid = rp.node.paper_id
        if pid in anchor_ids:
            role = "cluster_anchor"
        elif pid in direct_hit_ids:
            role = "direct_hit"
        else:
            role = "candidate"
        trace_nodes.append(
            TraceNodeSnapshot(
                paper_id=pid,
                title=rp.node.title,
                year=rp.node.year,
                cited_by_count=rp.node.cited_by_count,
                cluster_id=node_to_cluster_id.get(pid),
                role=role,
                score=rp.rrf_score,
                source_origin="search",
            )
        )

    trace_clusters: List[Dict[str, Any]] = [
        {
            "cluster_id": c.cluster_id,
            "size": len(c.members),
            "conductance": c.conductance,
            "lift_phrases": c.lift_phrases,
            "anchor_central_id": c.anchor_central.node.paper_id if c.anchor_central else None,
            "anchor_relevant_id": c.anchor_relevant.node.paper_id if c.anchor_relevant else None,
        }
        for c in clusters_out
    ]

    # --- Step 4: Format Dual-Channel Anti-Miss Output ---
    formatted = _format_search_cluster_output(
        queries=cleaned_queries,
        total_unique=len(ranked_papers),
        dedup_merges=dedup_merges,
        direct_hits=direct_hits,
        clusters=clusters_out,
        stripped_noise=stripped_noise,
        truncation_notes=truncation_notes,
    )

    return SearchClusterOutput(
        queries=cleaned_queries,
        top_n_per_cluster=effective_top_n,
        direct_hits=direct_hits,
        clusters=clusters_out,
        stripped_noise=stripped_noise,
        dedup_merges=dedup_merges,
        lsh_candidate_pairs_checked=len(lsh_pairs),
        truncated=truncated_any,
        truncation_notes=truncation_notes,
        formatted_text=formatted,
        trace_nodes=trace_nodes,
        trace_edges=trace_edges,
        trace_clusters=trace_clusters,
    )


def _format_search_cluster_output(
    queries: Sequence[str],
    total_unique: int,
    dedup_merges: Sequence[Tuple[str, str]],
    direct_hits: Sequence[RankedPaper],
    clusters: Sequence[PaperCluster],
    stripped_noise: Sequence[RankedPaper],
    truncation_notes: Sequence[str],
) -> str:
    lines: List[str] = []
    lines.append(
        f"=== Search & Cluster Landscape ({total_unique} unique candidates across {len(queries)} queries"
        f"{f', {len(dedup_merges)} cross-version duplicates unified' if dedup_merges else ''}) ==="
    )

    # Channel 1: Top Direct Hits (Protects specific/low-citation targets from cluster-center shadowing)
    lines.append("")
    lines.append(f"## 1. Top Direct Hits (Top {len(direct_hits)} by Cross-Query RRF)")
    for rank, rp in enumerate(direct_hits, start=1):
        n = rp.node
        year_str = str(n.year) if n.year else "n.d."
        venue_str = f", {n.venue}" if n.venue else ""
        alias_str = f" | Aliases: {', '.join(n.aliases[:2])}" if n.aliases else ""
        code_str = f" | Code: {n.code_urls[0]}" if n.code_urls else ""
        url_str = f" | URL: {n.paper_url}" if n.paper_url else ""
        lines.append(
            f"{rank}. [{n.paper_id}] {n.title} ({year_str}{venue_str}, Cited: {n.cited_by_count}, RRF: {rp.rrf_score:.4f})"
            f"{alias_str}{url_str}{code_str}"
        )
        lines.append(f"   Summary: {one_sentence_summary(n.abstract)}")

    # Channel 2: Clustered Landscape Overview
    lines.append("")
    lines.append(f"## 2. Clustered Research Lineages ({len(clusters)} clusters)")
    for c in clusters:
        lift_str = ", ".join(c.lift_phrases) if c.lift_phrases else "general"
        lines.append(
            f"### [Cluster {c.cluster_id}] (size={len(c.members)}, conductance φ={c.conductance:.2f}) | Lift Terms: {lift_str}"
        )
        if c.anchor_central is not None:
            ac = c.anchor_central.node
            lines.append(
                f"  - Centrality Anchor: [{ac.paper_id}] {ac.title} ({ac.year or 'n.d.'}, Cited: {ac.cited_by_count})"
                f"{f' — {ac.paper_url}' if ac.paper_url else ''}"
            )
        if c.anchor_relevant is not None:
            ar = c.anchor_relevant.node
            lines.append(
                f"  - Query-Top Anchor:  [{ar.paper_id}] {ar.title} ({ar.year or 'n.d.'}, Cited: {ar.cited_by_count}, RRF: {c.anchor_relevant.rrf_score:.4f})"
                f"{f' — {ar.paper_url}' if ar.paper_url else ''}"
            )
        lines.append("  - Compact Directory:")
        for rp in c.displayed_members:
            n = rp.node
            lines.append(f"    * [{n.paper_id}] {n.title} ({n.year or 'n.d.'})")
        if c.remaining_count > 0:
            lines.append(
                f"    ... (+{c.remaining_count} more papers in Cluster {c.cluster_id}; pass anchor IDs to expand_by_coupling or increase top_n_per_cluster)"
            )

    if stripped_noise:
        noise_ids = ", ".join(rp.node.paper_id for rp in stripped_noise[:5])
        more_noise = f" (+{len(stripped_noise) - 5} more)" if len(stripped_noise) > 5 else ""
        lines.append("")
        lines.append(
            f"Diagnostic: Stripped {len(stripped_noise)} high-conductance / isolated off-topic candidate(s): {noise_ids}{more_noise}"
        )

    if truncation_notes:
        lines.append(f"Pagination/Truncation Note: {'; '.join(truncation_notes)}")

    return "\n".join(lines)
