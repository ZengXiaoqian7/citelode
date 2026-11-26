"""
Tool 1 Algorithm: Multi-Query Post-RRF Retrieval, MinHash-LSH + Exact-Verified Deduplication,
Hybrid Citation/Lexical Graph Construction, Fixed-Seed Louvain Clustering, Conductance Diagnosis,
and Dual-Channel Anti-Miss Output (`src/algorithms/search_cluster.py`).

Design Red Lines Enforced:
- NO artificial `token_budget` cap and NO silent discarding: every paper above the post-RRF
  relevance floor is either a direct hit, a cluster member, or listed under
  "Unclustered but relevant". Conductance is a diagnostic only (it decides cluster membership,
  never visibility). Each paper is printed exactly once; one pagination note closes the output.
- NO synthetic IDs: duplicates are merged strictly via `merge_paper_nodes` (`oa: > s2: > doris: > arxiv:`)
  and persisted back to `backend.register_alias_merge(canonical_id, merged_node)`.
- LSH buckets ONLY generate candidate pairs; every merge must pass explicit ID/DOI identity, or
  standalone version/Roman-numeral/part guards plus author/year consistency and exact 4-shingle
  Jaccard >= 0.80.
"""

from __future__ import annotations

import math
import random
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.contracts import CorpusBackend, PaperNode, compact_paper_ref, merge_paper_nodes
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
    unclustered: List[RankedPaper]  # relevant papers outside any cluster (never discarded)
    dedup_merges: List[Tuple[str, str]]  # (canonical_id, absorbed_id)
    lsh_candidate_pairs_checked: int
    truncated: bool
    truncation_notes: List[str]
    formatted_text: str
    trace_nodes: List[TraceNodeSnapshot] = field(default_factory=list)
    trace_edges: List[TraceEdgeSnapshot] = field(default_factory=list)
    trace_clusters: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def stripped_noise(self) -> List[RankedPaper]:
        """Backward-compatible view: Tool 1 no longer strips any paper above the relevance floor."""
        return []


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


_GUARD_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
_STANDALONE_NUM_RE = re.compile(r"\d+(?:\.\d+)*")
_VERSION_MARKER_RE = re.compile(r"v\d+(?:\.\d+)*")
# Trailing numeral glued to a name (`Llama2`, `GPT4`, `ColBERTv2`); digits INSIDE a name (`H2O`) never count
_TRAILING_NUM_NAME_RE = re.compile(r"[a-z]{2,}(\d+(?:\.\d+)*)")
_ROMAN_TOKENS: Set[str] = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"}
_ORDINAL_TOKENS: Set[str] = {
    "first", "second", "third", "fourth", "fifth", "one", "two", "three", "four", "five", "alpha", "beta",
}


def _version_markers(title: str) -> Counter:
    """
    Extract standalone version/part/edition markers from a title as a multiset:
    standalone numbers (`Llama 2`, `Study #3`, `2-bit`), `v1`/`v2.1`, trailing numerals glued to a
    name (`Llama2`, `ColBERTv2`), Roman numerals (`Part II`) and word ordinals (`Alpha`, `Second`).
    Alphanumeric names with internal digits (`H2O`, `S4D`, `2bit`) are NOT markers.
    """
    markers: Counter = Counter()
    for tok in _GUARD_TOKEN_RE.findall((title or "").lower()):
        if _STANDALONE_NUM_RE.fullmatch(tok):
            markers[("num", tok)] += 1
        elif _VERSION_MARKER_RE.fullmatch(tok):
            markers[("num", tok[1:])] += 1
        elif tok in _ROMAN_TOKENS:
            markers[("roman", tok)] += 1
        elif tok in _ORDINAL_TOKENS:
            markers[("ord", tok)] += 1
        else:
            m = _TRAILING_NUM_NAME_RE.fullmatch(tok)
            if m:
                markers[("num", m.group(1))] += 1
    return markers


def has_conflicting_version_or_part(title_a: str, title_b: str) -> bool:
    """
    Anti-false-merge guard for distinct works with near-identical titles:
    - Version / generation numbers: `v1` vs `v2`, `Llama 2` vs `Llama 3`, `Study #1` vs `Study #2`
    - Roman numeral parts: `Part I` vs `Part II`
    - Word ordinals / editions: `First` vs `Second`, `Alpha` vs `Beta`
    Only standalone markers count, so `H2O: Heavy-Hitter Oracle` vs `Heavy-Hitter Oracle` is
    not a conflict (the digit lives inside the name `H2O`).
    """
    return _version_markers(title_a) != _version_markers(title_b)


def _clean_doi(doi: Optional[str]) -> str:
    return (doi or "").lower().replace("https://doi.org/", "").replace("http://doi.org/", "").strip()


def shares_explicit_identity(node_a: PaperNode, node_b: PaperNode) -> Optional[str]:
    """Return `"id"` / `"doi"` when two records share a canonical ID/alias or an exact DOI, else None."""
    ids_a = {x.lower() for x in [node_a.paper_id, *node_a.aliases] if x}
    ids_b = {x.lower() for x in [node_b.paper_id, *node_b.aliases] if x}
    if ids_a & ids_b:
        return "id"
    doi_a, doi_b = _clean_doi(node_a.doi), _clean_doi(node_b.doi)
    if doi_a and doi_a == doi_b:
        return "doi"
    return None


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
    1. If explicit canonical ID / alias / DOI identity matches, accept (identity beats title drift,
       e.g. a same-DOI record whose title carries an extra number).
    2. Reject on any standalone numeric, version, Roman numeral, or ordinal marker discrepancy.
    3. Require author surname overlap (when both author lists present) and year gap <= 2 (when both years present).
    4. Require exact character 4-shingle Jaccard >= 0.80 on raw or content-compact normalized title.
    """
    if shares_explicit_identity(node_a, node_b):
        return True

    if has_conflicting_version_or_part(node_a.title, node_b.title):
        return False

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
        for item in sorted(bag):
            ref_df[item] += 1

    # Only references appearing in >= 2 bags can ever contribute to pairwise similarity
    external_shared_refs = sorted(
        r for r, count in ref_df.items() if count >= 2 and r not in local_citations
    )[:120]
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
        for item in sorted(bag):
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
            if s_cit < 0.08 and s_lex < 0.10:
                continue

            if any_refs and (cit_vecs[i] or cit_vecs[j]):
                w = 0.55 * s_cit + 0.45 * s_lex
            else:
                w = s_lex

            if w < 0.05:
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
    resolution: float = 0.8,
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


def partition_clusters_with_conductance(
    comm_map: Dict[int, int],
    adj: Dict[int, Dict[int, float]],
    *,
    min_cluster_size: int = 3,
    enable_cross_cluster_merge: bool = False,
) -> Tuple[List[Set[int]], List[int]]:
    """
    Turn Louvain communities into displayable clusters using conductance phi(C) as a diagnostic:
    1. Peel weakly attached boundary nodes whose removal substantially lowers cluster conductance.
    2. Optionally merge high-conductance split clusters (`enable_cross_cluster_merge=True`).
    3. Communities smaller than `min_cluster_size` (e.g. isolated singletons) are not clusters.

    Returns `(clusters, unclustered_indices)`. Nothing is discarded: peeled and isolated nodes are
    returned as `unclustered_indices` so the caller lists them as "Unclustered but relevant".
    """
    clusters_by_id: Dict[int, Set[int]] = defaultdict(set)
    for u, cid in comm_map.items():
        clusters_by_id[cid].add(u)

    loose: List[int] = []
    active_clusters: List[Set[int]] = []

    for cid in sorted(clusters_by_id):
        c_set = set(clusters_by_id[cid])
        while len(c_set) >= 3:
            curr_phi = compute_conductance(c_set, adj)
            if curr_phi <= 0.50:
                break
            worst_u: Optional[int] = None
            best_new_phi = curr_phi
            for u in sorted(c_set):
                deg_u = sum(adj[u].values())
                in_u = sum(w for v, w in adj[u].items() if v in c_set and v != u)
                if deg_u > 0 and (in_u / deg_u) < 0.20:
                    cand_phi = compute_conductance(c_set - {u}, adj)
                    if cand_phi < best_new_phi - 0.05:
                        best_new_phi = cand_phi
                        worst_u = u
            if worst_u is None:
                break
            c_set.remove(worst_u)
            loose.append(worst_u)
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

    final_clusters: List[Set[int]] = []
    for c_set in active_clusters:
        if len(c_set) >= max(2, min_cluster_size):
            final_clusters.append(c_set)
        else:
            loose.extend(c_set)
    return final_clusters, sorted(set(loose))


# --- High-Lift Phrase Extraction & Summary Helper ---

_URL_OR_EMAIL_RE = re.compile(
    r"(?:https?://|www\.)\S+|\S+@\S+|\b[\w.-]+\.(?:com|org|io|net|edu|html?)\b\S*",
    re.IGNORECASE,
)
# Split label text into phrase chunks at any punctuation except intra-word hyphens/underscores,
# so bigrams never span commas, parentheses, colons or sentence boundaries.
_PHRASE_CHUNK_SPLIT_RE = re.compile(r"[^\w\s-]+")
_LABEL_BOILERPLATE: Set[str] = {
    "et", "al", "https", "http", "www", "github", "gitlab", "com", "org", "io", "net", "html",
    "doi", "arxiv", "available", "code", "publicly", "url", "pdf", "abs", "preprint", "fig",
    "figure", "table", "section", "appendix", "papers", "results", "experiments", "experimental",
    "extensive", "significantly", "significant", "outperforms", "state", "art", "existing", "prior",
    "performance", "grows", "linearly", "widely", "recently", "however", "although", "despite",
    "furthermore", "moreover", "specifically", "particularly", "remain", "remains", "bottleneck",
}

_SURVEY_TITLE_MARKER_RE = re.compile(
    r"\b(?:surveys?|reviews?|overviews?|tutorials?)\b"
    r"|\ba comprehensive\b|\bsystematic literature\b",
    re.IGNORECASE,
)


def _is_survey_node(node: PaperNode) -> bool:
    return node.work_type == "review" or bool(_SURVEY_TITLE_MARKER_RE.search(node.title or ""))


_LABEL_BIGRAM_BONUS: float = 1.6
_LABEL_MIN_LIFT: float = 1.25


def _label_token_ok(tok: str) -> bool:
    return (
        len(tok) >= 2
        and not tok.isdigit()
        and tok not in _LEXICAL_STOPWORDS
        and tok not in _LABEL_BOILERPLATE
    )


def label_terms(text: str) -> Set[str]:
    """
    Candidate label terms of a text: clean unigrams plus bigrams of RAW-ADJACENT tokens
    (both tokens must be clean; a stopword, URL fragment, digit or boilerplate token between
    two words breaks the bigram instead of gluing non-adjacent words together).
    """
    terms: Set[str] = set()
    clean = _URL_OR_EMAIL_RE.sub(" , ", text or "")
    for chunk in _PHRASE_CHUNK_SPLIT_RE.split(clean.lower()):
        raw = _WORD_RE.findall(chunk)
        for k, tok in enumerate(raw):
            if not _label_token_ok(tok):
                continue
            terms.add(tok)
            if k + 1 < len(raw):
                nxt = raw[k + 1]
                if nxt != tok and _label_token_ok(nxt):
                    terms.add(f"{tok} {nxt}")
    return terms


def extract_lift_phrases(
    cluster_indices: Set[int],
    all_nodes: Sequence[PaperNode],
    top_k: int = 3,
    *,
    doc_terms: Optional[Sequence[Set[str]]] = None,
) -> List[str]:
    """
    Compute discriminative cluster phrases via Lift = P(term | C) / P(term | V), weighted by
    cluster document coverage, preferring adjacent-word bigrams. Terms must appear in >= 2 cluster
    papers (when the cluster has >= 2 papers) and terms covering more than half of a pool of
    >= 8 papers are skipped as non-discriminative; both constraints relax only if nothing survives.
    """
    n_total = len(all_nodes)
    n_cluster = len(cluster_indices)
    if n_total == 0 or n_cluster == 0:
        return []

    if doc_terms is None:
        doc_terms = [label_terms(f"{n.title}. {n.abstract or ''}") for n in all_nodes]

    pool_df: Counter[str] = Counter()
    cluster_df: Counter[str] = Counter()
    for idx, terms in enumerate(doc_terms):
        for term in terms:
            pool_df[term] += 1
            if idx in cluster_indices:
                cluster_df[term] += 1

    def _score(strict: bool) -> List[Tuple[float, str]]:
        min_df = 2 if (strict and n_cluster >= 2) else 1
        scored: List[Tuple[float, str]] = []
        for term, c_df in cluster_df.items():
            if c_df < min_df:
                continue
            p_in_c = c_df / n_cluster
            p_global = pool_df[term] / n_total
            if strict and n_total >= 8 and n_cluster < n_total and p_global > 0.5:
                continue
            lift = p_in_c / max(p_global, 1e-9)
            if strict and n_cluster < n_total and lift < _LABEL_MIN_LIFT:
                continue
            bigram_bonus = _LABEL_BIGRAM_BONUS if " " in term else 1.0
            scored.append((p_in_c * math.log(1.0 + lift) * bigram_bonus, term))
        scored.sort(key=lambda x: (-x[0], -len(x[1]), x[1]))
        return scored

    selected: List[str] = []
    covered_words: Set[str] = set()
    for strict in (True, False):
        for _score_val, phrase in _score(strict):
            words = set(phrase.split())
            # Avoid redundant unigram/bigram overlap so each label carries distinct signal
            if words & covered_words:
                continue
            selected.append(phrase)
            covered_words.update(words)
            if len(selected) >= top_k:
                return selected
        if selected:
            break
    return selected


_CONTRIBUTION_CUE_RE = re.compile(
    r"\b(?:we\s+(?:propose|present|introduce|develop|design|discover|formulate|build|construct|study|show)"
    r"|this\s+(?:paper|work|study|article)"
    r"|in\s+this\s+(?:paper|work|study)"
    r"|our\s+(?:method|approach|framework|algorithm|model|system|scheme))\b",
    re.IGNORECASE,
)


def _split_abstract_sentences(text: str) -> List[str]:
    sentences: List[str] = []
    start = 0
    for boundary in _SENT_SPLIT_RE.finditer(text):
        prefix = text[start : boundary.start()]
        if re.search(r"\b(?:et al|e\.g|i\.e|fig|eq|sec|dr|prof|vs|resp|[A-Z])\.$", prefix, re.I):
            continue
        seg = prefix.strip()
        if seg:
            sentences.append(seg)
        start = boundary.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def one_sentence_summary(abstract: str) -> str:
    """Extract a clean single-sentence contribution summary from abstract without arbitrary token caps."""
    clean = " ".join((abstract or "").split())
    if not clean:
        return ""
    sentences = _split_abstract_sentences(clean)
    if not sentences:
        return ""
    if _CONTRIBUTION_CUE_RE.search(sentences[0]):
        return sentences[0]
    for sent in sentences[1:5]:
        if _CONTRIBUTION_CUE_RE.search(sent):
            return sent
    if len(sentences) >= 2 and len(sentences[0]) < 85:
        for sent in sentences[1:3]:
            low = sent.lower()
            if any(cue in low for cue in ("we ", "present", "propose", "introduce", "discover")):
                return sent
    return sentences[0]


# --- Main Entry Point for Tool 1 ---

_DIRECT_HIT_COUNT = 6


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
    min_cluster_size: int = 3,
) -> SearchClusterOutput:
    """
    Execute Tool 1 (`search_and_cluster`):
    1. Retrieve per-query candidates from `backend.search_papers`, fuse via cross-channel RRF,
       and prune tail noise strictly on post-RRF fused score (the number pruned is reported).
    2. Run 4-shingle + 64-dim MinHash + 16x4 LSH candidate generation followed by explicit
       ID/DOI identity or exact Jaccard >= 0.80 + version/Roman/part/author verification; merge via
       `merge_paper_nodes` and persist via `backend.register_alias_merge` (zero synthetic IDs).
    3. Build hybrid citation-IDF + lexical TF-IDF similarity graph, partition deterministically
       with fixed-seed Louvain (`seed=42`), and use conductance `phi(C)` to decide cluster
       membership; loosely attached / isolated papers become "Unclustered but relevant".
    4. Format Dual-Channel Anti-Miss output: Top-6 Direct Hits + Clusters + Unclustered list, each
       paper printed exactly once, with a single pagination note at the end.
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
            unclustered=[],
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
            truncation_notes.append(f"search {q_str!r} fetched {res.fetched_count}/{est_str}")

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
            unclustered=[],
            dedup_merges=[],
            lsh_candidate_pairs_checked=0,
            truncated=truncated_any,
            truncation_notes=truncation_notes,
            formatted_text=msg,
        )

    rrf_floor = 1.0 / (rrf_k + single_query_rank_cap)
    pre_dedup_ids: List[str] = []
    below_floor = 0
    for pid, q_ranks in ranks_by_id.items():
        score = sum(1.0 / (rrf_k + r) for r in q_ranks.values())
        if score >= rrf_floor - 1e-12:
            pre_dedup_ids.append(pid)
        else:
            below_floor += 1
    if below_floor:
        truncated_any = True
        truncation_notes.append(
            f"{below_floor} result(s) matched by only one query at rank >{single_query_rank_cap} "
            "were omitted by the relevance floor"
        )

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
    cluster_index_sets, unclustered_indices = partition_clusters_with_conductance(
        raw_comm_map,
        adj,
        min_cluster_size=min_cluster_size,
        enable_cross_cluster_merge=enable_cross_cluster_merge,
    )

    # Order clusters by top-3 cumulative RRF relevance
    def _cluster_sort_key(c_indices: Set[int]) -> Tuple[float, int, int]:
        top_scores = sorted((ranked_papers[idx].rrf_score for idx in c_indices), reverse=True)[:3]
        return (-sum(top_scores), -len(c_indices), min(c_indices))

    cluster_index_sets.sort(key=_cluster_sort_key)

    direct_hits = ranked_papers[: min(_DIRECT_HIT_COUNT, len(ranked_papers))]
    direct_hit_ids = {rp.node.paper_id for rp in direct_hits}

    doc_terms = [label_terms(f"{n.title}. {n.abstract or ''}") for n in deduped_nodes]
    clusters_out: List[PaperCluster] = []
    node_to_cluster_id: Dict[str, int] = {}
    anchor_ids: Set[str] = set()
    hidden_notes: List[str] = []

    for cid_zero, c_indices in enumerate(cluster_index_sets, start=1):
        phi = round(compute_conductance(c_indices, adj), 4)
        phrases = extract_lift_phrases(c_indices, deduped_nodes, top_k=3, doc_terms=doc_terms)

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
            raw_central = 0.65 * (in_deg / max_in_deg) + 0.35 * cite_norm
            if _is_survey_node(ranked_papers[idx].node):
                raw_central *= 0.55
            ranked_papers[idx].centrality_score = round(raw_central, 4)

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

        # Members already printed as direct hits are referenced by rank, never re-listed
        anchors = [a for a in (anchor_central, anchor_relevant) if a is not None]
        non_dh_anchors = [a for a in anchors if a.node.paper_id not in direct_hit_ids]
        non_dh_anchor_ids = {a.node.paper_id for a in non_dh_anchors}
        ordered = non_dh_anchors + [
            rp
            for rp in members_by_rrf
            if rp.node.paper_id not in direct_hit_ids and rp.node.paper_id not in non_dh_anchor_ids
        ]
        displayed = ordered[: max(effective_top_n, len(non_dh_anchors))]
        remaining = max(0, len(ordered) - len(displayed))
        if remaining > 0:
            truncated_any = True
            hidden_notes.append(f"C{cid_zero}: {remaining} more member(s) not shown")

        for rp in members_by_rrf:
            node_to_cluster_id[rp.node.paper_id] = cid_zero
        for a in anchors:
            anchor_ids.add(a.node.paper_id)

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

    unclustered = [ranked_papers[idx] for idx in unclustered_indices]
    unclustered.sort(key=lambda rp: (-rp.rrf_score, -rp.node.cited_by_count, rp.node.paper_id))
    unclustered_listable = [rp for rp in unclustered if rp.node.paper_id not in direct_hit_ids]
    unclustered_cap = max(10, 2 * effective_top_n)
    unclustered_shown = unclustered_listable[:unclustered_cap]
    unclustered_hidden = len(unclustered_listable) - len(unclustered_shown)
    if unclustered_hidden > 0:
        truncated_any = True
        hidden_notes.append(f"unclustered: {unclustered_hidden} more not shown")
    truncation_notes.extend(hidden_notes)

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
        unclustered_shown=unclustered_shown,
        unclustered_total=len(unclustered_listable),
        truncation_notes=truncation_notes,
        has_hidden_members=bool(hidden_notes),
    )

    return SearchClusterOutput(
        queries=cleaned_queries,
        top_n_per_cluster=effective_top_n,
        direct_hits=direct_hits,
        clusters=clusters_out,
        unclustered=unclustered,
        dedup_merges=dedup_merges,
        lsh_candidate_pairs_checked=len(lsh_pairs),
        truncated=truncated_any,
        truncation_notes=truncation_notes,
        formatted_text=formatted,
        trace_nodes=trace_nodes,
        trace_edges=trace_edges,
        trace_clusters=trace_clusters,
    )


def _paper_line(node: PaperNode) -> str:
    """Canonical one-line paper rendering: `[paper_id] Title (year, cited by K)`."""
    title = " ".join((node.title or "(untitled)").split())
    year = node.year if node.year else "n.d."
    survey_tag = " [survey]" if _is_survey_node(node) else ""
    return f"[{node.paper_id}] {title} ({year}, cited by {node.cited_by_count}){survey_tag} | {compact_paper_ref(node)}"


def _format_search_cluster_output(
    queries: Sequence[str],
    total_unique: int,
    dedup_merges: Sequence[Tuple[str, str]],
    direct_hits: Sequence[RankedPaper],
    clusters: Sequence[PaperCluster],
    unclustered_shown: Sequence[RankedPaper],
    unclustered_total: int,
    truncation_notes: Sequence[str],
    has_hidden_members: bool = False,
) -> str:
    """
    Agent-facing compact text. Every paper appears exactly once; anchors keep the
    `Centrality Anchor: [id]` / `Query-Top Anchor: [id]` form on whichever line they are printed.
    """
    dh_rank = {rp.node.paper_id: rank for rank, rp in enumerate(direct_hits, start=1)}
    anchor_label: Dict[str, str] = {}
    cluster_of: Dict[str, int] = {}
    for c in clusters:
        for rp in c.members:
            cluster_of[rp.node.paper_id] = c.cluster_id
        if c.anchor_central is not None:
            anchor_label[c.anchor_central.node.paper_id] = "Centrality Anchor"
        if c.anchor_relevant is not None:
            anchor_label.setdefault(c.anchor_relevant.node.paper_id, "Query-Top Anchor")

    merged_str = f", {len(dedup_merges)} duplicate record(s) merged" if dedup_merges else ""
    lines: List[str] = [
        f"=== Search & Cluster: {total_unique} unique papers from {len(queries)} queries{merged_str} ===",
        "",
        f"## Top direct hits ({len(direct_hits)})",
    ]
    for rank, rp in enumerate(direct_hits, start=1):
        pid = rp.node.paper_id
        prefix = ""
        if pid in anchor_label:
            prefix = f"C{cluster_of[pid]} {anchor_label[pid]}: "
        elif pid in cluster_of:
            prefix = f"C{cluster_of[pid]}: "
        lines.append(f"{rank}. {prefix}{_paper_line(rp.node)}")
        summary = one_sentence_summary(rp.node.abstract)
        code_hint = f" (Code: {rp.node.code_urls[0]})" if rp.node.code_urls else ""
        if summary:
            lines.append(f"   {summary}{code_hint}")
        elif code_hint:
            lines.append(f"   Code: {rp.node.code_urls[0]}")

    if clusters:
        lines.append("")
        lines.append(f"## Clusters ({len(clusters)})")
        for c in clusters:
            label = "; ".join(c.lift_phrases) if c.lift_phrases else "(no distinctive terms)"
            lines.append(f"C{c.cluster_id} ({len(c.members)} papers): {label}")
            dh_in_c = sorted(dh_rank[rp.node.paper_id] for rp in c.members if rp.node.paper_id in dh_rank)
            if dh_in_c:
                lines.append(f"  includes direct hit(s) #{', #'.join(str(r) for r in dh_in_c)}")
            for rp in c.displayed_members:
                role = anchor_label.get(rp.node.paper_id)
                role_str = f"{role}: " if role else ""
                lines.append(f"  - {role_str}{_paper_line(rp.node)}")

    if unclustered_total:
        lines.append("")
        lines.append(f"## Unclustered but relevant ({unclustered_total})")
        for rp in unclustered_shown:
            lines.append(f"- {_paper_line(rp.node)}")

    if truncation_notes:
        hint = (
            " (raise top_n_per_cluster or pass an anchor ID to expand_by_coupling)"
            if has_hidden_members
            else ""
        )
        lines.append("")
        lines.append(f"Pagination/Truncation Note: {'; '.join(truncation_notes)}{hint}")

    return "\n".join(lines)
