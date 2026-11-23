"""
Tool 3 Algorithm: Section-Role Heuristic Weighted BM25 Evidence Localization,
4-Shingle Snippet Deduplication, and Honest Three-State Packaging (`src/algorithms/section_locator.py`).

Design Red Lines Enforced:
- Consumes ONLY normalized `SectionPassage` lists from `CorpusBackend.get_paper_passages`
  (HTML/S2ORC parsing belongs exclusively to Track A backends).
- Strictly bounded to cross-candidate condition verification: extracts at most 1-2 short
  verbatim snippets per `(paper_id, condition)` and hands off deep single-paper reading via `paper_url`.
- Never conflates lexical non-match with factual absence: explicitly distinguishes
  `MATCH_FOUND`, `NO_MATCH_IN_FULLTEXT`, and `ABSTRACT_ONLY_NO_MATCH`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.contracts import (
    ConditionEvidenceResult,
    CorpusBackend,
    EvidenceSnippet,
    EvidenceStatus,
    PaperNode,
    PassageSourceScope,
    SectionPassage,
    SectionRole,
    build_paper_url,
)
from src.trace_logger import TraceNodeSnapshot

SECTION_ROLE_WEIGHTS: Dict[SectionRole, float] = {
    SectionRole.METHOD: 1.2,
    SectionRole.EXPERIMENTS: 1.2,
    SectionRole.RELATED_WORK: 0.6,
    SectionRole.ABSTRACT_CONCLUSION: 1.0,
    SectionRole.OTHER: 1.0,
}

RELATED_WORK_CAUTION = (
    "CAUTION: Matched in Related Work — verify whether this describes prior baselines "
    "rather than this paper's own method/experiments."
)
NEGATION_OR_DEFERRAL_CAUTION = (
    "CAUTION: Snippet contains explicit negation or future-work deferral near matched terms."
)
_NEGATION_DEFERRAL_RE = re.compile(
    r"\b(?:is\s+not|are\s+not|not\s+training-free|left\s+to\s+future\s+work|leave\s+.*\s+future\s+work)\b",
    re.IGNORECASE,
)

_RAW_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_ATOM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
_DISJUNCTION_SPLIT_RE = re.compile(r"\s+(?:or|OR)\s+|\s*\|\s*|\s+/\s+")

_QUERY_FILLER_WORDS: Set[str] = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "of",
    "in",
    "on",
    "to",
    "for",
    "and",
    "or",
    "with",
    "by",
    "as",
    "at",
    "from",
    "into",
    "that",
    "this",
    "these",
    "those",
    "it",
    "its",
    "we",
    "our",
    "their",
    "whether",
    "does",
    "do",
    "did",
    "has",
    "have",
    "had",
    "can",
    "using",
    "via",
    "based",
    "paper",
    "method",
    "model",
    "approach",
    "provide",
    "provides",
    "report",
    "reports",
    "include",
    "includes",
    "support",
    "supports",
}

# Modifier words excluded from mandatory coverage count ONLY when more specific terms exist
_WEAK_MODIFIER_WORDS: Set[str] = {
    "without",
    "no",
    "not",
    "zero",
    "free",
    "end",
    "low",
    "high",
    "fast",
    "real",
    "time",
}


@dataclass
class UnavailablePaperRecord:
    """Paper for which neither full text nor abstract could be searched."""

    paper_id: str
    paper_title: str
    paper_url: str
    reason: str = "no_text_available"
    is_error: bool = False


@dataclass
class LocateEvidenceOutput:
    paper_ids: List[str]
    conditions: List[str]
    enable_section_weights: bool
    results: List[ConditionEvidenceResult]
    status_summary: Dict[str, int]
    truncated: bool
    truncation_notes: List[str]
    formatted_text: str
    trace_nodes: List[TraceNodeSnapshot] = field(default_factory=list)
    unavailable_papers: List[UnavailablePaperRecord] = field(default_factory=list)
    verified_paper_ids: List[str] = field(default_factory=list)
    scope_counts: Dict[str, int] = field(default_factory=dict)
    partial_error: Optional[str] = None


# --- Section Role Classification ---


def classify_section_role(section_title: str) -> SectionRole:
    """Heuristically classify normalized section title into `SectionRole`."""
    low = " ".join(_ATOM_TOKEN_RE.findall((section_title or "").lower()))
    if not low:
        return SectionRole.OTHER

    if any(
        kw in low
        for kw in (
            "related work",
            "prior work",
            "previous work",
            "literature review",
            "background and related",
        )
    ):
        return SectionRole.RELATED_WORK

    if any(
        kw in low
        for kw in (
            "abstract",
            "conclusion",
            "concluding",
            "summary",
            "discussion",
            "limitation",
            "future work",
        )
    ):
        return SectionRole.ABSTRACT_CONCLUSION

    if any(
        kw in low
        for kw in (
            "experiment",
            "evaluation",
            "empirical",
            "benchmark",
            "ablation",
            "result",
            "throughput",
            "latency",
            "performance",
            "case stud",
        )
    ):
        return SectionRole.EXPERIMENTS

    if any(
        kw in low
        for kw in (
            "method",
            "methodology",
            "approach",
            "algorithm",
            "framework",
            "architecture",
            "formulation",
            "proposed",
            "design",
            "mechanism",
            "routing",
            "tracking",
            "eviction",
            "quantization",
            "calibration",
        )
    ):
        return SectionRole.METHOD

    return SectionRole.OTHER


# --- Light Stemming, Shingling & Passage Windowing ---


def _light_stem(word: str) -> str:
    """Conservative deterministic suffix stripper for English technical terms."""
    w = word.lower()
    if len(w) <= 3 or any(ch.isdigit() for ch in w):
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    for suffix in ("ization", "isation", "ational", "fulness", "ousness"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)] + ("iz" if "iz" in suffix or "is" in suffix else "")
    for suffix in ("ingly", "edly"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    for suffix in ("ation", "ition", "ment", "ness"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    for suffix in ("ing", "ers", "ed", "es"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            stem = w[: -len(suffix)]
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            return stem
    if w.endswith("e") and len(w) >= 5 and not w.endswith(("ee", "le")):
        return w[:-1]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) >= 4:
        return w[:-1]
    return w


def _tokenize_for_bm25(text: str) -> Tuple[List[str], Set[str]]:
    """
    Return `(bm25_terms, atomic_stems)`.
    - `bm25_terms` includes atomic stems AND joined hyphenated compounds (e.g. `finetun`, `trainingfre`)
      so `"fine-tuning"` matches `"fine-tune"` AND `"wall-clock"` matches `"wall clock"`.
    - `atomic_stems` holds normalized atomic stems for coverage checking.
    """
    raw_tokens = _RAW_TOKEN_RE.findall((text or "").lower())
    bm25_terms: List[str] = []
    atomic_stems: Set[str] = set()

    for tok in raw_tokens:
        if "-" in tok:
            parts = [p for p in tok.split("-") if p]
            joined = "".join(parts)
            joined_stem = _light_stem(joined)
            bm25_terms.append(joined_stem)
            for p in parts:
                if p not in _QUERY_FILLER_WORDS:
                    ps = _light_stem(p)
                    bm25_terms.append(ps)
                    atomic_stems.add(ps)
            atomic_stems.add(joined_stem)
        else:
            if tok in _QUERY_FILLER_WORDS:
                continue
            st = _light_stem(tok)
            bm25_terms.append(st)
            atomic_stems.add(st)

    return bm25_terms, atomic_stems


def _extract_query_clause_terms(clause: str) -> Tuple[List[str], Set[str]]:
    """
    Extract `(bm25_query_terms, mandatory_coverage_groups)` where each hyphenated token
    can be satisfied either by its joined stem (e.g. `finetun`) OR all of its sub-stems.
    """
    raw_tokens = _RAW_TOKEN_RE.findall((clause or "").lower())
    bm25_q: List[str] = []
    # Represent each query concept as a set of acceptable stem alternatives (OR within concept)
    concept_groups: List[Tuple[str, Set[str]]] = []

    for tok in raw_tokens:
        if "-" in tok:
            parts = [p for p in tok.split("-") if p]
            joined_stem = _light_stem("".join(parts))
            bm25_q.append(joined_stem)
            part_stems = [_light_stem(p) for p in parts if p not in _QUERY_FILLER_WORDS]
            bm25_q.extend(part_stems)
            # Accept joined stem OR primary non-weak part stem if compound has hyphen variation
            alts = {joined_stem}
            strong_parts = [ps for p, ps in zip(parts, [_light_stem(x) for x in parts]) if p not in _WEAK_MODIFIER_WORDS and p not in _QUERY_FILLER_WORDS]
            if len(strong_parts) == 1 and len(parts) == 2 and any(p in _WEAK_MODIFIER_WORDS for p in parts):
                # e.g. "fine-tuning" -> joined `finetun` (do NOT allow bare `free` in `training-free` alone!)
                pass
            elif len(parts) >= 2 and all(p not in _WEAK_MODIFIER_WORDS for p in parts):
                # e.g. "wall-clock" -> accept `wallclock` OR `wall` (when `clock` also present handled below)
                pass
            concept_groups.append((tok, alts | (set(part_stems) if len(part_stems) == 1 else set())))
        else:
            if tok in _QUERY_FILLER_WORDS:
                continue
            st = _light_stem(tok)
            bm25_q.append(st)
            concept_groups.append((tok, {st}))

    # Filter weak modifiers (`without`, `no`, `zero`, `free`) ONLY if stronger concepts exist
    strong_groups = [
        (raw, alts) for raw, alts in concept_groups if raw not in _WEAK_MODIFIER_WORDS
    ]
    effective_groups = strong_groups if strong_groups else concept_groups

    # Flatten each concept group: for hyphenated words like "wall-clock", check joined stem OR all sub-parts
    mandatory_keys: Set[str] = set()
    for raw, _alts in effective_groups:
        mandatory_keys.add(raw)
    return bm25_q, mandatory_keys


def _count_matched_concepts(clause: str, doc_stems: Set[str]) -> Tuple[int, int]:
    """
    Return `(matched_units, total_units)` for a query clause against `doc_stems`.
    An exact multi-part hyphenated technical compound match (e.g. `training-free`, `zero-shot`,
    `wall-clock`, `on-chip`) counts as a 2-unit phrase hit so synonymous condition phrasings
    like `"training-free without fine-tuning"` match `"strictly training-free"` while single-word
    false overlaps like `"budget"` in `"privacy budget"` remain rejected.
    """
    raw_tokens = _RAW_TOKEN_RE.findall((clause or "").lower())
    # Each entry: (raw_token, matched_units, total_units, is_weak)
    entries: List[Tuple[str, int, int, bool]] = []

    for tok in raw_tokens:
        if "-" in tok:
            parts = [p for p in tok.split("-") if p and p not in _QUERY_FILLER_WORDS]
            joined_stem = _light_stem("".join(tok.split("-")))
            part_stems = [_light_stem(p) for p in parts]
            exact_compound = joined_stem in doc_stems or (
                len(part_stems) >= 2 and all(ps in doc_stems for ps in part_stems)
            )
            is_weak = all(p in _WEAK_MODIFIER_WORDS for p in tok.split("-") if p)
            if exact_compound:
                entries.append((tok, 2, 2, is_weak))
            else:
                entries.append((tok, 0, 1, is_weak))
        else:
            if tok in _QUERY_FILLER_WORDS:
                continue
            st = _light_stem(tok)
            is_weak = tok in _WEAK_MODIFIER_WORDS
            entries.append((tok, 1 if st in doc_stems else 0, 1, is_weak))

    strong = [e for e in entries if not e[3]]
    active = strong if strong else entries
    if not active:
        return 0, 0
    hits = sum(e[1] for e in active)
    tot = sum(e[2] for e in active)
    return hits, tot


def _passes_coverage(matched: int, total: int) -> bool:
    if total <= 0 or matched <= 0:
        return False
    if total == 1:
        return matched >= 1
    if total == 2:
        return matched >= 2
    return matched >= max(2, math.ceil(0.60 * total))


@dataclass
class _CandidateWindow:
    section_title: str
    section_role: SectionRole
    source_scope: PassageSourceScope
    text: str
    bm25_terms: List[str]
    doc_stems: Set[str]


def _segment_passage_into_windows(
    passage: SectionPassage,
    max_window_chars: int = 420,
) -> List[_CandidateWindow]:
    """
    Keep short passages intact verbatim; split long full-text paragraphs into tight
    1-2 sentence windows so `locate_evidence` never dumps entire sections.
    """
    role = classify_section_role(passage.section_title)
    clean_text = " ".join((passage.text or "").split()).strip()
    if not clean_text:
        return []

    raw_windows: List[str] = []
    if len(clean_text) <= max_window_chars:
        raw_windows.append(clean_text)
    else:
        sentences = [s.strip() for s in _SENT_BOUNDARY_RE.split(clean_text) if s.strip()]
        if len(sentences) <= 1:
            # Hard-slice very long run-on block cleanly on word boundaries
            words = clean_text.split()
            chunk: List[str] = []
            curr_len = 0
            for w in words:
                if curr_len + len(w) + 1 > max_window_chars and chunk:
                    raw_windows.append(" ".join(chunk) + " ...")
                    chunk = chunk[-8:]  # small overlap
                    curr_len = sum(len(x) + 1 for x in chunk)
                chunk.append(w)
                curr_len += len(w) + 1
            if chunk:
                raw_windows.append(" ".join(chunk))
        else:
            idx = 0
            while idx < len(sentences):
                win = sentences[idx]
                if idx + 1 < len(sentences) and len(win) + 1 + len(sentences[idx + 1]) <= max_window_chars:
                    win = f"{win} {sentences[idx + 1]}"
                if len(win) > max_window_chars:
                    win = win[: max_window_chars - 4].rsplit(" ", 1)[0] + " ..."
                raw_windows.append(win)
                idx += 1

    title_terms, title_stems = _tokenize_for_bm25(passage.section_title)
    out: List[_CandidateWindow] = []
    for w_text in raw_windows:
        body_terms, body_stems = _tokenize_for_bm25(w_text)
        # Lightly include section heading stems so e.g. §3 "without Training" + body aids recall
        combined_terms = [*body_terms, *body_terms, *title_terms]
        combined_stems = body_stems | title_stems
        out.append(
            _CandidateWindow(
                section_title=passage.section_title,
                section_role=role,
                source_scope=passage.source_scope,
                text=w_text,
                bm25_terms=combined_terms,
                doc_stems=combined_stems,
            )
        )
    return out


def _char_4shingles(text: str) -> Set[str]:
    norm = "".join(_ATOM_TOKEN_RE.findall((text or "").lower()))
    if not norm:
        return set()
    if len(norm) <= 4:
        return {norm}
    return {norm[i : i + 4] for i in range(len(norm) - 3)}


def _is_redundant_snippet(cand_text: str, selected_texts: Sequence[str]) -> bool:
    sh_cand = _char_4shingles(cand_text)
    if not sh_cand:
        return True
    for prev in selected_texts:
        sh_prev = _char_4shingles(prev)
        if not sh_prev:
            continue
        inter = len(sh_cand & sh_prev)
        union = len(sh_cand | sh_prev)
        jaccard = inter / union if union else 0.0
        containment = inter / min(len(sh_cand), len(sh_prev))
        if jaccard >= 0.50 or containment >= 0.70:
            return True
    return False


# --- Core Paper-Level Localization ---


def locate_evidence_in_passages(
    paper_id: str,
    paper_title: str,
    paper_url: str,
    passages: Sequence[SectionPassage],
    conditions: Sequence[str],
    *,
    enable_section_weights: bool = True,
    max_snippets_per_condition: int = 2,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    pool_df: Optional[Counter[str]] = None,
    pool_n_win: Optional[int] = None,
    pool_avgdl: Optional[float] = None,
) -> List[ConditionEvidenceResult]:
    """
    Score normalized `SectionPassage` items for a single paper across multiple conditions
    using Okapi BM25 * SectionRole multiplier + 4-shingle deduplication.
    """
    has_fulltext = any(p.source_scope == PassageSourceScope.FULLTEXT for p in passages)
    default_scope = (
        PassageSourceScope.FULLTEXT if has_fulltext else PassageSourceScope.ABSTRACT_FALLBACK
    )
    default_miss_status = (
        EvidenceStatus.NO_MATCH_IN_FULLTEXT
        if has_fulltext
        else EvidenceStatus.ABSTRACT_ONLY_NO_MATCH
    )

    windows: List[_CandidateWindow] = []
    for p in passages:
        windows.extend(_segment_passage_into_windows(p))

    if not windows:
        # Never fabricate `ABSTRACT_ONLY_NO_MATCH` when zero searchable text exists.
        return []

    # Use shared candidate-pool BM25 statistics when available; otherwise smooth local window stats
    win_tf: List[Counter[str]] = [Counter(w.bm25_terms) for w in windows]
    win_lens: List[int] = [max(1, len(w.bm25_terms)) for w in windows]
    if pool_df is not None and pool_n_win and pool_avgdl:
        df = pool_df
        n_win = pool_n_win
        avgdl = pool_avgdl
    else:
        n_win = len(windows)
        avgdl = sum(win_lens) / n_win
        df = Counter()
        for tf_map in win_tf:
            for term in tf_map:
                df[term] += 1

    results: List[ConditionEvidenceResult] = []
    cap = max(1, min(2, int(max_snippets_per_condition)))

    for cond in conditions:
        clauses = [c.strip() for c in _DISJUNCTION_SPLIT_RE.split(cond or "") if c.strip()]
        if not clauses:
            results.append(
                ConditionEvidenceResult(
                    paper_id=paper_id,
                    paper_title=paper_title,
                    paper_url=paper_url,
                    condition=cond,
                    status=default_miss_status,
                    source_scope=default_scope,
                    snippets=[],
                )
            )
            continue

        scored_windows: List[Tuple[float, int, _CandidateWindow]] = []
        for w_idx, win in enumerate(windows):
            best_clause_bm25 = 0.0
            for clause in clauses:
                matched_c, total_c = _count_matched_concepts(clause, win.doc_stems)
                if not _passes_coverage(matched_c, total_c):
                    continue
                q_terms, _ = _extract_query_clause_terms(clause)
                tf_map = win_tf[w_idx]
                dl = win_lens[w_idx]
                bm25_raw = 0.0
                for qt in dict.fromkeys(q_terms):
                    f = tf_map.get(qt, 0)
                    if f <= 0:
                        continue
                    df_qt = df.get(qt, 1)
                    # Virtual background smoothing prevents main contribution terms repeated across
                    # sections of a single paper from collapsing to near-zero IDF
                    n_eff = max(n_win + 4, 2 * df_qt + 2)
                    idf = math.log(1.0 + (n_eff - df_qt + 0.5) / (df_qt + 0.5)) + 0.35
                    denom = f + bm25_k1 * (1.0 - bm25_b + bm25_b * (dl / avgdl))
                    bm25_raw += idf * (f * (bm25_k1 + 1.0)) / denom
                cov_ratio = matched_c / max(1, total_c)
                clause_score = bm25_raw * (0.75 + 0.25 * cov_ratio)
                if clause_score > best_clause_bm25:
                    best_clause_bm25 = clause_score

            if best_clause_bm25 <= 0.0:
                continue

            role_mult = SECTION_ROLE_WEIGHTS[win.section_role] if enable_section_weights else 1.0
            final_score = best_clause_bm25 * role_mult
            scored_windows.append((final_score, w_idx, win))

        scored_windows.sort(key=lambda x: (-x[0], x[1]))

        selected_snippets: List[EvidenceSnippet] = []
        selected_texts: List[str] = []
        top_score = scored_windows[0][0] if scored_windows else 0.0

        for sc, _w_idx, win in scored_windows:
            if len(selected_snippets) >= cap:
                break
            if selected_snippets:
                contrasts_related_work = (
                    selected_snippets[0].section_role == SectionRole.RELATED_WORK
                    and win.section_role in (SectionRole.METHOD, SectionRole.EXPERIMENTS)
                )
                if sc < 0.45 * top_score and not contrasts_related_work:
                    continue
                if _is_redundant_snippet(win.text, selected_texts):
                    continue

            notes: List[str] = []
            if win.section_role == SectionRole.RELATED_WORK:
                notes.append(RELATED_WORK_CAUTION)
            if _NEGATION_DEFERRAL_RE.search(win.text):
                notes.append(NEGATION_OR_DEFERRAL_CAUTION)
            caution = " ".join(notes)

            selected_snippets.append(
                EvidenceSnippet(
                    section_title=win.section_title,
                    section_role=win.section_role,
                    text=win.text,
                    score=round(sc, 4),
                    caution_note=caution,
                )
            )
            selected_texts.append(win.text)

        if selected_snippets:
            res_scope = (
                PassageSourceScope.FULLTEXT
                if has_fulltext
                else PassageSourceScope.ABSTRACT_FALLBACK
            )
            results.append(
                ConditionEvidenceResult(
                    paper_id=paper_id,
                    paper_title=paper_title,
                    paper_url=paper_url,
                    condition=cond,
                    status=EvidenceStatus.MATCH_FOUND,
                    source_scope=res_scope,
                    snippets=selected_snippets,
                )
            )
        else:
            results.append(
                ConditionEvidenceResult(
                    paper_id=paper_id,
                    paper_title=paper_title,
                    paper_url=paper_url,
                    condition=cond,
                    status=default_miss_status,
                    source_scope=default_scope,
                    snippets=[],
                )
            )

    return results


def score_paper_by_evidence(results: Sequence[ConditionEvidenceResult]) -> float:
    """
    Aggregate top snippet scores across conditions for deterministic document reranking
    ablation (discounting Related-Work / negated caution matches).
    """
    total = 0.0
    for r in results:
        if r.status == EvidenceStatus.MATCH_FOUND and r.snippets:
            top = r.snippets[0]
            discount = 0.35 if top.caution_note else 1.0
            total += top.score * discount
    return round(total, 4)


# --- Main Entry Point for Tool 3 ---


def locate_evidence(
    backend: CorpusBackend,
    paper_ids: Sequence[str],
    conditions: Sequence[str],
    *,
    enable_section_weights: bool = True,
    max_snippets_per_condition: int = 2,
) -> LocateEvidenceOutput:
    """
    Execute Tool 3 (`locate_evidence`):
    Horizontally verify `conditions` across candidate `paper_ids`, returning at most 1-2
    short verbatim snippets per `(paper_id, condition)` with honest three-state status
    (`MATCH_FOUND`, `NO_MATCH_IN_FULLTEXT`, `ABSTRACT_ONLY_NO_MATCH`) and `paper_url` handoff.
    """
    clean_pids = list(dict.fromkeys(p.strip() for p in (paper_ids or []) if p and p.strip()))
    clean_conds = list(dict.fromkeys(c.strip() for c in (conditions or []) if c and c.strip()))

    if not clean_pids or not clean_conds:
        msg = "Both `paper_ids` and `conditions` must be non-empty lists."
        return LocateEvidenceOutput(
            paper_ids=clean_pids,
            conditions=clean_conds,
            enable_section_weights=enable_section_weights,
            results=[],
            status_summary={},
            truncated=False,
            truncation_notes=[],
            formatted_text=msg,
        )

    batch_meta = backend.get_papers_batch(clean_pids)
    unresolved = [pid for pid in clean_pids if pid not in batch_meta]
    resolved_fallback = backend.resolve_papers(unresolved) if unresolved else {}

    all_results: List[ConditionEvidenceResult] = []
    unavailable_papers: List[UnavailablePaperRecord] = []
    verified_paper_ids: List[str] = []
    scope_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    truncated_any = False
    truncation_notes: List[str] = []
    trace_nodes: List[TraceNodeSnapshot] = []
    first_exc: Optional[Exception] = None
    error_messages: List[str] = []

    # Fetch passages across the batch first, separating fulltext / abstract_fallback / no_text / error
    paper_records: List[Tuple[str, str, str, Optional[PaperNode], Sequence[SectionPassage]]] = []
    pool_df: Counter[str] = Counter()
    total_win_len = 0
    pool_n_win = 0

    for raw_pid in clean_pids:
        meta: Optional[PaperNode] = batch_meta.get(raw_pid) or resolved_fallback.get(raw_pid)
        canonical_pid = meta.paper_id if meta else raw_pid
        title = meta.title if meta and meta.title else canonical_pid
        url = (
            meta.paper_url
            if meta and meta.paper_url
            else build_paper_url(canonical_pid, meta.aliases if meta else (), meta.doi if meta else None)
        )

        try:
            passage_res = backend.get_paper_passages(canonical_pid)
        except Exception as exc:
            if first_exc is None:
                first_exc = exc
            err_reason = f"backend_error: {exc}"
            error_messages.append(f"{canonical_pid}: {exc}")
            unavailable_papers.append(
                UnavailablePaperRecord(
                    paper_id=canonical_pid,
                    paper_title=title,
                    paper_url=url,
                    reason=err_reason,
                    is_error=True,
                )
            )
            scope_counts["unavailable"] += 1
            trace_nodes.append(
                TraceNodeSnapshot(
                    paper_id=canonical_pid,
                    title=title,
                    year=meta.year if meta else None,
                    cited_by_count=meta.cited_by_count if meta else 0,
                    role="candidate",
                    score=0.0,
                    source_origin="locate_evidence_unavailable",
                )
            )
            continue

        if passage_res.truncated:
            truncated_any = True
            truncation_notes.append(
                f"passages({canonical_pid}): fetched {passage_res.fetched_count}/{passage_res.total_estimate or '?'}"
            )

        segmented: List[_CandidateWindow] = []
        for p in passage_res.items:
            segmented.extend(_segment_passage_into_windows(p))

        if not passage_res.items or not segmented:
            no_text_reason = (passage_res.source_note or "").strip() or "no_text_available"
            unavailable_papers.append(
                UnavailablePaperRecord(
                    paper_id=canonical_pid,
                    paper_title=title,
                    paper_url=url,
                    reason=no_text_reason,
                    is_error=False,
                )
            )
            scope_counts["unavailable"] += 1
            trace_nodes.append(
                TraceNodeSnapshot(
                    paper_id=canonical_pid,
                    title=title,
                    year=meta.year if meta else None,
                    cited_by_count=meta.cited_by_count if meta else 0,
                    role="candidate",
                    score=0.0,
                    source_origin="locate_evidence_unavailable",
                )
            )
            continue

        has_ft = any(p.source_scope == PassageSourceScope.FULLTEXT for p in passage_res.items)
        scope_counts["fulltext" if has_ft else "abstract_fallback"] += 1
        verified_paper_ids.append(canonical_pid)
        paper_records.append((canonical_pid, title, url, meta, passage_res.items))

        for w in segmented:
            pool_n_win += 1
            total_win_len += max(1, len(w.bm25_terms))
            for term in set(w.bm25_terms):
                pool_df[term] += 1

    # Do not disguise a total backend exception across all requested papers as a valid empty reply
    if first_exc is not None and not paper_records and all(u.is_error for u in unavailable_papers):
        raise first_exc

    pool_avgdl = (total_win_len / pool_n_win) if pool_n_win > 0 else 1.0

    for canonical_pid, title, url, meta, p_items in paper_records:
        paper_results = locate_evidence_in_passages(
            paper_id=canonical_pid,
            paper_title=title,
            paper_url=url,
            passages=p_items,
            conditions=clean_conds,
            enable_section_weights=enable_section_weights,
            max_snippets_per_condition=max_snippets_per_condition,
            pool_df=pool_df if pool_n_win > 0 else None,
            pool_n_win=pool_n_win if pool_n_win > 0 else None,
            pool_avgdl=pool_avgdl if pool_n_win > 0 else None,
        )
        all_results.extend(paper_results)
        for r in paper_results:
            status_counts[r.status.value] += 1

        trace_nodes.append(
            TraceNodeSnapshot(
                paper_id=canonical_pid,
                title=title,
                year=meta.year if meta else None,
                cited_by_count=meta.cited_by_count if meta else 0,
                role="candidate",
                score=score_paper_by_evidence(paper_results),
                source_origin="locate_evidence",
            )
        )

    if unavailable_papers:
        status_counts["unavailable_papers"] = len(unavailable_papers)
    err_cnt = sum(1 for u in unavailable_papers if u.is_error)
    if err_cnt:
        status_counts["paper_errors"] = err_cnt

    partial_err_str = "; ".join(error_messages) if error_messages else None

    formatted = _format_evidence_matrix(
        clean_pids=clean_pids,
        clean_conds=clean_conds,
        verified_count=len(verified_paper_ids),
        results=all_results,
        unavailable_papers=unavailable_papers,
        status_summary=dict(status_counts),
        enable_section_weights=enable_section_weights,
        truncation_notes=truncation_notes,
    )

    return LocateEvidenceOutput(
        paper_ids=clean_pids,
        conditions=clean_conds,
        enable_section_weights=enable_section_weights,
        results=all_results,
        status_summary=dict(status_counts),
        truncated=truncated_any,
        truncation_notes=truncation_notes,
        formatted_text=formatted,
        trace_nodes=trace_nodes,
        unavailable_papers=unavailable_papers,
        verified_paper_ids=verified_paper_ids,
        scope_counts=dict(scope_counts),
        partial_error=partial_err_str,
    )


def _format_evidence_matrix(
    clean_pids: Sequence[str],
    clean_conds: Sequence[str],
    verified_count: int,
    results: Sequence[ConditionEvidenceResult],
    unavailable_papers: Sequence[UnavailablePaperRecord],
    status_summary: Dict[str, int],
    enable_section_weights: bool,
    truncation_notes: Sequence[str],
) -> str:
    mode_tag = "Section-Weighted BM25" if enable_section_weights else "Plain Uniform BM25"
    unavail_part = (
        f", UNAVAILABLE_PAPERS={len(unavailable_papers)}" if unavailable_papers else ""
    )
    lines: List[str] = [
        (
            f"=== Cross-Paper Evidence Localization "
            f"(searched {verified_count}/{len(clean_pids)} papers x {len(clean_conds)} conditions | {mode_tag}) ==="
        ),
        (
            "Summary: "
            f"MATCH_FOUND={status_summary.get(EvidenceStatus.MATCH_FOUND.value, 0)}, "
            f"NO_MATCH_IN_FULLTEXT={status_summary.get(EvidenceStatus.NO_MATCH_IN_FULLTEXT.value, 0)}, "
            f"ABSTRACT_ONLY_NO_MATCH={status_summary.get(EvidenceStatus.ABSTRACT_ONLY_NO_MATCH.value, 0)}"
            f"{unavail_part}"
        ),
        "Note: Snippets are capped at 1-2 short excerpts per condition. For single-paper deep reading, inspect `paper_url` directly.",
    ]

    grouped: Dict[str, List[ConditionEvidenceResult]] = {}
    for r in results:
        grouped.setdefault(r.paper_id, []).append(r)

    for _pid, p_results in grouped.items():
        first = p_results[0]
        url_part = f" | URL: {first.paper_url}" if first.paper_url else ""
        lines.append("")
        lines.append(f"### [{first.paper_id}] {first.paper_title}{url_part}")
        for r in p_results:
            lines.append(
                f"  - Condition `{r.condition}` -> **{r.status.value.upper()}** (scope={r.source_scope.value})"
            )
            if r.status == EvidenceStatus.MATCH_FOUND:
                for idx, s in enumerate(r.snippets, start=1):
                    lines.append(
                        f"    [{idx}] ({s.section_title} | role={s.section_role.value} | score={s.score:.2f}): \"{s.text}\""
                    )
                    if s.caution_note:
                        lines.append(f"        ! {s.caution_note}")
            elif r.status == EvidenceStatus.NO_MATCH_IN_FULLTEXT:
                lines.append(
                    "    (Full text searched; no lexical match met coverage threshold — concept may be absent or differently phrased.)"
                )
            else:
                lines.append(
                    "    (Full text unavailable; ONLY abstract was checked with no lexical match — do NOT conclude absent from full paper.)"
                )

    if unavailable_papers:
        lines.append("")
        lines.append(f"## Unavailable Papers ({len(unavailable_papers)} without searchable text)")
        for u in unavailable_papers:
            kind = "BACKEND_ERROR" if u.is_error else "TEXT_UNAVAILABLE"
            url_part = f" | URL: {u.paper_url}" if u.paper_url else ""
            lines.append(f"### [{u.paper_id}] {u.paper_title}{url_part}")
            lines.append(
                f"  - Status: **{kind}** (reason={u.reason}) — Neither full text nor abstract was retrieved; no conditions were evaluated."
            )

    if truncation_notes:
        lines.append("")
        lines.append(f"Pagination/Truncation Note: {'; '.join(truncation_notes)}")

    return "\n".join(lines)
