"""
Tool 3 Algorithm: Attribution-Aware BM25 Evidence Localization, 4-Shingle Snippet
Deduplication, and Honest Packaging (`src/algorithms/section_locator.py`).

Design Red Lines Enforced:
- Consumes ONLY normalized `SectionPassage` lists from `CorpusBackend.get_paper_passages`
  (HTML/S2ORC parsing belongs exclusively to Track A backends).
- Strictly bounded to cross-candidate condition verification: extracts at most 1-2 short
  verbatim snippets per `(paper_id, condition)` and hands off deep single-paper reading via `paper_url`.
- Never conflates lexical non-match with factual absence: the frozen three-state lexical status
  (`MATCH_FOUND`, `NO_MATCH_IN_FULLTEXT`, `ABSTRACT_ONLY_NO_MATCH`) is kept unchanged.
- Attribution-aware mode (default) adds, alongside that status, a per-snippet `attribution`
  (`own_work` / `prior_work_context` / `negated` / `unknown`) and a per-(paper, condition)
  `verdict` (`supported_own_work` / `prior_work_only` / `negated` / `unattributed_match` /
  `no_match` / `unavailable`). A lexical hit inside Related Work / Introduction / Background,
  or one that is explicitly negated, is never reported as support. `attribution_aware=False`
  yields a plain BM25 snippet locator (no role/negation labels) for the B1 baseline.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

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

# --- Attribution vocabulary (snippet level) ---
ATTRIBUTION_OWN_WORK = "own_work"
ATTRIBUTION_PRIOR_WORK = "prior_work_context"
ATTRIBUTION_NEGATED = "negated"
ATTRIBUTION_UNKNOWN = "unknown"

# --- Verdict vocabulary (per paper x condition) ---
VERDICT_SUPPORTED = "supported_own_work"
VERDICT_PRIOR_ONLY = "prior_work_only"
VERDICT_NEGATED = "negated"
VERDICT_UNATTRIBUTED = "unattributed_match"
VERDICT_NO_MATCH = "no_match"
VERDICT_UNAVAILABLE = "unavailable"
VERDICT_LEXICAL_MATCH = "lexical_match"  # plain (attribution_aware=False) mode only

VERDICT_SYMBOLS: Dict[str, str] = {
    VERDICT_SUPPORTED: "✓",
    VERDICT_PRIOR_ONLY: "⚠",
    VERDICT_NEGATED: "✗",
    VERDICT_UNATTRIBUTED: "?",
    VERDICT_NO_MATCH: "·",
    VERDICT_UNAVAILABLE: "∅",
    VERDICT_LEXICAL_MATCH: "+",
}
ATTRIBUTION_SYMBOLS: Dict[str, str] = {
    ATTRIBUTION_OWN_WORK: "✓",
    ATTRIBUTION_PRIOR_WORK: "⚠",
    ATTRIBUTION_NEGATED: "✗",
    ATTRIBUTION_UNKNOWN: "?",
}

PRIOR_WORK_CAUTION = (
    "CAUTION: Matched in a prior-work context section (Related Work / Introduction / "
    "Background) — likely describes other papers, not this paper's own contribution."
)
NEGATION_CAUTION = (
    "CAUTION: Explicit negation or future-work deferral governs the matched terms — "
    "the snippet contradicts rather than supports the condition."
)
UNLABELED_SECTION_NOTE = (
    "NOTE: Section is not recognisable as own-work or prior-work context; check the surrounding text."
)
# Backward-compatible aliases (older callers import these names).
RELATED_WORK_CAUTION = PRIOR_WORK_CAUTION
NEGATION_OR_DEFERRAL_CAUTION = NEGATION_CAUTION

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
class AttributedEvidenceSnippet(EvidenceSnippet):
    """`EvidenceSnippet` plus attribution label (empty string in plain mode)."""

    attribution: str = ""
    match_char_offset: int = -1


@dataclass
class AttributedConditionResult(ConditionEvidenceResult):
    """`ConditionEvidenceResult` plus the attribution-aware verdict."""

    verdict: str = ""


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
    attribution_aware: bool = True


# --- Section Role / Attribution Context Classification ---

_HEADING_SPLIT_RE = re.compile(r"\s+>\s+")
_SECTION_NUMBER_RE = re.compile(r"^\s*(?:section\s+|§\s*)?(\d{1,2})(?=[\s.:)]|$)", re.IGNORECASE)

_RELATED_WORK_KWS: Tuple[str, ...] = (
    "related work",
    "prior work",
    "previous work",
    "literature review",
    "related literature",
    "background and related",
)
# Prior-work context: sections that typically describe OTHER papers or general background.
_PRIOR_CONTEXT_KWS: Tuple[str, ...] = (
    *_RELATED_WORK_KWS,
    "background",
    "introduction",
    "preliminar",
    "motivat",
)
_ABSTRACT_CONCLUSION_KWS: Tuple[str, ...] = (
    "abstract",
    "conclusion",
    "concluding",
    "summary",
    "discussion",
    "limitation",
    "future work",
)
_EXPERIMENT_KWS: Tuple[str, ...] = (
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
# Generic method-section vocabulary only (no topic words such as routing/eviction/quantization).
_METHOD_KWS: Tuple[str, ...] = (
    "method",
    "approach",
    "algorithm",
    "framework",
    "architecture",
    "formulation",
    "proposed",
    "design",
    "mechanism",
    "implementation",
)
_OWN_EXTRA_KWS: Tuple[str, ...] = ("analysis", "appendix", "supplementa")
# Sub-headings of an Introduction/Background that announce THIS paper's own claims.
_OWN_CONTRIBUTION_KWS: Tuple[str, ...] = (
    "contribution",
    "outline",
    "main result",
    "our result",
    "summary of result",
    "overview of our",
    "paper organization",
    "organization of the paper",
    "organisation of the paper",
)


def split_heading_path(section_title: str) -> List[str]:
    """Split a hierarchical title such as `"2 Related Work > 2.1 Graph methods"`."""
    return [c.strip() for c in _HEADING_SPLIT_RE.split(section_title or "") if c.strip()]


def _norm_heading(component: str) -> str:
    return " ".join(_ATOM_TOKEN_RE.findall((component or "").lower()))


def _has_kw(low: str, kws: Sequence[str]) -> bool:
    return any(kw in low for kw in kws)


def _classify_component(low: str) -> SectionRole:
    if _has_kw(low, _ABSTRACT_CONCLUSION_KWS):
        return SectionRole.ABSTRACT_CONCLUSION
    if _has_kw(low, _EXPERIMENT_KWS):
        return SectionRole.EXPERIMENTS
    if _has_kw(low, _METHOD_KWS):
        return SectionRole.METHOD
    return SectionRole.OTHER


def classify_section_role(section_title: str) -> SectionRole:
    """
    Heuristically classify a (possibly hierarchical) section title into `SectionRole`.
    Any Related-Work ancestor wins; any other prior-context ancestor (Introduction /
    Background / Preliminaries / Motivation) yields `OTHER` so it never receives the
    METHOD/EXPERIMENTS boost; otherwise the most specific recognisable component decides.
    """
    lows = [_norm_heading(c) for c in split_heading_path(section_title)]
    lows = [low for low in lows if low]
    if not lows:
        return SectionRole.OTHER
    if any(_has_kw(low, _RELATED_WORK_KWS) for low in lows):
        return SectionRole.RELATED_WORK
    if any(_has_kw(low, _PRIOR_CONTEXT_KWS) for low in lows):
        return SectionRole.OTHER
    for low in reversed(lows):
        role = _classify_component(low)
        if role != SectionRole.OTHER:
            return role
    return SectionRole.OTHER


def classify_attribution_context(section_title: str) -> str:
    """
    Return `prior_work_context` if ANY heading component is Related Work / Background /
    Introduction / Preliminaries / Motivation, `own_work` if any component is Abstract /
    Method / Approach / Experiments / Evaluation / Results / Analysis / Conclusion /
    Appendix (and similar generic own-contribution headings), else `unknown`.
    Exception: a "Contributions" / "Outline" / "Main results" sub-heading under an
    Introduction / Background (but not under Related Work) is `own_work`.
    """
    lows = [_norm_heading(c) for c in split_heading_path(section_title)]
    lows = [low for low in lows if low]
    if not lows:
        return ATTRIBUTION_UNKNOWN
    if any(_has_kw(low, _PRIOR_CONTEXT_KWS) for low in lows):
        # "1 Introduction > Contributions and outline" announces this paper's own claims;
        # an explicit Related-Work ancestor is never overridden.
        if not any(_has_kw(low, _RELATED_WORK_KWS) for low in lows) and any(
            _has_kw(low, _OWN_CONTRIBUTION_KWS) for low in lows
        ):
            return ATTRIBUTION_OWN_WORK
        return ATTRIBUTION_PRIOR_WORK
    for low in lows:
        if _classify_component(low) != SectionRole.OTHER or _has_kw(low, _OWN_EXTRA_KWS):
            return ATTRIBUTION_OWN_WORK
    return ATTRIBUTION_UNKNOWN


def _top_section_number(section_title: str) -> Optional[int]:
    comps = split_heading_path(section_title)
    if not comps:
        return None
    m = _SECTION_NUMBER_RE.match(comps[0])
    return int(m.group(1)) if m else None


def _paper_attribution_contexts(titles: Sequence[str]) -> Dict[str, str]:
    """
    Per-paper attribution context for each distinct section title. Unlabeled numbered
    sections are resolved by document structure: a section sharing its top-level number
    with a prior-work (own-work) section inherits that context (this also repairs flat,
    non-hierarchical titles such as `"2.1 KV Cache Eviction"` under `"2 Related Work"`);
    a section numbered after the last prior-context section, or at/after the first
    own-work section, is treated as the paper's own body. Everything else stays `unknown`.
    """
    base = {t: classify_attribution_context(t) for t in dict.fromkeys(titles)}
    prior_nums: Set[int] = set()
    own_nums: Set[int] = set()
    for t in base:
        n = _top_section_number(t)
        if n is None:
            continue
        # Structural numbering uses the TOP-LEVEL heading only ("1 Introduction > Contributions"
        # still marks section 1 as introductory context).
        ctx = classify_attribution_context(split_heading_path(t)[0])
        if ctx == ATTRIBUTION_PRIOR_WORK:
            prior_nums.add(n)
        elif ctx == ATTRIBUTION_OWN_WORK:
            own_nums.add(n)
    out: Dict[str, str] = {}
    for t, ctx in base.items():
        n = _top_section_number(t)
        if ctx != ATTRIBUTION_UNKNOWN or n is None:
            out[t] = ctx
        elif n in prior_nums:
            out[t] = ATTRIBUTION_PRIOR_WORK
        elif n in own_nums:
            out[t] = ATTRIBUTION_OWN_WORK
        elif (prior_nums and n > max(prior_nums)) or (own_nums and n >= min(own_nums)):
            out[t] = ATTRIBUTION_OWN_WORK
        else:
            out[t] = ATTRIBUTION_UNKNOWN
    return out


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
    Section headings are NOT folded into window terms: a heading alone must never
    satisfy coverage or create a match.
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

    out: List[_CandidateWindow] = []
    for w_text in raw_windows:
        body_terms, body_stems = _tokenize_for_bm25(w_text)
        out.append(
            _CandidateWindow(
                section_title=passage.section_title,
                section_role=role,
                source_scope=passage.source_scope,
                text=w_text,
                bm25_terms=list(body_terms),
                doc_stems=set(body_stems),
            )
        )
    return out


# --- Generic Negation / Polarity Detection ---

# Hard boundaries end a clause; a comma is a soft boundary that only stops look-back/ahead.
_POLARITY_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?(?:-[a-z0-9]+)*|[.;:!?](?=\s|$)|,")
_HARD_BOUNDARIES = frozenset({".", ";", ":", "!", "?"})
_NEGATOR_WORDS = frozenset(
    {
        "not",
        "no",
        "without",
        "never",
        "cannot",
        "neither",
        "nor",
        "lacks",
        "lack",
        "lacking",
        "zero",
    }
)
_ABSENCE_VERB_PREFIXES: Tuple[str, ...] = ("eliminat", "avoid", "obviat", "bypass")
_NOT_EXCEPTION_NEXT = frozenset({"only", "just", "merely", "simply"})
_AUX_WORDS = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "can",
        "could",
        "will",
        "would",
        "should",
        "may",
        "might",
        "must",
    }
)
_DEFERRAL_NEXT = frozenset({"work", "research", "studies", "study", "version", "versions"})
_LOOKBACK_TOKENS = 5
_LOOKAHEAD_TOKENS = 3
_MENTION_GAP_TOKENS = 4


@dataclass(frozen=True)
class _PTok:
    raw: str
    start: int
    stems: FrozenSet[str]
    hard: bool = False
    soft: bool = False

    @property
    def boundary(self) -> bool:
        return self.hard or self.soft


def _scan_polarity_tokens(text: str) -> List[_PTok]:
    # Same-length apostrophe normalisation keeps character offsets valid.
    low = (text or "").lower().replace("\u2019", "'")
    toks: List[_PTok] = []
    for m in _POLARITY_TOKEN_RE.finditer(low):
        raw = m.group(0)
        if raw in _HARD_BOUNDARIES:
            toks.append(_PTok(raw, m.start(), frozenset(), hard=True))
            continue
        if raw == ",":
            toks.append(_PTok(raw, m.start(), frozenset(), soft=True))
            continue
        base = raw.split("'", 1)[0]
        if "-" in base:
            parts = [p for p in base.split("-") if p]
            stems = {_light_stem("".join(parts))} | {_light_stem(p) for p in parts}
        else:
            stems = {_light_stem(base)}
        toks.append(_PTok(raw, m.start(), frozenset(stems)))
    return toks


def _clause_anchor_stems(clause: str) -> Set[str]:
    """Stems of the clause's content concepts (weak modifiers / negators excluded)."""
    entries: List[Tuple[Set[str], bool]] = []
    for tok in _RAW_TOKEN_RE.findall((clause or "").lower()):
        if "-" in tok:
            parts = [p for p in tok.split("-") if p]
            alts = {_light_stem("".join(parts))}
            alts |= {
                _light_stem(p)
                for p in parts
                if p not in _WEAK_MODIFIER_WORDS and p not in _QUERY_FILLER_WORDS
            }
            is_weak = all(p in _WEAK_MODIFIER_WORDS for p in parts)
            entries.append((alts, is_weak))
        else:
            if tok in _QUERY_FILLER_WORDS:
                continue
            entries.append(({_light_stem(tok)}, tok in _WEAK_MODIFIER_WORDS))
    strong = [alts for alts, weak in entries if not weak]
    chosen = strong if strong else [alts for alts, _ in entries]
    out: Set[str] = set()
    for alts in chosen:
        out |= alts
    return out


def _is_negator_at(toks: Sequence[_PTok], i: int, anchors: Optional[Set[str]]) -> bool:
    """Generic negation cue at token `i` (`anchors=None` -> condition-side counting)."""
    t = toks[i]
    if t.boundary:
        return False
    r = t.raw
    nxt = toks[i + 1].raw if i + 1 < len(toks) else ""
    nxt2 = toks[i + 2].raw if i + 2 < len(toks) else ""
    if r == "not" and nxt in _NOT_EXCEPTION_NEXT:
        return False  # "not only ... but also"
    if r == "without" and nxt == "loss" and nxt2 == "of":
        return False  # "without loss of generality"
    if r == "no" and nxt in ("matter", "doubt"):
        return False
    if r in _NEGATOR_WORDS or r.endswith("n't"):
        return True
    if r == "rather" and nxt == "than":
        return True
    if r == "instead" and nxt == "of":
        return True
    if r in ("fail", "fails", "failed", "unable") and nxt == "to":
        return True
    if r.startswith(_ABSENCE_VERB_PREFIXES):
        return True
    if r == "free":
        return True  # "training free", "free of fine-tuning"
    if "-" in r and r.endswith("-free"):
        # "training-free": absence cue governing the compound itself
        return anchors is None or bool(t.stems & anchors)
    return False


def _clause_concepts(clause: str) -> List[Tuple[Set[str], int]]:
    """
    Content concepts of a condition clause with the number of negation cues governing
    each one: a prefix negator governs the next content concept ("requires no fine-tuning"
    -> `fine-tuning`), a `-free` compound governs itself ("training-free"), and a
    standalone "free" governs the preceding concept ("training free"). Polarity is thus
    tracked per concept, so "training-free without fine-tuning" is two negated concepts
    rather than a double negation.
    """
    strong_alts = _clause_anchor_stems(clause)
    toks = _scan_polarity_tokens(clause)
    concepts: List[List] = []
    pending = 0
    for i, t in enumerate(toks):
        if t.boundary:
            continue
        r = t.raw
        is_free_compound = "-" in r and r.endswith("-free")
        if r == "free" and concepts:
            concepts[-1][1] += 1
            continue
        if not is_free_compound and _is_negator_at(toks, i, None):
            pending += 1
            continue
        if r in _QUERY_FILLER_WORDS or not (t.stems & strong_alts):
            continue
        concepts.append([set(t.stems & strong_alts), pending + (1 if is_free_compound else 0)])
        pending = 0
    if pending and concepts:
        concepts[-1][1] += pending
    return [(alts, n) for alts, n in concepts]


def _mention_spans(toks: Sequence[_PTok], anchors: Set[str]) -> List[Tuple[int, int]]:
    idxs = [i for i, t in enumerate(toks) if not t.boundary and t.stems & anchors]
    spans: List[Tuple[int, int]] = []
    for i in idxs:
        if spans:
            lo, hi = spans[-1]
            gap_ok = i - hi <= _MENTION_GAP_TOKENS
            no_boundary = not any(toks[k].boundary for k in range(hi + 1, i))
            if gap_ok and no_boundary:
                spans[-1] = (lo, i)
                continue
        spans.append((i, i))
    return spans


def _mention_is_negated(
    toks: Sequence[_PTok], lo: int, hi: int, anchors: Set[str], expected_parity: int
) -> bool:
    count = 0
    # Look-back (stops at any boundary) plus the mention span itself.
    start = lo
    while start > 0 and lo - start < _LOOKBACK_TOKENS and not toks[start - 1].boundary:
        start -= 1
    for i in range(start, hi + 1):
        if _is_negator_at(toks, i, anchors):
            count += 1
    # Short look-ahead: "fine-tuning is not required", "training free", "isn't needed".
    j = hi + 1
    while j < len(toks) and j - hi <= _LOOKAHEAD_TOKENS and not toks[j].boundary:
        r = toks[j].raw
        prev = toks[j - 1].raw
        if r.endswith("n't") or r == "free":
            count += 1
        elif r in ("not", "never") and prev in _AUX_WORDS:
            count += 1
        j += 1
    # Future-work deferral anywhere later in the same clause negates the mention.
    k = hi + 1
    while k < len(toks) and not toks[k].hard:
        if toks[k].raw == "future" and k + 1 < len(toks) and toks[k + 1].raw in _DEFERRAL_NEXT:
            return True
        k += 1
    return (count % 2) != expected_parity


_FIRST_PERSON_RE = re.compile(
    r"\b(?:we|our|ours|this\s+(?:paper|work|study|article)|in\s+this\s+(?:paper|work)"
    r"|the\s+present\s+(?:paper|work))\b",
    re.IGNORECASE,
)
_CITATION_OR_OTHERS_RE = re.compile(
    r"et\s+al\b|\(\s*(?:[^()]*?,\s*)?(?:19|20)\d{2}[a-z]?\s*\)|\[\s*[\w:.\-]+(?:\s*[,;\u2013-]\s*[\w:.\-]+)*\s*\]"
    r"|\b(?:unlike|in\s+contrast|contrary\s+to|prior|previous|previously|existing|earlier"
    r"|recent\s+work|recent\s+methods|baselines?)\b",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)")


def _is_first_person_own_claim(text: str, offset: int) -> bool:
    """
    Conservative check that the sentence holding the (non-negated) mention is a
    first-person claim about THIS paper ("We show that LASER reduces ...") with no
    citation markers or references to other/prior work ("X et al.", "(2021)", "[12]",
    "unlike", "prior", "existing"). Used only to rescue own claims made inside
    Introduction / Background contexts.
    """
    if offset < 0 or not text:
        return False
    start = 0
    for m in _SENTENCE_END_RE.finditer(text, 0, offset):
        start = m.end()
    end_m = _SENTENCE_END_RE.search(text, offset)
    sentence = text[start : end_m.end() if end_m else len(text)]
    return bool(_FIRST_PERSON_RE.search(sentence)) and not _CITATION_OR_OTHERS_RE.search(sentence)


def _first_mention_offset(text: str, clause: str) -> int:
    """Character offset of the first condition-term mention (excerpt centering only)."""
    anchors = _clause_anchor_stems(clause)
    if not anchors:
        return -1
    for t in _scan_polarity_tokens(text):
        if not t.boundary and t.stems & anchors:
            return t.start
    return -1


def _analyze_window_polarity(text: str, clause: str) -> Tuple[bool, int]:
    """
    Return `(negated, first_mention_char_offset)`. A window is negated only if EVERY
    mention of the condition's content terms has opposite polarity to the condition
    (e.g. "AdapterKV is NOT training-free" for "training-free"), so contrastive sentences
    such as "unlike X, which is not training-free, ours is training-free" stay positive.
    Negators that are part of the condition itself ("requires no fine-tuning") are
    matched per concept by parity rather than treated as negation.
    """
    anchors = _clause_anchor_stems(clause)
    if not anchors:
        return False, -1
    toks = _scan_polarity_tokens(text)
    spans = _mention_spans(toks, anchors)
    if not spans:
        return False, -1
    concepts = _clause_concepts(clause)
    first_offset = toks[spans[0][0]].start
    flags: List[bool] = []
    for lo, hi in spans:
        present: Set[str] = set()
        for k in range(lo, hi + 1):
            present |= toks[k].stems
        # Expected polarity = negation cues the condition attaches to the concepts present here.
        expected = sum(n for alts, n in concepts if alts & present) % 2
        flags.append(_mention_is_negated(toks, lo, hi, anchors, expected))
    if all(flags):
        return True, first_offset
    first_pos = next(i for i, f in enumerate(flags) if not f)
    return False, toks[spans[first_pos][0]].start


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


@dataclass
class _ScoredWindow:
    score: float
    w_idx: int
    win: _CandidateWindow
    clause: str
    attribution: str = ""
    context: str = ""
    match_offset: int = -1


def _derive_verdict(scored: Sequence[_ScoredWindow]) -> Tuple[str, Optional[_ScoredWindow]]:
    """
    Verdict precedence: own-work support > own/unknown-section negation > unlabeled-section
    match > prior-work-only. Prior-work context (even if negated there) yields
    `prior_work_only` because it describes other papers, not this one.
    """
    def best(pred) -> Optional[_ScoredWindow]:
        cands = [s for s in scored if pred(s)]
        return max(cands, key=lambda s: (s.score, -s.w_idx)) if cands else None

    def ctx_of(s: _ScoredWindow) -> str:
        return s.context

    own = best(lambda s: s.attribution == ATTRIBUTION_OWN_WORK)
    if own:
        return VERDICT_SUPPORTED, own
    neg_own = best(lambda s: s.attribution == ATTRIBUTION_NEGATED and ctx_of(s) == ATTRIBUTION_OWN_WORK)
    if neg_own:
        return VERDICT_NEGATED, neg_own
    unk = best(lambda s: s.attribution == ATTRIBUTION_UNKNOWN)
    if unk:
        return VERDICT_UNATTRIBUTED, unk
    neg_unk = best(lambda s: s.attribution == ATTRIBUTION_NEGATED and ctx_of(s) == ATTRIBUTION_UNKNOWN)
    if neg_unk:
        return VERDICT_NEGATED, neg_unk
    prior = best(lambda s: ctx_of(s) == ATTRIBUTION_PRIOR_WORK)
    if prior:
        return VERDICT_PRIOR_ONLY, prior
    return VERDICT_NO_MATCH, None


def _caution_for(attribution: str) -> str:
    if attribution == ATTRIBUTION_PRIOR_WORK:
        return PRIOR_WORK_CAUTION
    if attribution == ATTRIBUTION_NEGATED:
        return NEGATION_CAUTION
    if attribution == ATTRIBUTION_UNKNOWN:
        return UNLABELED_SECTION_NOTE
    return ""


def locate_evidence_in_passages(
    paper_id: str,
    paper_title: str,
    paper_url: str,
    passages: Sequence[SectionPassage],
    conditions: Sequence[str],
    *,
    enable_section_weights: bool = True,
    attribution_aware: bool = True,
    max_snippets_per_condition: int = 2,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    pool_df: Optional[Counter[str]] = None,
    pool_n_win: Optional[int] = None,
    pool_avgdl: Optional[float] = None,
) -> List[ConditionEvidenceResult]:
    """
    Score normalized `SectionPassage` items for a single paper across multiple conditions
    using Okapi BM25 (x optional SectionRole multiplier) + 4-shingle deduplication.
    With `attribution_aware=True`, each snippet is labelled `own_work` /
    `prior_work_context` / `negated` / `unknown` and each result carries a `verdict`.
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

    contexts: Dict[str, str] = (
        _paper_attribution_contexts([p.section_title for p in passages]) if attribution_aware else {}
    )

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
    miss_verdict = VERDICT_NO_MATCH if attribution_aware else ""

    for cond in conditions:
        clauses = [c.strip() for c in _DISJUNCTION_SPLIT_RE.split(cond or "") if c.strip()]
        scored: List[_ScoredWindow] = []
        for w_idx, win in enumerate(windows):
            best_clause_bm25 = 0.0
            best_clause = ""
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
                    best_clause = clause

            if best_clause_bm25 <= 0.0:
                continue

            role_mult = SECTION_ROLE_WEIGHTS[win.section_role] if enable_section_weights else 1.0
            sw = _ScoredWindow(best_clause_bm25 * role_mult, w_idx, win, best_clause)
            if attribution_aware:
                ctx = contexts.get(win.section_title, ATTRIBUTION_UNKNOWN)
                negated, offset = _analyze_window_polarity(win.text, best_clause)
                if (
                    ctx == ATTRIBUTION_PRIOR_WORK
                    and not negated
                    and _is_first_person_own_claim(win.text, offset)
                ):
                    ctx = ATTRIBUTION_OWN_WORK  # the paper's own claim made inside its Intro
                sw.context = ctx
                sw.attribution = ATTRIBUTION_NEGATED if negated else ctx
                sw.match_offset = offset
            else:
                sw.match_offset = _first_mention_offset(win.text, best_clause)
            scored.append(sw)

        scored.sort(key=lambda s: (-s.score, s.w_idx))

        if not scored:
            results.append(
                AttributedConditionResult(
                    paper_id=paper_id,
                    paper_title=paper_title,
                    paper_url=paper_url,
                    condition=cond,
                    status=default_miss_status,
                    source_scope=default_scope,
                    snippets=[],
                    verdict=miss_verdict,
                )
            )
            continue

        if attribution_aware:
            verdict, lead = _derive_verdict(scored)
            ordered = [lead] + [s for s in scored if s is not lead] if lead else list(scored)
        else:
            verdict = VERDICT_LEXICAL_MATCH
            ordered = list(scored)

        selected: List[_ScoredWindow] = []
        selected_texts: List[str] = []
        top_score = ordered[0].score
        for sw in ordered:
            if len(selected) >= cap:
                break
            if selected:
                informative_contrast = attribution_aware and sw.attribution not in {
                    s.attribution for s in selected
                }
                if sw.score < 0.45 * top_score and not informative_contrast:
                    continue
                if _is_redundant_snippet(sw.win.text, selected_texts):
                    continue
            selected.append(sw)
            selected_texts.append(sw.win.text)

        snippets: List[EvidenceSnippet] = [
            AttributedEvidenceSnippet(
                section_title=sw.win.section_title,
                section_role=sw.win.section_role,
                text=sw.win.text,
                score=round(sw.score, 4),
                caution_note=_caution_for(sw.attribution) if attribution_aware else "",
                attribution=sw.attribution,
                match_char_offset=sw.match_offset,
            )
            for sw in selected
        ]
        results.append(
            AttributedConditionResult(
                paper_id=paper_id,
                paper_title=paper_title,
                paper_url=paper_url,
                condition=cond,
                status=EvidenceStatus.MATCH_FOUND,
                source_scope=default_scope,
                snippets=snippets,
                verdict=verdict,
            )
        )

    return results


_VERDICT_SCORE_WEIGHT: Dict[str, float] = {
    VERDICT_SUPPORTED: 1.0,
    VERDICT_UNATTRIBUTED: 0.6,
    VERDICT_PRIOR_ONLY: 0.2,
    VERDICT_NEGATED: 0.0,
}


def score_paper_by_evidence(results: Sequence[ConditionEvidenceResult]) -> float:
    """
    Aggregate top snippet scores across conditions for deterministic document reranking.
    Attribution-aware results are weighted by verdict (own-work support counts fully,
    prior-work-only and negated matches barely or not at all); plain results fall back to
    discounting any caution-bearing top snippet.
    """
    total = 0.0
    for r in results:
        if r.status != EvidenceStatus.MATCH_FOUND or not r.snippets:
            continue
        top = r.snippets[0]
        verdict = getattr(r, "verdict", "")
        if verdict in _VERDICT_SCORE_WEIGHT:
            total += top.score * _VERDICT_SCORE_WEIGHT[verdict]
        else:
            total += top.score * (0.35 if top.caution_note else 1.0)
    return round(total, 4)


# --- Main Entry Point for Tool 3 ---


def locate_evidence(
    backend: CorpusBackend,
    paper_ids: Sequence[str],
    conditions: Sequence[str],
    *,
    enable_section_weights: bool = True,
    attribution_aware: bool = True,
    max_snippets_per_condition: int = 2,
) -> LocateEvidenceOutput:
    """
    Execute Tool 3 (`locate_evidence`):
    Horizontally verify `conditions` across candidate `paper_ids`, returning at most 1-2
    short verbatim snippets per `(paper_id, condition)` with the honest three-state lexical
    status (`MATCH_FOUND`, `NO_MATCH_IN_FULLTEXT`, `ABSTRACT_ONLY_NO_MATCH`) and `paper_url`.

    `attribution_aware=True` (default) additionally labels each snippet's attribution and
    derives a per-cell verdict, rendered as a compact paper x condition matrix
    (✓ own-work support, ⚠ prior-work only, ✗ negated, ? unlabeled section, · no match,
    ∅ no text). `attribution_aware=False` is a plain BM25 snippet locator (B1 baseline).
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
            attribution_aware=attribution_aware,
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

    verdict_counts: Counter[str] = Counter()
    for canonical_pid, title, url, meta, p_items in paper_records:
        paper_results = locate_evidence_in_passages(
            paper_id=canonical_pid,
            paper_title=title,
            paper_url=url,
            passages=p_items,
            conditions=clean_conds,
            enable_section_weights=enable_section_weights,
            attribution_aware=attribution_aware,
            max_snippets_per_condition=max_snippets_per_condition,
            pool_df=pool_df if pool_n_win > 0 else None,
            pool_n_win=pool_n_win if pool_n_win > 0 else None,
            pool_avgdl=pool_avgdl if pool_n_win > 0 else None,
        )
        all_results.extend(paper_results)
        for r in paper_results:
            status_counts[r.status.value] += 1
            verdict_counts[getattr(r, "verdict", "")] += 1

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

    if attribution_aware:
        for key in (VERDICT_SUPPORTED, VERDICT_PRIOR_ONLY, VERDICT_NEGATED, VERDICT_UNATTRIBUTED):
            status_counts[key] = verdict_counts.get(key, 0)
    if unavailable_papers:
        status_counts["unavailable_papers"] = len(unavailable_papers)
    err_cnt = sum(1 for u in unavailable_papers if u.is_error)
    if err_cnt:
        status_counts["paper_errors"] = err_cnt

    partial_err_str = "; ".join(error_messages) if error_messages else None
    summary = dict(status_counts)

    formatter = _format_attribution_matrix if attribution_aware else _format_plain_matrix
    formatted = formatter(
        clean_pids=clean_pids,
        clean_conds=clean_conds,
        verified_count=len(verified_paper_ids),
        results=all_results,
        unavailable_papers=unavailable_papers,
        status_summary=summary,
        enable_section_weights=enable_section_weights,
        truncation_notes=truncation_notes,
    )

    return LocateEvidenceOutput(
        paper_ids=clean_pids,
        conditions=clean_conds,
        enable_section_weights=enable_section_weights,
        results=all_results,
        status_summary=summary,
        truncated=truncated_any,
        truncation_notes=truncation_notes,
        formatted_text=formatted,
        trace_nodes=trace_nodes,
        unavailable_papers=unavailable_papers,
        verified_paper_ids=verified_paper_ids,
        scope_counts=dict(scope_counts),
        partial_error=partial_err_str,
        attribution_aware=attribution_aware,
    )


# --- Compact Agent-Facing Rendering ---

_ATTRIBUTION_LEGEND = (
    "Legend: ✓ own-work support · ⚠ only in Related Work/Intro (likely prior work) · "
    "✗ negated · ? match in unlabeled section · · no lexical match · ∅ no text"
)
_ATTRIBUTION_CAUTION = (
    "CAUTION: ✓ means a lexical match in the paper's own sections, not verified truth; "
    "open the URL before relying on it."
)
_PLAIN_LEGEND = "Legend: + lexical match · · no lexical match · ∅ no text"
_MAX_TITLE_CHARS = 70
_MAX_SECTION_CHARS = 90
_MAX_QUOTE_CHARS = 180


def _display(text: str) -> str:
    """Single-line display text with square brackets neutralised (no bracketed IDs in quotes)."""
    return " ".join((text or "").split()).replace("[", "(").replace("]", ")")


def _shorten(text: str, limit: int) -> str:
    t = _display(text)
    if len(t) <= limit:
        return t
    cut = t[: limit - 1].rsplit(" ", 1)[0]
    return (cut or t[: limit - 1]) + "…"


def _excerpt(text: str, anchor: int, limit: int = _MAX_QUOTE_CHARS) -> str:
    """Verbatim excerpt (≤ `limit` chars) around the first relevant mention."""
    t = " ".join((text or "").split())
    if len(t) <= limit:
        return _display(t)
    anchor = max(0, min(anchor if anchor >= 0 else 0, len(t) - 1))
    start = max(0, anchor - limit // 3)
    end = min(len(t), start + limit)
    start = max(0, end - limit)
    if start > 0:
        sp = t.find(" ", start)
        start = sp + 1 if 0 <= sp < anchor else start
    if end < len(t):
        sp = t.rfind(" ", start, end)
        end = sp if sp > anchor else end
    body = t[start:end].strip()
    return _display(("…" if start > 0 else "") + body + ("…" if end < len(t) else ""))


def _quote_lines(quotes: Dict[Tuple[str, str], Tuple[EvidenceSnippet, List[str]]]) -> List[str]:
    """One line per distinct snippet; cells sharing the same quote are listed together."""
    out: List[str] = []
    for (section_title, text), (snip, tags) in quotes.items():
        quote = _excerpt(text, getattr(snip, "match_char_offset", -1))
        out.append(
            f"  {', '.join(tags)} ({_shorten(section_title, _MAX_SECTION_CHARS)}) \"{quote}\""
        )
    return out


def _cond_labels(clean_conds: Sequence[str]) -> Dict[str, str]:
    return {c: f"C{i}" for i, c in enumerate(clean_conds, start=1)}


def _scope_label(results: Sequence[ConditionEvidenceResult]) -> str:
    return (
        "fulltext"
        if any(r.source_scope == PassageSourceScope.FULLTEXT for r in results)
        else "abstract-only"
    )


def _unavailable_block(
    unavailable_papers: Sequence[UnavailablePaperRecord], clean_conds: Sequence[str]
) -> List[str]:
    if not unavailable_papers:
        return []
    lines = ["", f"## Unavailable Papers ({len(unavailable_papers)} without searchable text; no conditions evaluated)"]
    for u in unavailable_papers:
        kind = "BACKEND_ERROR" if u.is_error else "TEXT_UNAVAILABLE"
        url_part = f" {u.paper_url}" if u.paper_url else ""
        lines.append(
            f"[{u.paper_id}] {_shorten(u.paper_title, _MAX_TITLE_CHARS)} (no text) | all ∅ | "
            f"{kind}: {_shorten(u.reason, 120)}{url_part}"
        )
    return lines


def _group_results(results: Sequence[ConditionEvidenceResult]) -> Dict[str, List[ConditionEvidenceResult]]:
    grouped: Dict[str, List[ConditionEvidenceResult]] = {}
    for r in results:
        grouped.setdefault(r.paper_id, []).append(r)
    return grouped


def _lexical_status_line(status_summary: Dict[str, int], n_unavail: int) -> str:
    unavail_part = f", UNAVAILABLE_PAPERS={n_unavail}" if n_unavail else ""
    return (
        f"MATCH_FOUND={status_summary.get(EvidenceStatus.MATCH_FOUND.value, 0)}, "
        f"NO_MATCH_IN_FULLTEXT={status_summary.get(EvidenceStatus.NO_MATCH_IN_FULLTEXT.value, 0)}, "
        f"ABSTRACT_ONLY_NO_MATCH={status_summary.get(EvidenceStatus.ABSTRACT_ONLY_NO_MATCH.value, 0)}"
        f"{unavail_part}"
    )


def _format_attribution_matrix(
    clean_pids: Sequence[str],
    clean_conds: Sequence[str],
    verified_count: int,
    results: Sequence[ConditionEvidenceResult],
    unavailable_papers: Sequence[UnavailablePaperRecord],
    status_summary: Dict[str, int],
    enable_section_weights: bool,
    truncation_notes: Sequence[str],
) -> str:
    labels = _cond_labels(clean_conds)
    no_match_cells = sum(1 for r in results if getattr(r, "verdict", "") == VERDICT_NO_MATCH)
    lines: List[str] = [
        f"=== Evidence matrix: {verified_count}/{len(clean_pids)} papers searched x {len(clean_conds)} conditions ===",
        _ATTRIBUTION_LEGEND,
        _ATTRIBUTION_CAUTION,
        "Conditions: " + " | ".join(f"{labels[c]}=`{c}`" for c in clean_conds),
        (
            f"Summary: ✓{status_summary.get(VERDICT_SUPPORTED, 0)} "
            f"⚠{status_summary.get(VERDICT_PRIOR_ONLY, 0)} "
            f"✗{status_summary.get(VERDICT_NEGATED, 0)} "
            f"?{status_summary.get(VERDICT_UNATTRIBUTED, 0)} "
            f"·{no_match_cells} "
            f"∅{len(unavailable_papers) * len(clean_conds)} cells | lexical status: "
            + _lexical_status_line(status_summary, len(unavailable_papers))
        ),
    ]

    for _pid, p_results in _group_results(results).items():
        first = p_results[0]
        cells = "  ".join(
            f"{labels.get(r.condition, r.condition)} {VERDICT_SYMBOLS.get(getattr(r, 'verdict', ''), '·')}"
            for r in p_results
        )
        url_part = f" {first.paper_url}" if first.paper_url else ""
        lines.append("")
        lines.append(
            f"[{first.paper_id}] {_shorten(first.paper_title, _MAX_TITLE_CHARS)} "
            f"({_scope_label(p_results)}) | {cells} |{url_part}"
        )
        quotes: Dict[Tuple[str, str], Tuple[EvidenceSnippet, List[str]]] = {}
        for r in p_results:
            verdict = getattr(r, "verdict", "")
            if verdict in (VERDICT_NO_MATCH, VERDICT_UNAVAILABLE, "") or not r.snippets:
                continue
            shown: List[str] = []
            for s in r.snippets[:2]:
                attr = getattr(s, "attribution", "") or ATTRIBUTION_UNKNOWN
                if attr in shown:
                    continue  # a second quote with the same label adds no decision value
                shown.append(attr)
                tag = f"{labels.get(r.condition, r.condition)} {ATTRIBUTION_SYMBOLS.get(attr, '?')}"
                quotes.setdefault((s.section_title, s.text), (s, []))[1].append(tag)
        lines.extend(_quote_lines(quotes))

    lines.extend(_unavailable_block(unavailable_papers, clean_conds))
    if truncation_notes:
        lines.append("")
        lines.append(f"Pagination/Truncation Note: {'; '.join(truncation_notes)}")
    return "\n".join(lines)


def _format_plain_matrix(
    clean_pids: Sequence[str],
    clean_conds: Sequence[str],
    verified_count: int,
    results: Sequence[ConditionEvidenceResult],
    unavailable_papers: Sequence[UnavailablePaperRecord],
    status_summary: Dict[str, int],
    enable_section_weights: bool,
    truncation_notes: Sequence[str],
) -> str:
    """Plain BM25 rendering (B1): lexical match / no match only, no role or negation labels."""
    labels = _cond_labels(clean_conds)
    mode_tag = "section-weighted BM25" if enable_section_weights else "plain BM25"
    lines: List[str] = [
        f"=== Snippet matrix ({mode_tag}): {verified_count}/{len(clean_pids)} papers searched x {len(clean_conds)} conditions ===",
        _PLAIN_LEGEND,
        "Conditions: " + " | ".join(f"{labels[c]}=`{c}`" for c in clean_conds),
        "Summary: " + _lexical_status_line(status_summary, len(unavailable_papers)),
    ]
    for _pid, p_results in _group_results(results).items():
        first = p_results[0]
        cells = "  ".join(
            f"{labels.get(r.condition, r.condition)} {'+' if r.status == EvidenceStatus.MATCH_FOUND else '·'}"
            for r in p_results
        )
        url_part = f" {first.paper_url}" if first.paper_url else ""
        lines.append("")
        lines.append(
            f"[{first.paper_id}] {_shorten(first.paper_title, _MAX_TITLE_CHARS)} "
            f"({_scope_label(p_results)}) | {cells} |{url_part}"
        )
        quotes: Dict[Tuple[str, str], Tuple[EvidenceSnippet, List[str]]] = {}
        for r in p_results:
            if r.status != EvidenceStatus.MATCH_FOUND:
                continue
            for s in r.snippets[:2]:
                tag = f"{labels.get(r.condition, r.condition)} +"
                quotes.setdefault((s.section_title, s.text), (s, []))[1].append(tag)
        lines.extend(_quote_lines(quotes))
    lines.extend(_unavailable_block(unavailable_papers, clean_conds))
    if truncation_notes:
        lines.append("")
        lines.append(f"Pagination/Truncation Note: {'; '.join(truncation_notes)}")
    return "\n".join(lines)
