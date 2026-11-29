"""Structure-aware, section-diversified Okapi BM25 quote localization.

No semantic verdicts: a lexical match may describe a baseline, a negation or a
survey entry. The host interprets complete sentences and backend heading paths.
B1 uses identical retrieval with paths and section diversity disabled.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.contracts import (
    ConditionEvidenceResult,
    CorpusBackend,
    EvidenceSnippet,
    EvidenceStatus,
    PaperNode,
    PassageSourceScope,
    SectionPassage,
    build_paper_url,
)
from src.trace_logger import TraceNodeSnapshot

_ATOM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
_DISJUNCTION_SPLIT_RE = re.compile(r"\s+or\s+|\s*\|\s*", re.IGNORECASE)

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


@dataclass
class UnavailablePaperRecord:
    paper_id: str
    paper_title: str
    paper_url: str
    reason: str = "no_text_available"
    is_error: bool = False


@dataclass
class LocateEvidenceOutput:
    paper_ids: List[str]
    conditions: List[str]
    section_labels: bool
    section_diversity: bool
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


_ABSENCE_CUE_STEMS: Set[str] = {
    "no",
    "not",
    "without",
    "zero",
    "free",
    "never",
    "neither",
    "non",
    "avoid",
    "off",
}


def _light_stem(word: str) -> str:
    """Conservative deterministic suffix stripper for English technical terms."""
    w = word.lower()
    if len(w) <= 3 or any(ch.isdigit() for ch in w):
        return w
    # 1. Normalize plurals first so plural nouns hit derivational rules identically to singulars.
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif (w.endswith(("ses", "xes", "zes")) and len(w) > 4) or (
        w.endswith(("ches", "shes")) and len(w) > 5
    ):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) >= 4:
        w = w[:-1]
    if len(w) <= 3:
        return w

    # 2. Derivational & technical noun/verb alignments (`compress/compression`, `evict/eviction`, `sparse/sparsity`).
    if w.endswith("ity") and len(w) - 3 >= 5:
        return w[:-3]
    for suffix in ("ization", "isation", "ational", "fulness", "ousness"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)] + ("iz" if "iz" in suffix or "is" in suffix else "")
    for suffix in ("ingly", "edly"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    if w.endswith("duction") and len(w) - 4 >= 4:
        return w[:-4]
    if w.endswith("ssion") and len(w) - 3 >= 4:
        return w[:-3]
    if w.endswith("ction") and len(w) - 3 >= 3:
        return w[:-3]
    for suffix in ("ation", "ition", "ated", "ating"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    if w.endswith("ate") and len(w) - 3 >= 4:
        return w[:-3]
    for suffix in ("ment", "ness"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]

    # 3. Inflectional verb endings; never collapse double l/s/z (`compressed` -> `compress`, `passing` -> `pass`).
    for suffix in ("ing", "ers", "ed", "es"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            stem = w[: -len(suffix)]
            if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in ("l", "s", "z"):
                stem = stem[:-1]
            return stem
    if w.endswith("e") and len(w) >= 5 and not w.endswith(("ee", "le")):
        return w[:-1]
    return w


def _terms(text: str) -> List[str]:
    return [
        _light_stem(t) for t in _ATOM_TOKEN_RE.findall(text.lower()) if t not in _QUERY_FILLER_WORDS
    ]


@dataclass
class _CandidateWindow:
    section_title: str
    source_scope: PassageSourceScope
    text: str
    bm25_terms: List[str]


def _sentences(text: str) -> List[str]:
    """Keep common scholarly abbreviations and initials with the following clause."""
    sentences = []
    start = 0
    for boundary in _SENT_BOUNDARY_RE.finditer(text):
        prefix = text[start : boundary.start()]
        if re.search(r"\b(?:et al|e\.g|i\.e|fig|eq|sec|dr|prof|vs|resp|[A-Z])\.$", prefix, re.I):
            continue
        sentences.append(text[start : boundary.start()])
        start = boundary.end()
    if text[start:]:
        sentences.append(text[start:])
    return sentences


def _segment_passage_into_windows(
    passage: SectionPassage, max_window_chars: int = 420
) -> List[_CandidateWindow]:
    # Soft size target: never truncate a sentence (including negation or citations).
    text = " ".join((passage.text or "").split())
    sentences = _sentences(text)
    chunks: List[str] = []
    pending = ""
    sentence_count = 0
    for sentence in sentences:
        if pending and (sentence_count >= 2 or len(pending) + len(sentence) + 1 > max_window_chars):
            chunks.append(pending)
            pending = ""
            sentence_count = 0
        pending = f"{pending} {sentence}".strip()
        sentence_count += 1
    if pending:
        chunks.append(pending)
    return [
        _CandidateWindow(passage.section_title, passage.source_scope, t, _terms(t)) for t in chunks
    ]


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


def _top_section(title: str) -> str:
    return title.split(" > ", 1)[0].strip()


def locate_evidence_in_passages(
    paper_id: str,
    paper_title: str,
    paper_url: str,
    passages: Sequence[SectionPassage],
    conditions: Sequence[str],
    *,
    section_labels: bool = True,
    section_diversity: bool = True,
    max_snippets_per_condition: int = 2,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
) -> List[ConditionEvidenceResult]:
    """Shared per-paper lexical retrieval; structure affects only Top-2 selection and path display.

    ``section_labels`` controls whether snippets carry their hierarchical heading path;
    ``section_diversity`` controls whether the second pick prefers a different top-level
    section among quality-comparable candidates. The two mechanisms are independent:
    BM25 scoring itself never uses section information.
    """
    has_fulltext = any(p.source_scope == PassageSourceScope.FULLTEXT for p in passages)
    passages = [
        p for p in passages if not has_fulltext or p.source_scope == PassageSourceScope.FULLTEXT
    ]
    windows = [w for p in passages for w in _segment_passage_into_windows(p)]
    if not windows:
        return []
    scope = PassageSourceScope.FULLTEXT if has_fulltext else PassageSourceScope.ABSTRACT_FALLBACK
    miss = (
        EvidenceStatus.NO_MATCH_IN_FULLTEXT
        if has_fulltext
        else EvidenceStatus.ABSTRACT_ONLY_NO_MATCH
    )
    tf = [Counter(w.bm25_terms) for w in windows]
    lengths = [max(1, len(w.bm25_terms)) for w in windows]
    df = Counter(t for terms in tf for t in terms)
    n = len(windows)
    avgdl = sum(lengths) / n
    results = []
    cap = max(1, min(2, int(max_snippets_per_condition)))
    for condition in conditions:
        clauses = [set(_terms(c)) for c in _DISJUNCTION_SPLIT_RE.split(condition)]
        scored = []
        for i, win in enumerate(windows):
            best = 0.0
            for terms in clauses:
                hits = len(terms & tf[i].keys())
                required = len(terms) if len(terms) <= 2 else max(2, math.ceil(0.6 * len(terms)))
                if not terms or hits < required:
                    continue
                if (terms & _ABSENCE_CUE_STEMS) and not (tf[i].keys() & _ABSENCE_CUE_STEMS):
                    continue
                score = 0.0
                for t in sorted(terms):
                    f = tf[i][t]
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    score += (
                        idf
                        * f
                        * (bm25_k1 + 1)
                        / (f + bm25_k1 * (1 - bm25_b + bm25_b * lengths[i] / avgdl))
                    )
                best = max(best, score)
            if best > 0:
                scored.append((best, i, win))
        scored.sort(key=lambda s: (-s[0], s[1]))
        selected = scored[:1]
        if selected and cap > 1:
            eligible = [
                s
                for s in scored[1:]
                if s[0] >= 0.4 * selected[0][0]
                and not _is_redundant_snippet(s[2].text, [selected[0][2].text])
            ]
            diverse = [
                s
                for s in eligible
                if _top_section(s[2].section_title) != _top_section(selected[0][2].section_title)
            ]
            second = (diverse if section_diversity and diverse else eligible)[:1]
            selected.extend(second)
        snippets = [
            EvidenceSnippet(
                w.section_title if section_labels else "",
                w.text,
                round(score, 4),
            )
            for score, _, w in selected
        ]
        results.append(
            ConditionEvidenceResult(
                paper_id,
                paper_title,
                paper_url,
                condition,
                EvidenceStatus.MATCH_FOUND if snippets else miss,
                scope,
                snippets,
            )
        )
    return results


def score_paper_by_evidence(results: Sequence[ConditionEvidenceResult]) -> float:
    """Lexical relevance only; never a score of whether the paper supports a claim."""
    return round(sum(r.snippets[0].score for r in results if r.snippets), 4)


def locate_evidence(
    backend: CorpusBackend,
    paper_ids: Sequence[str],
    conditions: Sequence[str],
    *,
    section_labels: bool = True,
    section_diversity: bool = True,
    max_snippets_per_condition: int = 2,
) -> LocateEvidenceOutput:
    """Locate lexical quotes across papers; interpretation belongs to the host LLM.

    ``section_labels`` and ``section_diversity`` are independent mechanism switches:
    labels control heading-path display, diversity controls second-pick section
    preference. No semantic section weights are applied to BM25 scoring in any mode.
    """
    clean_pids = list(dict.fromkeys(p.strip() for p in (paper_ids or []) if p and p.strip()))
    clean_conds = list(dict.fromkeys(c.strip() for c in (conditions or []) if c and c.strip()))

    if not clean_pids or not clean_conds:
        msg = "Both `paper_ids` and `conditions` must be non-empty lists."
        return LocateEvidenceOutput(
            paper_ids=clean_pids,
            conditions=clean_conds,
            section_labels=section_labels,
            section_diversity=section_diversity,
            results=[],
            status_summary={},
            truncated=False,
            truncation_notes=[],
            formatted_text=msg,
        )

    first_exc: Optional[Exception] = None
    error_messages: List[str] = []
    meta_errors: Dict[str, Exception] = {}

    try:
        batch_meta = backend.get_papers_batch(clean_pids)
    except Exception:
        batch_meta = {}
        for pid in clean_pids:
            try:
                batch_meta.update(backend.get_papers_batch([pid]))
            except Exception as exc:
                meta_errors[pid] = exc

    unresolved = [pid for pid in clean_pids if pid not in batch_meta and pid not in meta_errors]
    resolved_fallback: Dict[str, PaperNode] = {}
    if unresolved:
        try:
            resolved_fallback = backend.resolve_papers(unresolved)
        except Exception:
            for pid in unresolved:
                try:
                    resolved_fallback.update(backend.resolve_papers([pid]))
                except Exception as exc:
                    meta_errors[pid] = exc

    all_results: List[ConditionEvidenceResult] = []
    unavailable_papers: List[UnavailablePaperRecord] = []
    verified_paper_ids: List[str] = []
    scope_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    truncated_any = False
    truncation_notes: List[str] = []
    trace_nodes: List[TraceNodeSnapshot] = []

    # Fetch passages across the batch first, separating fulltext / abstract_fallback / no_text / error
    paper_records: List[Tuple[str, str, str, Optional[PaperNode], Sequence[SectionPassage]]] = []

    # Pre-fetch passages in bounded-concurrency waves when the backend is thread-safe
    # (per-paper HTML round trips overlap); results are consumed in input order below,
    # so output is identical to the serial fetch. Exceptions are captured per paper and
    # re-raised at the exact position the serial loop would have raised them.
    fetch_plan: List[str] = []
    for raw_pid in clean_pids:
        if raw_pid in meta_errors:
            continue
        meta = batch_meta.get(raw_pid) or resolved_fallback.get(raw_pid)
        canonical_pid = meta.paper_id if meta else raw_pid
        if canonical_pid not in fetch_plan:
            fetch_plan.append(canonical_pid)
    prefetched: Dict[str, Any] = {}
    prefetch_errors: Dict[str, Exception] = {}
    if fetch_plan:
        workers = (
            min(4, len(fetch_plan))
            if getattr(backend, "thread_safe_acquisition", False)
            else 1
        )
        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="citelode-passages"
            ) as pool:
                futures = {
                    pid: pool.submit(backend.get_paper_passages, pid) for pid in fetch_plan
                }
                for pid in fetch_plan:
                    try:
                        prefetched[pid] = futures[pid].result()
                    except Exception as exc:
                        prefetch_errors[pid] = exc
        else:
            for pid in fetch_plan:
                try:
                    prefetched[pid] = backend.get_paper_passages(pid)
                except Exception as exc:
                    prefetch_errors[pid] = exc

    for raw_pid in clean_pids:
        if raw_pid in meta_errors:
            exc = meta_errors[raw_pid]
            if first_exc is None:
                first_exc = exc
            error_messages.append(f"{raw_pid}: {exc}")
            unavailable_papers.append(
                UnavailablePaperRecord(
                    paper_id=raw_pid,
                    paper_title=raw_pid,
                    paper_url=build_paper_url(raw_pid),
                    reason=f"backend_error: {exc}",
                    is_error=True,
                )
            )
            scope_counts["unavailable"] += 1
            trace_nodes.append(
                TraceNodeSnapshot(
                    paper_id=raw_pid,
                    title=raw_pid,
                    year=None,
                    cited_by_count=0,
                    role="candidate",
                    score=0.0,
                    source_origin="locate_evidence_unavailable",
                )
            )
            continue
        meta: Optional[PaperNode] = batch_meta.get(raw_pid) or resolved_fallback.get(raw_pid)
        canonical_pid = meta.paper_id if meta else raw_pid
        title = meta.title if meta and meta.title else canonical_pid
        url = (
            meta.paper_url
            if meta and meta.paper_url
            else build_paper_url(
                canonical_pid, meta.aliases if meta else (), meta.doi if meta else None
            )
        )

        try:
            if canonical_pid in prefetch_errors:
                raise prefetch_errors[canonical_pid]
            passage_res = prefetched[canonical_pid]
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

        has_ft = any(p.source_scope == PassageSourceScope.FULLTEXT for p in passage_res.items)
        searchable = [
            p
            for p in passage_res.items
            if not has_ft or p.source_scope == PassageSourceScope.FULLTEXT
        ]
        segmented: List[_CandidateWindow] = []
        for p in searchable:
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

        scope_counts["fulltext" if has_ft else "abstract_fallback"] += 1
        verified_paper_ids.append(canonical_pid)
        paper_records.append((canonical_pid, title, url, meta, searchable))

    # Do not disguise a total backend exception across all requested papers as a valid empty reply
    if first_exc is not None and not paper_records and all(u.is_error for u in unavailable_papers):
        raise first_exc

    for canonical_pid, title, url, meta, p_items in paper_records:
        paper_results = locate_evidence_in_passages(
            paper_id=canonical_pid,
            paper_title=title,
            paper_url=url,
            passages=p_items,
            conditions=clean_conds,
            section_labels=section_labels,
            section_diversity=section_diversity,
            max_snippets_per_condition=max_snippets_per_condition,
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
    summary = dict(status_counts)

    formatted = _format_matrix(
        clean_pids=clean_pids,
        clean_conds=clean_conds,
        verified_count=len(verified_paper_ids),
        results=all_results,
        unavailable_papers=unavailable_papers,
        status_summary=summary,
        section_labels=section_labels,
        section_diversity=section_diversity,
        truncation_notes=truncation_notes,
    )

    return LocateEvidenceOutput(
        paper_ids=clean_pids,
        conditions=clean_conds,
        section_labels=section_labels,
        section_diversity=section_diversity,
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
    )


def _format_matrix(
    clean_pids: Sequence[str],
    clean_conds: Sequence[str],
    verified_count: int,
    results: Sequence[ConditionEvidenceResult],
    unavailable_papers: Sequence[UnavailablePaperRecord],
    status_summary: Dict[str, int],
    section_labels: bool,
    section_diversity: bool,
    truncation_notes: Sequence[str],
) -> str:
    labels = {c: f"C{i}" for i, c in enumerate(clean_conds, 1)}
    if section_labels and section_diversity:
        mode = "section-diversified BM25"
    elif section_labels:
        mode = "section-labeled BM25"
    elif section_diversity:
        mode = "diversity-filtered BM25"
    else:
        mode = "flat BM25"
    lines = [
        f"=== Snippet matrix ({mode}): {verified_count}/{len(clean_pids)} papers searched x {len(clean_conds)} conditions ===",
        "HIT=lexical match; FT_MISS=no match in fulltext; ABS_MISS=no match in abstract only; NO_TEXT=unavailable.",
        "Interpret subject, negation and support from quotes; lexical misses are not proof of absence.",
        "Conditions: " + " | ".join(f"{labels[c]}=`{c}`" for c in clean_conds),
        "Summary: " + ", ".join(f"{k.upper()}={v}" for k, v in status_summary.items()),
    ]
    grouped: Dict[str, List[ConditionEvidenceResult]] = {}
    for r in results:
        grouped.setdefault(r.paper_id, []).append(r)
    statuses = {
        EvidenceStatus.MATCH_FOUND: "HIT",
        EvidenceStatus.NO_MATCH_IN_FULLTEXT: "FT_MISS",
        EvidenceStatus.ABSTRACT_ONLY_NO_MATCH: "ABS_MISS",
    }
    for pid, rows in grouped.items():
        first = rows[0]
        scope = "fulltext" if first.source_scope == PassageSourceScope.FULLTEXT else "abstract-only"
        cells = "  ".join(f"{labels[r.condition]} {statuses[r.status]}" for r in rows)
        lines.extend(["", f"[{pid}] {first.paper_title} ({scope}) | {cells} | {first.paper_url}"])
        quotes: Dict[Tuple[str, str], List[str]] = {}
        for r in rows:
            for s in r.snippets:
                quotes.setdefault((s.section_title, s.text), []).append(labels[r.condition])
        for (path, quote), tags in quotes.items():
            location = f" ({path})" if path else ""
            lines.append(f'  {", ".join(tags)}{location} "{quote}"')
    if unavailable_papers:
        lines.extend(
            ["", f"## Unavailable Papers ({len(unavailable_papers)}; no conditions evaluated)"]
        )
        for u in unavailable_papers:
            kind = "BACKEND_ERROR" if u.is_error else "TEXT_UNAVAILABLE"
            lines.append(
                f"[{u.paper_id}] {u.paper_title} (no text) | all NO_TEXT | {kind}: {u.reason} {u.paper_url}"
            )
    if truncation_notes:
        lines.append("Pagination/Truncation Note: " + "; ".join(truncation_notes))
    return "\n".join(lines)
