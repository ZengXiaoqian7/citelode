"""Offline BM25/cosine RRF over the same frozen title/abstract records.

Document vectors are supplied by data preparation, never downloaded or encoded
here. Query vectors come from a frozen cache or an explicitly injected encoder.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping, Protocol, Sequence

import numpy as np


class BenchDataError(ValueError):
    """A local benchmark artifact is missing, inconsistent or malformed."""


class BenchIndexError(BenchDataError):
    """The dense index cannot be used in its declared embedding space."""


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    revision: str
    tokenizer_revision: str
    dimension: int
    max_seq_length: int
    pooling: str
    query_prefix: str = ""
    document_prefix: str = ""
    normalize: bool = True
    preprocessing: str = "title_abstract_v1"

    def __post_init__(self):
        for name in ("name", "pooling"):
            if (
                not isinstance(getattr(self, name), str)
                or not getattr(self, name).strip()
            ):
                raise BenchIndexError(f"Encoder {name} must be explicit")
        for name in ("revision", "tokenizer_revision"):
            if not isinstance(getattr(self, name), str) or not re.fullmatch(
                r"[0-9a-f]{40,64}", getattr(self, name)
            ):
                raise BenchIndexError(f"Encoder {name} must be a pinned commit/hash")
        for name in ("dimension", "max_seq_length"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise BenchIndexError(f"Encoder {name} must be a positive integer")
        if self.normalize is not True or self.preprocessing != "title_abstract_v1":
            raise BenchIndexError("Expected normalized vectors and title_abstract_v1")
        if not all(
            isinstance(v, str) for v in (self.query_prefix, self.document_prefix)
        ):
            raise BenchIndexError("Encoder prefixes must be strings")


class QueryEncoder(Protocol):
    spec: EncoderSpec

    def encode_query(self, text: str) -> Sequence[float]:
        """Encode already-prefixed text under exactly this spec, without side effects."""


def document_text(title: str, abstract: str) -> str:
    return f"Title: {title}\nAbstract: {abstract}"


def document_fingerprint(records: Sequence[tuple[str, str]]) -> str:
    """Bind vector row order AND complete model-input text, not just paper IDs."""
    digest = hashlib.sha256()
    for paper_id, text in records:
        digest.update(
            (json.dumps([paper_id, text], ensure_ascii=False) + "\n").encode("utf-8")
        )
    return digest.hexdigest()


def _terms(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def _vector(raw, dimension: int) -> np.ndarray:
    try:
        vector = np.asarray(raw)
        if vector.dtype.kind not in "fiu":
            raise BenchIndexError("Query vector must contain real numeric values")
        vector = vector.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise BenchIndexError("Invalid query vector") from exc
    if vector.shape != (dimension,) or not np.isfinite(vector).all():
        raise BenchIndexError("Query vector has wrong dimension or nonfinite values")
    if not math.isclose(float(np.linalg.norm(vector)), 1.0, abs_tol=1e-4):
        raise BenchIndexError("Query vector is not L2-normalized")
    return vector


class HybridIndex:
    def __init__(
        self,
        records: Sequence[tuple[str, str]],
        vector_path: Path,
        specification: Mapping,
        fingerprint: str,
        query_vectors: Mapping[str, Sequence[float]],
        query_encoder: QueryEncoder | None = None,
    ):
        try:
            self.spec = EncoderSpec(**specification)
        except TypeError as exc:
            raise BenchIndexError("Incomplete or unknown encoder fields") from exc
        self.ids = [pid for pid, _ in records]
        model_records = [
            (pid, self.spec.document_prefix + text) for pid, text in records
        ]
        self.fingerprint = document_fingerprint(model_records)
        if fingerprint != self.fingerprint:
            raise BenchIndexError(
                "Dense document fingerprint/order differs from corpus"
            )
        if query_encoder is not None and query_encoder.spec != self.spec:
            raise BenchIndexError("Query encoder and document encoder specs differ")
        self.encoder = query_encoder
        self.query_vectors = {
            query: _vector(raw, self.spec.dimension)
            for query, raw in query_vectors.items()
        }
        try:
            self.vectors = np.load(vector_path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise BenchIndexError("Cannot read document_vectors.npy") from exc
        if (
            self.vectors.shape != (len(records), self.spec.dimension)
            or self.vectors.dtype.kind != "f"
        ):
            raise BenchIndexError(
                "Document vector shape/dtype differs from encoder/corpus"
            )
        for start in range(0, len(records), 4096):
            block = self.vectors[start : start + 4096]
            if not np.isfinite(block).all() or not np.allclose(
                np.linalg.norm(block, axis=1), 1.0, atol=1e-4, rtol=0
            ):
                raise BenchIndexError(
                    "Document vectors must be finite and L2-normalized"
                )
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = []
        for position, (_, text) in enumerate(records):
            terms = Counter(_terms(text))
            self.lengths.append(sum(terms.values()))
            for term, frequency in terms.items():
                self.postings[term].append((position, frequency))
        self.avgdl = sum(self.lengths) / max(1, len(records)) or 1.0

    def search(
        self,
        query: str,
        allowed: set[str],
        canonical: Callable[[str], str],
    ) -> list[tuple[str, float]]:
        vector = self.query_vectors.get(query)
        if vector is None:
            if self.encoder is None:
                raise BenchIndexError(
                    "No frozen vector for this query; inject an approved QueryEncoder. "
                    "BenchBackend never downloads or silently substitutes a model/BM25-only search."
                )
            vector = _vector(
                self.encoder.encode_query(self.spec.query_prefix + query),
                self.spec.dimension,
            )
        positions = [i for i, pid in enumerate(self.ids) if canonical(pid) in allowed]
        if not positions:
            return []
        position_set = set(positions)
        lexical = defaultdict(float)
        n = len(self.ids)
        for term in set(_terms(query)):
            postings = self.postings.get(term, [])
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, frequency in postings:
                if i in position_set:
                    denominator = frequency + 1.5 * (
                        1 - 0.75 + 0.75 * self.lengths[i] / self.avgdl
                    )
                    lexical[i] += idf * frequency * 2.5 / denominator
        dense = self.vectors[positions] @ vector
        if not np.isfinite(dense).all():
            raise BenchIndexError("Nonfinite dense search scores")
        channels = (
            sorted(lexical, key=lambda i: (-lexical[i], self.ids[i])),
            [
                positions[j]
                for j in sorted(
                    range(len(positions)),
                    key=lambda j: (-float(dense[j]), self.ids[positions[j]]),
                )
            ],
        )
        scores = defaultdict(float)
        for ranking in channels:
            seen = set()
            for i in ranking:
                pid = canonical(self.ids[i])
                if pid not in seen:
                    seen.add(pid)
                    scores[pid] += 1.0 / (60 + len(seen))
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))

    def to_manifest(self) -> dict:
        return {
            "encoder": asdict(self.spec),
            "document_fingerprint": self.fingerprint,
            "document_count": len(self.ids),
            "bm25": {"k1": 1.5, "b": 0.75, "tokenizer": "unicode_casefold_alnum_v1"},
            "rrf_k": 60,
            "query_provider": (
                "injected_encoder" if self.encoder else "frozen_query_vectors"
            ),
            "bm25_statistics": "frozen_full_corpus",
            "alias_ranking": "best_channel_rank_per_canonical_id",
        }

    def close(self):
        mapping = getattr(self.vectors, "_mmap", None)
        if mapping is not None:
            mapping.close()
