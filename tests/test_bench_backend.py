"""Independent tiny corpora and ranking oracles; no downloads or model inference."""

from __future__ import annotations

import hashlib
import inspect
import json
import socket
import sqlite3
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.algorithms.coupling_ppr import expand_by_coupling
from src.backends.bench_backend import BenchBackend, BenchScopeError
from src.backends.bench_data import doris_pools, doris_record, litsearch_record
from src.backends.bench_index import BenchDataError, BenchIndexError, EncoderSpec
from src.config import load_settings
from src.contracts import CorpusBackend, PassageSourceScope


SPEC = EncoderSpec(
    name="synthetic-unit-test-not-a-model",
    revision="a" * 40,
    tokenizer_revision="b" * 40,
    dimension=2,
    max_seq_length=512,
    pooling="synthetic",
    query_prefix="query: ",
)


def paper(pid, title, abstract, refs, count, **extra):
    return dict(
        paper_id=pid,
        title=title,
        abstract=abstract,
        references=refs,
        cited_by_count=count,
        **extra,
    )


PAPERS = [
    paper(
        "s2:1",
        "Count sketch",
        "streaming frequency estimate",
        ["s2:9"],
        10,
        aliases=["oa:W1"],
        doi="10.1000/count",
        year=2020,
        pub_date="2020-06-01",
    ),
    paper(
        "s2:2",
        "KV compression",
        "memory attention kernel",
        ["s2:9", "s2:1"],
        0,
        year=2022,
        pub_date="2022-01-01",
    ),
    paper("s2:3", "Count sketch", "streaming frequency sketch", ["s2:9"], 5),
    paper(
        "s2:4",
        "Vectors only",
        "neural document neighbor",
        ["s2:2"],
        3,
        aliases=["arxiv:2401.00001"],
        year=2024,
        pub_date="2024-01-02",
    ),
]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path, data):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data),
        encoding="utf-8",
    )


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle(data_dir, dataset="litsearch", papers=None, documents=None):
    """Write fixture bytes independently of the production loader/normalizer."""
    rows = deepcopy(PAPERS if papers is None else papers)
    root = data_dir / "processed" / dataset
    root.mkdir(parents=True, exist_ok=True)
    write_jsonl(root / "papers.jsonl", rows)
    np.save(
        root / "document_vectors.npy",
        np.asarray([[0.6, 0.8], [1, 0], [0, 1], [-1, 0]], dtype=np.float32),
    )
    write_jsonl(
        root / "query_vectors.jsonl",
        [
            {"query": "streaming", "vector": [1, 0]},
            {"query": "attention", "vector": [0, 1]},
        ],
    )
    fingerprint = hashlib.sha256()
    for row in rows:
        text = f"Title: {row['title']}\nAbstract: {row.get('abstract', '')}"
        fingerprint.update(
            (json.dumps([row["paper_id"], text], ensure_ascii=False) + "\n").encode()
        )
    manifest = {
        "schema_version": "1.0",
        "dataset": dataset,
        "scope": (
            "full_corpus"
            if dataset == "litsearch"
            else "official_labeled_candidate_pool_per_query"
        ),
        "citation_count_scope": "global",
        "sources": [
            {
                "url": "https://example.invalid/synthetic",
                "revision": "synthetic-v1",
                "license": "synthetic-test-only",
            }
        ],
        "index": {
            "encoder": asdict(SPEC),
            "document_fingerprint": fingerprint.hexdigest(),
        },
        "files": {},
    }
    for name, filename in (
        ("papers", "papers.jsonl"),
        ("document_vectors", "document_vectors.npy"),
        ("query_vectors", "query_vectors.jsonl"),
    ):
        manifest["files"][name] = {
            "path": filename,
            "sha256": checksum(root / filename),
        }
    if documents is not None:
        write_jsonl(root / "documents.jsonl", documents)
        manifest["files"]["documents"] = {
            "path": "documents.jsonl",
            "sha256": checksum(root / "documents.jsonl"),
        }
    if dataset == "doris":
        write_jsonl(
            root / "candidate_pools.jsonl",
            [
                {"query_id": "0", "paper_ids": ["s2:1", "s2:3"]},
                {"query_id": "1", "paper_ids": ["s2:2", "s2:4"]},
            ],
        )
        manifest["files"]["candidate_pools"] = {
            "path": "candidate_pools.jsonl",
            "sha256": checksum(root / "candidate_pools.jsonl"),
        }
    write_json(root / "manifest.json", manifest)
    return root, manifest


class SyntheticEncoder:
    def __init__(self, spec=SPEC):
        self.spec, self.inputs = spec, []

    def encode_query(self, text):
        self.inputs.append(text)
        return [1.0, 0.0]


class TestBenchBackend(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data_dir = Path(temporary.name)
        self.root, self.manifest = bundle(self.data_dir)
        # This includes every search/coupling/parser check below, not just the constructor.
        self.network = patch.object(
            socket.socket,
            "connect",
            side_effect=AssertionError("Bench tests must be offline"),
        )
        self.network.start()
        self.addCleanup(self.network.stop)

    def backend(self, **kwargs):
        backend = BenchBackend(data_dir=self.data_dir, **kwargs)
        self.addCleanup(backend.close)
        return backend

    def update_file(self, name, rows):
        spec = self.manifest["files"][name]
        path = self.root / spec["path"]
        write_jsonl(path, rows)
        spec["sha256"] = checksum(path)
        write_json(self.root / "manifest.json", self.manifest)

    def test_frozen_contract_and_shared_settings_constructor(self):
        settings = load_settings(
            environ={},
            overrides={"backend.mode": "bench", "backend.data_dir": str(self.data_dir)},
        )
        with BenchBackend(**settings.backend_kwargs()) as backend:
            self.assertIsInstance(backend, CorpusBackend)
            for name in CorpusBackend.__abstractmethods__:
                self.assertFalse(inspect.iscoroutinefunction(getattr(backend, name)))
            self.assertEqual(backend.get_index_manifest()["active_paper_count"], 4)

    def test_hybrid_ranking_matches_hand_computed_rrf(self):
        result = self.backend().search_papers("streaming")
        self.assertEqual(
            [p.paper_id for p in result.items], ["s2:1", "s2:3", "s2:2", "s2:4"]
        )
        expected = {
            "s2:1": 1 / 61 + 1 / 62,
            "s2:3": 1 / 62 + 1 / 63,
            "s2:2": 1 / 61,
            "s2:4": 1 / 64,
        }
        for node in result.items:
            self.assertAlmostEqual(node.raw_score, expected[node.paper_id])
        self.assertEqual(result.total_estimate, 4)
        self.assertFalse(result.truncated)

    def test_limits_and_date_filter_keep_scope_and_unknown_dates_explicit(self):
        backend = self.backend()
        page = backend.search_papers("streaming", limit=1)
        self.assertEqual(
            (len(page.items), page.fetched_count, page.total_estimate, page.truncated),
            (1, 1, 4, True),
        )
        dated = backend.search_papers("streaming", date_to="2022-01-01")
        self.assertEqual({p.paper_id for p in dated.items}, {"s2:1", "s2:2"})
        self.assertIn("unknown_dates_excluded=1", dated.source_note)
        self.assertEqual(backend.search_papers("uncached", limit=0).items, [])
        self.assertTrue(backend.search_papers("uncached", limit=0).truncated)

    def test_unseen_query_never_silently_falls_back_or_loads_a_model(self):
        backend = self.backend()
        with self.assertRaisesRegex(BenchIndexError, "approved QueryEncoder"):
            backend.search_papers("not in frozen vectors")

    def test_explicit_encoder_uses_matched_space_and_exact_prefix(self):
        encoder = SyntheticEncoder()
        backend = self.backend(query_encoder=encoder)
        self.assertEqual(encoder.inputs, [])
        backend.search_papers("streaming")
        self.assertEqual(encoder.inputs, [])
        backend.search_papers("novel query")
        self.assertEqual(encoder.inputs, ["query: novel query"])
        self.assertEqual(backend.get_index_manifest()["index"]["encoder"], asdict(SPEC))

    def test_query_and_document_encoder_mismatch_is_rejected(self):
        for spec in (
            replace(SPEC, revision="c" * 40),
            replace(SPEC, query_prefix="other: "),
            replace(SPEC, max_seq_length=128),
        ):
            with self.subTest(spec=spec), self.assertRaises(BenchIndexError):
                self.backend(query_encoder=SyntheticEncoder(spec))

    def test_invalid_query_vectors_are_rejected(self):
        for vector in ([1], [0, 0], [2, 0], [float("nan"), 0]):
            self.update_file(
                "query_vectors", [{"query": "streaming", "vector": vector}]
            )
            with self.subTest(vector=vector), self.assertRaises(BenchIndexError):
                self.backend()

    def test_title_doi_alias_and_arxiv_resolution_preserve_input_keys(self):
        backend = self.backend()
        inputs = [
            " https://doi.org/10.1000/COUNT ",
            "https://openalex.org/W1",
            "2401.00001v2",
            "Vectors only",
            "s2:missing",
        ]
        result = backend.resolve_papers(inputs)
        self.assertEqual(set(result), set(inputs[:-1]))
        self.assertEqual(result[inputs[0]].paper_id, "s2:1")
        self.assertEqual(result[inputs[2]].paper_id, "s2:4")
        self.assertEqual(result[inputs[3]].paper_id, "s2:4")
        with self.assertRaisesRegex(BenchDataError, "Ambiguous"):
            backend.resolve_papers(["Count sketch"])
        self.assertEqual(backend.resolve_papers(["Count sketch II"]), {})
        self.assertEqual(backend.get_papers_batch(["Vectors only"]), {})

    def test_citing_union_deduplicates_and_preserves_dangling_references(self):
        backend = self.backend()
        page = backend.get_citing_papers(["s2:9", "oa:W1"], limit=2)
        self.assertEqual([p.paper_id for p in page.items], ["s2:1", "s2:3"])
        self.assertEqual(
            (page.total_estimate, page.fetched_count, page.truncated), (3, 2, True)
        )
        self.assertIn("citing_scope=local", page.source_note)
        self.assertEqual(backend.get_papers_batch(["s2:9"]), {})
        self.assertEqual(backend.get_papers_batch(["s2:2"])["s2:2"].cited_by_count, 0)
        self.assertIn("s2:9", backend.get_papers_batch(["s2:1"])["s2:1"].references)
        self.assertEqual(backend.get_citing_papers([]).total_estimate, 0)
        self.assertEqual(
            [
                p.paper_id
                for p in backend.get_citing_papers(["s2:9"], date_to="2020-12-31").items
            ],
            ["s2:1"],
        )

    def test_returns_are_copies_and_search_does_not_mutate_metadata_scores(self):
        backend = self.backend()
        node = backend.search_papers("streaming").items[0]
        node.references.clear()
        node.title = "corrupted"
        actual = backend.get_papers_batch(["s2:1"])["s2:1"]
        self.assertEqual(actual.title, "Count sketch")
        self.assertEqual(actual.references, ["s2:9"])
        self.assertEqual(actual.raw_score, 0)
        manifest = backend.get_index_manifest()
        manifest["sources"].clear()
        self.assertTrue(backend.get_index_manifest()["sources"])

    def test_merge_persists_identity_references_and_deduplicates_rankings(self):
        cache = self.data_dir / "cache.sqlite3"
        backend = self.backend(alias_cache_path=cache)
        node = backend.get_papers_batch(["s2:1"])["s2:1"]
        node.aliases += ["s2:4", "arxiv:2401.00001"]
        backend.register_alias_merge("s2:1", node)
        self.assertEqual(backend.get_papers_batch(["s2:4"])["s2:4"].paper_id, "s2:1")
        self.assertEqual(
            backend.get_papers_batch(["s2:1"])["s2:1"].references, ["s2:2", "s2:9"]
        )
        ids = [p.paper_id for p in backend.search_papers("streaming").items]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 3)
        backend.close()
        reopened = self.backend(alias_cache_path=cache)
        self.assertEqual(
            reopened.resolve_papers(["2401.00001"])["2401.00001"].paper_id, "s2:1"
        )
        self.assertEqual(reopened.get_index_manifest()["alias_merge_count"], 1)

    def test_merge_is_atomic_on_cache_write_failure(self):
        backend = self.backend(alias_cache_path=self.data_dir / "cache.sqlite3")
        node = backend.get_papers_batch(["s2:1"])["s2:1"]
        node.aliases.append("s2:4")
        backend._state.execute("DROP TABLE bench_merges")
        with self.assertRaises(sqlite3.OperationalError):
            backend.register_alias_merge("s2:1", node)
        self.assertEqual(backend.get_papers_batch(["s2:4"])["s2:4"].paper_id, "s2:4")
        self.assertEqual(backend.get_index_manifest()["alias_merge_count"], 0)

    def test_coupling_uses_real_backend_without_creating_fake_external_nodes(self):
        result = expand_by_coupling(self.backend(), ["s2:1"])
        self.assertIn("s2:3", {item.node.paper_id for item in result.items})
        self.assertNotIn("s2:9", {item.node.paper_id for item in result.items})
        self.assertTrue(
            any(
                "global citation count unavailable" in note
                for note in result.truncation_notes
            )
        )

    def test_qrels_are_not_loaded_or_exposed(self):
        (self.root / "qrels.json").write_text(
            "NOT EVEN VALID JSON; TOPSECRET_LABEL", encoding="utf-8"
        )
        backend = self.backend()
        exported = json.dumps(backend.get_index_manifest()) + json.dumps(
            [p.to_dict() for p in backend.search_papers("streaming").items]
        )
        self.assertNotIn("TOPSECRET_LABEL", exported)
        rows = deepcopy(PAPERS)
        rows[0]["relevance"] = 5
        self.update_file("papers", rows)
        with self.assertRaisesRegex(BenchDataError, "labels"):
            self.backend()

    def test_doris_requires_known_query_and_scopes_every_method(self):
        bundle(self.data_dir, dataset="doris")
        for query in (None, "", "missing"):
            with self.subTest(query=query), self.assertRaises(BenchScopeError):
                self.backend(dataset="doris", query_id=query)
        backend = self.backend(dataset="doris", query_id="0")
        self.assertEqual(
            {p.paper_id for p in backend.search_papers("streaming").items},
            {"s2:1", "s2:3"},
        )
        self.assertEqual(backend.resolve_papers(["s2:2"]), {})
        self.assertEqual(backend.get_papers_batch(["s2:2"]), {})
        self.assertEqual(
            {p.paper_id for p in backend.get_citing_papers(["s2:9"]).items},
            {"s2:1", "s2:3"},
        )
        with self.assertRaises(BenchScopeError):
            backend.get_paper_passages("s2:2")
        node = backend.get_papers_batch(["s2:1"])["s2:1"]
        node.aliases.append("s2:2")
        with self.assertRaises(BenchScopeError):
            backend.register_alias_merge("s2:1", node)
        with self.assertRaises(AttributeError):
            backend.query_id = "1"
        with self.assertRaises(BenchScopeError):
            self.backend(query_id="0")

    def test_doris_rejects_missing_pool_members_and_label_fields(self):
        self.root, self.manifest = bundle(self.data_dir, dataset="doris")
        for row in (
            {"query_id": "0", "paper_ids": ["s2:missing"]},
            {"query_id": "0", "paper_ids": ["s2:1"], "aspects": ["label"]},
            {"query_id": "0", "paper_ids": ["s2:1", "s2:1"]},
        ):
            self.update_file("candidate_pools", [row])
            with self.subTest(row=row), self.assertRaises(BenchScopeError):
                self.backend(dataset="doris", query_id="0")

    def test_source_and_schema_provenance_are_required(self):
        for change in (
            {"citation_count_scope": "local"},
            {"schema_version": "2.0"},
            {"sources": []},
            {"scope": "unknown"},
        ):
            modified = {**self.manifest, **change}
            write_json(self.root / "manifest.json", modified)
            with self.subTest(change=change), self.assertRaises(BenchDataError):
                self.backend()

    def test_unknown_citation_count_or_references_cannot_default_to_zero(self):
        for key, value in (
            ("cited_by_count", None),
            ("cited_by_count", True),
            ("cited_by_count", -1),
            ("references", None),
        ):
            rows = deepcopy(PAPERS)
            rows[0][key] = value
            self.update_file("papers", rows)
            with self.subTest(key=key, value=value), self.assertRaises(BenchDataError):
                self.backend()
        rows = deepcopy(PAPERS)
        del rows[0]["cited_by_count"]
        self.update_file("papers", rows)
        with self.assertRaises(BenchDataError):
            self.backend()

    def test_checksums_and_path_confinement_are_enforced(self):
        spec = self.manifest["files"]["papers"]
        spec["sha256"] = "0" * 64
        write_json(self.root / "manifest.json", self.manifest)
        with self.assertRaisesRegex(BenchDataError, "sha256"):
            self.backend()
        spec["path"] = "../escape.jsonl"
        write_json(self.root / "manifest.json", self.manifest)
        with self.assertRaisesRegex(BenchDataError, "escapes"):
            self.backend()

    def test_vector_row_order_text_and_shape_cannot_drift(self):
        for rows in (
            list(reversed(PAPERS)),
            [{**PAPERS[0], "abstract": "different"}, *PAPERS[1:]],
        ):
            self.update_file("papers", rows)
            with (
                self.subTest(rows=rows),
                self.assertRaisesRegex(BenchIndexError, "fingerprint"),
            ):
                self.backend()
        self.update_file("papers", PAPERS)
        path = self.root / "document_vectors.npy"
        for values in (np.ones((3, 2)), np.zeros((4, 2)), np.full((4, 2), np.nan)):
            np.save(path, values)
            self.manifest["files"]["document_vectors"]["sha256"] = checksum(path)
            write_json(self.root / "manifest.json", self.manifest)
            with self.subTest(values=values), self.assertRaises(BenchIndexError):
                self.backend()

    def test_unpinned_or_underspecified_encoder_is_rejected(self):
        for key, value in (
            ("revision", "main"),
            ("tokenizer_revision", "latest"),
            ("dimension", True),
            ("normalize", False),
        ):
            modified = deepcopy(self.manifest)
            modified["index"]["encoder"][key] = value
            write_json(self.root / "manifest.json", modified)
            with self.subTest(key=key), self.assertRaises(BenchIndexError):
                self.backend()

    def test_abstract_fallback_and_true_no_text_are_distinct(self):
        rows = deepcopy(PAPERS)
        rows[3]["abstract"] = ""
        self.root, self.manifest = bundle(self.data_dir, papers=rows)
        backend = self.backend()
        abstract = backend.get_paper_passages("s2:1")
        self.assertEqual(
            abstract.items[0].source_scope, PassageSourceScope.ABSTRACT_FALLBACK
        )
        self.assertEqual(abstract.items[0].char_offset, 0)
        empty = backend.get_paper_passages("s2:4")
        self.assertEqual(empty.items, [])
        self.assertTrue(empty.source_note.startswith("no_text_available"))
        with self.assertRaises(BenchScopeError):
            backend.get_paper_passages("s2:missing")

    def test_body_passages_offsets_code_urls_and_copy_isolation(self):
        docs = [
            {
                "paper_id": "s2:1",
                "body_text": [
                    {"section": "Method", "text": "  We use Ω and cafe\u0301.  "},
                    {
                        "section": "Experiments",
                        "text": "Code https://github.com/example/repo.\nLatency 2 ms.",
                    },
                    {"section": "References", "text": "This is a bibliography entry."},
                ],
            }
        ]
        bundle(self.data_dir, documents=docs)
        backend = self.backend()
        passages = backend.get_paper_passages("s2:1")
        record = backend.get_document_record("s2:1")
        self.assertEqual(len(passages.items), 2)
        self.assertEqual(passages.items[0].text, "We use Ω and café.")
        for p in passages.items:
            self.assertEqual(p.source_scope, PassageSourceScope.FULLTEXT)
            self.assertEqual(
                record["normalized_text"][p.char_offset : p.char_offset + len(p.text)],
                p.text,
            )
        self.assertNotIn("bibliography", record["normalized_text"])
        self.assertIn(
            "https://github.com/example/repo",
            backend.get_papers_batch(["s2:1"])["s2:1"].code_urls,
        )
        passages.items[0].text = "changed"
        self.assertNotEqual(backend.get_paper_passages("s2:1").items[0].text, "changed")

    def test_modern_s2orc_spans_preserve_sections_and_exclude_metadata(self):
        text = "Title\n\nAbstract fake\n\n1 Method\n\nWe use Ω.\n\n2 Experiments\n\nLatency 2 ms.\n\nReferences\n\nIgnore ref."

        def span(value):
            start = text.index(value)
            return {"start": start, "end": start + len(value)}

        annotations = {
            "title": json.dumps([span("Title")]),
            "abstract": json.dumps([span("Abstract fake")]),
            "sectionheader": json.dumps(
                [span("1 Method"), span("2 Experiments"), span("References")]
            ),
            "paragraph": json.dumps(
                [
                    span(v)
                    for v in (
                        "Abstract fake",
                        "We use Ω.",
                        "Latency 2 ms.",
                        "Ignore ref.",
                    )
                ]
            ),
            "bibentry": json.dumps([span("Ignore ref.")]),
        }
        bundle(
            self.data_dir,
            documents=[
                {
                    "paper_id": "s2:1",
                    "s2orc": {"content": {"text": text, "annotations": annotations}},
                }
            ],
        )
        result = self.backend().get_paper_passages("s2:1")
        self.assertEqual(
            [(p.section_title, p.text) for p in result.items],
            [("1 Method", "We use Ω."), ("2 Experiments", "Latency 2 ms.")],
        )

    def test_malformed_s2orc_is_an_error_not_abstract_fallback(self):
        bundle(
            self.data_dir,
            documents=[
                {
                    "paper_id": "s2:1",
                    "s2orc": {
                        "content": {
                            "text": "body",
                            "annotations": {"paragraph": '[{"start":0,"end":99}]'},
                        }
                    },
                }
            ],
        )
        with self.assertRaisesRegex(BenchDataError, "character range"):
            self.backend().get_paper_passages("s2:1")

    def test_identical_s2orc_paragraph_spans_emit_text_once(self):
        text = "Café 算法.\n\nSecond paragraph."
        end = text.index("\n\n")
        paragraphs = [
            {"start": 0, "end": end},
            {"start": 0, "end": end},
            {"start": end + 2, "end": len(text)},
        ]
        bundle(
            self.data_dir,
            documents=[
                {
                    "paper_id": "s2:1",
                    "s2orc": {
                        "content": {
                            "text": text,
                            "annotations": {"paragraph": json.dumps(paragraphs)},
                        }
                    },
                }
            ],
        )
        backend = self.backend()
        result = backend.get_paper_passages("s2:1")
        self.assertEqual(
            [p.text for p in result.items], ["Café 算法.", "Second paragraph."]
        )
        normalized = backend.get_document_record("s2:1")["normalized_text"]
        self.assertEqual(normalized, text)
        for passage in result.items:
            self.assertEqual(
                normalized[
                    passage.char_offset : passage.char_offset + len(passage.text)
                ],
                passage.text,
            )

    def test_distinct_overlapping_s2orc_paragraphs_still_fail(self):
        bundle(
            self.data_dir,
            documents=[
                {
                    "paper_id": "s2:1",
                    "s2orc": {
                        "content": {
                            "text": "abcdefghij",
                            "annotations": {
                                "paragraph": '[{"start":0,"end":7},{"start":4,"end":10}]'
                            },
                        }
                    },
                }
            ],
        )
        with self.assertRaisesRegex(BenchDataError, "Overlapping S2ORC paragraphs"):
            self.backend().get_paper_passages("s2:1")

    def test_empty_supported_body_can_fall_back(self):
        bundle(self.data_dir, documents=[{"paper_id": "s2:1", "body_text": []}])
        self.assertEqual(
            self.backend().get_paper_passages("s2:1").items[0].source_scope,
            PassageSourceScope.ABSTRACT_FALLBACK,
        )

    def test_frozen_document_changed_after_open_is_not_silently_used(self):
        root, _ = bundle(
            self.data_dir,
            documents=[{"paper_id": "s2:1", "full_text": "Original body"}],
        )
        backend = self.backend()
        write_jsonl(
            root / "documents.jsonl",
            [{"paper_id": "s2:1", "full_text": "Modified body"}],
        )
        with self.assertRaisesRegex(BenchDataError, "changed"):
            backend.get_paper_passages("s2:1")

    def test_persistent_alias_state_is_isolated_by_doris_query(self):
        bundle(self.data_dir, dataset="doris")
        cache = self.data_dir / "aliases.sqlite3"
        first = self.backend(dataset="doris", query_id="0", alias_cache_path=cache)
        node = first.get_papers_batch(["s2:1"])["s2:1"]
        node.aliases.append("arxiv:2001.00001")
        first.register_alias_merge("s2:1", node)
        other = self.backend(dataset="doris", query_id="1", alias_cache_path=cache)
        self.assertEqual(other.resolve_papers(["arxiv:2001.00001"]), {})
        self.assertEqual(other.get_index_manifest()["alias_merge_count"], 0)
        again = self.backend(dataset="doris", query_id="0", alias_cache_path=cache)
        self.assertEqual(
            again.resolve_papers(["arxiv:2001.00001"])["arxiv:2001.00001"].paper_id,
            "s2:1",
        )

    def test_alias_cache_cannot_modify_frozen_bundle(self):
        with self.assertRaisesRegex(BenchDataError, "outside the frozen bundle"):
            self.backend(alias_cache_path=self.root / "papers.jsonl")
        self.assertEqual(
            checksum(self.root / "papers.jsonl"),
            self.manifest["files"]["papers"]["sha256"],
        )

    def test_corpusid_url_and_external_reference_urls_use_one_identity(self):
        rows = deepcopy(PAPERS)
        rows[0]["references"] = ["https://api.semanticscholar.org/CorpusID:9"]
        self.update_file("papers", rows)
        backend = self.backend()
        self.assertEqual(
            backend.resolve_papers(["https://api.semanticscholar.org/CorpusID:1"])[
                "https://api.semanticscholar.org/CorpusID:1"
            ].paper_id,
            "s2:1",
        )
        self.assertEqual(backend.get_citing_papers(["s2:9"]).total_estimate, 3)

    def test_invalid_inputs_and_closed_backend_are_explicit(self):
        backend = self.backend()
        for kwargs in (
            {"limit": -1},
            {"limit": True},
            {"date_to": "2022-02-30"},
            {"date_to": "20220101"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(BenchDataError):
                backend.search_papers("streaming", **kwargs)
        for value in ("s2:1", [None], [""]):
            with self.subTest(value=value), self.assertRaises(BenchDataError):
                backend.resolve_papers(value)
        backend.close()
        backend.close()
        with self.assertRaisesRegex(BenchDataError, "closed"):
            backend.search_papers("streaming")


class TestOfficialRecordAdapters(unittest.TestCase):
    def test_litsearch_outgoing_ids_and_global_count_have_separate_meanings(self):
        result = litsearch_record(
            {
                "corpusid": 17,
                "title": "Title",
                "abstract": "Body",
                "citations": [19, 18, 19],
                "full_paper": "unused",
            },
            {"cited_by_count": 500},
        )
        self.assertEqual(result["paper_id"], "s2:17")
        self.assertEqual(result["references"], ["s2:18", "s2:19"])
        self.assertEqual(result["cited_by_count"], 500)
        with self.assertRaises(BenchDataError):
            litsearch_record({"corpusid": 17, "citations": []}, {})

    def test_doris_uses_original_abstract_and_membership_without_labels(self):
        row = doris_record(
            "abstract-1",
            {
                "title": "Title",
                "original_abstract": "Original",
                "masked_abstract": "MASKED",
                "score": "ANSWER",
            },
            {"references": [], "cited_by_count": 0},
        )
        self.assertEqual(row["paper_id"], "doris:abstract-1")
        self.assertEqual(row["abstract"], "Original")
        self.assertNotIn("ANSWER", json.dumps(row))
        pools = doris_pools(
            [{"candidate_pool": ["abstract-1"], "aspects": {"ANSWER": 4}}]
        )
        self.assertEqual(pools, [{"query_id": "0", "paper_ids": ["doris:abstract-1"]}])
        with self.assertRaises(BenchDataError):
            doris_record("abstract-1", {"title": "Title"}, {})


if __name__ == "__main__":
    unittest.main()
