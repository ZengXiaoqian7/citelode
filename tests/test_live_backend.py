"""LiveBackend protocol tests with synthetic HTTP, SQLite and real HTML parsing."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from xml.etree.ElementTree import Element, SubElement, tostring

from src.algorithms.coupling_ppr import expand_by_coupling
from src.backends.live_backend import (
    AmbiguousPaperError,
    LiveBackend,
    LiveMetadataUnavailableError,
    LiveParseError,
    LiveRequestError,
    arxiv_identifier,
    normalize_arxiv_html,
    parse_arxiv_feed,
    parse_openalex_work,
    reconstruct_abstract,
)
from src.backends.live_http import HTTPResponse
from src.contracts import CorpusBackend, PassageSourceScope, merge_paper_nodes

HAS_TRACK_B = importlib.util.find_spec("src.servers.ours_mcp") is not None


def work(
    number=1,
    *,
    title=None,
    abstract="A reliable abstract.",
    refs=(),
    count=0,
    arxiv=None,
    published="2023-05-30",
):
    words = abstract.split() if abstract is not None else []
    index = {}
    for position, word in enumerate(words):
        index.setdefault(word, []).append(position)
    return {
        "id": f"https://openalex.org/W{number}",
        "display_name": title or f"Synthetic work {number}",
        "doi": f"https://doi.org/10.1234/paper{number}",
        "publication_year": int(published[:4]),
        "publication_date": published,
        "authorships": [{"author": {"display_name": "Test Author"}}],
        "abstract_inverted_index": index if abstract is not None else None,
        "referenced_works": [f"https://openalex.org/W{ref}" for ref in refs],
        "cited_by_count": count,
        "locations": (
            [{"landing_page_url": "https://arxiv.org/abs/" + arxiv}] if arxiv else []
        ),
        "primary_location": {"source": {"display_name": "Test venue"}},
        "updated_date": "2026-11-01T12:00:00Z",
    }


def page(records, total=None, cursor=None):
    return {
        "results": records,
        "meta": {
            "count": len(records) if total is None else total,
            "next_cursor": cursor,
        },
    }


def atom(entries, total=None):
    ns = "http://www.w3.org/2005/Atom"
    root = Element("{" + ns + "}feed")
    SubElement(root, "{http://a9.com/-/spec/opensearch/1.1/}totalResults").text = str(
        len(entries) if total is None else total
    )
    for identifier, title in entries:
        entry = SubElement(root, "{" + ns + "}entry")
        for key, value in {
            "id": "http://arxiv.org/abs/" + identifier,
            "title": title,
            "summary": "An arXiv abstract with https://github.com/example/repo.",
            "published": "2023-05-30T00:00:00Z",
            "updated": "2023-06-01T00:00:00Z",
        }.items():
            SubElement(entry, "{" + ns + "}" + key).text = value
        author = SubElement(entry, "{" + ns + "}author")
        SubElement(author, "{" + ns + "}name").text = "arXiv Author"
    return tostring(root)


HTML = b"""<html><body><nav>not evidence</nav><article class="ltx_document">
<h1>Document title</h1><div class="ltx_abstract"><p>Abstract is not the body.</p></div>
<section><h2>2 Related Work</h2><p>Earlier work reports speedups.</p></section>
<section><h2>3 Method</h2><p>Our method uses a <math alttext="x+y">duplicate</math> sketch.</p>
<ul><li><p>One list item.</p></li></ul><p>Code: <a href="https://github.com/example/live-code">repository</a>.</p>
<h3>3.1 Unicode</h3><p>\xe4\xb8\xad\xe6\x96\x87 and caf\xc3\xa9.</p></section>
<section class="ltx_bibliography"><h2>References</h2><p>not evidence bibliography</p></section>
<script>not evidence script</script></article></body></html>"""


class Router:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def __call__(self, url, headers, timeout):
        parsed = urlsplit(url)
        query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
        self.calls.append((url, dict(headers), timeout))
        result = self.handler(parsed.hostname, unquote(parsed.path), query)
        if isinstance(result, HTTPResponse):
            return result
        if isinstance(result, dict):
            return HTTPResponse(
                200,
                json.dumps(result).encode(),
                {"Content-Type": "application/json"},
                url,
            )
        if isinstance(result, bytes):
            return HTTPResponse(200, result, {"Content-Type": "text/html"}, url)
        status = result if type(result) is int else 404
        return HTTPResponse(status, b"not available", {}, url)


class TestLiveParsers(unittest.TestCase):
    def test_identifiers_preserve_revision_and_support_old_arxiv_namespaces(self):
        self.assertEqual(
            arxiv_identifier("https://arxiv.org/pdf/2305.18290v2.pdf"),
            ("2305.18290", "v2"),
        )
        self.assertEqual(
            arxiv_identifier("arxiv:hep-th/9901001v3"), ("hep-th/9901001", "v3")
        )
        self.assertIsNone(arxiv_identifier("https://example.org/abs/2305.18290"))

    def test_openalex_mapping_reconstructs_abstract_and_retains_dangling_refs(self):
        node = parse_openalex_work(
            work(refs=[42, 42, 900], arxiv="2305.18290v2", count=0)
        )
        self.assertEqual(node.paper_id, "oa:W1")
        self.assertEqual(node.cited_by_count, 0)
        self.assertEqual(node.references, ["oa:W42", "oa:W900"])
        self.assertEqual(node.aliases, ["arxiv:2305.18290"])
        self.assertEqual(node.abstract, "A reliable abstract.")
        self.assertEqual(node.doi, "10.1234/paper1")

    def test_missing_or_invalid_counts_and_reference_scope_do_not_become_zero(self):
        for key, value in (
            ("cited_by_count", None),
            ("cited_by_count", -1),
            ("cited_by_count", True),
            ("referenced_works", None),
            ("doi", 123),
            ("publication_year", "2023"),
        ):
            raw = work()
            raw[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(LiveParseError):
                parse_openalex_work(raw)

    def test_inconsistent_abstract_indices_are_errors(self):
        self.assertEqual(
            reconstruct_abstract({"again": [1, 2], "once": [0]}), "once again again"
        )
        for value in ({"a": [0], "b": [0]}, {"a": [2]}, {"a": [-1]}, {"a": [True]}):
            with self.subTest(value=value), self.assertRaises(LiveParseError):
                reconstruct_abstract(value)

    def test_html_sections_math_and_unicode_have_exact_normalized_offsets(self):
        passages, normalized = normalize_arxiv_html(HTML, "oa:W1")
        self.assertEqual(len(passages), 5)
        self.assertEqual(passages[0].section_title, "2 Related Work")
        # Hierarchical heading stack: subsection titles keep their parent section.
        self.assertEqual(passages[1].section_title, "3 Method")
        self.assertEqual(passages[-1].section_title, "3 Method > 3.1 Unicode")
        self.assertIn("x+y", normalized)
        self.assertIn("中文 and café", normalized)
        self.assertEqual(normalized.count("One list item."), 1)
        self.assertNotIn("not evidence", normalized)
        self.assertNotIn("Abstract is not", normalized)
        for index, passage in enumerate(passages):
            self.assertEqual(passage.passage_index, index)
            self.assertEqual(
                normalized[
                    passage.char_offset : passage.char_offset + len(passage.text)
                ],
                passage.text,
            )

    def test_heading_stack_pops_by_level_and_keeps_offsets(self):
        html = b"""<html><body><article class="ltx_document">
<h2>2 Related Work</h2><p>Prior methods are training-free.</p>
<h3>2.1 KV Cache Eviction</h3><p>H2O evicts tokens.</p>
<h4>Heavy hitters</h4><p>Scores accumulate.</p>
<h3>2.2 Quantization</h3><p>KIVI quantizes keys.</p>
<h2>3 Method</h2><p>Our sketch is new.</p>
<h4>Skipped level</h4><p>Deep paragraph.</p>
<h3>3.1 Update</h3><p>We update counters.</p>
</article></body></html>"""
        passages, normalized = normalize_arxiv_html(html, "oa:W1")
        self.assertEqual(
            [p.section_title for p in passages],
            [
                "2 Related Work",
                "2 Related Work > 2.1 KV Cache Eviction",
                "2 Related Work > 2.1 KV Cache Eviction > Heavy hitters",
                "2 Related Work > 2.2 Quantization",
                "3 Method",
                "3 Method > Skipped level",
                "3 Method > 3.1 Update",
            ],
        )
        for passage in passages:
            self.assertEqual(
                normalized[passage.char_offset : passage.char_offset + len(passage.text)],
                passage.text,
            )

    def test_gapped_abstract_preserves_graph_metadata_without_fabricating_text(self):
        raw = work(7, refs=[8], count=19)
        raw["abstract_inverted_index"] = {"without": [0], "training": [2]}
        node = parse_openalex_work(raw)
        self.assertEqual(node.abstract, "")
        self.assertEqual(node.references, ["oa:W8"])
        self.assertEqual(node.cited_by_count, 19)

    def test_interstitials_and_empty_conversion_are_not_fulltext(self):
        for content in (
            b"<html>Just a moment</html>",
            b"<article><div>Conversion unavailable</div></article>",
            b"<article><p>Checking your browser</p></article>",
        ):
            with self.subTest(content=content), self.assertRaises(LiveParseError):
                normalize_arxiv_html(content, "oa:W1")

    def test_atom_metadata_versions_and_malformed_xml(self):
        entries, total = parse_arxiv_feed(atom([("2305.18290v2", "A title")]))
        self.assertEqual(
            (entries[0]["id"], entries[0]["version"], total), ("2305.18290", "v2", 1)
        )
        for content in (b"<bad", b"<html/>"):
            with self.subTest(content=content), self.assertRaises(LiveParseError):
                parse_arxiv_feed(content)


class TestLiveBackend(unittest.TestCase):
    def test_gapped_source_abstract_is_auditable_and_not_used_as_evidence(self):
        raw = work(77, refs=[8])
        raw["abstract_inverted_index"] = {"without": [0], "training": [2]}
        backend = LiveBackend(":memory:", transport=Router(lambda *args: raw))
        self.addCleanup(backend.close)
        self.assertEqual(backend.resolve_papers(["oa:W77"])["oa:W77"].abstract, "")
        self.assertIn(
            "text_withheld", backend.get_source_records("oa:W77")[0]["reason"]
        )
        passages = backend.get_paper_passages("oa:W77")
        self.assertEqual(passages.items, [])
        self.assertIn("openalex_abstract_withheld_incomplete", passages.source_note)

    def test_explicit_no_content_html_200_falls_back_and_is_rechecked(self):
        clock = [0.0]
        empty = b'<html><title> No content available </title><article class="ltx_document"></article></html>'

        def handler(host, path, query):
            if host == "api.openalex.org":
                return work(arxiv="1812.08434")
            if host == "arxiv.org":
                return 404
            return empty if clock[0] < 600 else HTML

        backend = self.backend(Router(handler), clock=lambda: clock[0])
        result = backend.get_paper_passages("oa:W1")
        self.assertEqual(
            result.items[0].source_scope, PassageSourceScope.ABSTRACT_FALLBACK
        )
        self.assertIn("html_explicitly_unavailable", result.source_note)
        record = next(
            row
            for row in backend.get_source_records("oa:W1")
            if row.get("reason") == "explicit_no_html_content"
        )
        self.assertEqual(record["http_status"], 200)
        self.assertEqual(record["sha256"], hashlib.sha256(empty).hexdigest())
        clock[0] = 601
        recovered = backend.get_paper_passages("oa:W1")
        self.assertEqual(recovered.items[0].source_scope, PassageSourceScope.FULLTEXT)

    def test_empty_article_without_explicit_unavailability_is_still_parse_failure(self):
        raw = b'<html><title>Unexpected document</title><article class="ltx_document"></article></html>'
        backend = self.backend(
            Router(
                lambda host, path, query: (
                    work(arxiv="1812.08434")
                    if host == "api.openalex.org"
                    else (404 if host == "arxiv.org" else raw)
                )
            )
        )
        with self.assertRaises(LiveParseError):
            backend.get_paper_passages("oa:W1")

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "live.sqlite3"
        self.backends = []
        self.addCleanup(lambda: [backend.close() for backend in self.backends])
        self.sleeps = []

    def backend(self, router, **kwargs):
        settings = dict(
            max_retries=0, slot=lambda _: nullcontext(), sleeper=self.sleeps.append
        )
        settings.update(kwargs)
        backend = LiveBackend(self.path, transport=router, **settings)
        self.backends.append(backend)
        return backend

    def close(self, backend):
        backend.close()
        self.backends.remove(backend)

    def test_six_frozen_methods_are_synchronous(self):
        self.assertFalse(LiveBackend.__abstractmethods__)
        for name in CorpusBackend.__abstractmethods__:
            self.assertFalse(inspect.iscoroutinefunction(getattr(LiveBackend, name)))

    def test_shared_arxiv_identity_coalesces_openalex_records_and_preserves_union(self):
        router = Router(
            lambda *args: page(
                [
                    work(1, refs=[7], arxiv="1412.6980", count=9),
                    work(2, refs=[8], arxiv="1412.6980", count=12),
                ]
            )
        )
        backend = self.backend(router, include_arxiv_search=False)
        result = backend.search_papers("optimizer")
        self.assertEqual(len(result.items), 1)
        self.assertEqual(result.total_estimate, 1)
        nodes = backend.get_papers_batch(["oa:W1", "oa:W2", "arxiv:1412.6980"])
        self.assertEqual({node.paper_id for node in nodes.values()}, {"oa:W1"})
        self.assertEqual(nodes["oa:W1"].references, ["oa:W7", "oa:W8"])
        self.assertEqual(nodes["oa:W2"].cited_by_count, 12)
        self.assertEqual(len(router.calls), 1)
        self.close(backend)
        reopened = self.backend(router)
        self.assertEqual(
            reopened.resolve_papers(["oa:W2"])["oa:W2"].references, ["oa:W7", "oa:W8"]
        )

    def test_legacy_conflicting_alias_cache_is_repaired_before_returning_nodes(self):
        backend = self.backend(Router(lambda *args: self.fail("No request expected")))
        first = parse_openalex_work(work(1, refs=[7], arxiv="1412.6980"))
        second = parse_openalex_work(work(2, refs=[8], arxiv="1412.6980"))
        backend.store.put_json_many(
            [
                ("papers", "oa:W1", first.to_dict(), None),
                ("papers", "oa:W2", second.to_dict(), None),
                ("aliases", "oa:w1", "oa:W1", None),
                ("aliases", "oa:w2", "oa:W2", None),
                ("aliases", "arxiv:1412.6980", "oa:W2", None),
            ]
        )
        nodes = backend.get_papers_batch(["oa:W1", "oa:W2"])
        self.assertEqual({node.paper_id for node in nodes.values()}, {"oa:W2"})
        self.assertEqual(nodes["oa:W1"].references, ["oa:W7", "oa:W8"])
        self.assertIn("oa:W1", nodes["oa:W2"].aliases)

    def test_resolve_original_keys_aliases_and_cache_copies(self):
        router = Router(
            lambda host, path, query: (
                work(arxiv="2305.18290") if path.startswith("/works/") else 404
            )
        )
        backend = self.backend(router)
        inputs = ["W1", "oa:w1", "https://doi.org/10.1234/paper1", "arxiv:2305.18290v2"]
        result = backend.resolve_papers(inputs)
        self.assertEqual(set(result), set(inputs))
        self.assertEqual({node.paper_id for node in result.values()}, {"oa:W1"})
        self.assertEqual(len(router.calls), 1)
        result["W1"].references.append("corruption")
        self.assertNotIn("corruption", backend.resolve_papers(["W1"])["W1"].references)

    def test_batch_lookup_uses_or_chunks_and_keeps_alias_input_keys(self):
        def handler(host, path, query):
            identifiers = query["filter"].split(":", 1)[1].split("|")
            return page([work(int(identifier[1:])) for identifier in identifiers])

        router = Router(handler)
        backend = self.backend(router)
        identifiers = [f"oa:W{index}" for index in range(1, 102)]
        result = backend.get_papers_batch(identifiers)
        self.assertEqual(set(result), set(identifiers))
        self.assertEqual(len(router.calls), 2)
        self.assertTrue(all("corpus=all" in call[0] for call in router.calls))

    def test_explicit_arxiv_lookup_alias_survives_metadata_without_locations(self):
        router = Router(
            lambda host, path, query: work() if host == "api.openalex.org" else HTML
        )
        backend = self.backend(router)
        node = backend.resolve_papers(["arxiv:2305.18290"])["arxiv:2305.18290"]
        self.assertIn("arxiv:2305.18290", node.aliases)
        result = backend.get_paper_passages("oa:W1")
        self.assertEqual(result.items[0].source_scope, PassageSourceScope.FULLTEXT)

    def test_unknown_openalex_404_is_omitted_but_server_failure_is_not(self):
        backend = self.backend(Router(lambda *args: 404))
        self.assertEqual(backend.resolve_papers(["oa:W999"]), {})
        router = Router(lambda *args: 503)
        failure = self.backend(router)
        with self.assertRaises(LiveRequestError):
            failure.resolve_papers(["oa:W998"])

    def test_complete_batch_uses_reported_merges_and_avoids_per_missing_id_requests(
        self,
    ):
        response = page([work(2)])
        response["meta"]["merged_ids"] = [
            {
                "id": "https://openalex.org/W1",
                "merge_into_id": "https://openalex.org/W2",
            }
        ]
        router = Router(lambda host, path, query: response if path == "/works" else 503)
        backend = self.backend(router)
        result = backend.get_papers_batch(["oa:W1", "oa:W2", "oa:W404"])
        self.assertEqual(set(result), {"oa:W1", "oa:W2"})
        self.assertEqual({node.paper_id for node in result.values()}, {"oa:W2"})
        self.assertEqual(len(router.calls), 1)
        records = backend.get_source_records("oa:W404")
        self.assertEqual(records[0]["http_status"], 200)
        self.assertEqual(records[0]["reason"], "not_returned_by_complete_id_filter")
        # A later explicit lookup still requests the entity and propagates its actual error.
        with self.assertRaises(LiveRequestError):
            backend.resolve_papers(["oa:W404"])

    def test_incomplete_batch_retains_single_entity_recovery(self):
        router = Router(
            lambda host, path, query: (
                page([work(1)], total=2, cursor="next") if path == "/works" else work(2)
            )
        )
        backend = self.backend(router)
        result = backend.get_papers_batch(["oa:W1", "oa:W2"])
        self.assertEqual(set(result), {"oa:W1", "oa:W2"})
        self.assertEqual(len(router.calls), 2)

    def test_cached_batch_absence_is_rechecked_after_ten_minutes(self):
        clock = [0.0]
        router = Router(lambda *args: page([] if clock[0] < 600 else [work(8)]))
        backend = self.backend(router, clock=lambda: clock[0])
        self.assertEqual(backend.get_papers_batch(["oa:W8"]), {})
        clock[0] = 601
        self.assertEqual(backend.get_papers_batch(["oa:W8"])["oa:W8"].paper_id, "oa:W8")
        self.assertEqual(len(router.calls), 2)

    def test_batch_merge_cycles_and_unrequested_results_are_errors(self):
        cyclic = page([work(2)])
        cyclic["meta"]["merged_ids"] = [
            {
                "id": "https://openalex.org/W1",
                "merge_into_id": "https://openalex.org/W2",
            },
            {
                "id": "https://openalex.org/W2",
                "merge_into_id": "https://openalex.org/W1",
            },
        ]
        backend = self.backend(Router(lambda *args: cyclic))
        with self.assertRaisesRegex(LiveParseError, "Cycle"):
            backend.get_papers_batch(["oa:W1"])
        self.close(backend)
        other = self.backend(Router(lambda *args: page([work(3)])))
        with self.assertRaisesRegex(LiveParseError, "unrequested"):
            other.get_papers_batch(["oa:W1"])

    def test_exact_title_does_not_merge_part_i_and_part_ii(self):
        records = [work(1, title="A Study Part I"), work(2, title="A Study Part II")]
        router = Router(lambda *args: page(records))
        result = self.backend(router).resolve_papers(["A Study Part II"])
        self.assertEqual(result["A Study Part II"].paper_id, "oa:W2")
        self.assertIn("search.title.exact", router.calls[0][0])

    def test_ambiguous_titles_and_incomplete_title_scope_require_identifiers(self):
        backend = self.backend(
            Router(
                lambda *args: page(
                    [work(1, title="Same title"), work(2, title="Same title")]
                )
            )
        )
        with self.assertRaises(AmbiguousPaperError):
            backend.resolve_papers(["Same title"])
        incomplete = self.backend(
            Router(
                lambda *args: page(
                    [work(3, title="Truncated title")], total=200, cursor="next"
                )
            )
        )
        with self.assertRaises(LiveMetadataUnavailableError):
            incomplete.resolve_papers(["Truncated title"])

    def test_unindexed_arxiv_retains_provenance_without_fabricated_graph_count(self):
        router = Router(
            lambda host, path, query: (
                atom([("2305.18290v2", "Unindexed")])
                if host == "export.arxiv.org"
                else 404
            )
        )
        backend = self.backend(router)
        with self.assertRaisesRegex(
            LiveMetadataUnavailableError, "citation count is unknown"
        ):
            backend.resolve_papers(["arxiv:2305.18290"])
        records = backend.get_source_records("arxiv:2305.18290")
        self.assertEqual(records[0]["document_version"], "v2")
        self.assertTrue(records[0]["sha256"])

    def test_alias_merge_persists_references_sources_and_survives_source_refresh(self):
        clock = [0.0]
        router = Router(
            lambda host, path, query: work(
                int(path.rsplit("W", 1)[1]), refs=[7] if path.endswith("W1") else [8]
            )
        )
        backend = self.backend(router, clock=lambda: clock[0], cache_ttl_seconds=10)
        nodes = {
            **backend.resolve_papers(["oa:W1"]),
            **backend.resolve_papers(["oa:W2"]),
        }
        merged = merge_paper_nodes(nodes["oa:W1"], nodes["oa:W2"])
        backend.register_alias_merge("oa:W1", merged)
        self.close(backend)
        reopened = self.backend(router, clock=lambda: clock[0], cache_ttl_seconds=10)
        self.assertEqual(
            reopened.resolve_papers(["oa:W2"])["oa:W2"].references, ["oa:W7", "oa:W8"]
        )
        self.assertEqual(len(reopened.get_source_records("oa:W2")), 2)
        clock[0] = 11
        refreshed = reopened.resolve_papers(["oa:W2"])["oa:W2"]
        self.assertEqual(refreshed.paper_id, "oa:W1")
        self.assertEqual(refreshed.references, ["oa:W7", "oa:W8"])
        with self.assertRaises(ValueError):
            reopened.register_alias_merge("oa:W2", nodes["oa:W2"])

    def test_federated_search_rrf_deduplicates_registered_arxiv_identity(self):
        def handler(host, path, query):
            if host == "export.arxiv.org":
                return atom([("2305.18290v2", "One"), ("2306.00001v1", "Two")])
            if path == "/works":
                return page([work(1, arxiv="2305.18290")])
            return work(2, arxiv="2306.00001")

        result = self.backend(Router(handler)).search_papers("useful research", limit=3)
        self.assertEqual([node.paper_id for node in result.items], ["oa:W1", "oa:W2"])
        self.assertGreater(result.items[0].raw_score, result.items[1].raw_score)
        self.assertFalse(result.truncated)

    def test_search_records_partial_source_failure_and_raises_if_all_fail(self):
        router = Router(
            lambda host, path, query: (
                page([work()]) if host == "api.openalex.org" else 503
            )
        )
        result = self.backend(router).search_papers("topic")
        self.assertTrue(result.truncated)
        self.assertIn("arxiv_search_failed", result.source_note)
        self.assertEqual(len(result.items), 1)
        other = self.backend(Router(lambda *args: 503))
        with self.assertRaises(LiveRequestError):
            other.search_papers("different")

    def test_search_date_filters_both_sources_and_uses_earliest_observed_publication(
        self,
    ):
        def handler(host, path, query):
            if host == "export.arxiv.org":
                self.assertIn(
                    "submittedDate:[199101010000 TO 202401012359]",
                    query["search_query"],
                )
                return atom([("2305.18290v2", "One")])
            if path == "/works":
                self.assertEqual(query["filter"], "to_publication_date:2024-01-01")
                return page([])
            return work(1, arxiv="2305.18290", published="2025-01-01")

        result = self.backend(Router(handler)).search_papers(
            "topic", date_to="2024-01-01"
        )
        self.assertEqual(result.items[0].pub_date, "2023-05-30")

    def test_keyless_cursor_stops_explicitly_while_authenticated_paging_reaches_limit(
        self,
    ):
        def handler(host, path, query):
            if query["cursor"] == "*":
                return page(
                    [work(index) for index in range(1, 101)], total=150, cursor="second"
                )
            return page([work(index) for index in range(101, 151)], total=150)

        anonymous = self.backend(Router(handler), include_arxiv_search=False)
        result = anonymous.search_papers("topic", limit=150)
        self.assertEqual(len(result.items), 100)
        self.assertTrue(result.truncated)
        self.assertIn("cursor_requires_api_key", result.source_note)
        # A separate SQLite cache avoids reusing a partial anonymous observation.
        self.close(anonymous)
        other_path = Path(self.temporary.name) / "authorized.sqlite3"
        authenticated = LiveBackend(
            other_path,
            api_key="synthetic-key",
            transport=Router(handler),
            slot=lambda _: nullcontext(),
            include_arxiv_search=False,
        )
        self.backends.append(authenticated)
        result = authenticated.search_papers("topic", limit=150)
        self.assertEqual(len(result.items), 150)
        self.assertFalse(result.truncated)
        self.assertEqual(result.total_estimate, 150)
        self.assertIsNone(result.next_cursor)

    def test_citation_chunks_deduplicate_overlap_instead_of_summing_totals(self):
        def handler(host, path, query):
            self.assertIn("to_publication_date:2024-01-01", query["filter"])
            tail = query["filter"].split(",")[0].split(":")[1].split("|")
            records = [
                work(900, count=20),
                work(901 if len(tail) > 1 else 902, count=1),
            ]
            return page(records)

        backend = self.backend(Router(handler))
        result = backend.get_citing_papers(
            [f"oa:W{index}" for index in range(1, 102)], date_to="2024-01-01"
        )
        self.assertEqual(
            [node.paper_id for node in result.items], ["oa:W900", "oa:W901", "oa:W902"]
        )
        self.assertEqual(result.total_estimate, 3)
        self.assertFalse(result.truncated)

    def test_truncated_multichunk_citation_union_has_unknown_total(self):
        backend = self.backend(
            Router(lambda *args: page([work(900)], total=2, cursor="more"))
        )
        result = backend.get_citing_papers(
            [f"oa:W{index}" for index in range(1, 102)], limit=1
        )
        self.assertTrue(result.truncated)
        self.assertIsNone(result.total_estimate)
        self.assertIn("chunked_union_total_unknown", result.source_note)

    def test_repeated_cursor_is_an_error_instead_of_infinite_paging(self):
        backend = self.backend(
            Router(lambda *args: page([work()], total=1000, cursor="same")),
            api_key="synthetic",
            include_arxiv_search=False,
        )
        with self.assertRaisesRegex(LiveParseError, "repeated"):
            backend.search_papers("topic", limit=200)

    def test_bounded_page_budget_reports_incomplete_observation(self):
        backend = self.backend(
            Router(lambda *args: page([work()], total=1000, cursor="next")),
            api_key="synthetic",
            max_pages=1,
            include_arxiv_search=False,
        )
        result = backend.search_papers("topic", limit=200)
        self.assertTrue(result.truncated)
        self.assertIn("max_pages", result.source_note)

    def test_empty_queries_and_zero_limits_make_no_requests(self):
        router = Router(lambda *args: 500)
        backend = self.backend(router)
        self.assertEqual(backend.search_papers("").items, [])
        self.assertEqual(backend.search_papers("topic", limit=0).items, [])
        self.assertEqual(backend.get_citing_papers([]).items, [])
        self.assertEqual(
            backend.get_citing_papers(["doi:10.1234/unknown"], limit=0).items, []
        )
        self.assertEqual(router.calls, [])
        for kwargs in ({"limit": -1}, {"limit": True}, {"date_to": "2023-02-30"}):
            with self.assertRaises(ValueError):
                backend.search_papers("topic", **kwargs)

    def test_retry_after_is_honored_and_credentials_never_enter_sqlite(self):
        attempts = [0]

        def handler(host, path, query):
            attempts[0] += 1
            if attempts[0] == 1:
                return HTTPResponse(
                    429,
                    b"rate limited",
                    {"Retry-After": "2"},
                    "https://api.openalex.org/works/W1",
                )
            return work(arxiv="2305.18290")

        router = Router(handler)
        backend = self.backend(router, max_retries=2, api_key="synthetic-secret-key")
        backend.resolve_papers(["oa:W1"])
        self.assertEqual(self.sleeps, [2.0])
        self.assertEqual(
            router.calls[0][1]["Authorization"], "Bearer synthetic-secret-key"
        )
        self.assertNotIn("synthetic-secret-key", router.calls[0][0])
        self.assertNotIn(b"synthetic-secret-key", self.path.read_bytes())

    def test_long_retry_after_fails_without_early_retry_or_sleep(self):
        router = Router(
            lambda *args: HTTPResponse(
                429,
                b"budget",
                {"Retry-After": "120"},
                "https://api.openalex.org/works/W1",
            )
        )
        backend = self.backend(router, max_retries=2)
        with self.assertRaises(LiveRequestError) as raised:
            backend.resolve_papers(["oa:W1"])
        self.assertEqual(raised.exception.retry_after, 120)
        self.assertEqual(len(router.calls), 1)
        self.assertEqual(self.sleeps, [])

    def test_invalid_json_is_evicted_and_can_recover(self):
        count = [0]

        def handler(*args):
            count[0] += 1
            return b"not JSON" if count[0] == 1 else work()

        backend = self.backend(Router(handler))
        with self.assertRaises(LiveParseError):
            backend.resolve_papers(["oa:W1"])
        self.assertEqual(backend.resolve_papers(["oa:W1"])["oa:W1"].paper_id, "oa:W1")

    def test_metadata_cache_expiry_and_404_negative_cache(self):
        clock = [0.0]
        router = Router(
            lambda host, path, query: 404 if path.endswith("w404") else work()
        )
        backend = self.backend(router, clock=lambda: clock[0], cache_ttl_seconds=10)
        backend.resolve_papers(["doi:10.1234/w1", "doi:10.1234/w404"])
        backend.resolve_papers(["doi:10.1234/w1", "doi:10.1234/w404"])
        self.assertEqual(len(router.calls), 2)
        clock[0] = 11
        backend.resolve_papers(["doi:10.1234/w1", "doi:10.1234/w404"])
        self.assertEqual(len(router.calls), 4)

    def test_native_fulltext_provenance_code_urls_offsets_and_reopen_cache(self):
        router = Router(
            lambda host, path, query: (
                work(arxiv="2305.18290") if host == "api.openalex.org" else HTML
            )
        )
        backend = self.backend(router, api_key="synthetic-secret")
        result = backend.get_paper_passages("arxiv:2305.18290")
        self.assertTrue(
            all(
                item.source_scope is PassageSourceScope.FULLTEXT
                for item in result.items
            )
        )
        record = backend.get_document_record("oa:W1")
        self.assertEqual(record["sha256"], hashlib.sha256(HTML).hexdigest())
        self.assertEqual(record["normalization_version"], "citelode-html-v2")
        self.assertIn(
            "https://github.com/example/live-code",
            backend.resolve_papers(["oa:W1"])["oa:W1"].code_urls,
        )
        html_headers = next(
            headers
            for url, headers, _ in router.calls
            if url.startswith("https://arxiv.org/html/")
        )
        self.assertNotIn("Authorization", html_headers)
        count = len(router.calls)
        self.close(backend)
        reopened = self.backend(router)
        self.assertEqual(reopened.get_paper_passages("oa:W1").items, result.items)
        self.assertEqual(len(router.calls), count)

    def test_legacy_flat_heading_documents_are_upgraded_from_cached_html_only(self):
        router = Router(
            lambda host, path, query: (
                work(arxiv="2305.18290") if host == "api.openalex.org" else HTML
            )
        )
        backend = self.backend(router)
        fresh = backend.get_paper_passages("arxiv:2305.18290").items
        key = backend._document_key("oa:W1")
        legacy = backend.get_document_record("oa:W1")
        legacy["normalization_version"] = "citelode-html-v1"
        legacy["passages"] = [
            dict(raw, section_title=raw["section_title"].split(" > ")[-1])
            for raw in legacy["passages"]
        ]
        backend.store.put_json("documents", key, legacy, 3600)
        count = len(router.calls)
        self.close(backend)

        reopened = self.backend(router)
        upgraded = reopened.get_paper_passages("oa:W1").items
        self.assertEqual(
            [p.section_title for p in upgraded], [p.section_title for p in fresh]
        )
        self.assertIn("3 Method > 3.1 Unicode", [p.section_title for p in upgraded])
        self.assertEqual([p.char_offset for p in upgraded], [p.char_offset for p in fresh])
        self.assertEqual(len(router.calls), count)  # cache-only upgrade, no network

        # Without the cached HTML bytes the legacy record is served unchanged.
        reopened.http.evict(legacy["source_url"])
        self.close(reopened)
        offline = self.backend(Router(lambda *args: 503))
        flat = offline.get_paper_passages("oa:W1").items
        self.assertEqual(flat[-1].section_title, "3.1 Unicode")

    def test_openalex_select_trims_work_batch_and_citing_requests_only_when_enabled(self):
        def handler(host, path, query):
            if host != "api.openalex.org":
                return 404
            if path.startswith("/works/"):
                return work(1)
            if "filter" in query and query["filter"].startswith("ids.openalex:"):
                return page([work(2), work(3)])
            return page([work(4)])

        for enabled in (True, False):
            with self.subTest(openalex_select=enabled):
                router = Router(handler)
                backend = self.backend(router, openalex_select=enabled, include_arxiv_search=False)
                backend.resolve_papers(["oa:W1"])
                backend.get_papers_batch(["oa:W2", "oa:W3"])
                backend.get_citing_papers(["oa:W1"], limit=5)
                backend.search_papers("sketch eviction", limit=5)
                queries = [
                    {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
                    for url, _, _ in router.calls
                ]
                lookups = [q for q in queries if "search" not in q]
                self.assertEqual(len(lookups), 3)
                for query in lookups:
                    if enabled:
                        fields = set(query["select"].split(","))
                        self.assertTrue(
                            {"id", "cited_by_count", "referenced_works", "abstract_inverted_index"}
                            <= fields
                        )
                        self.assertNotIn("relevance_score", fields)
                    else:
                        self.assertNotIn("select", query)
                search_query = next(q for q in queries if "search" in q)
                self.assertNotIn("select", search_query)
                self.close(backend)
                self.path.unlink()
        with self.assertRaises(ValueError):
            LiveBackend(self.path, openalex_select="yes")

    def test_ar5iv_fallback_never_claims_an_exact_document_revision(self):
        router = Router(
            lambda host, path, query: (
                work(arxiv="2305.18290")
                if host == "api.openalex.org"
                else (404 if host == "arxiv.org" else HTML)
            )
        )
        backend = self.backend(router)
        backend.get_paper_passages("oa:W1")
        self.assertEqual(
            backend.get_document_record("oa:W1")["document_version"],
            "ar5iv_single_version_unverified",
        )

    def test_explicit_revision_does_not_use_single_version_ar5iv(self):
        router = Router(
            lambda host, path, query: (
                work(arxiv="2305.18290") if host == "api.openalex.org" else 404
            )
        )
        backend = self.backend(router)
        result = backend.get_paper_passages("arxiv:2305.18290v2")
        self.assertEqual(
            result.items[0].source_scope, PassageSourceScope.ABSTRACT_FALLBACK
        )
        self.assertFalse(any("ar5iv" in url for url, _, _ in router.calls))
        self.assertEqual(
            backend.get_document_record("arxiv:2305.18290v2")["document_version"],
            "metadata_snapshot",
        )

    def test_revision_redirect_mismatch_is_not_accepted_as_requested_fulltext(self):
        router = Router(
            lambda host, path, query: (
                work(arxiv="2305.18290")
                if host == "api.openalex.org"
                else HTTPResponse(200, HTML, {}, "https://arxiv.org/html/2305.18290v3")
            )
        )
        backend = self.backend(router)
        with self.assertRaisesRegex(LiveParseError, "revision"):
            backend.get_paper_passages("arxiv:2305.18290v2")

    def test_known_unavailable_html_falls_back_to_real_abstract_or_no_text(self):
        router = Router(
            lambda host, path, query: (
                work(arxiv="2305.18290") if host == "api.openalex.org" else 404
            )
        )
        backend = self.backend(router)
        result = backend.get_paper_passages("oa:W1")
        self.assertEqual(
            result.items[0].source_scope, PassageSourceScope.ABSTRACT_FALLBACK
        )
        self.assertTrue(result.source_note.startswith("abstract_fallback"))
        other = self.backend(Router(lambda *args: work(2, abstract=None)))
        result = other.get_paper_passages("oa:W2")
        self.assertEqual(result.items, [])
        self.assertTrue(result.source_note.startswith("no_text_available"))

    def test_network_or_parse_failure_never_masquerades_as_abstract_no_match(self):
        for status in (503, 403, b"<html>interstitial</html>"):
            router = Router(
                lambda host, path, query: (
                    work(arxiv="2305.18290")
                    if host == "api.openalex.org"
                    else (status if host == "arxiv.org" else 404)
                )
            )
            backend = self.backend(router)
            with (
                self.subTest(status=status),
                self.assertRaises((LiveRequestError, LiveParseError)),
            ):
                backend.get_paper_passages("oa:W1")
            self.assertIsNone(backend.get_document_record("oa:W1"))
            self.close(backend)
            # Fresh response cache for each independent source-failure scenario.
            self.path.unlink()

    def test_cached_document_corruption_is_detected_by_offset_validation(self):
        router = Router(
            lambda host, path, query: (
                work(arxiv="2305.18290") if host == "api.openalex.org" else HTML
            )
        )
        backend = self.backend(router)
        backend.get_paper_passages("oa:W1")
        record = backend.get_document_record("oa:W1")
        record["passages"][0]["char_offset"] += 1
        backend.store.put_json("documents", "oa:W1|", record)
        with self.assertRaisesRegex(LiveParseError, "offset"):
            backend.get_paper_passages("oa:W1")

    def test_abstract_fallback_cache_rechecks_html_after_negative_ttl(self):
        clock = [0.0]

        def handler(host, path, query):
            if host == "api.openalex.org":
                return work(arxiv="2305.18290")
            return 404 if clock[0] < 600 else HTML

        backend = self.backend(Router(handler), clock=lambda: clock[0])
        first = backend.get_paper_passages("oa:W1")
        self.assertEqual(
            first.items[0].source_scope, PassageSourceScope.ABSTRACT_FALLBACK
        )
        clock[0] = 601
        refreshed = backend.get_paper_passages("oa:W1")
        self.assertEqual(refreshed.items[0].source_scope, PassageSourceScope.FULLTEXT)

    def test_live_backend_and_real_coupling_share_the_synchronous_contract(self):
        def handler(host, path, query):
            if path.startswith("/works/"):
                return work(1, refs=[3])
            if query["filter"].startswith("ids.openalex:"):
                return page([work(3, count=10)])
            if query["filter"] == "cites:W3":
                return page([work(1, refs=[3]), work(2, refs=[3], count=0)])
            return page([])

        result = expand_by_coupling(self.backend(Router(handler)), ["oa:W1"], limit=10)
        candidate = next(item for item in result.items if item.node.paper_id == "oa:W2")
        self.assertEqual(candidate.node.cited_by_count, 0)
        self.assertEqual(candidate.shared_reference_ids, ["oa:W3"])


@unittest.skipUnless(HAS_TRACK_B, "Track B services are not merged into this checkout")
class TestRealLiveMounting(unittest.TestCase):
    def test_factory_real_backend_and_real_coupling_run_three_tool_chain(self):
        from src.config import load_settings
        from src.servers import ours_mcp
        from src.servers._runtime import create_backend
        from src.trace_logger import read_trace_events

        def handler(host, path, query):
            if host != "api.openalex.org":
                return HTML
            if "search" in query:
                return page(
                    [
                        work(1, refs=[3], arxiv="2305.18290"),
                        work(2, refs=[3], arxiv="2306.00001"),
                    ]
                )
            if query.get("filter", "").startswith("ids.openalex:"):
                return page([work(3, count=10)])
            if query.get("filter") == "cites:W3":
                return page(
                    [
                        work(1, refs=[3], arxiv="2305.18290"),
                        work(2, refs=[3], arxiv="2306.00001"),
                    ]
                )
            return page([])

        with tempfile.TemporaryDirectory() as temporary:
            settings = load_settings(
                environ={
                    "CITELODE_SQLITE_PATH": str(Path(temporary) / "live.db"),
                    "OPENALEX_API_KEY": "synthetic",
                },
                overrides={"backend.mode": "live"},
            )
            backend, name = create_backend(
                settings=settings,
                transport=Router(handler),
                slot=lambda _: nullcontext(),
                include_arxiv_search=False,
            )
            try:
                self.assertIsInstance(backend, LiveBackend)
                service = ours_mcp.OursMCPService(
                    backend, backend_name=name, log_dir=Path(temporary)
                )
                self.assertIs(service._coupling_fn, expand_by_coupling)
                self.assertIn("oa:W1", service.search_and_cluster(["sketch"]))
                self.assertIn("[oa:W2]", service.expand_by_coupling(["oa:W1"]))
                self.assertIn(
                    "MATCH_FOUND", service.locate_evidence(["oa:W2"], ["sketch"])
                )
                self.assertEqual(
                    len(read_trace_events(service.logger.trace_path)), 3
                )
            finally:
                backend.close()


if __name__ == "__main__":
    unittest.main()


def test_openalex_work_type_survives_parse_and_merge():
    from src.contracts import PaperNode, merge_paper_nodes
    raw = work(7)
    raw["type"] = "review"
    node = parse_openalex_work(raw)
    assert node.work_type == "review"
    assert merge_paper_nodes(PaperNode(node.paper_id, node.title), node).work_type == "review"


def test_html_table_rows_extract_cleanly_with_valid_offsets():
    html = b"""<html><body><article class="ltx_document">
<h2>4 Experiments</h2>
<figure class="ltx_table"><figcaption>Table 1: Throughput on A100</figcaption>
<table><tr><th>Method</th><th>Model</th><th>Tok/s</th></tr>
<tr><td>Ours</td><td>LLaMA-2-7B</td><td>142.5</td></tr></table></figure>
</article></body></html>"""
    passages, normalized = normalize_arxiv_html(html, "oa:W1")
    texts = [p.text for p in passages]
    assert "Method | Model | Tok/s" in texts
    assert "Ours | LLaMA-2-7B | 142.5" in texts
    for p in passages:
        assert p.section_title == "4 Experiments"
        assert normalized[p.char_offset : p.char_offset + len(p.text)] == p.text


def test_redirect_to_abs_and_source_no_html_fall_back_to_abstract(tmp_path):
    def handler(host, path, query):
        if host == "api.openalex.org":
            return work(1, arxiv="2204.00650", abstract="Double hashing stream sketch.")
        if host == "arxiv.org":
            return HTTPResponse(
                200,
                b"<html><h1>HTML is not available for the source</h1></html>",
                {"Content-Type": "text/html"},
                "https://arxiv.org/html/2204.00650",
            )
        return HTTPResponse(
            200,
            b"<html><body>Abstract landing page</body></html>",
            {"Content-Type": "text/html"},
            "https://arxiv.org/abs/2204.00650",
        )

    with LiveBackend(tmp_path / "live.db", transport=Router(handler), slot=lambda _: nullcontext()) as backend:
        res = backend.get_paper_passages("oa:W1")
        assert len(res.items) == 1
        assert res.items[0].source_scope == PassageSourceScope.ABSTRACT_FALLBACK
        assert "Double hashing" in res.items[0].text


def test_exact_title_coalesces_preprint_and_proceedings_of_same_work(tmp_path):
    long_title = "Draft and Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding"
    conf = work(10, title=long_title, refs=[1], count=45, published="2024-08-01")
    conf["doi"] = "https://doi.org/10.18653/v1/2024.acl-long.607"
    preprint = work(11, title=long_title, refs=[2], count=12, arxiv="2404.00244", published="2024-04-01")
    preprint["doi"] = "https://doi.org/10.48550/arxiv.2404.00244"
    with LiveBackend(
        tmp_path / "live.db",
        transport=Router(lambda *a: page([conf, preprint])),
        slot=lambda _: nullcontext(),
    ) as backend:
        resolved = backend.resolve_papers([long_title])[long_title]
        assert resolved.paper_id == "oa:W10"
        assert "arxiv:2404.00244" in resolved.aliases
        assert resolved.references == ["oa:W1", "oa:W2"]


def test_resolve_papers_batches_multiple_uncached_openalex_ids_before_other_types(tmp_path):
    def handler(host, path, query):
        if path == "/works" and query.get("filter", "").startswith("ids.openalex:"):
            ids = query["filter"].split(":", 1)[1].split("|")
            assert ids == ["W1", "W2", "W3"]
            return page([work(1), work(2)])  # W3 absent in complete batch -> no extra /works/W3 call!
        if path == "/works/doi:10.5555/extra4":
            w4 = work(4)
            w4["doi"] = "https://doi.org/10.5555/extra4"
            return w4
        raise AssertionError(f"Unexpected call: {host}{path}?{query}")

    router = Router(handler)
    with LiveBackend(tmp_path / "live.db", transport=router, slot=lambda _: nullcontext()) as backend:
        out = backend.resolve_papers(
            ["oa:W1", "W2", "https://openalex.org/W3", "doi:10.5555/extra4"]
        )
        assert set(out) == {"oa:W1", "W2", "doi:10.5555/extra4"}
        assert len(router.calls) == 2


def test_search_papers_batch_warms_multiple_uncached_arxiv_hits_via_landing_url_and_doi(tmp_path):
    ns_atom = "http://www.w3.org/2005/Atom"
    ns_arxiv = "http://arxiv.org/schemas/atom"
    root = Element("{" + ns_atom + "}feed")
    SubElement(root, "{http://a9.com/-/spec/opensearch/1.1/}totalResults").text = "3"
    specs = [
        ("2306.14048v2", "H2O KV Eviction", None),
        ("2405.11111v1", "ACL Published Paper", "10.18653/v1/2024.acl-long.99"),
        ("2611.99999v1", "Brand New Unindexed Preprint", None),
    ]
    for aid, title, pub_doi in specs:
        entry = SubElement(root, "{" + ns_atom + "}entry")
        SubElement(entry, "{" + ns_atom + "}id").text = f"http://arxiv.org/abs/{aid}"
        SubElement(entry, "{" + ns_atom + "}title").text = title
        SubElement(entry, "{" + ns_atom + "}summary").text = "Abstract text."
        SubElement(entry, "{" + ns_atom + "}published").text = "2024-06-01T00:00:00Z"
        SubElement(entry, "{" + ns_atom + "}updated").text = "2024-06-02T00:00:00Z"
        author = SubElement(entry, "{" + ns_atom + "}author")
        SubElement(author, "{" + ns_atom + "}name").text = "Test Author"
        if pub_doi:
            SubElement(entry, "{" + ns_arxiv + "}doi").text = pub_doi
    atom_bytes = tostring(root)

    single_calls = []

    def handler(host, path, query):
        if host == "export.arxiv.org":
            return atom_bytes
        if path == "/works" and "search" in query:
            return page([])
        if path == "/works" and query.get("filter", "").startswith("locations.landing_page_url:"):
            # W10 has publisher DOI in OpenAlex, matched via its arXiv landing_page_url!
            w10 = work(10, title="H2O KV Eviction", arxiv="2306.14048")
            w10["doi"] = "https://doi.org/10.5555/neurips.h2o"
            return page([w10])
        if path == "/works" and query.get("filter", "").startswith("doi:"):
            assert "10.18653/v1/2024.acl-long.99" in query["filter"]
            assert "10.48550/arxiv.2611.99999" in query["filter"]
            # W11 lacks arXiv location in OpenAlex, matched via Atom publisher DOI!
            w11 = work(11, title="ACL Published Paper", arxiv=None)
            w11["doi"] = "https://doi.org/10.18653/v1/2024.acl-long.99"
            return page([w11])
        if path.startswith("/works/arxiv:"):
            single_calls.append(path)
            return 404
        raise AssertionError(f"Unexpected call: {host}{path}?{query}")

    router = Router(handler)
    with LiveBackend(tmp_path / "live.db", transport=router, slot=lambda _: nullcontext()) as backend:
        res = backend.search_papers("kv cache", limit=5)
        assert [p.paper_id for p in res.items] == ["oa:W10", "oa:W11"]
        assert "arxiv:2306.14048" in res.items[0].aliases
        assert "arxiv:2405.11111" in res.items[1].aliases
        assert single_calls == []
        assert "arxiv_graph_metadata_unavailable:2611.99999" in res.source_note


def test_host_pacing_splits_arxiv_atom_api_html_and_ar5iv_slots():
    from src.backends.live_http import _host_pacing

    assert _host_pacing("https://export.arxiv.org/api/query?search_query=all:kv") == ("arxiv_api", 3.0)
    assert _host_pacing("https://arxiv.org/html/2306.14048") == ("arxiv_html", 1.0)
    assert _host_pacing("https://ar5iv.labs.arxiv.org/html/2306.14048") == ("ar5iv_html", 0.5)
    assert _host_pacing("https://api.openalex.org/works/W1") == ("api.openalex.org", 0.12)


def test_coupling_gracefully_returns_partial_ranking_on_mid_expansion_429(tmp_path):
    def handler(host, path, query):
        if path == "/works/W1":
            return work(1, refs=[2, 3], count=20)
        if query.get("filter", "").startswith("ids.openalex:"):
            return page([work(2, count=5), work(3, count=8)])
        if query.get("filter") == "cites:W1":
            return page([])
        if query.get("filter") == "cites:W2":
            return page([work(1, refs=[2, 3]), work(9, title="Blind Spot Peer", refs=[2, 3], count=4)])
        if query.get("filter") == "cites:W3":
            return HTTPResponse(
                429,
                b"rate limit",
                {"Retry-After": "60"},
                "https://api.openalex.org/works?filter=cites:W3",
            )
        return page([])

    with LiveBackend(
        tmp_path / "live429.db",
        transport=Router(handler),
        slot=lambda _: nullcontext(),
        max_retries=0,
    ) as backend:
        res = expand_by_coupling(backend, ["oa:W1"], limit=10)
        assert res.truncated is True
        assert res.items[0].node.paper_id == "oa:W9"
        assert res.items[0].relation == "coupling_only"
        only_cpl = expand_by_coupling(
            backend, ["oa:W1"], limit=10, relation_filter="coupling_only"
        )
        assert [c.node.paper_id for c in only_cpl.items] == ["oa:W9"]
        assert any("live_request_interrupted" in n for n in res.truncation_notes)
        assert any("CITELODE_OPENALEX_MAILTO" in n for n in res.truncation_notes)
