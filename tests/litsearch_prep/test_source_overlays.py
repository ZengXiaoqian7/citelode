"""Exact title sources and version-pinned body replacement without network/models."""

from __future__ import annotations

import hashlib
import json
import socket
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from eval.litsearch_prep import prepare_source_overlays as overlays
from eval.litsearch_prep.enrich_litsearch import merge_metadata, preparation_scope
from eval.litsearch_prep.prepare_litsearch import prepare_litsearch
from eval.litsearch_prep.prepare_litsearch_documents import prepare_documents
from eval.litsearch_prep.s2ag_metadata import MetadataError, MetadataStore
from src.backends.bench_data import DocumentStore

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None


@unittest.skipIf(pa is None, "Source body projection requires optional pyarrow")
class SourceOverlayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        blocked = patch.object(socket.socket, "connect", side_effect=AssertionError("No network"))
        blocked.start()
        self.addCleanup(blocked.stop)
        self.raw, self.sources, self.baseline = (
            self.root / name for name in ("raw", "sources", "baseline")
        )
        self.sources.mkdir()
        self.baseline.mkdir()
        self.source = []
        self.external = [
            {"arxiv": "2401.00001", "dblp": "conf/test/A24"},
            {"dblp": "conf/test/B24"},
            {"doi": "10.48550/arxiv.2401.00003"},
        ]
        for pid in (1, 2, 3):
            self.source.append(
                {
                    "corpusid": pid,
                    "externalids": self.external[pid - 1],
                    "year": 2024.0,
                    "content": {
                        "text": "Old body. References",
                        "source": {
                            "pdfurls": ["https://export.arxiv.org/pdf/2401.00003v2.pdf"]
                            if pid == 3
                            else [],
                            "pdfsha": "c" * 40 if pid == 3 else None,
                        },
                        "annotations": {
                            "paragraph": json.dumps([{"start": 0, "end": 8}]),
                            "bibentry": json.dumps([{"start": 10, "end": 999}])
                            if pid == 3
                            else None,
                        },
                    },
                }
            )
        raw_rows = {
            "corpus_s2orc": self.source,
            "corpus_clean": [
                {
                    "corpusid": pid,
                    "title": "Original three" if pid == 3 else "",
                    "abstract": "Original abstract",
                    "full_paper": "unused source field",
                    "citations": [2],
                }
                for pid in (1, 2, 3)
            ],
            "query": [
                {
                    "query_set": "inline_acl",
                    "query": "query",
                    "specificity": 0,
                    "quality": 2,
                    "corpusids": [2],
                }
            ],
        }
        for config, rows in raw_rows.items():
            folder = self.raw / config
            folder.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist(rows), folder / "full-00000-of-00001.parquet")
        preparation = prepare_litsearch(
            self.raw,
            revision="a" * 40,
            output_root=self.root / "preparations",
            hash_files_per_config=0,
            body_sample_size=0,
        )
        self.prep = Path(preparation["directory"])
        self.scope = preparation_scope(self.prep)[3]
        self.originals = [
            json.loads(line)
            for line in (self.prep / "corpus_records.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        (self.baseline / "report.json").write_text(
            json.dumps(
                {
                    "scope": self.scope,
                    "metadata_revision": "b" * 64,
                    "papers_file": "papers.incomplete.jsonl",
                }
            ),
            encoding="utf-8",
        )
        (self.baseline / "papers.incomplete.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in self.originals), encoding="utf-8"
        )
        self.descriptors = []
        self.arxiv = self.write_source(
            "arxiv.html",
            "https://arxiv.org/abs/2401.00001",
            b'<html><meta name="citation_arxiv_id" content="2401.00001">'
            b'<meta name="citation_title" content="First title"></html>',
        )
        self.dblp_data = {
            "results": {
                "bindings": [
                    {
                        "pub": {"type": "uri", "value": "https://dblp.org/rec/conf/test/A24"},
                        "title": {"type": "literal", "value": "First title."},
                    },
                    {
                        "pub": {"type": "uri", "value": "https://dblp.org/rec/conf/test/B24"},
                        "title": {"type": "literal", "value": "Second title."},
                    },
                ]
            }
        }
        self.dblp = self.write_source(
            "dblp.json",
            "https://sparql.dblp.org/sparql?query=synthetic",
            json.dumps(self.dblp_data).encode(),
        )
        self.html = self.write_source(
            "body.html",
            "https://arxiv.org/html/2401.00003v2",
            b"""<html>
            <a href="/abs/2401.00003v2">Abstract</a><article class="ltx_document">
            <h1>Original three</h1><div class="ltx_abstract"><p>Excluded abstract</p></div>
            <h2>Methods</h2><p>Cafe&#769; body.</p>
            <div class="ltx_bibliography"><p>Excluded bibliography</p></div></article></html>""",
        )
        for name in ("queries.jsonl", "judgments.jsonl", "query_origins.jsonl"):
            (self.prep / name).write_text("Not JSON; labels must not be read", encoding="utf-8")

    def write_source(self, name, url, body):
        (self.sources / name).write_bytes(body)
        descriptor = {
            "directory": str(self.sources),
            "path": name,
            "url": url,
            "status": 200,
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "retrieved_at_utc": "2026-11-26T00:00:00Z",
        }
        self.descriptors = [d for d in self.descriptors if d["path"] != name] + [descriptor]
        (self.sources / "responses.json").write_text(json.dumps(self.descriptors), encoding="utf-8")
        return descriptor

    def run_overlay(self, **options):
        return overlays.prepare_source_overlays(
            self.prep,
            self.baseline,
            [self.sources],
            output_root=self.root / "overlays",
            replace_body=options.pop("replace_body", ["s2:3"]),
            **options,
        )

    def test_exact_consensus_and_same_version_body_are_prepared(self):
        report = self.run_overlay()
        self.assertEqual(
            report["counts"],
            {"residual_blank_titles": 2, "titles": 2, "unresolved_titles": 0, "documents": 1},
        )
        _, titles = overlays.load_source_overlay(report["directory"], self.scope, "titles")
        _, docs = overlays.load_source_overlay(report["directory"], self.scope, "documents")
        self.assertEqual(titles["s2:1"]["title"], "First title")
        self.assertEqual(len(titles["s2:1"]["evidence"]), 2)
        self.assertEqual(
            docs["s2:3"]["document"]["body_text"], [{"section": "Methods", "text": "Café body."}]
        )

    def test_conflicting_source_titles_remain_unresolved(self):
        data = deepcopy(self.dblp_data)
        data["results"]["bindings"][0]["title"]["value"] = "Different title"
        self.write_source("dblp.json", self.dblp["url"], json.dumps(data).encode())
        report = self.run_overlay()
        self.assertEqual(report["counts"]["titles"], 1)
        self.assertEqual(report["counts"]["unresolved_titles"], 1)

    def test_crossref_identifier_as_title_is_rejected(self):
        source = self.write_source(
            "crossref.json",
            "https://api.crossref.org/works/10.1000%2Fa",
            json.dumps({"message": {"DOI": "10.1000/a", "title": ["10.1000/a"]}}).encode(),
        )
        with self.assertRaisesRegex(MetadataError, "placeholder"):
            list(overlays.extract_titles(source, overlays.read_response(source)))

    def test_historical_acl_sources_preserve_native_old_volume_ids(self):
        for collection, xml, expected in (
            (
                "J79",
                '<volume id="J79"><paper id="1045"><title>Historical title</title>'
                "</paper></volume>",
                "J79-1045",
            ),
            (
                "2020.webnlg",
                '<collection id="2020.webnlg"><volume id="papers"><paper id="21">'
                "<title>Old volume title</title></paper></volume></collection>",
                "2020.webnlg-papers.21",
            ),
        ):
            with self.subTest(collection=collection):
                source = self.write_source(
                    collection + ".xml",
                    "https://raw.githubusercontent.com/acl-org/acl-anthology/"
                    + "a" * 40
                    + "/data/xml/"
                    + collection
                    + ".xml",
                    xml.encode(),
                )
                parsed = list(overlays.extract_titles(source, overlays.read_response(source)))
                self.assertEqual((parsed[0]["kind"], parsed[0]["value"]), ("acl", expected))

    def test_acl_history_refuses_floating_revision_and_mismatched_collection(self):
        source = self.write_source(
            "legacy.xml",
            "https://raw.githubusercontent.com/acl-org/acl-anthology/main/data/xml/J79.xml",
            b'<volume id="J79"/>',
        )
        with self.assertRaisesRegex(MetadataError, "pinned"):
            overlays.read_response(source)
        source = self.write_source(
            "legacy.xml",
            "https://raw.githubusercontent.com/acl-org/acl-anthology/"
            + "a" * 40
            + "/data/xml/J79.xml",
            b'<collection id="WRONG"/>',
        )
        with self.assertRaises(ValueError):
            list(overlays.extract_titles(source, overlays.read_response(source)))
        source = self.write_source("legacy.xml", source["url"], b'<collection id="J79">')
        with self.assertRaisesRegex(MetadataError, "Malformed"):
            list(overlays.extract_titles(source, overlays.read_response(source)))

    def test_arxiv_response_must_identify_requested_article(self):
        source = dict(self.arxiv, url="https://arxiv.org/abs/2401.99999")
        with self.assertRaisesRegex(MetadataError, "exact article"):
            list(overlays.extract_titles(source, overlays.read_response(source)))

    def test_invalid_dblp_record_uri_is_not_title_evidence(self):
        data = deepcopy(self.dblp_data)
        data["results"]["bindings"][0]["pub"]["value"] = "https://other.org/rec/conf/test/A24"
        with self.assertRaises(MetadataError):
            list(overlays.extract_titles(self.dblp, json.dumps(data).encode()))

    def test_body_version_title_and_abstract_link_are_all_verified(self):
        with self.assertRaises(MetadataError):
            overlays.verified_body(
                self.html, "s2:3", "Original three", "https://arxiv.org/pdf/2401.00003v1"
            )
        with self.assertRaises(MetadataError):
            overlays.verified_body(
                self.html, "s2:3", "Wrong title", "https://arxiv.org/pdf/2401.00003v2"
            )
        body = (
            (self.sources / "body.html")
            .read_bytes()
            .replace(b"/abs/2401.00003v2", b"/abs/2401.00003v1")
        )
        source = self.write_source("body.html", self.html["url"], body)
        with self.assertRaises(MetadataError):
            overlays.verified_body(
                source, "s2:3", "Original three", "https://arxiv.org/pdf/2401.00003v2"
            )

    def test_source_fingerprint_and_path_guards(self):
        with self.assertRaises(MetadataError):
            overlays.read_response(dict(self.arxiv, path="../arxiv.html"))
        with self.assertRaises(MetadataError):
            overlays.read_response(dict(self.arxiv, status=202))
        (self.sources / "arxiv.html").write_bytes(b"changed")
        with self.assertRaises(MetadataError):
            overlays.read_response(self.arxiv)

    def test_scope_and_forged_title_evidence_are_rejected(self):
        report = self.run_overlay()
        folder = Path(report["directory"])
        with self.assertRaises(MetadataError):
            overlays.load_source_overlay(
                folder, {**self.scope, "dataset_revision": "f" * 40}, "titles"
            )
        rows = [
            json.loads(line)
            for line in (folder / "title_updates.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        rows[0]["title"] = "Forged title"
        data = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (folder / "title_updates.jsonl").write_bytes(data)
        report["title_updates.jsonl_sha256"] = hashlib.sha256(data).hexdigest()
        (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(MetadataError, "Conflicting"):
            overlays.load_source_overlay(folder, self.scope, "titles")

    def test_original_body_locator_version_and_text_are_bound(self):
        report = self.run_overlay()
        _, docs = overlays.load_source_overlay(report["directory"], self.scope, "documents")
        update = docs["s2:3"]
        locator = self.originals[2]["document_source"]
        overlays.validate_original_body(update, self.source[2], locator)
        for change in ("text", "pdfsha", "pdfurls"):
            record = deepcopy(self.source[2])
            if change == "text":
                record["content"]["text"] += "!"
            else:
                record["content"]["source"][change] = [] if change == "pdfurls" else "d" * 40
            with self.subTest(change=change), self.assertRaises(MetadataError):
                overlays.validate_original_body(update, record, locator)

    def test_real_document_export_and_store_use_verified_override(self):
        report = self.run_overlay()
        exported = prepare_documents(
            self.prep,
            operation="export",
            source_overlays_dir=report["directory"],
            output_root=self.root / "documents",
        )
        self.assertTrue(exported["bodies_valid"])
        self.assertEqual(exported["counts"]["overridden_records"], 1)
        folder = Path(exported["directory"])
        store = DocumentStore(folder / "documents.jsonl", {"s2:1", "s2:2", "s2:3"})
        self.assertEqual(store.get("s2:3")["normalized_text"], "Café body.")
        self.assertTrue((folder / "body_overrides.jsonl").read_text(encoding="utf-8").strip())
        self.assertFalse(
            prepare_documents(self.prep, output_root=self.root / "strict")["bodies_valid"]
        )

    def test_real_merge_fills_titles_without_fabricating_counts(self):
        report = self.run_overlay()
        cache = self.root / "s2ag.sqlite3"
        with MetadataStore(cache, scope=self.scope):
            pass
        merged = merge_metadata(
            self.prep,
            cache,
            source_overlays_dir=report["directory"],
            output_root=self.root / "merged",
        )
        self.assertEqual(merged["counts"]["source_titles_filled"], 2)
        self.assertEqual(merged["counts"]["citation_counts_filled"], 0)
        rows = [
            json.loads(line)
            for line in (Path(merged["directory"]) / merged["papers_file"])
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(
            [r["title"] for r in rows], ["First title", "Second title.", "Original three"]
        )
        self.assertTrue(all(r["cited_by_count"] is None for r in rows))
        self.assertEqual(rows[0]["references"], self.originals[0]["references"])

    def test_changed_nonempty_original_title_rejects_overlay(self):
        report = self.run_overlay()
        cache = self.root / "s2ag.sqlite3"
        with MetadataStore(cache, scope=self.scope):
            pass
        rows = deepcopy(self.originals)
        rows[0]["title"] = "Populated original"
        (self.prep / "corpus_records.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
        with self.assertRaisesRegex(MetadataError, "original blank"):
            merge_metadata(
                self.prep,
                cache,
                source_overlays_dir=report["directory"],
                output_root=self.root / "rejected",
            )


if __name__ == "__main__":
    unittest.main()
