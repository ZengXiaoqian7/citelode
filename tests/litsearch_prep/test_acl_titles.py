"""Exact ACL title overlays, source provenance, and metadata-merge boundaries."""

from __future__ import annotations

import hashlib
import io
import json
import socket
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval.litsearch_prep import acl_metadata as acl
from eval.litsearch_prep.enrich_litsearch import merge_metadata, preparation_scope
from eval.litsearch_prep.match_acl_titles import load_title_overlay, match_acl_titles
from eval.litsearch_prep.s2ag_metadata import MetadataResponse, MetadataStore

ACL_REVISION = "b" * 40
DATASET_REVISION = "a" * 40


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class ACLTitleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "acl" / ACL_REVISION
        self.source.mkdir(parents=True)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.preparation = self.root / "preparation"
        self.preparation.mkdir()
        self.outputs = self.root / "outputs"
        self.network = patch.object(
            socket.socket, "connect", side_effect=AssertionError("No network in tests")
        )
        self.network.start()
        self.addCleanup(self.network.stop)
        self.xml = {
            "2023.acl": (
                '<collection id="2023.acl"><volume id="long"><paper id="1">'
                '<title>Different upstream title</title></paper><paper id="2">'
                "<title>Can <fixed-case>ACL</fixed-case> help Café 算法?</title>"
                "<doi>10.18653/v1/2023.acl-long.2</doi></paper></volume></collection>"
            ),
            "W19": (
                '<collection id="W19"><volume id="59"><paper id="40">'
                "<title>Workshop title</title></paper></volume></collection>"
            ),
            "P19": (
                '<collection id="P19"><volume id="1"><meta>'
                "<booktitle>Proceedings of ACL 2019</booktitle></meta>"
                "<frontmatter/></volume></collection>"
            ),
        }
        self._snapshot()
        self.rows = [
            {
                "paper_id": "s2:1",
                "title": "Keep original",
                "externalids": {"acl": "2023.acl-long.1"},
            },
            {
                "paper_id": "s2:2",
                "title": "",
                "externalids": {
                    "acl": "2023.acl-long.2",
                    "doi": "https://doi.org/10.18653/v1/2023.acl-long.2",
                },
            },
            {"paper_id": "s2:3", "title": None, "externalids": {"acl": "W19-5940"}},
            {"paper_id": "s2:4", "title": "\t ", "externalids": {"acl": None}},
            {"paper_id": "s2:5", "title": "", "externalids": {"acl": "P19-1000"}},
        ]
        self._preparation()

    def _snapshot(self, *, extra=None):
        archive = self.source / "source.tar.gz"
        with tarfile.open(archive, "w:gz") as stream:
            for collection, body in self.xml.items():
                body = body.encode("utf-8")
                member = tarfile.TarInfo(f"acl-anthology-{ACL_REVISION}/data/xml/{collection}.xml")
                member.size = len(body)
                stream.addfile(member, io.BytesIO(body))
            if extra:
                stream.addfile(extra)
        manifest = {
            "schema_version": "1.0",
            "repository": acl.REPOSITORY,
            "revision": ACL_REVISION,
            "archive_url": f"https://codeload.github.com/acl-org/acl-anthology/tar.gz/{ACL_REVISION}",
            "archive_bytes": archive.stat().st_size,
            "archive_mtime_ns": archive.stat().st_mtime_ns,
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        }
        (self.source / "snapshot.json").write_text(json.dumps(manifest), encoding="utf-8")

    def _preparation(self):
        report = {
            "dataset": "litsearch",
            "revision": DATASET_REVISION,
            "input_integrity_ok": True,
            "corpus": {"rows": len(self.rows)},
            "raw_dir": str(self.raw),
            "dataset_license_in_card": None,
        }
        (self.preparation / "report.json").write_text(json.dumps(report), encoding="utf-8")
        rows = [
            {
                "abstract": "Original abstract",
                "references": ["s2:99"],
                "cited_by_count": None,
                **row,
            }
            for row in self.rows
        ]
        (self.preparation / "corpus_records.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        requests = [
            {
                "paper_id": row["paper_id"],
                "corpusid": int(row["paper_id"][3:]),
                "externalids": row["externalids"],
                "needed_fields": ["cited_by_count"],
            }
            for row in self.rows
        ]
        (self.preparation / "metadata_requests.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in requests), encoding="utf-8"
        )
        for name in ("queries.jsonl", "judgments.jsonl", "query_origins.jsonl"):
            (self.preparation / name).write_text("UNREADABLE SECRET LABEL INPUT", encoding="utf-8")

    def match(self, **kwargs):
        return match_acl_titles(self.preparation, self.source, output_root=self.outputs, **kwargs)

    def test_matches_only_blank_titles_and_preserves_members_and_source_inputs(self):
        original = {path.name: path.read_bytes() for path in self.preparation.iterdir()}
        report = self.match()
        self.assertEqual(report["counts"]["titles_matched"], 3)
        self.assertEqual(report["counts"]["unresolved_blank_titles"], 1)
        self.assertFalse(report["ready_for_bench"])
        rows = read_rows(Path(report["directory"]) / "title_updates.jsonl")
        self.assertEqual([row["paper_id"] for row in rows], ["s2:2", "s2:3", "s2:5"])
        self.assertEqual(rows[0]["title"], "Can ACL help Café 算法?")
        self.assertEqual(rows[2]["title"], "Proceedings of ACL 2019")
        self.assertTrue(all(row["source_revision"] == ACL_REVISION for row in rows))
        self.assertFalse(any("citationCount" in row or "relevant_ids" in row for row in rows))
        for name, value in original.items():
            self.assertEqual((self.preparation / name).read_bytes(), value)
        self.assertEqual(report["source_scan"]["parsed_collections"], 3)

    def test_inline_formatting_preserves_word_boundaries_and_unicode(self):
        body = (
            b'<collection id="2023.acl"><volume id="long"><paper id="2">'
            b"<title>A<i> title </i>with<par/>space &amp; text.</title>"
            b"</paper></volume></collection>"
        )
        row = list(acl.collection_records(body, "2023.acl"))[0]
        self.assertEqual(row["title"], "A title with space & text.")

    def test_legacy_workshops_and_numbering_exceptions(self):
        cases = [
            ("W19", "59", "40", "W19-5940"),
            ("P19", "1", "597", "P19-1597"),
            ("C69", "1", "2", "C69-0102"),
            ("D19", "50", "1", "D19-5001"),
            ("D19", "1", "2", "D19-1002"),
            ("2021.case", "1", "17", "2021.case-1.17"),
        ]
        for collection, volume, paper, expected in cases:
            with self.subTest(expected=expected):
                body = (
                    f'<collection id="{collection}"><volume id="{volume}">'
                    f'<paper id="{paper}"><title>Title</title></paper></volume></collection>'
                ).encode()
                self.assertEqual(
                    list(acl.collection_records(body, collection))[0]["acl_id"], expected
                )

    def test_url_identifiers_are_normalized_without_fuzzy_matching(self):
        self.assertEqual(
            acl.normalize_acl_id("https://www.aclweb.org/anthology/W19-5940.pdf"), "W19-5940"
        )
        self.assertEqual(
            acl.normalize_acl_id("https://aclanthology.org/2023.acl-long.2/"), "2023.acl-long.2"
        )
        with self.assertRaises(acl.ACLMetadataError):
            acl.normalize_acl_id("https://example.invalid/2023.acl-long.2")

    def test_conflicting_canonical_url_comment_is_not_accepted(self):
        body = (
            b'<collection id="P19"><volume id="1"><paper id="1">'
            b"<!-- https://aclanthology.org/P19-1002/ -->"
            b"<title>Wrong ID</title></paper></volume></collection>"
        )
        with self.assertRaisesRegex(acl.ACLMetadataError, "canonical URL"):
            list(acl.collection_records(body, "P19"))

    def test_duplicate_conflicting_acl_titles_are_unresolved(self):
        self.xml["2023.acl"] = self.xml["2023.acl"].replace(
            "</volume>", '<paper id="2"><title>Conflicting title</title></paper></volume>'
        )
        self._snapshot()
        report = self.match()
        self.assertEqual(report["unresolved_reasons"]["ambiguous_acl_record"], 1)
        self.assertEqual(report["counts"]["titles_matched"], 2)

    def test_doi_conflict_is_reported_without_guessing_identity(self):
        self.rows[1]["externalids"]["doi"] = "10.9999/different-paper"
        self._preparation()
        report = self.match()
        self.assertEqual(report["unresolved_reasons"]["doi_conflict_requires_review"], 1)
        rows = read_rows(Path(report["directory"]) / "title_updates.jsonl")
        self.assertNotIn("s2:2", [row["paper_id"] for row in rows])

    def test_missing_id_empty_title_and_missing_collection_stay_explicit(self):
        self.rows[1]["externalids"]["acl"] = "2022.missing-1.1"
        self.xml["W19"] = self.xml["W19"].replace("Workshop title", "")
        self._preparation()
        self._snapshot()
        report = self.match()
        self.assertEqual(
            report["unresolved_reasons"],
            {"acl_id_not_found": 1, "acl_title_empty": 1, "missing_acl_id": 1},
        )
        self.assertEqual(report["source_scan"]["missing_collections"], ["2022.missing"])

    def test_rejects_malformed_xml_wrong_collection_and_dtd(self):
        for body in (
            b"<collection",
            b'<collection id="other"/>',
            b'<!DOCTYPE collection><collection id="P19"/>',
        ):
            with self.subTest(body=body), self.assertRaises(acl.ACLMetadataError):
                list(acl.collection_records(body, "P19"))

    def test_source_archive_is_streamed_without_extracting_members(self):
        with (
            patch.object(
                tarfile.TarFile, "extractall", side_effect=AssertionError("No extraction")
            ),
            patch.object(tarfile.TarFile, "extract", side_effect=AssertionError("No extraction")),
        ):
            report = self.match()
        self.assertEqual(report["counts"]["titles_matched"], 3)
        self.assertEqual(
            {path.name for path in self.source.iterdir()}, {"source.tar.gz", "snapshot.json"}
        )

    def test_nonregular_xml_member_is_rejected(self):
        del self.xml["W19"]
        member = tarfile.TarInfo(f"acl-anthology-{ACL_REVISION}/data/xml/W19.xml")
        member.type = tarfile.SYMTYPE
        member.linkname = "../../outside.xml"
        self._snapshot(extra=member)
        with self.assertRaisesRegex(acl.ACLMetadataError, "non-regular"):
            self.match()

    def test_changed_archive_size_or_mtime_requires_inspection(self):
        with (self.source / "source.tar.gz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(acl.ACLMetadataError, "size/mtime"):
            self.match()

    def test_overlay_loading_binds_revision_order_and_small_file_fingerprint(self):
        report = self.match()
        _, _, _, scope = preparation_scope(self.preparation)
        directory = Path(report["directory"])
        _, updates = load_title_overlay(directory, scope)
        self.assertEqual(len(updates), 3)
        with self.assertRaisesRegex(acl.ACLMetadataError, "another dataset"):
            load_title_overlay(directory, {**scope, "dataset_revision": "c" * 40})
        path = directory / "title_updates.jsonl"
        path.write_text(
            path.read_text(encoding="utf-8").replace("Workshop title", "Modified title"),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(acl.ACLMetadataError, "fingerprint"):
            load_title_overlay(directory, scope)

    def test_acl_titles_apply_even_without_semantic_scholar_observations(self):
        titles = self.match()
        _, _, _, scope = preparation_scope(self.preparation)
        cache = self.root / "s2ag.sqlite3"
        with MetadataStore(cache, scope=scope):
            pass
        merged = merge_metadata(
            self.preparation, cache, output_root=self.outputs, acl_titles_dir=titles["directory"]
        )
        rows = read_rows(Path(merged["directory"]) / "papers.incomplete.jsonl")
        self.assertEqual(rows[1]["title"], "Can ACL help Café 算法?")
        self.assertEqual(rows[0]["title"], "Keep original")
        self.assertTrue(all(row["cited_by_count"] is None for row in rows))
        self.assertEqual(merged["counts"]["acl_titles_filled"], 3)
        self.assertFalse(merged["metadata_complete"])

    def test_acl_overlay_precedes_api_title_but_keeps_exact_global_counts(self):
        titles = self.match()
        _, _, ids, scope = preparation_scope(self.preparation)
        cache = self.root / "s2ag.sqlite3"
        body = json.dumps(
            [{"corpusId": pid, "title": "API title", "citationCount": 0} for pid in ids]
        ).encode()
        with MetadataStore(cache, scope=scope) as store:
            store.record(ids, MetadataResponse(200, body), now=1700000000)
        merged = merge_metadata(
            self.preparation, cache, output_root=self.outputs, acl_titles_dir=titles["directory"]
        )
        rows = read_rows(Path(merged["directory"]) / "papers.jsonl")
        self.assertEqual(rows[1]["title"], "Can ACL help Café 算法?")
        self.assertEqual(rows[3]["title"], "API title")
        self.assertTrue(all(row["cited_by_count"] == 0 for row in rows))
        provenance = read_rows(Path(merged["directory"]) / "metadata_provenance.jsonl")
        self.assertEqual(provenance[1]["title_source"], "acl_exact_id")
        self.assertEqual(provenance[1]["acl_title_source"]["acl_id"], "2023.acl-long.2")

    def test_modified_original_blank_title_cannot_reuse_stale_overlay(self):
        titles = self.match()
        self.rows[1]["title"] = "New original title"
        self._preparation()
        _, _, _, scope = preparation_scope(self.preparation)
        cache = self.root / "s2ag.sqlite3"
        with MetadataStore(cache, scope=scope):
            pass
        with self.assertRaisesRegex(ValueError, "original blank title"):
            merge_metadata(
                self.preparation,
                cache,
                output_root=self.outputs,
                acl_titles_dir=titles["directory"],
            )

    def test_output_cannot_overwrite_source_or_preparation(self):
        for path in (self.source / "new", self.raw / "new", self.preparation / "new"):
            with self.subTest(path=path), self.assertRaises(acl.ACLMetadataError):
                match_acl_titles(self.preparation, self.source, output_root=path)

    def test_download_caches_one_pinned_archive_and_reuses_without_rehash(self):
        content = (self.source / "source.tar.gz").read_bytes()

        class Response(io.BytesIO):
            headers = {"Content-Length": str(len(content))}

        raw_root = self.root / "download"
        result = acl.fetch_acl_snapshot(
            ACL_REVISION, raw_root=raw_root, opener=lambda *args, **kwargs: Response(content)
        )
        self.assertEqual(result["archive_sha256"], hashlib.sha256(content).hexdigest())
        with patch.object(acl.hashlib, "sha256", side_effect=AssertionError("No rehash")):
            cached = acl.fetch_acl_snapshot(
                ACL_REVISION,
                raw_root=raw_root,
                opener=lambda *args, **kwargs: self.fail("No repeat download"),
            )
        self.assertTrue(cached["reused"])


if __name__ == "__main__":
    unittest.main()
