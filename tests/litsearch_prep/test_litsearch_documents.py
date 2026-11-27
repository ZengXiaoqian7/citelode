"""Local body export, complete membership, malformed sources, and bounded storage."""

from __future__ import annotations

import hashlib
import json
import socket
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from eval.litsearch_prep import prepare_litsearch_documents as documents
from eval.litsearch_prep.prepare_litsearch import PreparationError, prepare_litsearch
from src.backends.bench_data import BenchDataError, DocumentStore, normalized_document

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None

REVISION = "a" * 40


class S2ORCCoordinatesTests(unittest.TestCase):
    def _repair_row(self):
        text = "Title\n\nCafé 中文.\n\nReferences\n\nOld reference."
        return {
            "paper_id": "s2:1",
            "s2orc": {
                "content": {
                    "text": text,
                    "annotations": {
                        "title": [{"start": 0, "end": 5}],
                        "paragraph": [{"start": 7, "end": text.index("\n\nReferences")}],
                        "bibentry": json.dumps(
                            [
                                {"start": text.index("Old"), "end": len(text)},
                                {"start": str(len(text) + 1), "end": str(len(text) + 50)},
                            ]
                        ),
                    },
                }
            },
        }

    def test_explicit_tail_projection_preserves_body_unicode_and_raw_input(self):
        row = self._repair_row()
        original = deepcopy(row)
        projected, audit = documents.repair_trailing_bibentries(row)
        self.assertEqual(row, original)
        self.assertEqual(projected["s2orc"]["content"]["text"], row["s2orc"]["content"]["text"])
        self.assertEqual(normalized_document("s2:1", projected)["normalized_text"], "Café 中文.")
        self.assertEqual(len(audit["discarded_spans"]), 1)
        self.assertEqual(
            audit["source_bibentry"], row["s2orc"]["content"]["annotations"]["bibentry"]
        )
        self.assertEqual(len(projected["s2orc"]["content"]["annotations"]["bibentry"]), 1)
        with self.assertRaises(BenchDataError):
            normalized_document("s2:1", row)

    def test_tail_projection_refuses_missing_or_invalid_paragraphs(self):
        for paragraphs in (None, [], [{"start": 0, "end": 999}]):
            row = self._repair_row()
            row["s2orc"]["content"]["annotations"]["paragraph"] = paragraphs
            with self.subTest(paragraphs=paragraphs), self.assertRaises(BenchDataError):
                documents.repair_trailing_bibentries(row)

    def test_tail_projection_refuses_body_overlap_and_invalid_coordinate_types(self):
        for span in (
            {"start": 8, "end": 999},
            {"start": True, "end": 999},
            {"start": "-1", "end": "999"},
            {"start": 100, "end": 50},
            {"start": 100.0, "end": 999},
            {"start": "１００", "end": "999"},
        ):
            row = self._repair_row()
            row["s2orc"]["content"]["annotations"]["bibentry"] = [span]
            with self.subTest(span=span), self.assertRaises(BenchDataError):
                documents.repair_trailing_bibentries(row)

    def test_tail_projection_does_not_mask_distinct_paragraph_overlaps(self):
        row = self._repair_row()
        row["s2orc"]["content"]["annotations"]["paragraph"].append({"start": 8, "end": 12})
        with self.assertRaisesRegex(BenchDataError, "Overlapping S2ORC paragraphs"):
            documents.repair_trailing_bibentries(row)

    def test_bibentry_outside_source_text_is_not_clipped_or_ignored(self):
        row = {
            "s2orc": {
                "content": {
                    "text": "Methods\n\nABC",
                    "annotations": {
                        "paragraph": [{"start": 9, "end": 12}],
                        "bibentry": [{"start": 10, "end": 99}],
                    },
                }
            }
        }
        with self.assertRaisesRegex(BenchDataError, "Invalid S2ORC bibentry character range"):
            normalized_document("s2:1", row)

    def test_decimal_string_offsets_keep_unicode_slices_and_original_input(self):
        text = "Methods\n\nCafé 中文."
        annotations = {
            "sectionheader": [{"start": "0", "end": "7"}],
            "paragraph": [{"start": "9", "end": str(len(text))}],
        }
        original = deepcopy(annotations)
        row = {"paper_id": "s2:1", "s2orc": {"content": {"text": text, "annotations": annotations}}}
        result = normalized_document("s2:1", row)
        self.assertEqual(annotations, original)
        self.assertEqual(result["normalized_text"], "Café 中文.")
        self.assertEqual(result["passages"][0]["section_title"], "Methods")
        self.assertEqual(result["passages"][0]["char_offset"], 0)

    def test_nonintegral_negative_boolean_and_out_of_bounds_offsets_still_fail(self):
        for start, end in [
            (True, 2),
            (0.0, 2),
            ("+0", "2"),
            (" 0", "2"),
            ("-1", "2"),
            ("０", "2"),
            ("0.0", "2"),
            ("0", "99"),
            ("2", "1"),
        ]:
            with self.subTest(start=start, end=end):
                row = {
                    "s2orc": {
                        "content": {
                            "text": "ABC",
                            "annotations": {"paragraph": [{"start": start, "end": end}]},
                        }
                    }
                }
                with self.assertRaises(BenchDataError):
                    normalized_document("s2:1", row)

    def test_numeric_string_duplicate_spans_deduplicate_but_overlaps_fail(self):
        row = {
            "s2orc": {
                "content": {
                    "text": "ABC DEF",
                    "annotations": {
                        "paragraph": [{"start": "0", "end": "3"}, {"start": 0, "end": 3}]
                    },
                }
            }
        }
        self.assertEqual(len(normalized_document("s2:1", row)["passages"]), 1)
        row["s2orc"]["content"]["annotations"]["paragraph"].append({"start": "2", "end": "5"})
        with self.assertRaisesRegex(BenchDataError, "Overlapping"):
            normalized_document("s2:1", row)


@unittest.skipIf(pa is None, "Local document preparation requires optional pyarrow")
class LitSearchDocumentsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "raw" / REVISION
        self.raw.mkdir(parents=True)
        self.output = self.root / "documents"
        self.network = patch.object(
            socket.socket, "connect", side_effect=AssertionError("No network")
        )
        self.network.start()
        self.addCleanup(self.network.stop)
        text = "Methods\n\nCafé 中文."
        self.bodies = []
        for pid in (2, 1, 3):  # Source order deliberately differs from the paper/vector order.
            self.bodies.append(
                {
                    "corpusid": pid,
                    "externalids": {"acl": f"2023.acl-long.{pid}"},
                    "year": 2023.0,
                    "content": {
                        "text": text if pid == 1 else "",
                        "annotations": {
                            "title": '[{"start":"0","end":"7"}]' if pid == 1 else None,
                            "abstract": None,
                            "bibentry": None,
                            "sectionheader": '[{"start":"0","end":"7"}]' if pid == 1 else None,
                            "paragraph": json.dumps([{"start": "9", "end": str(len(text))}])
                            if pid == 1
                            else None,
                            "author": "unused annotation; not exported",
                        },
                        "source": {"oainfo": {"license": None, "status": "GOLD"}},
                    },
                }
            )
        self._snapshot()

    def _snapshot(self):
        rows = {
            "corpus_s2orc": self.bodies,
            "corpus_clean": [
                {
                    "corpusid": pid,
                    "title": "Title" if pid == 2 else "",
                    "abstract": "Abstract" if pid != 3 else "",
                    "citations": [2],
                    "full_paper": "not used",
                }
                for pid in (1, 2, 3)
            ],
            "query": [
                {
                    "query_set": "inline_acl",
                    "query": "test",
                    "specificity": 0,
                    "quality": 2,
                    "corpusids": [3],
                }
            ],
        }
        for config, data in rows.items():
            directory = self.raw / config
            directory.mkdir(exist_ok=True)
            pq.write_table(pa.Table.from_pylist(data), directory / "full-00000-of-00001.parquet")
        report = prepare_litsearch(
            self.raw,
            revision=REVISION,
            output_root=self.root / "preparations",
            hash_files_per_config=0,
            body_sample_size=0,
        )
        self.preparation = Path(report["directory"])

    def _run(self, operation="check", **kwargs):
        return documents.prepare_documents(
            self.preparation, operation=operation, output_root=self.output, **kwargs
        )

    def _rewrite_corpus(self, mutate):
        path = self.preparation / "corpus_records.jsonl"
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        mutate(rows)
        path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")

    def test_check_validates_all_bodies_without_copy_or_labels_or_hash_sweep(self):
        for name in ("queries.jsonl", "judgments.jsonl", "query_origins.jsonl"):
            (self.preparation / name).write_text("invalid label data; never read", encoding="utf-8")
        with patch("eval.litsearch_prep.prepare_litsearch._sha256", side_effect=AssertionError("No input rehash")):
            report = self._run()
        self.assertTrue(report["bodies_valid"])
        self.assertFalse(report["ready_for_bench"])
        self.assertEqual(report["counts"]["records"], 3)
        self.assertEqual(report["counts"]["fulltext"], 1)
        self.assertEqual(report["counts"]["empty_body"], 2)
        self.assertEqual(report["verification"]["raw_files_rehashed"], 0)
        self.assertEqual(report["blank_titles_after_optional_overlay"], 2)
        self.assertIsNone(report["documents"])
        self.assertFalse(list(Path(report["directory"]).glob("documents*")))
        self.assertFalse((Path(report["directory"]) / "manifest.json").exists())
        self.assertIn("merged_global_metadata_not_validated", report["readiness_blockers"])

    def test_explicit_tail_repair_exports_valid_projection_and_audits_source(self):
        body = next(r for r in self.bodies if r["corpusid"] == 1)
        original_end = len(body["content"]["text"])
        body["content"]["text"] += "\n\nReference source"
        body["content"]["annotations"]["bibentry"] = json.dumps(
            [{"start": original_end + 2, "end": len(body["content"]["text"]) + 50}]
        )
        original = deepcopy(self.bodies)
        self._snapshot()
        strict = self._run()
        self.assertFalse(strict["bodies_valid"])
        projected = self._run("export", repair_trailing_bibentry=True)
        self.assertTrue(projected["bodies_valid"])
        self.assertEqual(projected["counts"]["repaired_records"], 1)
        self.assertEqual(projected["body_repairs"]["validity_scope"], "projected_bodies")
        self.assertFalse(projected["body_repairs"]["raw_snapshot_modified"])
        directory = Path(projected["directory"])
        audit = json.loads((directory / "body_repairs.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(audit["paper_id"], "s2:1")
        self.assertEqual(audit["source_bibentry"], body["content"]["annotations"]["bibentry"])
        store = DocumentStore(directory / "documents.jsonl", {"s2:1", "s2:2", "s2:3"})
        rows = [
            json.loads(line)
            for line in (directory / "documents.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        row = next(r for r in rows if r["paper_id"] == "s2:1")
        self.assertEqual(row["s2orc"]["content"]["text"], body["content"]["text"])
        self.assertEqual(len(store.get("s2:1")["passages"]), 1)
        self.assertEqual(self.bodies, original)

    def test_explicit_tail_repair_keeps_overlapping_source_error(self):
        body = next(r for r in self.bodies if r["corpusid"] == 1)
        body["content"]["annotations"]["bibentry"] = json.dumps([{"start": 10, "end": 999}])
        self._snapshot()
        report = self._run("export", repair_trailing_bibentry=True)
        self.assertFalse(report["bodies_valid"])
        self.assertEqual(report["counts"]["repaired_records"], 0)
        self.assertEqual(report["documents"]["path"], "documents.incomplete.jsonl")
        self.assertEqual((Path(report["directory"]) / "body_repairs.jsonl").stat().st_size, 0)

    def test_export_is_one_file_accepted_by_document_store_with_streamed_hash(self):
        report = self._run("export")
        path = Path(report["directory"]) / report["documents"]["path"]
        self.assertEqual(path.name, "documents.jsonl")
        self.assertEqual(report["documents"]["bytes"], path.stat().st_size)
        self.assertEqual(
            report["documents"]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
        )
        self.assertEqual(
            report["ordered_document_ids_sha256"], hashlib.sha256(b"2\n1\n3\n").hexdigest()
        )
        store = DocumentStore(path, {"s2:1", "s2:2", "s2:3"})
        self.assertEqual(store.get("s2:1")["normalized_text"], "Café 中文.")
        self.assertEqual(store.get("s2:3")["passages"], [])
        self.assertNotIn(b"unused annotation", path.read_bytes())
        self.assertEqual(len(list(Path(report["directory"]).glob("documents*.jsonl"))), 1)

    def test_raw_titles_are_review_candidates_and_never_automatically_applied(self):
        report = self._run()
        review = [
            json.loads(x)
            for x in (Path(report["directory"]) / "title_review.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(len(review), 2)
        self.assertEqual(review[0]["paper_id"], "s2:1")
        self.assertEqual(review[0]["raw_title_candidates"], ["Methods"])
        self.assertTrue(all(x["applied"] is False for x in review))
        self.assertEqual(report["title_review"]["automatically_applied"], 0)

    def test_optional_acl_overlay_limits_review_and_checks_original_identity(self):
        overlay = {"title_updates_sha256": "b" * 64, "source_revision": "c" * 40}
        updates = {
            "s2:1": {"original_title": "", "acl_id": "2023.acl-long.1", "title": "ACL title"}
        }
        with patch.object(documents, "load_title_overlay", return_value=(overlay, updates)):
            report = self._run(acl_titles_dir=self.root / "acl")
            self.assertEqual(report["blank_titles_after_optional_overlay"], 1)
            review = (Path(report["directory"]) / "title_review.jsonl").read_text(encoding="utf-8")
            self.assertEqual(json.loads(review)["paper_id"], "s2:3")
            updates["s2:1"]["acl_id"] = "2023.acl-long.999"
            with self.assertRaisesRegex(PreparationError, "original blank/ACL ID"):
                self._run(acl_titles_dir=self.root / "acl")

    def test_null_text_remains_known_empty_body(self):
        self.bodies[2]["content"]["text"] = None
        self._snapshot()
        report = self._run("export")
        self.assertTrue(report["bodies_valid"])
        self.assertEqual(report["counts"]["empty_body"], 2)
        path = Path(report["directory"]) / report["documents"]["path"]
        self.assertEqual(DocumentStore(path, {"s2:1", "s2:2", "s2:3"}).get("s2:3")["passages"], [])

    def test_source_changed_during_stream_is_rejected(self):
        real_rows = documents._rows

        def changing_rows(*args, **kwargs):
            yield from real_rows(*args, **kwargs)
            with (self.raw / "corpus_s2orc/full-00000-of-00001.parquet").open("ab") as stream:
                stream.write(b"changed after reading")

        with patch.object(documents, "_rows", changing_rows):
            with self.assertRaisesRegex(PreparationError, "changed since preparation"):
                self._run("export")
        self.assertFalse(list(self.output.rglob("documents.jsonl")))

    def test_malformed_body_remains_explicit_and_export_is_incomplete(self):
        self.bodies[1]["content"]["annotations"]["paragraph"] = '[{"start":"0","end":"999"}]'
        self._snapshot()
        report = self._run("export")
        self.assertFalse(report["bodies_valid"])
        self.assertEqual(report["counts"]["normalization_error"], 1)
        self.assertEqual(report["documents"]["path"], "documents.incomplete.jsonl")
        folder = Path(report["directory"])
        self.assertEqual(
            len((folder / report["documents"]["path"]).read_text(encoding="utf-8").splitlines()), 3
        )
        issue = json.loads((folder / "body_issues.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(issue["paper_id"], "s2:1")
        self.assertIn("body_normalization_errors", report["readiness_blockers"])

    def test_changed_raw_file_is_rejected_without_hashing(self):
        path = self.raw / "corpus_s2orc/full-00000-of-00001.parquet"
        with path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(PreparationError, "changed since preparation"):
            self._run()

    def test_extra_shard_is_not_silently_included(self):
        (self.raw / "corpus_s2orc/extra.parquet").write_bytes(b"not expected")
        with self.assertRaisesRegex(PreparationError, "shard list"):
            self._run()

    def test_id_locator_swap_and_out_of_bounds_locators_are_rejected(self):
        def swap(rows):
            rows[0]["document_source"], rows[1]["document_source"] = (
                rows[1]["document_source"],
                rows[0]["document_source"],
            )

        self._rewrite_corpus(swap)
        with self.assertRaisesRegex(PreparationError, "ID/locator mismatch"):
            self._run()
        self._rewrite_corpus(lambda rows: rows[0]["document_source"].update(row_index=999))
        with self.assertRaisesRegex(PreparationError, "outside the frozen"):
            self._run()

    def test_missing_paper_is_not_reduced_to_a_subset(self):
        self._rewrite_corpus(lambda rows: rows.pop())
        with self.assertRaisesRegex(PreparationError, "full-corpus membership"):
            self._run()

    def test_reordered_papers_are_rejected_even_if_membership_matches(self):
        self._rewrite_corpus(lambda rows: rows.reverse())
        with self.assertRaisesRegex(PreparationError, "Corpus order"):
            self._run()

    def test_output_cannot_overlap_raw_or_preparation(self):
        for root in (self.raw, self.raw.parent, self.preparation):
            with self.subTest(root=root), self.assertRaisesRegex(PreparationError, "outside raw"):
                documents.prepare_documents(self.preparation, output_root=root)

    def test_cli_returns_error_for_parser_failures_and_success_for_body_check(self):
        args = [
            "check",
            "--preparation-dir",
            str(self.preparation),
            "--output-root",
            str(self.output),
        ]
        with patch("builtins.print"):
            self.assertEqual(documents.main(args), 0)
        self.bodies[1]["content"]["annotations"]["paragraph"] = "invalid JSON"
        self._snapshot()
        args[2] = str(self.preparation)
        with patch("builtins.print"):
            self.assertEqual(documents.main(args), 2)


if __name__ == "__main__":
    unittest.main()
