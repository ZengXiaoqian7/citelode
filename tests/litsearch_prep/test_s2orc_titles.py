"""Title-span recovery uses exact source membership and never query judgments."""

from __future__ import annotations

import hashlib
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval.litsearch_prep.enrich_litsearch import merge_metadata, preparation_scope
from eval.litsearch_prep.match_s2orc_titles import load_s2orc_title_overlay, match_s2orc_titles
from eval.litsearch_prep.openalex_metadata import OpenAlexStore, lookup_plan
from eval.litsearch_prep.prepare_litsearch import prepare_litsearch
from eval.litsearch_prep.s2ag_metadata import MetadataError, MetadataResponse, MetadataStore

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None


@unittest.skipIf(pa is None, "S2ORC source projection requires optional pyarrow")
class S2ORCTitleTests(unittest.TestCase):
    def test_openalex_counts_and_source_title_keep_separate_provenance(self):
        for row in self.source:
            row["externalids"]["doi"] = f"10.1000/{row['corpusid']}"
        self._snapshot()
        overlay = self._run()
        cache = self.root / "openalex.sqlite3"
        scope = lookup_plan(self.preparation)[3]
        records = [
            {
                "id": f"https://openalex.org/W{pid}",
                "doi": f"https://doi.org/10.1000/{pid}",
                "ids": {},
                "display_name": "Provider title",
                "cited_by_count": pid - 1,
                "locations": [],
            }
            for pid in (1, 2, 3)
        ]
        body = json.dumps({"meta": {"count": 3}, "results": records}).encode("utf-8")
        with OpenAlexStore(cache, scope=scope) as store:
            store.record(
                "doi", [f"10.1000/{pid}" for pid in (1, 2, 3)], MetadataResponse(200, body), 100
            )
        merged = merge_metadata(
            self.preparation,
            cache,
            provider="openalex",
            s2orc_titles_dir=overlay["directory"],
            output_root=self.root / "merged",
        )
        self.assertTrue(merged["metadata_complete"])
        self.assertFalse(merged["ready_for_bench"])
        folder = Path(merged["directory"])
        rows = [
            json.loads(line)
            for line in (folder / "papers.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(
            [row["title"] for row in rows], ["Keep original", "Café 中文", "Provider title"]
        )
        self.assertEqual([row["cited_by_count"] for row in rows], [0, 1, 2])
        evidence = [
            json.loads(line)
            for line in (folder / "metadata_provenance.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(evidence[1]["title_source"], "s2orc_title_annotation")
        self.assertEqual(evidence[1]["citation_count_scope"], "openalex_graph_global_work")
        self.assertEqual(evidence[1]["openalex_crosswalk"]["work_id"], "https://openalex.org/W2")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "raw" / ("a" * 40)
        self.output = self.root / "titles"
        self.network = patch.object(
            socket.socket, "connect", side_effect=AssertionError("No network")
        )
        self.network.start()
        self.addCleanup(self.network.stop)
        self.clean = [
            {
                "corpusid": pid,
                "title": "Keep original" if pid == 1 else "" if pid == 2 else None,
                "abstract": "Abstract",
                "citations": [1],
                "full_paper": "Body",
            }
            for pid in (1, 2, 3)
        ]
        titles = {1: "Different raw title", 2: "Café 中文", 3: "English\nFrench"}
        self.source = []
        for pid in (2, 1, 3):
            title = titles[pid]
            spans = (
                [{"start": "0", "end": str(len(title))}] * 2
                if pid != 3
                else [{"start": 0, "end": 7}, {"start": 8, "end": 14}]
            )
            self.source.append(
                {
                    "corpusid": pid,
                    "externalids": {"acl": f"2020.acl-main.{pid}"},
                    "year": 2020.0,
                    "content": {
                        "text": title + "\n\nBody",
                        "annotations": {"title": json.dumps(spans)},
                        "source": {"oainfo": {"license": None, "status": "GOLD"}},
                    },
                }
            )
        self._snapshot()

    def _snapshot(self):
        groups = {
            "corpus_clean": self.clean,
            "corpus_s2orc": self.source,
            "query": [
                {
                    "query_set": "inline_acl",
                    "query": "query",
                    "specificity": 0,
                    "quality": 2,
                    "corpusids": [3],
                }
            ],
        }
        for name, rows in groups.items():
            folder = self.raw / name
            folder.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), folder / "full-00000-of-00001.parquet")
        result = prepare_litsearch(
            self.raw,
            revision="a" * 40,
            output_root=self.root / "prep",
            hash_files_per_config=0,
            body_sample_size=0,
        )
        self.preparation = Path(result["directory"])

    def _run(self, **options):
        return match_s2orc_titles(self.preparation, output_root=self.output, **options)

    def _corpus_mutation(self, mutate):
        path = self.preparation / "corpus_records.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        mutate(rows)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_unique_duplicate_spans_recover_only_blank_and_keep_sources_unchanged(self):
        source_text = (self.preparation / "corpus_records.jsonl").read_text(encoding="utf-8")
        (self.preparation / "judgments.jsonl").write_text(
            "invalid; must never be read", encoding="utf-8"
        )
        report = self._run()
        scope = preparation_scope(self.preparation)[3]
        _, values = load_s2orc_title_overlay(report["directory"], scope)
        self.assertEqual(set(values), {"s2:2"})
        self.assertEqual(values["s2:2"]["title"], "Café 中文")
        self.assertEqual(len(values["s2:2"]["raw_title_spans"]), 2)
        self.assertEqual(
            report["counts"],
            {"residual_blank_titles": 2, "titles_matched": 1, "unresolved_titles": 1},
        )
        self.assertEqual(report["verification"]["raw_files_rehashed"], 0)
        self.assertEqual(
            (self.preparation / "corpus_records.jsonl").read_text(encoding="utf-8"), source_text
        )
        self.assertFalse((Path(report["directory"]) / "manifest.json").exists())

    def test_missing_invalid_and_distinct_titles_remain_unresolved(self):
        self.source[0]["content"]["annotations"]["title"] = '[{"start":0,"end":999}]'
        self._snapshot()
        report = self._run()
        self.assertEqual(
            report["unresolved_reasons"],
            {"invalid_title_annotation": 1, "multiple_distinct_title_annotations": 1},
        )
        self.source[0]["content"]["annotations"]["title"] = None
        self._snapshot()
        self.assertEqual(self._run()["unresolved_reasons"]["missing_title_annotation"], 1)

    def test_source_id_must_match_locator_even_with_same_member_set(self):
        def swap(rows):
            rows[1]["document_source"], rows[2]["document_source"] = (
                rows[2]["document_source"],
                rows[1]["document_source"],
            )

        self._corpus_mutation(swap)
        with self.assertRaisesRegex(MetadataError, "CorpusID differs"):
            self._run()

    def test_raw_change_and_protected_output_are_rejected(self):
        for root in (self.raw, self.raw.parent, self.preparation):
            with self.subTest(root=root), self.assertRaises(MetadataError):
                match_s2orc_titles(self.preparation, output_root=root)
        path = self.raw / "corpus_s2orc/full-00000-of-00001.parquet"
        with path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaises(ValueError):
            self._run()

    def test_overlay_scope_fingerprint_and_span_evidence_are_checked(self):
        report = self._run()
        folder = Path(report["directory"])
        scope = preparation_scope(self.preparation)[3]
        with self.assertRaisesRegex(MetadataError, "different preparation"):
            load_s2orc_title_overlay(folder, {**scope, "dataset_revision": "b" * 40})
        path = folder / "title_updates.jsonl"
        row = json.loads(path.read_text(encoding="utf-8"))
        row["title"] = "Forged title"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        report["title_updates_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(MetadataError, "unique source title"):
            load_s2orc_title_overlay(folder, scope)

    def test_merge_applies_source_title_independently_of_unknown_global_counts(self):
        report = self._run()
        scope = preparation_scope(self.preparation)[3]
        cache = self.root / "empty.sqlite3"
        with MetadataStore(cache, scope=scope):
            pass
        merged = merge_metadata(
            self.preparation,
            cache,
            s2orc_titles_dir=report["directory"],
            output_root=self.root / "merged",
        )
        rows = [
            json.loads(line)
            for line in (Path(merged["directory"]) / merged["papers_file"])
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual([row["paper_id"] for row in rows], ["s2:1", "s2:2", "s2:3"])
        self.assertEqual(rows[0]["title"], "Keep original")
        self.assertEqual(rows[1]["title"], "Café 中文")
        self.assertTrue(all(row["cited_by_count"] is None for row in rows))
        self.assertFalse(merged["metadata_complete"])
        self.assertEqual(merged["counts"]["s2orc_titles_filled"], 1)
        provenance = [
            json.loads(line)
            for line in (Path(merged["directory"]) / "metadata_provenance.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(provenance[1]["title_source"], "s2orc_title_annotation")

    def test_stale_original_blank_value_cannot_apply_overlay(self):
        report = self._run()
        scope = preparation_scope(self.preparation)[3]
        cache = self.root / "empty.sqlite3"
        with MetadataStore(cache, scope=scope):
            pass
        self._corpus_mutation(lambda rows: rows[1].update(title="\t"))
        with self.assertRaisesRegex(MetadataError, "original blank/locator"):
            merge_metadata(
                self.preparation,
                cache,
                s2orc_titles_dir=report["directory"],
                output_root=self.root / "merged",
            )

    def test_acl_overlay_excludes_previously_resolved_title(self):
        acl_report = {"title_updates_sha256": "b" * 64}
        updates = {
            "s2:2": {"original_title": "", "acl_id": "2020.acl-main.2", "title": "ACL title"}
        }
        with patch(
            "eval.litsearch_prep.match_s2orc_titles.load_title_overlay", return_value=(acl_report, updates)
        ):
            report = self._run(acl_titles_dir=self.root / "acl")
        self.assertEqual(report["counts"]["residual_blank_titles"], 1)
        self.assertEqual(report["counts"]["titles_matched"], 0)
        self.assertEqual(report["acl_title_overlay_sha256"], "b" * 64)


if __name__ == "__main__":
    unittest.main()
