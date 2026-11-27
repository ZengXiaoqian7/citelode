"""Tiny Parquet snapshots check data boundaries, failures, and bounded hashing."""

from __future__ import annotations

import hashlib
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval.deterministic_support import load_inputs
from eval.litsearch_prep import prepare_litsearch as preparation

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None

REVISION = "a" * 40


def _read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@unittest.skipIf(pa is None, "Parquet preparation needs the optional datasets/pyarrow dependency")
class LitSearchPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / REVISION
        self.raw.mkdir()
        self.output = self.root / "staging"
        self.network = patch.object(
            socket.socket, "connect", side_effect=AssertionError("Unexpected network")
        )
        self.network.start()
        self.addCleanup(self.network.stop)
        self.clean = [
            {
                "corpusid": 1,
                "title": "Memory sketch",
                "abstract": "Streaming algorithm",
                "citations": [2, 99],
                "full_paper": "Body",
            },
            {
                "corpusid": 2,
                "title": "Attention",
                "abstract": "",
                "citations": [1],
                "full_paper": "Body",
            },
            {"corpusid": 3, "title": "", "abstract": "", "citations": [], "full_paper": ""},
        ]
        self.queries = [
            {
                "query_set": "inline_acl",
                "query": "memory sketches",
                "specificity": 0,
                "quality": 2,
                "corpusids": [1],
            },
            {
                "query_set": "manual_iclr",
                "query": "other papers",
                "specificity": 1,
                "quality": 1,
                "corpusids": [3],
            },
        ]
        self.s2orc = [self._s2orc(pid) for pid in (1, 2, 3)]
        self._snapshot()

    @staticmethod
    def _s2orc(pid):
        return {
            "corpusid": pid,
            "externalids": {"doi": f"10.1234/paper{pid}", "arxiv": f"2401.{pid:05d}"},
            "year": 2024.0,
            "content": {
                "text": "Methods\n\nCafé 算法 handles sketches.",
                "annotations": {
                    "sectionheader": '[{"start":0,"end":7}]',
                    "paragraph": '[{"start":9,"end":33}]',
                },
                "source": {"oainfo": {"license": "CCBY" if pid == 1 else "", "status": "GOLD"}},
            },
        }

    def _snapshot(self):
        datasets = {"query": self.queries, "corpus_clean": self.clean, "corpus_s2orc": self.s2orc}
        tree = {"format_version": 1, "files": {}}
        for config, rows in datasets.items():
            folder = self.raw / config
            folder.mkdir(exist_ok=True)
            # All columns keep the same schema across shards, including empty lists.
            table = pa.Table.from_pylist(rows)
            for index, piece in enumerate((table.slice(0, 1), table.slice(1))):
                path = folder / f"full-{index:05d}-of-00002.parquet"
                pq.write_table(piece, path)
                relative = path.relative_to(self.raw).as_posix()
                tree["files"][relative] = {
                    "size": path.stat().st_size,
                    "lfs_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                download = self.raw / ".cache/huggingface/download" / (relative + ".metadata")
                download.parent.mkdir(parents=True, exist_ok=True)
                download.write_text(REVISION + "\nunused-etag\n1234.0\n", encoding="utf-8")
        cache = self.raw / ".cache/huggingface/trees"
        cache.mkdir(parents=True, exist_ok=True)
        (cache / f"{REVISION}.json").write_text(json.dumps(tree), encoding="utf-8")
        (self.raw / "README.md").write_text(
            "---\nconfigs: []\n---\nSynthetic test only.\n", encoding="utf-8"
        )

    def _prepare(self, **kwargs):
        return preparation.prepare_litsearch(
            self.raw, revision=REVISION, output_root=self.output, **kwargs
        )

    def test_complete_pool_keeps_empty_title_gold_and_isolates_labels(self):
        report = self._prepare()
        folder = Path(report["directory"])
        self.assertTrue(report["input_integrity_ok"])
        self.assertFalse(report["ready_for_bench"])
        queries, judgments = load_inputs(folder / "queries.jsonl", folder / "judgments.jsonl")
        self.assertEqual([query.query_type for query in queries], ["inline", "author"])
        self.assertEqual(judgments["litsearch-0001"].relevant_ids, {"s2:3"})
        self.assertEqual(report["queries"]["relevant_ids_with_blank_titles"], [3])
        self.assertEqual(report["queries"]["split"], "unassigned_full_pool")
        rows = _read_lines(folder / "corpus_records.jsonl")
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[2]["title"], "")
        self.assertTrue(all(row["cited_by_count"] is None for row in rows))
        self.assertEqual(rows[0]["references"], ["s2:2", "s2:99"])
        self.assertEqual(report["corpus"]["external_reference_ids"], 1)
        for row in rows:
            self.assertTrue(
                {"corpusids", "relevant_ids", "quality", "query_set", "query"}.isdisjoint(row)
            )
        self.assertEqual(
            _read_lines(folder / "metadata_requests.jsonl")[2]["needed_fields"],
            ["cited_by_count", "title"],
        )
        self.assertFalse((folder / "manifest.json").exists())

    def test_hashing_is_one_file_per_config_and_checks_declared_values(self):
        real_sha = preparation._sha256
        with patch.object(preparation, "_sha256", wraps=real_sha) as digest:
            report = self._prepare(body_sample_size=0)
        self.assertEqual(digest.call_count, 3)
        self.assertEqual(report["verification"]["parquet_file_count"], 6)
        self.assertEqual(
            sum(item["hash_status"] == "not_sampled" for item in report["inventory"]), 3
        )
        self.assertEqual(
            sum(
                item["hash_status"] == "matched_cached_declaration" for item in report["inventory"]
            ),
            3,
        )
        self.assertTrue(all(item["declared_sha256"] for item in report["inventory"]))

    def test_can_skip_local_rehash_and_still_inventory_ids(self):
        with patch.object(
            preparation, "_sha256", side_effect=AssertionError("Unexpected full-file hash")
        ):
            report = self._prepare(hash_files_per_config=0)
        self.assertEqual(report["verification"]["files_hashed"], 0)
        self.assertEqual(report["corpus"]["unique_ids"], 3)

    def test_hash_mismatch_is_explicit_and_cli_returns_failure(self):
        with patch.object(preparation, "_sha256", return_value="0" * 64):
            report = self._prepare()
            with patch("builtins.print"):
                result = preparation.main(
                    [
                        "--raw-dir",
                        str(self.raw),
                        "--revision",
                        REVISION,
                        "--output-root",
                        str(self.output),
                    ]
                )
        self.assertFalse(report["input_integrity_ok"])
        self.assertEqual(result, 1)
        self.assertTrue(any("SHA256 differs" in error for error in report["integrity_errors"]))

    def test_duplicate_corpus_ids_are_reported_without_claiming_readiness(self):
        self.clean[2]["corpusid"] = 2
        self._snapshot()
        report = self._prepare()
        self.assertFalse(report["input_integrity_ok"])
        self.assertTrue(any("Duplicate clean" in error for error in report["integrity_errors"]))
        self.assertEqual(report["corpus"]["rows"], 3)

    def test_missing_relevant_id_stays_in_labels_and_fails_integrity(self):
        self.queries[1]["corpusids"] = [888]
        self._snapshot()
        report = self._prepare()
        self.assertFalse(report["input_integrity_ok"])
        self.assertEqual(report["queries"]["missing_relevant_ids"], [888])
        labels = _read_lines(Path(report["directory"]) / "judgments.jsonl")
        self.assertEqual(labels[1]["relevant_ids"], ["s2:888"])

    def test_clean_s2orc_id_mismatch_is_not_silently_dropped(self):
        self.s2orc[-1]["corpusid"] = 999
        self._snapshot()
        report = self._prepare()
        self.assertEqual(report["corpus"]["s2orc_ids_missing"], 1)
        self.assertEqual(report["corpus"]["s2orc_ids_extra"], 1)
        self.assertFalse(report["input_integrity_ok"])

    def test_download_revision_mismatch_is_reported(self):
        metadata = next((self.raw / ".cache/huggingface/download").rglob("*.metadata"))
        metadata.write_text("b" * 40 + "\nunused\n1234\n", encoding="utf-8")
        report = self._prepare()
        self.assertFalse(report["input_integrity_ok"])
        self.assertTrue(any("revision differs" in error for error in report["integrity_errors"]))

    def test_missing_shard_detected_using_cached_file_list(self):
        (self.raw / "corpus_clean/full-00001-of-00002.parquet").unlink()
        report = self._prepare()
        self.assertFalse(report["input_integrity_ok"])
        self.assertTrue(any("shard list differs" in error for error in report["integrity_errors"]))

    def test_body_sample_uses_existing_normalizer_and_unicode_offsets(self):
        report = self._prepare()
        self.assertGreater(len(report["body_samples"]), 0)
        self.assertTrue(
            all(item["error"] is None and item["offsets_valid"] for item in report["body_samples"])
        )
        self.assertGreater(report["body_samples"][0]["passages"], 0)

    def test_malformed_body_sample_is_distinct_from_missing_text(self):
        for row in self.s2orc:
            row["content"]["annotations"]["paragraph"] = '[{"start":0,"end":9999}]'
        self._snapshot()
        report = self._prepare()
        self.assertIn("sampled_body_normalization_failed", report["readiness_blockers"])
        self.assertTrue(all(item["error"] for item in report["body_samples"]))

    def test_document_licenses_are_not_used_as_dataset_license(self):
        report = self._prepare()
        self.assertIsNone(report["dataset_license_in_card"])
        self.assertEqual(report["s2orc"]["document_license_values"]["CCBY"], 1)
        self.assertIn("dataset_license_not_declared_in_card", report["readiness_blockers"])

    def test_repeat_preparation_retains_previous_attempt(self):
        first = self._prepare(hash_files_per_config=0)
        first_bytes = (Path(first["directory"]) / "report.json").read_bytes()
        second = self._prepare(hash_files_per_config=0)
        self.assertNotEqual(first["directory"], second["directory"])
        self.assertEqual((Path(first["directory"]) / "report.json").read_bytes(), first_bytes)

    def test_rejects_floating_revision_and_output_inside_raw_inputs(self):
        with self.assertRaises(preparation.PreparationError):
            preparation.prepare_litsearch(self.raw, revision="main", output_root=self.output)
        with self.assertRaises(preparation.PreparationError):
            preparation.prepare_litsearch(
                self.raw, revision=REVISION, output_root=self.raw / "staging"
            )


if __name__ == "__main__":
    unittest.main()
