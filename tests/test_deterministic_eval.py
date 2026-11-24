"""Offline runner/CLI checks on synthetic local files, not benchmark experiments."""

from __future__ import annotations

import importlib.util
import io
import json
import socket
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from eval.deterministic_metrics import EvaluationError
from eval.deterministic_support import FrozenObservations, load_inputs
from eval.run_deterministic import DeterministicOptions, main, run_deterministic
from src.backends.bench_backend import BenchBackend
from src.backends.bench_data import file_sha256
from src.config import load_evaluation, load_settings
from src.contracts import PaperNode
from test_bench_backend import PAPERS, bundle, write_jsonl


HAS_B = all(
    importlib.util.find_spec(name) is not None
    for name in (
        "src.algorithms.search_cluster",
        "src.algorithms.section_locator",
    )
)
SOURCE = {
    "kind": "synthetic",
    "reference": "EVAL_ONLY_SENTINEL",
    "revision": "fixture-v1",
    "binarization": "explicit_positive_ID_set_and_binary_aspect_membership",
}


class TestDeterministicRunner(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "data"
        bundle(self.data)
        self.queries, self.judgments = (
            self.root / "queries.jsonl",
            self.root / "judgments.jsonl",
        )
        self.query_rows = [
            {"query_id": "q1", "query": "streaming", "query_type": "synthetic"}
        ]
        self.label_rows = [
            {"query_id": "q1", "relevant_ids": ["s2:3"], "label_source": SOURCE}
        ]
        self.write_inputs()
        self.options = DeterministicOptions(
            ks=(1, 2, 4), retrieval_limit=2, seed_count=1, candidate_limit=4
        )
        self.settings = load_settings(
            environ={},
            overrides={"backend.mode": "bench", "backend.data_dir": str(self.data)},
        )
        self.evaluation = load_evaluation(environ={})
        network = patch.object(
            socket.socket,
            "connect",
            side_effect=AssertionError("No network in deterministic tests"),
        )
        network.start()
        self.addCleanup(network.stop)

    def write_inputs(self):
        write_jsonl(self.queries, self.query_rows)
        write_jsonl(self.judgments, self.label_rows)

    def run_case(self, **kwargs):
        return run_deterministic(
            self.queries,
            self.judgments,
            settings=kwargs.pop("settings", self.settings),
            evaluation=self.evaluation,
            output_dir=self.root / "outputs",
            options=kwargs.pop("options", self.options),
            **kwargs,
        )

    def rows(self, summary):
        return json.loads(
            (Path(summary["artifact_directory"]) / "attempts.json").read_text(
                encoding="utf-8"
            )
        )

    def test_all_five_variants_use_fixed_seeds_and_graph_and_export_provenance(self):
        summary = self.run_case()
        self.assertTrue(summary["all_complete"])
        self.assertEqual(summary["num_attempts"], 5)
        rows = self.rows(summary)
        self.assertEqual(rows[0]["ranking"], ["s2:1", "s2:3"])
        self.assertEqual(rows[0]["metrics"]["reciprocal_rank"], 0.5)
        self.assertEqual(rows[0]["metrics"]["recall@1"], 0)
        self.assertEqual(len({r["details"]["topology_sha256"] for r in rows[2:]}), 1)
        self.assertFalse(rows[2]["details"]["options"]["degree_penalty"])
        self.assertTrue(rows[3]["details"]["options"]["degree_penalty"])
        self.assertEqual(rows[3]["details"]["options"]["aggregation"], "sum")
        self.assertEqual(
            rows[4]["details"]["options"]["aggregation"], "sqrt_sum_squared"
        )
        directory = Path(summary["artifact_directory"])
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        self.assertIsNone(manifest["model_usage"])
        self.assertEqual(manifest["query_encoding_policy"], "precomputed_only")
        for relative, expected in json.loads(
            (directory / "checksums.json").read_text(encoding="utf-8")
        ).items():
            self.assertEqual(file_sha256(directory / relative), expected)

    def test_gold_changes_affect_metrics_not_predictions_or_tool_observations(self):
        first = self.run_case()
        first_rows = self.rows(first)
        self.label_rows[0]["relevant_ids"] = ["s2:1"]
        self.write_inputs()
        second = self.run_case()
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(
            [r["ranking"] for r in first_rows],
            [r["ranking"] for r in self.rows(second)],
        )
        self.assertEqual(self.rows(second)[0]["metrics"]["reciprocal_rank"], 1)
        for directory in (
            Path(first["artifact_directory"]),
            Path(second["artifact_directory"]),
        ):
            for file in directory.rglob("observations.json"):
                text = file.read_text(encoding="utf-8")
                self.assertNotIn("EVAL_ONLY_SENTINEL", text)
                self.assertNotIn("relevant_ids", text)

    def test_failed_query_is_retained_while_later_queries_continue(self):
        self.query_rows = [
            {"query_id": "bad", "query": "not precomputed"},
            *self.query_rows,
        ]
        self.label_rows = [
            {"query_id": "bad", "relevant_ids": ["s2:1"], "label_source": SOURCE},
            *self.label_rows,
        ]
        self.write_inputs()
        summary = self.run_case()
        self.assertEqual((summary["failed_count"], summary["complete_count"]), (5, 5))
        self.assertFalse(summary["all_complete"])
        self.assertEqual(
            summary["variants"]["no_expansion"]["metrics"]["reciprocal_rank"][
                "total_attempt_count"
            ],
            2,
        )

    def test_missing_gold_does_not_shrink_the_denominator(self):
        self.label_rows[0]["relevant_ids"] = ["s2:missing"]
        self.write_inputs()
        summary = self.run_case()
        self.assertEqual(summary["failed_count"], 5)
        self.assertTrue(all(not r["metrics"] for r in self.rows(summary)))
        self.assertIn("denominator", summary["failure_cases"][0]["error"])

    def test_genuine_zero_positive_query_is_complete_with_null_recall_and_rr(self):
        self.label_rows[0]["relevant_ids"] = []
        self.write_inputs()
        summary = self.run_case()
        self.assertTrue(summary["all_complete"])
        self.assertIsNone(self.rows(summary)[0]["metrics"]["reciprocal_rank"])
        self.assertEqual(
            summary["variants"]["no_expansion"]["metrics"]["reciprocal_rank"][
                "defined_complete_count"
            ],
            0,
        )

    def test_runtime_factory_failure_has_every_expected_attempt(self):
        with patch(
            "eval.run_deterministic.BenchBackend",
            side_effect=RuntimeError("unavailable package"),
        ):
            summary = self.run_case()
        self.assertEqual(summary["failed_count"], 5)
        self.assertTrue(
            all("unavailable package" in r["error"] for r in self.rows(summary))
        )

    def test_cli_applies_explicit_settings_and_returns_nonzero_for_incomplete_runs(
        self,
    ):
        argv = [
            "--dataset",
            "litsearch",
            "--data-dir",
            str(self.data),
            "--queries",
            str(self.queries),
            "--judgments",
            str(self.judgments),
            "--output-dir",
            str(self.root / "cli"),
            "--ks",
            "1",
            "2",
            "--seed-count",
            "1",
            "--candidate-limit",
            "4",
        ]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(
                    argv,
                    environ={
                        "CITELODE_BACKEND": "live",
                        "OPENALEX_API_KEY": "NEVER_EXPORT_SECRET",
                    },
                ),
                0,
            )
        for path in (self.root / "cli").rglob("*.json"):
            self.assertNotIn("NEVER_EXPORT_SECRET", path.read_text(encoding="utf-8"))
        self.label_rows = []
        self.write_inputs()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(argv, environ={}), 1)

    def test_live_and_invalid_budget_are_rejected_before_a_backend_is_run(self):
        live = load_settings(environ={}, overrides={"backend.mode": "live"})
        with self.assertRaises(EvaluationError):
            self.run_case(settings=live)
        for changes in (
            {"ks": (0,)},
            {"seed_count": 9},
            {"candidate_limit": 1},
            {"alpha": float("nan")},
        ):
            with self.subTest(changes=changes), self.assertRaises(EvaluationError):
                replace(self.options, **changes)

    def test_query_files_cannot_contain_answers_or_duplicate_question_ids(self):
        self.query_rows[0]["relevant_ids"] = ["s2:3"]
        self.write_inputs()
        with self.assertRaises(EvaluationError):
            load_inputs(self.queries, self.judgments)
        self.query_rows = [self.query_rows[0]] * 2
        del self.query_rows[0]["relevant_ids"]
        self.write_inputs()
        with self.assertRaisesRegex(EvaluationError, "Duplicate"):
            load_inputs(self.queries, self.judgments)

    def test_frozen_observations_replay_copies_and_reject_new_requests(self):
        calls = []

        def batch(ids):
            calls.append(ids)
            return {ids[0]: PaperNode(ids[0], "Title")}

        observed = FrozenObservations(SimpleNamespace(get_papers_batch=batch))
        observed.get_papers_batch(["s2:1"])["s2:1"].title = "mutated"
        observed.frozen = True
        self.assertEqual(observed.get_papers_batch(["s2:1"])["s2:1"].title, "Title")
        with self.assertRaises(EvaluationError):
            observed.get_papers_batch(["s2:2"])
        self.assertEqual(len(calls), 1)

    def test_observation_errors_are_not_retried_for_another_variant(self):
        calls = []

        def fail(ids):
            calls.append(ids)
            raise RuntimeError("missing local metadata")

        observed = FrozenObservations(SimpleNamespace(get_papers_batch=fail))
        for _ in range(2):
            with self.assertRaisesRegex(EvaluationError, "missing local metadata"):
                observed.get_papers_batch(["s2:1"])
        self.assertEqual(len(calls), 1)
        self.assertTrue(observed.events[-1]["replayed"])

    def test_evaluation_config_selects_variants_without_inventing_extra_arms(self):
        evaluation = replace(
            self.evaluation,
            deterministic={
                **self.evaluation.deterministic,
                "expansion_variants": ["no_expansion"],
            },
        )
        summary = run_deterministic(
            self.queries,
            self.judgments,
            settings=self.settings,
            evaluation=evaluation,
            output_dir=self.root / "selected",
            options=self.options,
        )
        self.assertEqual(list(summary["variants"]), ["no_expansion"])
        self.assertEqual(summary["num_attempts"], 1)

    def test_backend_close_error_is_a_failed_attempt_not_a_success(self):
        def factory(**kwargs):
            backend = BenchBackend(**kwargs)
            original_close = backend.close

            def fail_close():
                original_close()
                raise RuntimeError("close failed")

            backend.close = fail_close
            return backend

        summary = self.run_case(backend_factory=factory)
        self.assertEqual(summary["failed_count"], 5)
        self.assertTrue(all("backend_close" in r["error"] for r in self.rows(summary)))

    def prepare_doris(self):
        papers = deepcopy(PAPERS)
        papers[2]["title"] = "A distinct streaming method"
        bundle(self.data, dataset="doris", papers=papers)
        self.query_rows = [
            {"query_id": "0", "query": "streaming", "query_type": "synthetic"}
        ]
        self.label_rows = [
            {
                "query_id": "0",
                "relevant_ids": ["s2:3"],
                "judged_ids": ["s2:1", "s2:3"],
                "doc_aspects": {"s2:1": [], "s2:3": ["A"]},
                "required_aspects": ["A"],
                "label_source": SOURCE,
            }
        ]
        self.write_inputs()
        return load_settings(
            environ={},
            overrides={"backend.mode": "doris", "backend.data_dir": str(self.data)},
        )

    def test_doris_context_is_bound_and_never_uses_out_of_pool_negatives(self):
        settings = self.prepare_doris()
        summary = self.run_case(settings=settings)
        self.assertTrue(summary["all_complete"])
        self.assertTrue(
            all(set(r["ranking"]) <= {"s2:1", "s2:3"} for r in self.rows(summary))
        )
        self.assertTrue(
            all(r["metric_scope"] == "official_pool_only" for r in self.rows(summary))
        )
        self.label_rows[0]["judged_ids"] = ["s2:3"]
        self.write_inputs()
        self.assertEqual(self.run_case(settings=settings)["failed_count"], 5)

    def test_missing_b_module_is_a_recorded_failure_without_fallback(self):
        self.query_rows[0]["query_type"] = "inline"
        self.write_inputs()
        with patch(
            "eval.run_deterministic.importlib.import_module",
            side_effect=ModuleNotFoundError("deliberately absent"),
        ):
            summary = self.run_case(options=replace(self.options, suites=("section",)))
        self.assertEqual(summary["failed_count"], 2)
        self.assertIn("Track B", summary["failure_cases"][0]["error"])

    @unittest.skipUnless(HAS_B, "Track B algorithms are not in this checkout")
    def test_real_b_section_variants_share_candidates_and_passage_observations(self):
        self.query_rows[0]["query_type"] = "inline"
        self.write_inputs()
        summary = self.run_case(options=replace(self.options, suites=("section",)))
        self.assertTrue(summary["all_complete"])
        rows = self.rows(summary)
        self.assertEqual(
            rows[0]["details"]["candidate_ids"], rows[1]["details"]["candidate_ids"]
        )
        self.assertFalse(rows[0]["details"]["output"]["enable_section_weights"])
        self.assertTrue(rows[1]["details"]["output"]["enable_section_weights"])
        observation_path = (
            Path(summary["artifact_directory"])
            / rows[0]["artifact_path"]
            / "observations.json"
        )
        observations = json.loads(observation_path.read_text(encoding="utf-8"))
        passages = [
            row for row in observations if row["method"] == "get_paper_passages"
        ]
        self.assertEqual(
            sum(not row["replayed"] for row in passages),
            len(rows[0]["details"]["candidate_ids"]),
        )
        self.assertTrue(any(row["replayed"] for row in passages))

    @unittest.skipUnless(HAS_B, "Track B algorithms are not in this checkout")
    def test_real_b_unavailable_text_is_partial_and_not_averaged_as_complete(self):
        papers = deepcopy(PAPERS)
        papers[3]["abstract"] = ""
        bundle(self.data, papers=papers)
        self.query_rows[0]["query_type"] = "inline"
        self.write_inputs()
        summary = self.run_case(
            options=replace(self.options, suites=("section",), retrieval_limit=4)
        )
        self.assertEqual(summary["partial_count"], 2)
        self.assertFalse(summary["all_complete"])
        for row in self.rows(summary):
            self.assertIsNone(row["details"]["scores"]["s2:4"])
            self.assertEqual(row["ranking"][-1], "s2:4")
        self.assertEqual(
            summary["variants"]["section_on"]["metrics"]["reciprocal_rank"][
                "defined_complete_count"
            ],
            0,
        )

    @unittest.skipUnless(HAS_B, "Track B algorithms are not in this checkout")
    def test_real_b_diversity_outputs_are_structured_and_judged_in_same_pool(self):
        summary = self.run_case(
            settings=self.prepare_doris(),
            options=replace(self.options, suites=("diversity",)),
        )
        self.assertTrue(summary["all_complete"], summary["failure_cases"])
        self.assertEqual(summary["num_attempts"], 2)
        for row in self.rows(summary):
            self.assertIn("alpha_ndcg_greedy@2", row["metrics"])
            self.assertEqual(set(row["ranking"]), {"s2:1", "s2:3"})


if __name__ == "__main__":
    unittest.main()
