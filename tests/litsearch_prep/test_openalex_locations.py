"""Offline regressions for exact source bridges, shared counts and provenance."""

from __future__ import annotations

import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from eval.litsearch_prep import openalex_locations as loc
from eval.litsearch_prep import openalex_metadata as oa
from eval.litsearch_prep.enrich_litsearch import merge_metadata
from eval.litsearch_prep.enrich_openalex import prepare_openalex
from eval.litsearch_prep.s2ag_metadata import MetadataError, MetadataResponse


def response(records, count=None):
    return MetadataResponse(
        200,
        json.dumps(
            {
                "meta": {"count": len(records) if count is None else count},
                "results": records,
            }
        ).encode(),
    )


def work(number, doi=None, count=7, **extra):
    return {
        "id": f"https://openalex.org/W{number}",
        "doi": f"https://doi.org/{doi}" if doi else None,
        "ids": {},
        "display_name": "Source title",
        "cited_by_count": count,
        "locations": [],
        **extra,
    }


def location(kind, value, number):
    namespace, native = loc.native_identifier(kind, value)
    return {
        "id": namespace + ":" + native,
        "native_id": native,
        "native_id_namespace": namespace,
        "work_id": f"https://openalex.org/W{number}",
        "title": "Native source title",
    }


class OpenAlexLocationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        no_network = patch.object(
            socket.socket, "connect", side_effect=AssertionError("No network")
        )
        no_network.start()
        self.addCleanup(no_network.stop)
        self.prep, self.raw = self.root / "prep", self.root / "raw"
        self.prep.mkdir()
        self.raw.mkdir()
        self.base, self.cache = self.root / "works.sqlite3", self.root / "locations.sqlite3"
        self.rows = [
            {
                "paper_id": "s2:1",
                "title": "Original1",
                "abstract": "Abstract1",
                "year": 2020,
                "references": ["s2:3"],
                "cited_by_count": None,
                "externalids": {"doi": "10.1000/a", "mag": "11"},
            },
            {
                "paper_id": "s2:2",
                "title": "",
                "abstract": "Abstract2",
                "year": 2021,
                "references": [],
                "cited_by_count": None,
                "externalids": {"arxiv": "2401.00002"},
            },
            {
                "paper_id": "s2:3",
                "title": "Original3",
                "abstract": "Abstract3",
                "year": 2022,
                "references": [],
                "cited_by_count": None,
                "externalids": {"doi": "10.1000/c"},
            },
        ]
        (self.prep / "report.json").write_text(
            json.dumps(
                {
                    "dataset": "litsearch",
                    "revision": "a" * 40,
                    "raw_dir": str(self.raw),
                    "input_integrity_ok": True,
                    "corpus": {"rows": 3},
                    "dataset_license_in_card": "synthetic-only",
                }
            ),
            encoding="utf-8",
        )
        (self.prep / "corpus_records.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8"
        )
        (self.prep / "metadata_requests.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "paper_id": r["paper_id"],
                        "corpusid": int(r["paper_id"][3:]),
                        "externalids": r["externalids"],
                        "needed_fields": ["cited_by_count"],
                    }
                )
                + "\n"
                for r in self.rows
            ),
            encoding="utf-8",
        )
        (self.prep / "judgments.jsonl").write_text(
            "NOT JSON: labels must not be read", encoding="utf-8"
        )
        _, _, self.plans, self.scope, _ = oa.lookup_plan(self.prep)
        with oa.OpenAlexStore(self.base, scope=self.scope) as store:
            store.record(
                "doi", ["10.1000/a"], response([work(1, "10.1000/a", ids={"mag": "22"})]), 1
            )
            store.record("doi", ["10.1000/c"], response([work(3, "10.1000/c")]), 1)
        self.base_before = self.base.read_bytes()

    def transport(self, kind, values, headers, timeout):
        if kind == "mag":
            return response([location("mag", "11", 1)])
        if kind == "arxiv":
            return response([location("arxiv", "2401.00002", 2)])
        self.assertEqual((kind, values), ("work", ["https://openalex.org/W2"]))
        return response([work(2, count=0)])

    def run_fetch(self, **extra):
        return loc.prepare_locations(
            self.prep,
            self.base,
            self.cache,
            operation="fetch",
            output_root=self.root / "runs",
            transport=extra.pop("transport", self.transport),
            max_requests=extra.pop("max_requests", 3),
            clock=lambda: 100,
            sleeper=lambda _: None,
            **extra,
        )

    def sources(self):
        with oa.OpenAlexStore(self.base, scope=self.scope, readonly=True) as store:
            base = store.results()
        return base, loc.read_location_results(
            self.cache, self.scope, self.plans, base, base_cache_path=self.base
        )

    def test_exact_native_ids_include_old_arxiv_and_preserve_missing(self):
        values = ["1706.03762", "cond-mat/0404022", "2401.00001"]
        parsed = loc.parse_locations(
            "arxiv",
            values,
            response([location("arxiv", values[1], 2), location("arxiv", values[0], 1)]),
        )
        self.assertEqual(parsed[values[0]]["work_id"], "https://openalex.org/W1")
        self.assertEqual(parsed[values[2]], {"status": "not_found"})
        self.assertNotIn("citation_count", parsed[values[0]])

    def test_wrong_namespace_case_native_id_and_work_rejected(self):
        correct = location("arxiv", "2401.00002", 1)
        for changes in (
            {"native_id_namespace": "mag"},
            {"id": "pmh:wrong"},
            {"native_id": "oai:arxiv.org:2401.00002"},
            {"work_id": "https://evil.org/W1"},
            {"work_id": "https://openalex.org/W0"},
        ):
            with self.subTest(changes=changes), self.assertRaises(MetadataError):
                loc.parse_locations("arxiv", ["2401.00002"], response([{**correct, **changes}]))

    def test_duplicate_truncated_and_invalid_meta_never_become_not_found(self):
        row = location("mag", "11", 1)
        duplicate = loc.parse_locations("mag", ["11"], response([row, row]))
        self.assertEqual(duplicate["11"]["status"], "ambiguous")
        with self.assertRaises(oa.TruncatedBatchError):
            loc.parse_locations("mag", ["11"], response([row], count=2))
        with loc.LocationStore(self.cache, scope=loc.location_scope(self.scope)) as store:
            error = store.record("mag", ["11"], response([row], count=2), 1)
            self.assertEqual(error, "truncated_batch_response")
            self.assertFalse(store.results())
            error = store.record(
                "mag", ["11"], MetadataResponse(200, b'{"results":[],"meta":null}'), 2
            )
            self.assertEqual(error, "invalid_batch_response")
            self.assertFalse(store.results())

    def test_url_uses_exact_oai_namespace_and_no_key_in_query(self):
        with patch.object(loc, "get_response", return_value=MetadataResponse(200, b"{}")) as get:
            loc.get_location_records(
                "arxiv", ["1706.03762", "cond-mat/0404022"], {"Authorization": "test"}, 4
            )
        url, headers, timeout = get.call_args.args
        query = parse_qs(urlparse(url).query)
        self.assertIn("oai:arXiv.org:cond-mat/0404022", query["filter"][0])
        self.assertEqual(query["per_page"], ["100"])
        self.assertNotIn("api_key", query)
        self.assertEqual((headers, timeout), ({"Authorization": "test"}, 4))
        for values in (["bad|injected"], ["bad,injected"], ["11"] * 101):
            with self.assertRaises(MetadataError):
                loc.get_location_records("mag", values, {}, 1)

    def test_phased_fetch_reuses_original_count_and_adds_true_zero(self):
        report = self.run_fetch()
        self.assertEqual(report["requests_sent"], 3)
        self.assertEqual([p["requests_sent"] for p in report["phases"]], [2, 1])
        self.assertEqual(report["observation_statuses"], {"found": 3})
        self.assertEqual(self.base.read_bytes(), self.base_before)
        base, locations = self.sources()
        mapped = oa.observations(self.plans, base, locations)
        self.assertEqual(mapped[1]["mags"], ["11", "22"])
        self.assertEqual(mapped[1]["location_evidence"][0]["location_id"], "mag:11")
        self.assertEqual(mapped[2]["citation_count"], 0)
        self.assertTrue(mapped[2]["location_match"])
        self.assertEqual(mapped[2]["work_response_cache"], str(self.cache))

    def test_budget_is_shared_and_resumed_work_counts_are_not_refetched(self):
        first = self.run_fetch(max_requests=2)
        self.assertEqual(first["requests_sent"], 2)
        self.assertEqual(first["observation_statuses"], {"found": 2, "not_requested": 1})
        second = self.run_fetch(max_requests=1)
        self.assertEqual(second["requests_sent"], 1)
        self.assertEqual(second["observation_statuses"], {"found": 3})
        third = self.run_fetch(
            max_requests=1, transport=lambda *a: self.fail("No repeated request")
        )
        self.assertEqual(third["requests_sent"], 0)

    def test_location_not_found_is_not_a_negative_work_lookup(self):
        self.run_fetch(transport=lambda *a: response([]), max_requests=2)
        base, locations = self.sources()
        mapped = oa.observations(self.plans, base, locations)
        self.assertEqual(mapped[2]["status"], "not_requested")
        self.assertEqual(mapped[1]["status"], "identifier_conflict_requires_review")

    def test_different_work_keeps_conflict_even_when_work_omits_identifier(self):
        self.run_fetch()
        base, locations = self.sources()
        base[("doi", "10.1000/a")]["mags"] = []
        locations[("mag", "11")]["work_id"] = "https://openalex.org/W999"
        mapped = oa.observations(self.plans, base, locations)
        self.assertEqual(mapped[1]["status"], "identifier_conflict_requires_review")
        self.assertEqual(
            mapped[1]["identity_conflicts"][0]["reason"], "exact_location_points_to_different_work"
        )

    def test_doi_disagreement_is_not_hidden_by_mag_confirmation(self):
        self.run_fetch()
        base, locations = self.sources()
        base[("doi", "10.1000/a")]["dois"] = ["10.1000/wrong"]
        mapped = oa.observations(self.plans, base, locations)
        self.assertEqual(mapped[1]["status"], "identifier_conflict_requires_review")
        self.assertEqual([r["kind"] for r in mapped[1]["identity_conflicts"]], ["doi"])

    def test_unqueried_doi_is_not_bypassed_and_multi_to_one_is_recomputed(self):
        self.run_fetch()
        base, locations = self.sources()
        del base[("doi", "10.1000/a")]
        self.assertEqual(oa.observations(self.plans, base, locations)[1]["status"], "not_requested")
        base, locations = self.sources()
        locations[("arxiv", "2401.00002")]["work_id"] = "https://openalex.org/W3"
        locations[("arxiv", "2401.00002")]["work_record"] = base[("doi", "10.1000/c")]
        mapped = oa.observations(self.plans, base, locations)
        self.assertEqual(mapped[2]["status"], "shared_work_requires_review")
        self.assertEqual(mapped[3]["status"], "shared_work_requires_review")
        self.assertEqual(len(mapped[2]["shared_work_evidence"]), 2)

    def test_429_stops_both_phases_and_retains_cooldown(self):
        report = self.run_fetch(
            transport=lambda *a: MetadataResponse(429, b"{}", "60"), max_requests=10
        )
        self.assertEqual(report["requests_sent"], 1)
        self.assertEqual(len(report["phases"]), 1)
        self.assertEqual(report["phases"][0]["status"], "http_429")
        again = self.run_fetch(transport=lambda *a: self.fail("Cooldown ignored"))
        self.assertEqual(again["requests_sent"], 0)

    def test_scopes_and_foreign_identifiers_are_rejected(self):
        self.run_fetch()
        with self.assertRaises(MetadataError):
            loc.LocationStore(self.cache, scope={"wrong": True}, readonly=True)
        with loc.LocationStore(self.cache, scope=loc.location_scope(self.scope)) as store:
            store.record("mag", ["999"], response([location("mag", "999", 999)]), 10)
        with self.assertRaisesRegex(MetadataError, "outside"):
            self.sources()

    def test_real_merge_and_audit_keep_identity_and_separate_sources(self):
        self.run_fetch()
        merged = merge_metadata(
            self.prep,
            self.base,
            provider="openalex",
            locations_cache_path=self.cache,
            output_root=self.root / "merged",
        )
        self.assertTrue(merged["metadata_complete"])
        self.assertEqual(merged["counts"]["citation_counts_filled"], 3)
        directory = Path(merged["directory"])
        rows = [
            json.loads(line)
            for line in (directory / merged["papers_file"]).read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([r["paper_id"] for r in rows], [r["paper_id"] for r in self.rows])
        self.assertEqual(rows[0]["references"], ["s2:3"])
        self.assertEqual(rows[0]["title"], "Original1")
        self.assertEqual(rows[1]["cited_by_count"], 0)
        provenance = [
            json.loads(line)
            for line in (directory / "metadata_provenance.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(
            provenance[1]["openalex_crosswalk"]["work_response_cache"], str(self.cache)
        )
        self.assertEqual(
            provenance[0]["openalex_crosswalk"]["location_evidence"][0]["location_response_cache"],
            str(self.cache),
        )
        audit = prepare_openalex(
            self.prep,
            operation="audit",
            cache_path=self.base,
            locations_cache_path=self.cache,
            output_root=self.root / "audit",
        )
        self.assertEqual(audit["observation_statuses"], {"found": 3})
        self.assertEqual(audit["network_requests"], 0)
        self.assertEqual(self.base.read_bytes(), self.base_before)

    def test_source_and_provider_guards(self):
        with self.assertRaises(MetadataError):
            loc.prepare_locations(self.prep, self.base, self.base)
        with self.assertRaises(MetadataError):
            loc.prepare_locations(self.prep, self.base, self.prep / "cache.sqlite3")
        with self.assertRaises(MetadataError):
            self.run_fetch(max_requests=0)
        with self.assertRaises(MetadataError):
            merge_metadata(
                self.prep,
                self.base,
                provider="s2ag",
                locations_cache_path=self.cache,
                output_root=self.root / "rejected",
            )

    def test_work_stage_runs_without_repeating_native_queries(self):
        self.run_fetch(max_requests=2, stages=("native",))
        calls = []

        def only_work(kind, values, headers, timeout):
            calls.append(kind)
            return self.transport(kind, values, headers, timeout)

        report = self.run_fetch(max_requests=1, stages=("work",), transport=only_work)
        self.assertEqual(calls, ["work"])
        self.assertEqual(report["observation_statuses"], {"found": 3})
        self.assertNotIn("all_counts_resolved", report["phases"][0])
        self.assertEqual(report["phases"][0]["total_targets"], 1)

    def test_primary_service_cooldown_is_respected_in_new_cache(self):
        with oa.OpenAlexStore(self.base, scope=self.scope) as store:
            store.control("retry_not_before", 160)
        report = self.run_fetch(transport=lambda *a: self.fail("Service cooldown ignored"))
        self.assertEqual(report["requests_sent"], 0)
        self.assertEqual(report["phases"][0]["status"], "cooldown_active")

    def test_work_lookup_verifies_id_and_uses_registered_filter(self):
        with patch.object(oa, "get_response", return_value=response([work(2)])) as get:
            oa.get_records("work", ["https://openalex.org/W2"], {}, 4)
        query = parse_qs(urlparse(get.call_args.args[0]).query)
        self.assertEqual(query["filter"], ["ids.openalex:https://openalex.org/W2"])
        with self.assertRaises(MetadataError):
            oa.parse_response("work", ["https://openalex.org/W2"], response([work(3)]))


if __name__ == "__main__":
    unittest.main()
