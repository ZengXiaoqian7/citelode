"""Synthetic exact-ID crosswalk, provider isolation, and auditable global counts."""

from __future__ import annotations

import gzip
import io
import json
import socket
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from eval.litsearch_prep import openalex_metadata as oa
from eval.litsearch_prep.enrich_litsearch import merge_metadata
from eval.litsearch_prep.enrich_openalex import main, prepare_openalex, read_api_key
from eval.litsearch_prep.s2ag_metadata import MetadataError, MetadataResponse


def work(number=1, doi="10.1000/a", count=7, **extra):
    return {
        "id": f"https://openalex.org/W{number}",
        "doi": f"https://doi.org/{doi}" if doi else None,
        "ids": {},
        "display_name": "Source title",
        "cited_by_count": count,
        "locations": [],
        **extra,
    }


def response(records, *, count=None):
    return MetadataResponse(
        200,
        json.dumps(
            {"meta": {"count": len(records) if count is None else count}, "results": records}
        ).encode(),
    )


def plan(pid=1, lookups=None, **extra):
    return {
        "corpus_id": pid,
        "lookups": [["doi", "10.1000/a"]] if lookups is None else lookups,
        "input_doi": None,
        "input_mag": None,
        "input_arxiv": None,
        **extra,
    }


class OpenAlexMetadataTests(unittest.TestCase):
    def test_truncated_batch_splits_within_budget_and_preserves_ambiguity(self):
        sizes = []

        def transport(kind, values, headers, timeout):
            sizes.append(len(values))
            if len(values) == 2:
                return response([work(1), work(2)], count=3)
            if values == ["10.1000/a"]:
                return response([work(1), work(2)])
            return response([work(3, "10.1000/b")])

        plans = [plan(), plan(2, [["doi", "10.1000/b"]])]
        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            report = oa.fetch_lookups(
                store,
                plans,
                max_requests=3,
                split_truncated_batches=True,
                transport=transport,
                sleeper=lambda _: None,
            )
            self.assertEqual(sizes, [2, 1, 1])
            self.assertEqual(report["requests_sent"], 3)
            self.assertEqual(report["truncated_batch_splits"], 1)
            self.assertEqual(report["observation_statuses"], {"ambiguous": 1, "found": 1})
            self.assertEqual(
                store.connection.execute("SELECT COUNT(*) FROM responses").fetchone()[0], 3
            )
            self.assertEqual(store.results()[("doi", "10.1000/a")]["status"], "ambiguous")

    def test_single_lookup_truncation_stops_instead_of_looping_or_filling_zero(self):
        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            report = oa.fetch_lookups(
                store,
                [plan()],
                max_requests=100,
                split_truncated_batches=True,
                transport=lambda *a: response([work()], count=101),
            )
            self.assertEqual(report["status"], "truncated_batch_response")
            self.assertEqual(report["requests_sent"], 1)
            self.assertFalse(store.results())

    def test_truncation_does_not_exceed_budget_or_accept_invalid_meta(self):
        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            report = oa.fetch_lookups(
                store,
                [plan(), plan(2, [["doi", "10.1000/b"]])],
                max_requests=1,
                split_truncated_batches=True,
                transport=lambda *a: response([work()], count=101),
            )
            self.assertEqual(report["requests_sent"], 1)
            self.assertEqual(report["truncated_batch_splits"], 0)
            self.assertFalse(store.results())
        with self.assertRaises(MetadataError):
            oa.parse_response(
                "doi", ["10.1000/a"], MetadataResponse(200, b'{"meta":null,"results":[]}')
            )

    def test_transport_retries_are_bounded_logged_and_counted_in_request_budget(self):
        calls, delays = [], []

        def transport(*args):
            calls.append(1)
            if len(calls) < 3:
                raise MetadataError("transport") from TimeoutError()
            return response([work()])

        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            report = oa.fetch_lookups(
                store,
                [plan(), plan(2, [["doi", "10.1000/b"]])],
                batch_size=1,
                max_requests=3,
                transport_retries=2,
                transport=transport,
                sleeper=delays.append,
            )
            self.assertEqual(report["requests_sent"], 3)
            self.assertFalse(report["all_counts_resolved"])
            self.assertEqual(report["status"], "budget_exhausted")
            self.assertEqual(report["transport_failures"], 2)
            self.assertTrue(report["transport_failures_recovered"])
            self.assertEqual(
                store.connection.execute("SELECT COUNT(*) FROM responses").fetchone()[0], 3
            )
            self.assertIn(2, delays)
            self.assertIn(4, delays)

    def test_repeated_transport_failure_stops_after_retry_limit(self):
        def transport(*args):
            raise MetadataError("transport") from TimeoutError()

        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            report = oa.fetch_lookups(
                store,
                [plan()],
                max_requests=100,
                transport_retries=2,
                transport=transport,
                sleeper=lambda _: None,
            )
            self.assertEqual(report["requests_sent"], 3)
            self.assertEqual(report["status"], "transport_error")
            self.assertFalse(report["transport_failures_recovered"])

    def test_retry_never_exceeds_total_request_budget_or_retries_http_429(self):
        def transport(*args):
            raise MetadataError("transport") from TimeoutError()

        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            report = oa.fetch_lookups(
                store, [plan()], max_requests=1, transport_retries=2, transport=transport
            )
            self.assertEqual(report["requests_sent"], 1)
        with oa.OpenAlexStore(self.root / "limited.sqlite3", scope=self.scope) as store:
            report = oa.fetch_lookups(
                store,
                [plan()],
                max_requests=100,
                transport_retries=2,
                transport=lambda *a: MetadataResponse(429, b"limited", "3600"),
            )
            self.assertEqual(report["requests_sent"], 1)
            self.assertEqual(report["status"], "http_429")

    def test_selected_routes_do_not_skip_unobserved_preferred_identifiers(self):
        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            plans = [plan(lookups=[["doi", "10.1000/a"], ["arxiv", "2101.06521"]])]
            report = oa.fetch_lookups(
                store,
                plans,
                lookup_kinds=["arxiv"],
                transport=lambda *a: self.fail("must first check DOI"),
            )
            self.assertEqual(report["status"], "selected_routes_exhausted")
            self.assertEqual(report["requests_sent"], 0)
            store.record("doi", ["10.1000/a"], response([]), 100)
            report = oa.fetch_lookups(
                store,
                plans,
                lookup_kinds=["doi", "mag"],
                transport=lambda *a: self.fail("arxiv excluded"),
            )
            self.assertEqual(report["status"], "selected_routes_exhausted")
            self.assertEqual(report["selected_lookup_kinds"], ["doi", "mag"])

    def test_conflict_diagnostics_identify_only_observed_disagreements(self):
        found = oa.parse_response("doi", ["10.1000/a"], response([work(ids={"mag": "22"})]))[
            "10.1000/a"
        ]
        item = oa.observations(
            [plan(input_mag="11", input_arxiv="2101.06521")], {("doi", "10.1000/a"): found}
        )[1]
        self.assertEqual(item["status"], "identifier_conflict_requires_review")
        self.assertEqual(
            item["identity_conflicts"], [{"kind": "mag", "input": "11", "observed": ["22"]}]
        )
        # An arXiv identifier absent from the provider record remains unverified,
        # rather than being falsely reported as a contradictory identifier.

    def test_shared_work_review_preserves_different_records_and_native_members(self):
        first = oa.parse_response(
            "doi", ["10.1000/a"], response([work(1, "10.1000/a", display_name="First paper")])
        )["10.1000/a"]
        second = oa.parse_response(
            "doi", ["10.1000/b"], response([work(1, "10.1000/b", display_name="Different paper")])
        )["10.1000/b"]
        plans = [plan(2, [["doi", "10.1000/b"]]), plan(1)]
        items = oa.observations(plans, {("doi", "10.1000/a"): first, ("doi", "10.1000/b"): second})
        self.assertEqual(set(items), {1, 2})
        self.assertTrue(
            all(item["status"] == "shared_work_requires_review" for item in items.values())
        )
        evidence = items[1]["shared_work_evidence"]
        self.assertEqual([row["paper_id"] for row in evidence], ["s2:1", "s2:2"])
        self.assertEqual([row["title"] for row in evidence], ["First paper", "Different paper"])
        self.assertEqual(evidence, items[2]["shared_work_evidence"])

    def test_pending_fallback_names_the_next_lookup_and_keeps_failure_evidence(self):
        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            store.record("doi", ["10.1000/a"], response([]), 100)
            result = oa.observations(
                [plan(lookups=[["doi", "10.1000/a"], ["mag", "11"]])], store.results()
            )[1]
            self.assertEqual(result["status"], "not_requested")
            self.assertEqual(result["next_lookup"], {"kind": "mag", "value": "11"})
            self.assertIsNotNone(result["response_id"])

    def test_transport_diagnostic_records_safe_exception_type_and_stops(self):
        def transport(*args):
            raise MetadataError("transport") from TimeoutError()

        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            report = oa.fetch_lookups(store, [plan()], transport=transport, max_requests=100)
            self.assertEqual(report["requests_sent"], 1)
            self.assertEqual(report["status"], "transport_error")
            self.assertEqual(report["transport_failure_type"], "TimeoutError")
            self.assertFalse(store.results())
            self.assertEqual(
                store.connection.execute("SELECT error FROM responses").fetchone()[0],
                "transport_error:TimeoutError",
            )

    def test_audit_exports_review_evidence_without_requests_or_corpus_copies(self):
        self.rows[0]["externalids"] = {}
        self._prepare()
        scope = oa.lookup_plan(self.preparation)[3]
        with oa.OpenAlexStore(self.cache, scope=scope) as store:
            store.record("doi", ["10.1000/b"], response([work(2, "10.1000/b", count=None)]), 100)
        report = prepare_openalex(
            self.preparation,
            operation="audit",
            cache_path=self.cache,
            output_root=self.root / "audit",
        )
        self.assertEqual(report["network_requests"], 0)
        self.assertEqual(report["review_records"], 2)
        folder = Path(report["directory"])
        rows = [
            json.loads(line)
            for line in (folder / "crosswalk_review.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual({r["paper_id"] for r in rows}, {"s2:1", "s2:2"})
        self.assertFalse((folder / "papers.incomplete.jsonl").exists())

    def test_acl_lookup_batch_limit_accounts_for_url_aliases(self):
        plans = [plan(pid, [["acl", f"2023.acl-long.{pid}"]]) for pid in range(1, 21)]
        sizes = []

        def transport(kind, values, headers, timeout):
            sizes.append(len(values))
            return response([])

        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            result = oa.fetch_lookups(
                store,
                plans,
                max_requests=0,
                batch_size=100,
                transport=transport,
                sleeper=lambda _: None,
            )
            self.assertEqual(sizes, [16, 4])
            self.assertEqual(result["observation_statuses"], {"not_found": 20})

    def test_merged_mag_location_is_valid_without_weakening_conflict_checks(self):
        record = work(ids={"mag": "22"}, locations=[{"id": "mag:11"}])
        found = oa.parse_response("doi", ["10.1000/a"], response([record]))["10.1000/a"]
        self.assertEqual(found["mags"], ["11", "22"])
        result = oa.observations([plan(input_mag="11")], {("doi", "10.1000/a"): found})
        self.assertEqual(result[1]["status"], "found")
        self.assertEqual(
            oa.parse_response("mag", ["11"], response([record]))["11"]["status"], "found"
        )
        result = oa.observations([plan(input_mag="99")], {("doi", "10.1000/a"): found})
        self.assertEqual(result[1]["status"], "identifier_conflict_requires_review")

    def test_legacy_cache_derives_mag_evidence_without_rewriting_observations(self):
        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            store.record(
                "doi",
                ["10.1000/a"],
                response([work(ids={"mag": "22"}, locations=[{"id": "mag:11"}])]),
                100,
            )
            saved = json.loads(
                store.connection.execute("SELECT result_json FROM lookups").fetchone()[0]
            )
            saved.pop("mags")
            saved.pop("acl_ids")
            old = json.dumps(saved)
            store.connection.execute("UPDATE lookups SET result_json=?", (old,))
            store.connection.commit()
        with oa.OpenAlexStore(self.cache, scope=self.scope, readonly=True) as store:
            result = store.results()[("doi", "10.1000/a")]
            self.assertEqual(result["mags"], ["11", "22"])
            self.assertEqual(
                store.connection.execute("SELECT result_json FROM lookups").fetchone()[0], old
            )

    def test_acl_location_evidence_is_exact_and_ignores_foreign_hosts(self):
        record = work(locations=[{"landing_page_url": "https://www.aclweb.org/anthology/N19-1423"}])
        found = oa.parse_response("acl", ["N19-1423"], response([record]))["N19-1423"]
        self.assertEqual(found["status"], "found")
        record["locations"][0]["landing_page_url"] = "https://example.org/N19-1423"
        with self.assertRaises(MetadataError):
            oa.parse_response("acl", ["N19-1423"], response([record]))

    def test_acl_url_plan_is_explicitly_separate_and_does_not_guess_invalid_ids(self):
        self.rows[0]["externalids"] = {"acl": "N19-1423"}
        self.rows[1]["externalids"] = {"acl": "11.textgraphs-1.18"}
        self._prepare()
        legacy = oa.lookup_plan(self.preparation)
        upgraded = oa.lookup_plan(self.preparation, include_acl_url=True)
        self.assertEqual(legacy[2][0]["lookups"], [])
        self.assertEqual(upgraded[2][0]["lookups"], [["acl", "N19-1423"]])
        self.assertEqual(upgraded[2][1]["lookups"], [])
        self.assertNotEqual(legacy[3]["lookup_plan_sha256"], upgraded[3]["lookup_plan_sha256"])
        self.assertNotEqual(legacy[3]["policy"], upgraded[3]["policy"])

    def test_acl_query_includes_historical_url_forms_and_bounds_or_values(self):
        class Reply(io.BytesIO):
            code = 200
            headers = {}

        opener = unittest.mock.Mock()
        opener.open.return_value = Reply(response([]).body)
        with patch.object(oa, "build_opener", return_value=opener):
            oa.get_records("acl", ["N19-1423"], {}, 5)
            url = opener.open.call_args.args[0].full_url
            from urllib.parse import parse_qs, urlparse

            query = parse_qs(urlparse(url).query)["filter"][0]
            self.assertIn("https://aclanthology.org/N19-1423/", query)
            self.assertIn("http://www.aclweb.org/anthology/N19-1423", query)
            with self.assertRaisesRegex(MetadataError, "100 OR"):
                oa.get_records("acl", [f"2023.acl-long.{i}" for i in range(17)], {}, 5)

    def test_seed_reuses_raw_responses_and_preserves_source_and_cooldown(self):
        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            store.record("doi", ["10.1000/a"], response([work(count=0)]), 100)
            store.control("retry_not_before", 3600)
        upgraded = self.root / "upgraded.sqlite3"
        with oa.OpenAlexStore(upgraded, scope={**self.scope, "policy": "extended"}) as target:
            report = oa.seed_cache(self.cache, self.scope, target, [plan()])
            self.assertEqual(report["responses_reused"], 1)
            self.assertEqual(report["network_requests"], 0)
            self.assertEqual(target.results()[("doi", "10.1000/a")]["citation_count"], 0)
            self.assertEqual(float(target.control("retry_not_before")), 3600)
            with self.assertRaisesRegex(MetadataError, "must be empty"):
                oa.seed_cache(self.cache, self.scope, target, [plan()])
        with oa.OpenAlexStore(self.cache, scope=self.scope, readonly=True) as source:
            self.assertEqual(
                source.connection.execute("SELECT COUNT(*) FROM responses").fetchone()[0], 1
            )

    def test_seed_rejects_responses_outside_new_plan_before_importing(self):
        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            store.record("doi", ["10.1000/a"], response([work()]), 100)
        with oa.OpenAlexStore(self.root / "other.sqlite3", scope={}) as target:
            with self.assertRaisesRegex(MetadataError, "outside the destination"):
                oa.seed_cache(self.cache, self.scope, target, [plan(lookups=[])])
            self.assertFalse(target.results())

    def test_explicit_key_file_handles_utf8_bom_and_overrides_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "key.txt"
            path.write_text("file-test-token\n", encoding="utf-8-sig")
            self.assertEqual(
                read_api_key(path, {"OPENALEX_API_KEY": "env-test-token"}), "file-test-token"
            )
            self.assertEqual(
                read_api_key(None, {"OPENALEX_API_KEY": "env-test-token"}), "env-test-token"
            )

    def test_invalid_key_file_errors_never_echo_secret_content(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "key.txt"
            for content in ("", "secret-one\nsecret-two", "OPENALEX_API_KEY=secret-token"):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(MetadataError) as caught:
                    read_api_key(path)
                self.assertNotIn("secret", str(caught.exception))

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "cache.sqlite3"
        self.scope = {"provider": "openalex", "revision": "a" * 40}
        self.network = patch.object(
            socket.socket, "connect", side_effect=AssertionError("No real network")
        )
        self.network.start()
        self.addCleanup(self.network.stop)
        self.preparation = self.root / "preparation"
        self.preparation.mkdir()
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.rows = [
            {
                "paper_id": f"s2:{pid}",
                "title": "Original" if pid != 2 else "",
                "abstract": "Real abstract",
                "references": ["s2:3"],
                "year": 2020,
                "externalids": {"doi": f"10.1000/{letter}"},
                "cited_by_count": None,
            }
            for pid, letter in enumerate("abc", 1)
        ]
        self._prepare()

    def _prepare(self):
        report = {
            "dataset": "litsearch",
            "revision": "a" * 40,
            "raw_dir": str(self.raw),
            "input_integrity_ok": True,
            "corpus": {"rows": len(self.rows)},
            "dataset_license_in_card": "synthetic-only",
        }
        (self.preparation / "report.json").write_text(json.dumps(report), encoding="utf-8")
        (self.preparation / "corpus_records.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8"
        )
        (self.preparation / "metadata_requests.jsonl").write_text(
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

    def test_unordered_batch_uses_id_evidence_not_response_positions(self):
        result = oa.parse_response(
            "doi",
            ["10.1000/a", "10.1000/b"],
            response([work(2, "10.1000/b", 2), work(1, "10.1000/a", 1)]),
        )
        self.assertEqual(result["10.1000/a"]["citation_count"], 1)
        self.assertEqual(result["10.1000/b"]["work_id"], "https://openalex.org/W2")

    def test_secondary_doi_from_location_is_explicit_evidence(self):
        record = work(
            doi="10.1000/published", locations=[{"doi": "https://doi.org/10.1000/preprint"}]
        )
        result = oa.parse_response("doi", ["10.1000/preprint"], response([record]))
        self.assertEqual(result["10.1000/preprint"]["status"], "found")
        self.assertIn("10.1000/published", result["10.1000/preprint"]["dois"])

    def test_ambiguous_id_is_not_arbitrarily_resolved(self):
        result = oa.parse_response("doi", ["10.1000/a"], response([work(1), work(2)]))
        self.assertEqual(result["10.1000/a"]["status"], "ambiguous")

    def test_truncation_and_unrelated_results_are_rejected(self):
        for bad in [
            response([work()], count=2),
            response([work(doi="10.1000/other")]),
            MetadataResponse(200, b'{"results":[],"meta":{}}'),
        ]:
            with self.subTest(body=bad.body), self.assertRaises(MetadataError):
                oa.parse_response("doi", ["10.1000/a"], bad)

    def test_zero_is_real_and_unknown_negative_boolean_are_not_zero(self):
        for count in [0, None, -1, True]:
            with self.subTest(count=count):
                item = oa.parse_response("doi", ["10.1000/a"], response([work(count=count)]))[
                    "10.1000/a"
                ]
                self.assertEqual(
                    item["status"],
                    "found" if type(count) is int and count == 0 else "missing_citation_count",
                )

    def test_arxiv_singleton_requires_matching_id_or_location(self):
        record = work(
            doi=None, locations=[{"landing_page_url": "https://arxiv.org/abs/2101.06521v2"}]
        )
        item = oa.parse_response(
            "arxiv", ["2101.06521"], MetadataResponse(200, json.dumps(record).encode())
        )["2101.06521"]
        self.assertEqual(item["status"], "found")
        with self.assertRaises(MetadataError):
            oa.parse_response(
                "arxiv", ["2101.99999"], MetadataResponse(200, json.dumps(record).encode())
            )

    def test_identifier_conflicts_and_many_to_one_mappings_stay_unresolved(self):
        result = oa.parse_response("doi", ["10.1000/a"], response([work(ids={"mag": "22"})]))[
            "10.1000/a"
        ]
        cached = {("doi", "10.1000/a"): result}
        conflict = oa.observations([plan(input_mag="11")], cached)
        self.assertEqual(conflict[1]["status"], "identifier_conflict_requires_review")
        shared = oa.observations([plan(1), plan(2)], cached)
        self.assertTrue(all(x["status"] == "shared_work_requires_review" for x in shared.values()))

    def test_lookup_fallback_only_after_verified_not_found(self):
        requested = []
        plans = [plan(lookups=[["doi", "10.1000/a"], ["mag", "11"], ["arxiv", "2101.06521"]])]

        def transport(kind, values, headers, timeout):
            requested.append(kind)
            return (
                response([])
                if kind != "arxiv"
                else MetadataResponse(
                    200,
                    json.dumps(
                        work(doi=None, ids={"arxiv": "https://arxiv.org/abs/2101.06521"})
                    ).encode(),
                )
            )

        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            report = oa.fetch_lookups(
                store, plans, max_requests=0, transport=transport, sleeper=lambda _: None
            )
            self.assertTrue(report["all_counts_resolved"])
            self.assertEqual(requested, ["doi", "mag", "arxiv"])
            oa.fetch_lookups(
                store, plans, max_requests=0, transport=lambda *a: self.fail("already cached")
            )

    def test_rate_limit_checkpoint_survives_restart_and_key_is_not_stored(self):
        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            report = oa.fetch_lookups(
                store,
                [plan()],
                api_key="secret-for-test",
                transport=lambda *a: MetadataResponse(429, b"limited", "3600"),
                clock=lambda: 100,
            )
            self.assertEqual(report["status"], "http_429")
        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            report = oa.fetch_lookups(
                store, [plan()], transport=lambda *a: self.fail("cooldown"), clock=lambda: 101
            )
            self.assertEqual(report["status"], "cooldown_active")
        self.assertNotIn(b"secret-for-test", self.cache.read_bytes())

    def test_transport_failure_and_malformed_response_are_archived_without_mappings(self):
        for mode in ["transport", "truncated"]:
            path = self.root / (mode + ".sqlite3")

            def transport(*args):
                if mode == "transport":
                    raise MetadataError("network")
                return response([work()], count=2)

            with oa.OpenAlexStore(path, scope=self.scope) as store:
                report = oa.fetch_lookups(store, [plan()], transport=transport)
                self.assertEqual(
                    report["status"],
                    "transport_error" if mode == "transport" else "truncated_batch_response",
                )
                self.assertFalse(store.results())
                self.assertEqual(
                    store.connection.execute("SELECT COUNT(*) FROM responses").fetchone()[0], 1
                )

    def test_resume_skips_completed_requests_and_compresses_each_response_once(self):
        plans = [plan(1), plan(2, [["doi", "10.1000/b"]])]
        with oa.OpenAlexStore(self.cache, scope=self.scope) as store:
            oa.fetch_lookups(
                store, plans, batch_size=1, max_requests=1, transport=lambda *a: response([work()])
            )
            seen = []

            def remaining(kind, values, headers, timeout):
                seen.extend(values)
                return response([work(2, "10.1000/b")])

            report = oa.fetch_lookups(
                store,
                plans,
                batch_size=1,
                max_requests=1,
                transport=remaining,
                sleeper=lambda _: None,
            )
            self.assertTrue(report["all_counts_resolved"])
            self.assertEqual(seen, ["10.1000/b"])
            rows = store.connection.execute("SELECT response_gzip FROM responses").fetchall()
            self.assertEqual(len(rows), 2)
            self.assertIn(b"results", gzip.decompress(rows[0][0]))

    def test_scope_mismatch_and_foreign_cache_are_rejected(self):
        with oa.OpenAlexStore(self.cache, scope=self.scope):
            pass
        with self.assertRaisesRegex(MetadataError, "different lookup plan"):
            oa.OpenAlexStore(self.cache, scope={**self.scope, "revision": "b" * 40})
        foreign = self.root / "foreign.sqlite3"
        with closing(sqlite3.connect(foreign)) as con:
            con.execute("CREATE TABLE user_data (value TEXT)")
        with self.assertRaisesRegex(MetadataError, "Not a CiteLode"):
            oa.OpenAlexStore(foreign, scope=self.scope)

    def test_plan_never_reads_labels_and_binds_external_identifier_changes(self):
        (self.preparation / "judgments.jsonl").write_text(
            "invalid; not a lookup input", encoding="utf-8"
        )
        _, _, plans, first, routes = oa.lookup_plan(self.preparation)
        self.assertEqual(routes, {"doi": 3})
        self.assertEqual(plans[0]["corpus_id"], 1)
        self.rows[0]["externalids"]["doi"] = "10.1000/changed"
        self._prepare()
        second = oa.lookup_plan(self.preparation)[3]
        self.assertNotEqual(first["lookup_plan_sha256"], second["lookup_plan_sha256"])

    def test_no_identifiers_are_explicit_and_not_counted_as_zero(self):
        self.rows[0]["externalids"] = {}
        self._prepare()
        plans = oa.lookup_plan(self.preparation)[2]
        item = oa.observations(plans, {})[1]
        self.assertEqual(item["status"], "no_supported_identifier")
        self.assertIsNone(item["citation_count"])

    def test_acl_doi_route_rejects_ambiguous_sources_and_binds_pinned_source(self):
        self.rows[0]["externalids"] = {"acl": "2020.acl-main.1"}
        self._prepare()
        source = {"revision": "b" * 40, "archive_sha256": "c" * 64}
        records = {"2020.acl-main.1": {"doi": "10.1000/acl"}}
        with patch.object(oa, "load_acl_snapshot", return_value=source):
            with patch.object(
                oa, "index_acl_targets", return_value=(dict(records), {"ambiguous_acl_ids": []})
            ):
                _, _, plans, scope, _ = oa.lookup_plan(self.preparation, self.root / "acl")
                self.assertEqual(plans[0]["lookups"], [["doi", "10.1000/acl"]])
                self.assertEqual(scope["acl_source"], source)
            with patch.object(
                oa,
                "index_acl_targets",
                return_value=(dict(records), {"ambiguous_acl_ids": ["2020.acl-main.1"]}),
            ):
                plans = oa.lookup_plan(self.preparation, self.root / "acl")[2]
                self.assertEqual(plans[0]["lookups"], [])

    def test_invalid_external_ids_fail_before_source_lookup(self):
        self.rows[0]["externalids"] = []
        self._prepare()
        with self.assertRaisesRegex(MetadataError, "External IDs must be an object"):
            oa.lookup_plan(self.preparation, self.root / "acl")

    def test_merge_preserves_native_ids_references_and_nonempty_title(self):
        _, _, plans, scope, _ = oa.lookup_plan(self.preparation)
        with oa.OpenAlexStore(self.cache, scope=scope) as store:
            store.record(
                "doi",
                ["10.1000/a", "10.1000/b", "10.1000/c"],
                response(
                    [work(1, "10.1000/a", 0), work(2, "10.1000/b", 10), work(3, "10.1000/c", 30)]
                ),
                100,
            )
        report = merge_metadata(
            self.preparation, self.cache, provider="openalex", output_root=self.root / "merged"
        )
        self.assertTrue(report["metadata_complete"])
        folder = Path(report["directory"])
        rows = [
            json.loads(x)
            for x in (folder / "papers.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([x["paper_id"] for x in rows], ["s2:1", "s2:2", "s2:3"])
        self.assertEqual(rows[0]["title"], "Original")
        self.assertEqual(rows[1]["title"], "Source title")
        self.assertEqual(rows[0]["cited_by_count"], 0)
        self.assertTrue(all(x["references"] == ["s2:3"] and "aliases" not in x for x in rows))
        detail = json.loads(
            (folder / "metadata_provenance.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        self.assertEqual(detail["citation_count_scope"], "openalex_graph_global_work")
        self.assertIsNone(detail["resolved_corpus_id"])
        self.assertEqual(detail["openalex_crosswalk"]["work_id"], "https://openalex.org/W1")
        self.assertFalse(report["ready_for_bench"])

    def test_unknown_counts_cannot_generate_complete_papers(self):
        scope = oa.lookup_plan(self.preparation)[3]
        with oa.OpenAlexStore(self.cache, scope=scope):
            pass
        report = merge_metadata(
            self.preparation, self.cache, provider="openalex", output_root=self.root / "merged"
        )
        self.assertFalse(report["metadata_complete"])
        self.assertEqual(report["papers_file"], "papers.incomplete.jsonl")
        self.assertEqual(report["counts"]["unresolved_papers"], 3)

    def test_provider_mixing_and_source_directory_writes_are_rejected(self):
        scope = oa.lookup_plan(self.preparation)[3]
        with oa.OpenAlexStore(self.cache, scope=scope):
            pass
        with self.assertRaises(MetadataError):
            merge_metadata(
                self.preparation, self.cache, provider="s2ag", output_root=self.root / "merged"
            )
        for destination in [self.raw, self.preparation]:
            with self.subTest(destination=destination), self.assertRaises(MetadataError):
                prepare_openalex(self.preparation, output_root=destination)

    def test_http_transport_uses_bearer_header_and_no_redirects_or_url_secrets(self):
        class Reply(io.BytesIO):
            code = 200
            headers = {}

        opener = unittest.mock.Mock()
        opener.open.return_value = Reply(response([]).body)
        with patch.object(oa, "build_opener", return_value=opener) as builder:
            oa.get_records("doi", ["10.1000/a"], {"Authorization": "Bearer secret"}, 5)
        request = opener.open.call_args.args[0]
        self.assertNotIn("secret", request.full_url)
        self.assertEqual(request.get_header("Authorization"), "Bearer secret")
        self.assertIsInstance(builder.call_args.args[0], oa._NoRedirect)

    def test_cli_plan_requires_no_key_and_reports_identifier_availability_only(self):
        with patch("builtins.print"):
            code = main(
                [
                    "plan",
                    "--preparation-dir",
                    str(self.preparation),
                    "--output-root",
                    str(self.root / "reports"),
                ]
            )
        self.assertEqual(code, 0)
        report = json.loads(
            next((self.root / "reports").rglob("report.json")).read_text(encoding="utf-8")
        )
        self.assertEqual(report["first_lookup_routes"], {"doi": 3})
        self.assertFalse(report["ready_for_bench"])
        self.assertFalse(self.cache.exists())


if __name__ == "__main__":
    unittest.main()
