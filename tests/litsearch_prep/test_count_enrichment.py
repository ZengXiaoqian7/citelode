"""Exact source identifiers, explicit API views and count provenance without network."""

from __future__ import annotations

import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from eval.litsearch_prep import enrich_count_sources as counts
from eval.litsearch_prep import enrich_dblp as db
from eval.litsearch_prep import openalex_metadata as oa
from eval.litsearch_prep.enrich_litsearch import merge_metadata
from eval.litsearch_prep.openalex_locations import target_observations, target_plan
from eval.litsearch_prep.s2ag_metadata import MetadataError, MetadataResponse


def dblp_response(keys, *, properties=None, total=None):
    rows = []
    for key in keys:
        for name, value in (
            properties
            or {
                "title": "Source title",
                "documentPage": "https://openreview.net/forum?id=source",
            }
        ).items():
            rows.append(
                {
                    "pub": {"type": "uri", "value": "https://dblp.org/rec/" + key},
                    "property": {"type": "uri", "value": db.PREFIX + name},
                    "value": {"type": "literal" if name == "title" else "uri", "value": value},
                }
            )
    return MetadataResponse(
        200,
        json.dumps(
            {
                "results": {"bindings": rows},
                "meta": {"result-size-total": len(rows) if total is None else total},
            }
        ).encode(),
    )


class CountSourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        blocked = patch.object(socket.socket, "connect", side_effect=AssertionError("No network"))
        blocked.start()
        self.addCleanup(blocked.stop)

    def test_dblp_returns_exact_identifiers_and_no_citation_counts(self):
        values = ["conf/test/A24", "conf/test/B24"]
        rows = db.parse_dblp(
            values,
            dblp_response(
                values[:1],
                properties={
                    "title": "Source title",
                    "doi": "https://doi.org/10.1000/a",
                    "documentPage": "https://arxiv.org/abs/2401.00001v2",
                    "primaryDocumentPage": "https://openreview.net/forum?id=source",
                },
            ),
        )
        self.assertEqual(rows[values[0]]["dois"], ["10.1000/a"])
        self.assertEqual(rows[values[0]]["arxivs"], ["2401.00001"])
        self.assertEqual(rows[values[0]]["urls"], ["https://openreview.net/forum?id=source"])
        self.assertNotIn("citation_count", rows[values[0]])
        self.assertEqual(rows[values[1]]["status"], "not_found")

    def test_dblp_rejects_unrequested_and_truncated_results(self):
        with self.assertRaises(MetadataError):
            db.parse_dblp(["conf/test/A24"], dblp_response(["conf/test/B24"]))
        with self.assertRaises(oa.TruncatedBatchError):
            db.parse_dblp(["conf/test/A24"], dblp_response(["conf/test/A24"], total=999))

    def test_dblp_resumes_and_preserves_429_cooldown(self):
        path = self.root / "dblp.sqlite3"
        scope = {"provider": "dblp", "scope": "test"}
        targets = target_plan([("dblp", "conf/test/A24")])
        with db.DBLPStore(path, scope=scope) as store:
            report = oa.fetch_lookups(
                store,
                targets,
                lookup_kinds=("dblp",),
                observation_mapper=target_observations,
                max_requests=1,
                transport=lambda *args: dblp_response(["conf/test/A24"]),
            )
            self.assertEqual(report["requests_sent"], 1)
        with db.DBLPStore(path, scope=scope) as store:
            report = oa.fetch_lookups(
                store,
                targets,
                lookup_kinds=("dblp",),
                observation_mapper=target_observations,
                max_requests=1,
                transport=lambda *args: self.fail("Refetch"),
            )
            self.assertEqual(report["requests_sent"], 0)
            store.record("dblp", ["conf/test/B24"], MetadataResponse(429, b"{}", "60"), 100)
            report = oa.fetch_lookups(
                store,
                target_plan([("dblp", "conf/test/B24")]),
                lookup_kinds=("dblp",),
                observation_mapper=target_observations,
                clock=lambda: 110,
                transport=lambda *args: self.fail("Cooldown ignored"),
            )
            self.assertEqual(report["status"], "cooldown_active")

    def test_explicit_openalex_view_does_not_change_default_requests(self):
        with patch.object(oa, "get_response", return_value=MetadataResponse(200, b"{}")) as get:
            oa.get_records("work", ["https://openalex.org/W1"], {}, 4)
            default = parse_qs(urlparse(get.call_args.args[0]).query)
            oa.get_records(
                "work", ["https://openalex.org/W1"], {}, 4, corpus="all", include_pulled=True
            )
            explicit = parse_qs(urlparse(get.call_args.args[0]).query)
        self.assertNotIn("corpus", default)
        self.assertEqual(explicit["corpus"], ["all"])
        self.assertEqual(explicit["include_pulled"], ["true"])

    def test_url_match_requires_exact_location_evidence(self):
        record = {
            "id": "https://openalex.org/W1",
            "doi": None,
            "ids": {},
            "display_name": "Source title",
            "cited_by_count": 0,
            "locations": [{"landing_page_url": "https://openreview.net/forum?id=source"}],
        }
        response = MetadataResponse(
            200, json.dumps({"meta": {"count": 1}, "results": [record]}).encode()
        )
        parsed = oa.parse_response("url", ["https://openreview.net/forum?id=source"], response)
        self.assertEqual(next(iter(parsed.values()))["citation_count"], 0)
        with self.assertRaises(MetadataError):
            oa.parse_response("url", ["https://openreview.net/forum?id=other"], response)


class CountMergeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        blocked = patch.object(socket.socket, "connect", side_effect=AssertionError("No network"))
        blocked.start()
        self.addCleanup(blocked.stop)
        self.prep, self.raw, self.baseline = [self.root / p for p in ("prep", "raw", "baseline")]
        for p in (self.prep, self.raw, self.baseline):
            p.mkdir()
        self.base, self.dblp, self.extra = [
            self.root / (p + ".sqlite3") for p in ("base", "dblp", "extra")
        ]
        self.rows = [
            {
                "paper_id": "s2:1",
                "title": "Original1",
                "abstract": "Abstract1",
                "references": ["s2:3"],
                "year": 2024,
                "externalids": {"doi": "10.1000/a", "dblp": "conf/test/A24"},
            },
            {
                "paper_id": "s2:2",
                "title": "Original2",
                "abstract": "Abstract2",
                "references": [],
                "year": 2024,
                "externalids": {"arxiv": "2401.00002", "mag": "22", "dblp": "conf/test/B24"},
            },
            {
                "paper_id": "s2:3",
                "title": "Original3",
                "abstract": "Abstract3",
                "references": [],
                "year": 2024,
                "externalids": {"doi": "10.1000/c", "acl": "2020.acl-main.3"},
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
        _, _, self.plans, self.scope, _ = oa.lookup_plan(self.prep, include_acl_url=True)
        with oa.OpenAlexStore(self.base, scope=self.scope) as store:
            store.record("doi", ["10.1000/a"], MetadataResponse(404, b"{}"), 1)
            store.record("mag", ["22"], self.response([]), 1)
            store.record("doi", ["10.1000/c"], self.response([self.work(3, "10.1000/c", 8)]), 1)
        self.original_base = self.base.read_bytes()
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
            "".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8"
        )
        (self.baseline / "unresolved.jsonl").write_text(
            json.dumps({"paper_id": "s2:1", "reasons": ["not_found"]})
            + "\n"
            + json.dumps({"paper_id": "s2:2", "reasons": ["not_requested"]})
            + "\n",
            encoding="utf-8",
        )
        _, _, self.targets, self.db_scope = db.identifier_plan(self.prep, self.baseline)
        first = json.loads(
            dblp_response(
                ["conf/test/A24"],
                properties={"doi": "https://doi.org/10.1000/a", "title": "Original1"},
            ).body
        )
        second = json.loads(
            dblp_response(
                ["conf/test/B24"],
                properties={
                    "title": "Original2",
                    "documentPage": "https://openreview.net/forum?id=source",
                },
            ).body
        )
        with db.DBLPStore(self.dblp, scope=self.db_scope) as store:
            store.record(
                "dblp",
                ["conf/test/A24", "conf/test/B24"],
                MetadataResponse(
                    200,
                    json.dumps(
                        {
                            "results": {
                                "bindings": first["results"]["bindings"]
                                + second["results"]["bindings"]
                            }
                        }
                    ).encode(),
                ),
                1,
            )
        (self.prep / "judgments.jsonl").write_text("labels must never be read", encoding="utf-8")

    @staticmethod
    def response(records):
        return MetadataResponse(
            200, json.dumps({"meta": {"count": len(records)}, "results": records}).encode()
        )

    @staticmethod
    def work(number, doi=None, count=0, **extra):
        return {
            "id": f"https://openalex.org/W{number}",
            "doi": "https://doi.org/" + doi if doi else None,
            "ids": {},
            "display_name": "Source title",
            "cited_by_count": count,
            "locations": [],
            **extra,
        }

    def transport(self, kind, values, headers, timeout):
        if kind == "doi":
            return self.response([self.work(1, "10.1000/a", 5)])
        if kind == "mag":
            return self.response([])
        self.assertEqual(kind, "url")
        return self.response(
            [
                self.work(
                    2,
                    ids={"mag": "22"},
                    locations=[
                        {"landing_page_url": values[0]},
                        {"landing_page_url": "https://arxiv.org/abs/2401.00002"},
                    ],
                )
            ]
        )

    def run_counts(self, **options):
        return counts.prepare_counts(
            self.prep,
            self.baseline,
            self.base,
            self.dblp,
            self.extra,
            operation="fetch",
            include_acl_url=True,
            output_root=self.root / "runs",
            max_requests=20,
            transport=options.pop("transport", self.transport),
            clock=lambda: 100,
            sleeper=lambda _: None,
            **options,
        )

    def test_all_view_and_dblp_fill_counts_with_old_positive_unchanged(self):
        report = self.run_counts()
        self.assertEqual(report["observation_statuses"], {"found": 3})
        self.assertEqual(report["scope"]["api_view"], {"corpus": "all", "include_pulled": True})
        self.assertEqual(self.base.read_bytes(), self.original_base)
        mapped, _ = counts.read_count_observations(
            self.prep, self.baseline, self.base, self.dblp, self.extra, include_acl_url=True
        )
        self.assertEqual(mapped[2]["citation_count"], 0)
        self.assertEqual(mapped[3]["match_kind"], "doi")
        self.assertEqual(mapped[2]["work_response_cache"], str(self.extra))
        self.assertEqual(mapped[2]["derived_identifier_evidence"][0]["cache_path"], str(self.dblp))

    def test_resume_uses_cache_and_scope_rejects_old_view(self):
        self.run_counts()
        report = self.run_counts(transport=lambda *a: self.fail("Repeated request"))
        self.assertEqual(report["fetch"]["requests_sent"], 0)
        with self.assertRaises(MetadataError):
            oa.OpenAlexStore(self.extra, scope=self.scope, readonly=True)

    def test_old_positive_is_not_blocked_by_unqueried_acl_url(self):
        context = counts.count_context(
            self.prep, self.baseline, self.base, self.dblp, include_acl_url=True
        )
        self.assertNotIn(
            ("url", "https://aclanthology.org/2020.acl-main.3/"), counts.candidate_pairs(context)
        )
        mapped, _ = counts.effective_observations(
            context, {}, self.base, self.extra, None, self.dblp
        )
        self.assertEqual(mapped[3]["status"], "found")

    def test_multi_to_one_still_quarantines_existing_positive(self):
        def transport(kind, values, headers, timeout):
            if kind != "url":
                return self.transport(kind, values, headers, timeout)
            return self.response(
                [
                    self.work(
                        3,
                        "10.1000/c",
                        8,
                        ids={"mag": "22"},
                        locations=[
                            {"landing_page_url": values[0]},
                            {"landing_page_url": "https://arxiv.org/abs/2401.00002"},
                        ],
                    )
                ]
            )

        report = self.run_counts(transport=transport)
        self.assertEqual(
            report["observation_statuses"], {"found": 1, "shared_work_requires_review": 2}
        )

    def test_native_identifier_conflict_is_not_overridden_by_dblp_url(self):
        def transport(kind, values, headers, timeout):
            if kind != "url":
                return self.transport(kind, values, headers, timeout)
            return self.response(
                [self.work(2, ids={"mag": "33"}, locations=[{"landing_page_url": values[0]}])]
            )

        report = self.run_counts(transport=transport)
        self.assertEqual(report["observation_statuses"]["identifier_conflict_requires_review"], 1)

    def test_all_derived_work_matches_must_agree(self):
        key = ("doi", "10.1000/a")
        other = ("url", "https://openreview.net/forum?id=different")
        plans = [dict(self.plans[0])]
        record = {
            "status": "found",
            "dois": ["10.1000/a"],
            "arxivs": [],
            "urls": [other[1]],
            "titles": ["Original1"],
        }
        combined = {
            key: {"status": "found", "work_id": "https://openalex.org/W1"},
            other: {"status": "found", "work_id": "https://openalex.org/W9"},
        }
        augmented = counts.augmented_plans(
            plans,
            [{"paper_id": "s2:1", "dblp_key": "conf/test/A24", "original_title": "Original1"}],
            {("dblp", "conf/test/A24"): record},
            combined,
        )
        self.assertEqual(
            augmented[0]["derived_identity_conflicts"][0]["reason"],
            "exact_sources_disagree_on_work",
        )

    def test_single_derived_source_must_agree_with_original_doi_candidate(self):
        item = {
            "work_id": "https://openalex.org/W1",
            "dois": ["10.1000/a"],
            "mags": [],
            "mag": None,
            "arxivs": [],
        }
        plan = {**self.plans[0], "verified_derived_work_ids": ["https://openalex.org/W9"]}
        self.assertEqual(
            oa.identity_conflicts(plan, item)[0]["reason"],
            "candidate_disagrees_with_exact_derived_source",
        )

    def test_dblp_title_mismatch_does_not_introduce_new_routes(self):
        context = counts.count_context(
            self.prep, self.baseline, self.base, self.dblp, include_acl_url=True
        )
        context["dblp"][("dblp", "conf/test/B24")]["titles"] = ["Different paper"]
        plans = counts.augmented_plans(
            context["plans"], context["targets"], context["dblp"], context["base"], {1, 2}
        )
        self.assertNotIn(["url", "https://openreview.net/forum?id=source"], plans[1]["lookups"])
        self.assertFalse(plans[1]["derived_identifier_evidence"][0]["title_agrees"])

    def test_original_openalex_cooldown_is_shared(self):
        with oa.OpenAlexStore(self.base, scope=self.scope) as store:
            store.control("retry_not_before", 160)
        report = self.run_counts(transport=lambda *a: self.fail("Cooldown ignored"))
        self.assertEqual(report["fetch"]["status"], "cooldown_active")
        self.assertEqual(report["fetch"]["requests_sent"], 0)

    def test_real_merge_preserves_members_references_and_count_provenance(self):
        self.run_counts()
        report = merge_metadata(
            self.prep,
            self.base,
            provider="openalex",
            include_acl_url=True,
            count_enrichment_cache_path=self.extra,
            dblp_cache_path=self.dblp,
            count_baseline_dir=self.baseline,
            output_root=self.root / "merged",
        )
        self.assertTrue(report["metadata_complete"])
        rows = [
            json.loads(line)
            for line in (Path(report["directory"]) / "papers.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual([r["paper_id"] for r in rows], [r["paper_id"] for r in self.rows])
        self.assertEqual(rows[0]["references"], ["s2:3"])
        self.assertEqual(rows[1]["cited_by_count"], 0)
        self.assertEqual(report["count_enrichment"]["scope"]["api_view"]["corpus"], "all")

    def test_foreign_dblp_keys_are_rejected(self):
        with db.DBLPStore(self.dblp, scope=self.db_scope) as store:
            store.record("dblp", ["conf/test/foreign"], dblp_response(["conf/test/foreign"]), 1)
        with self.assertRaisesRegex(MetadataError, "outside"):
            self.run_counts()


if __name__ == "__main__":
    unittest.main()
