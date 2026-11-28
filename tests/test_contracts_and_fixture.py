"""
Automated Contract & 7-Edge-Case Fixture Suite (`tests/test_contracts_and_fixture.py`).

Run with zero external dependencies:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.backends.fixture_backend import FixtureBackend
from src.contracts import (
    PassageSourceScope,
    build_paper_url,
    choose_canonical_id,
    merge_paper_nodes,
)
from src.trace_logger import TraceEdgeSnapshot, TraceLogger, TraceNodeSnapshot, read_trace_events


class TestContractsAndFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = FixtureBackend(default_citing_cap=6)

    def test_edge1_duplicate_merge_and_alias_continuity(self) -> None:
        """Scenario 1: Merging oa: and arxiv: versions keeps oa: ID, unions refs/URLs, and resolves both IDs."""
        c_id, sec_id = choose_canonical_id("arxiv:2306.14048", "oa:W_H2O_CONF")
        self.assertEqual(c_id, "oa:W_H2O_CONF")
        self.assertEqual(sec_id, "arxiv:2306.14048")

        batch = self.backend.get_papers_batch(["oa:W_H2O_CONF", "arxiv:2306.14048"])
        merged = merge_paper_nodes(batch["oa:W_H2O_CONF"], batch["arxiv:2306.14048"])

        self.assertEqual(merged.paper_id, "oa:W_H2O_CONF")
        self.assertIn("arxiv:2306.14048", merged.aliases)
        self.assertIn("oa:W_NICHE_COUNT_SKETCH", merged.references)
        self.assertIn("oa:W_NICHE_RESERVOIR", merged.references)
        self.assertEqual(merged.paper_url, "https://arxiv.org/abs/2306.14048")
        self.assertIn("https://github.com/FMInference/H2O", merged.code_urls)

        self.backend.register_alias_merge(merged.paper_id, merged)
        resolved = self.backend.resolve_papers(["2306.14048", "arxiv:2306.14048", "oa:W_H2O_CONF"])
        self.assertEqual(resolved["2306.14048"].paper_id, "oa:W_H2O_CONF")
        self.assertEqual(resolved["arxiv:2306.14048"].paper_id, "oa:W_H2O_CONF")

    def test_edge2_near_duplicate_distinct_works_present(self) -> None:
        """Scenario 2: Part I vs Part II and v1 vs v2 coexist as distinct canonical records."""
        res_part = self.backend.search_papers("Comprehensive Survey Part")
        ids_part = {p.paper_id for p in res_part.items}
        self.assertIn("oa:W_SURVEY_P1", ids_part)
        self.assertIn("oa:W_SURVEY_P2", ids_part)

        res_ver = self.backend.search_papers("FlashKV Sparse Attention")
        ids_ver = {p.paper_id for p in res_ver.items}
        self.assertIn("oa:W_FLASH_V1", ids_ver)
        self.assertIn("oa:W_FLASH_V2", ids_ver)

    def test_edge3_dangling_external_references_have_counts_but_no_body(self) -> None:
        """Scenario 3: External dangling references return global cited_by_count for hub penalty."""
        dangling = self.backend.get_papers_batch(["oa:W_HUB_ATTENTION", "oa:W_NICHE_ANGULAR_LSH"])
        self.assertEqual(dangling["oa:W_HUB_ATTENTION"].cited_by_count, 98000)
        self.assertEqual(dangling["oa:W_NICHE_ANGULAR_LSH"].cited_by_count, 28)

        passages = self.backend.get_paper_passages("oa:W_HUB_ATTENTION")
        self.assertEqual(len(passages.items), 0)

    def test_edge4_citing_query_pagination_truncation(self) -> None:
        """Scenario 4: Union citing queries exceeding page cap explicitly report truncated=True."""
        citing_res = self.backend.get_citing_papers(["oa:W_H2O_CONF"])
        self.assertTrue(citing_res.truncated)
        self.assertEqual(citing_res.fetched_count, 6)
        self.assertIsNotNone(citing_res.total_estimate)
        self.assertGreater(citing_res.total_estimate or 0, citing_res.fetched_count)

    def test_edge5_missing_fulltext_graceful_abstract_fallback(self) -> None:
        """Scenario 5: Legacy paper without fulltext returns ABSTRACT_FALLBACK scope."""
        passages = self.backend.get_paper_passages("oa:W_IEEE_LEGACY")
        self.assertEqual(len(passages.items), 1)
        self.assertEqual(passages.items[0].source_scope, PassageSourceScope.ABSTRACT_FALLBACK)
        self.assertIn("SRAM eviction table", passages.items[0].text)

    def test_edge6_fulltext_present_for_unmatched_condition_check(self) -> None:
        """Scenario 6: Paper with fulltext exposes structured FULLTEXT sections for negative checks."""
        passages = self.backend.get_paper_passages("oa:W_H2O_CONF")
        self.assertGreaterEqual(len(passages.items), 3)
        self.assertTrue(all(p.source_scope == PassageSourceScope.FULLTEXT for p in passages.items))
        combined = " ".join(p.text for p in passages.items).lower()
        self.assertNotIn("differential privacy", combined)

    def test_edge7_two_hop_non_citing_peer_and_related_work_trap(self) -> None:
        """Scenario 7: Zero-citation non-citing peer is reachable via niche ref, and trap paper has §2 vs §3 contrast."""
        seed = self.backend.get_papers_batch(["oa:W_MAGICPIG"])["oa:W_MAGICPIG"]
        self.assertIn("oa:W_NICHE_ANGULAR_LSH", seed.references)

        # Two-hop bridge: W_MAGICPIG -> W_NICHE_ANGULAR_LSH <- arxiv:2611.09981
        two_hop_citers = self.backend.get_citing_papers(["oa:W_NICHE_ANGULAR_LSH"], limit=20)
        citer_ids = {p.paper_id for p in two_hop_citers.items}
        self.assertIn("arxiv:2611.09981", citer_ids)
        peer = next(p for p in two_hop_citers.items if p.paper_id == "arxiv:2611.09981")
        self.assertEqual(peer.cited_by_count, 0)
        self.assertNotIn("oa:W_MAGICPIG", peer.references)

        # Related Work attribution trap check
        trap_passages = self.backend.get_paper_passages("oa:W_FINETUNE_TRAP").items
        self.assertIn("Related Work", trap_passages[0].section_title)
        self.assertIn("training-free", trap_passages[0].text)
        self.assertIn("Methodology", trap_passages[1].section_title)
        self.assertIn("NOT training-free", trap_passages[1].text)

    def test_trace_logger_dual_phase_accounting(self) -> None:
        """Verify shared JSONL trace schema records exploration vs verification tokens and graph snapshots."""
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = TraceLogger(log_dir=Path(tmpdir), session_id="unit_test", backend_name="fixture")
            logger.log_call(
                tool_name="search_and_cluster",
                inputs={"queries": ["KV cache eviction"]},
                output_text="[Cluster 1] H2O (2023) | MagicPIG (2024)",
                elapsed_ms=12.4,
                truncated=False,
                nodes=[TraceNodeSnapshot(paper_id="oa:W_H2O_CONF", title="H2O", year=2023, role="cluster_anchor")],
                edges=[TraceEdgeSnapshot(source="oa:W_MAGICPIG", target="oa:W_H2O_CONF", edge_type="cites")],
            )
            logger.log_call(
                tool_name="locate_evidence",
                inputs={"paper_ids": ["oa:W_H2O_CONF"], "conditions": ["training-free"]},
                output_text="MATCH_FOUND [3 Method]: H2O is training-free.",
                elapsed_ms=4.8,
                status_summary={"match_found": 1},
            )

            totals = logger.phase_token_totals
            self.assertGreater(totals["exploration"], 0)
            self.assertGreater(totals["verification"], 0)

            events = read_trace_events(logger.trace_path)
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]["phase"], "exploration")
            self.assertEqual(events[1]["phase"], "verification")
            self.assertEqual(
                events[1]["cumulative_payload_tokens"],
                totals["exploration"] + totals["verification"],
            )

    def test_build_paper_url_handles_prefixed_and_bare_doi_in_id_or_aliases(self) -> None:
        from src.algorithms.section_locator import locate_evidence

        self.assertEqual(
            build_paper_url("doi:10.1145/3589334.3645678"),
            "https://doi.org/10.1145/3589334.3645678",
        )
        self.assertEqual(
            build_paper_url("10.1109/TC.2019.290001"),
            "https://doi.org/10.1109/TC.2019.290001",
        )
        self.assertEqual(
            build_paper_url("oa:W_UNKNOWN", aliases=["https://doi.org/10.18653/v1/2024.acl-long.1"]),
            "https://doi.org/10.18653/v1/2024.acl-long.1",
        )
        # Unresolved DOI input in locate_evidence still hands off clean https://doi.org/... URL
        ev = locate_evidence(self.backend, ["doi:10.9999/unindexed.2025"], ["sketch"])
        self.assertEqual(len(ev.unavailable_papers), 1)
        self.assertEqual(ev.unavailable_papers[0].paper_url, "https://doi.org/10.9999/unindexed.2025")


if __name__ == "__main__":
    unittest.main()
