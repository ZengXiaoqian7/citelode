"""Configuration precedence, controlled groups and real consumer boundaries."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.backends.fixture_backend import FixtureBackend
from src.config import (
    ConfigError,
    experiment_group,
    load_evaluation,
    load_settings,
    main,
)

HAS_TRACK_B = importlib.util.find_spec("src.servers.ours_mcp") is not None


class TestSharedConfiguration(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        (self.root / "configs").mkdir()
        self.runtime = self.root / "configs/default.toml"
        self.evaluation = self.root / "configs/evaluation.toml"
        self.write(self.runtime)
        self.write(self.evaluation)

    @staticmethod
    def write(path: Path, body: str = "") -> None:
        path.write_text('schema_version = "0.2"\n' + body, encoding="utf-8")

    def load(self, **kwargs):
        kwargs.setdefault("environ", {})
        return load_settings(project_root=self.root, **kwargs)

    def test_shipped_files_validate_and_groups_do_not_inherit_exploratory_weights(self):
        evaluation = load_evaluation(environ={})
        self.assertEqual(
            [group.name for group in evaluation.groups],
            ["b0", "b1", "ours_no_sec_weight", "ours_full"],
        )
        for group in evaluation.groups:
            with self.subTest(group=group.name):
                settings = load_settings(environ={}, group=group.name)
                self.assertIs(settings.section_weighting, group.name == "ours_full")
        self.assertTrue(load_settings(environ={}).section_weighting)

    def test_python_toml_environment_cli_precedence_and_omitted_cli_values(self):
        self.write(self.runtime, '[backend]\nmode="live"\ndefault_citing_cap=8\n')
        self.assertEqual(self.load().backend.mode, "live")
        env = {
            "CITELODE_BACKEND": "snapshot",
            "CITELODE_SNAPSHOT_DIR": "snaps/v1",
            "CITELODE_FIXTURE_CITING_CAP": "9",
        }
        self.assertEqual(self.load(environ=env).backend.mode, "snapshot")
        resolved = self.load(
            environ=env,
            overrides={"backend.mode": "fixture", "backend.default_citing_cap": None},
        )
        self.assertEqual(resolved.backend.mode, "fixture")
        self.assertEqual(resolved.backend.default_citing_cap, 9)
        self.assertEqual(
            self.load(overrides={"backend.mode": None}).backend.mode, "live"
        )

    def test_explicit_config_path_beats_environment_and_environment_beats_default(self):
        other = self.root / "other.toml"
        self.write(other, '[backend]\nmode="live"\n')
        env = {"CITELODE_CONFIG": "other.toml"}
        self.assertEqual(self.load(environ=env).backend.mode, "live")
        self.assertEqual(
            self.load(config_path=self.runtime, environ=env).backend.mode, "fixture"
        )
        self.assertEqual(self.load(environ=env).config_path, other)
        evaluation_env = {"CITELODE_EVALUATION_CONFIG": "other.toml"}
        self.write(other, 'groups=["b1"]\n')
        self.assertEqual(
            load_evaluation(environ=evaluation_env, project_root=self.root)
            .groups[0]
            .name,
            "b1",
        )

    def test_relative_paths_are_project_relative_and_reach_real_fixture(self):
        self.write(
            self.runtime,
            '[backend]\ncache_path="cache/a.db"\ndefault_citing_cap=2\n',
        )
        settings = self.load()
        self.assertEqual(settings.backend.cache_path, self.root / "cache/a.db")
        self.assertEqual(settings.log_dir, self.root / "logs")
        backend = FixtureBackend(**settings.backend_kwargs())
        result = backend.get_citing_papers(["oa:W_HUB_ATTENTION"], limit=100)
        self.assertEqual(len(result.items), 2)
        self.assertTrue(result.truncated)

    def test_unknown_keys_types_and_nonpositive_caps_are_rejected(self):
        for body in (
            '[server]\ntransport="stdio"',
            '[backend]\nmode="unknown"',
            '[backend]\ncache_path=""',
            "[backend]\ndefault_citing_cap=true",
            "[backend]\ndefault_citing_cap=0",
            "[backend]\ndefault_citing_cap=-1",
            '[evidence]\nsection_weighting="false"',
            '[backend]\napi_key="synthetic-secret"',
        ):
            with self.subTest(body=body):
                self.write(self.runtime, body)
                with self.assertRaises(ConfigError) as raised:
                    self.load()
                self.assertNotIn("synthetic-secret", str(raised.exception))
        self.write(self.runtime)
        with self.assertRaisesRegex(ConfigError, "snapshot"):
            self.load(overrides={"backend.mode": "unknown"})
        with self.assertRaisesRegex(ConfigError, "Unknown configuration key"):
            self.load(overrides={"backend.typo": "live"})
        with self.assertRaisesRegex(ConfigError, "bool"):
            self.load(overrides={"evidence.section_weighting": 1})

    def test_malformed_missing_and_wrong_schema_files_are_rejected(self):
        for text in (
            'schema_version="0.1"',
            "[broken",
            'schema_version="0.2"\nbackend="x"',
        ):
            with self.subTest(text=text):
                self.runtime.write_text(text, encoding="utf-8")
                with self.assertRaises(ConfigError):
                    self.load()
        with self.assertRaisesRegex(ConfigError, "Cannot read"):
            self.load(config_path="missing.toml")

    def test_environment_types_are_validated_without_python_truthiness(self):
        self.assertFalse(
            self.load(environ={"CITELODE_SECTION_WEIGHTING": "False"}).section_weighting
        )
        for env in (
            {"CITELODE_SECTION_WEIGHTING": "0"},
            {"CITELODE_SECTION_WEIGHTING": "yes"},
            {"CITELODE_FIXTURE_CITING_CAP": "bad"},
            {"CITELODE_FIXTURE_CITING_CAP": "0"},
        ):
            with self.subTest(env=env), self.assertRaises(ConfigError):
                self.load(environ=env)

    def test_explicit_weights_conflicting_with_group_fail_after_precedence(self):
        for body, env, overrides in (
            ("[evidence]\nsection_weighting=true", {}, {}),
            ("", {"CITELODE_SECTION_WEIGHTING": "true"}, {}),
            ("", {}, {"evidence.section_weighting": True}),
        ):
            self.write(self.runtime, body)
            with (
                self.subTest(body=body, env=env),
                self.assertRaisesRegex(ConfigError, "conflicts with group b1"),
            ):
                self.load(environ=env, overrides=overrides, group="b1")
        self.write(self.runtime, "[evidence]\nsection_weighting=true")
        settings = self.load(
            group="b1", overrides={"evidence.section_weighting": False}
        )
        self.assertFalse(settings.section_weighting)
        with self.assertRaisesRegex(ConfigError, "Unknown experiment group"):
            self.load(group="other")

    def test_dotenv_is_not_implicitly_read_and_unrelated_environment_is_ignored(self):
        (self.root / ".env").write_text(
            "CITELODE_BACKEND=live\nOPENALEX_API_KEY=do-not-read", encoding="utf-8"
        )
        settings = self.load(
            environ={
                "CITELODE_SESSION_ID": "test-session",
                "SCHOLAR_CONFIG": "ignored.toml",
                "OPENALEX_CONTACT_EMAIL": "ignored@example.org",
            }
        )
        self.assertEqual(settings.backend.mode, "fixture")
        self.assertIsNone(settings.backend.mailto)
        self.assertIsNone(settings.openalex_api_key)

    def test_live_credentials_are_explicit_redacted_and_only_required_on_demand(self):
        self.assertEqual(self.load().backend.mode, "fixture")
        with self.assertRaisesRegex(ConfigError, "OPENALEX_API_KEY"):
            self.load().require_openalex_api_key()
        settings = self.load(
            environ={
                "CITELODE_BACKEND": "live",
                "OPENALEX_API_KEY": "synthetic-secret",
                "CITELODE_OPENALEX_MAILTO": "test@example.org",
            }
        )
        self.assertEqual(settings.require_openalex_api_key(), "synthetic-secret")
        self.assertEqual(settings.backend_kwargs()["api_key"], "synthetic-secret")
        self.assertEqual(settings.backend_kwargs()["mailto"], "test@example.org")
        self.assertNotIn("synthetic-secret", repr(settings))
        self.assertNotIn("synthetic-secret", json.dumps(settings.to_manifest()))

    def test_snapshot_kwargs_resolve_paths_without_leaking_live_credentials(self):
        settings = self.load(
            environ={
                "CITELODE_BACKEND": "snapshot",
                "CITELODE_SNAPSHOT_DIR": "snaps/refcompletion_v1",
                "CITELODE_TARGET_PAPER_ID": "oa:W1",
                "CITELODE_CUTOFF_DATE": "2025-01-01",
                "OPENALEX_API_KEY": "synthetic-secret",
            }
        )
        self.assertEqual(
            settings.backend_kwargs(),
            {
                "snapshot_dir": self.root / "snaps/refcompletion_v1",
                "target_paper_id": "oa:W1",
                "cutoff_date": "2025-01-01",
            },
        )

    def test_evaluation_rejects_invalid_groups_controls_and_unknown_sections(self):
        for body in (
            "groups=[]",
            'groups=["unknown"]',
            'groups=["b1","b1"]',
            "groups=[true]",
            '[groups.b1]\ntools=["plain_bm25_snippets"]',
            "[controls]\nshared_backend=false",
            "[controls]\nartificial_token_cap=true",
            '[datasets.litsearch]\nscope="full_corpus"',
        ):
            with self.subTest(body=body):
                self.write(self.evaluation, body)
                with self.assertRaises(ConfigError):
                    load_evaluation(project_root=self.root, environ={})

    def test_service_group_validation_uses_actual_registry_and_rejects_wrong_arm(self):
        def service(**kwargs):
            return SimpleNamespace(
                registered_tools=lambda: [SimpleNamespace(name="plain_bm25")], **kwargs
            )

        group = experiment_group("b1")
        self.assertEqual(group.service_kwargs(), {"mode": "b1"})
        self.assertEqual(group.tool_names(service(mode="b1")), ("plain_bm25",))
        with self.assertRaisesRegex(ConfigError, "mode"):
            group.tool_names(service(mode="b0"))
        with self.assertRaisesRegex(ConfigError, "weights"):
            experiment_group("ours_no_sec_weight").tool_names(
                service(enable_section_weights=True)
            )
        duplicate = service(mode="b1")
        duplicate.registered_tools = lambda: [
            SimpleNamespace(name="x"),
            SimpleNamespace(name="x"),
        ]
        with self.assertRaisesRegex(ConfigError, "unique"):
            group.tool_names(duplicate)

    def test_validation_cli_respects_explicit_flags_and_never_prints_keys(self):
        env = {"CITELODE_BACKEND": "live", "OPENALEX_API_KEY": "synthetic-secret"}
        output = io.StringIO()
        args = [
            "--config",
            str(self.runtime),
            "--evaluation-config",
            str(self.evaluation),
            "--group",
            "b1",
            "--backend",
            "fixture",
        ]
        with (
            patch.dict(os.environ, env, clear=True),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(main(args), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["runtime"]["backend"]["mode"], "fixture")
        self.assertFalse(result["runtime"]["evidence"]["section_weighting"])
        self.assertNotIn("synthetic-secret", output.getvalue())
        self.write(self.evaluation, 'groups=["b0"]')
        with (
            patch.dict(os.environ, {}, clear=True),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as raised:
                main(args)
        self.assertEqual(raised.exception.code, 2)

    def test_standalone_wheel_fallback_uses_builtin_defaults_and_user_cache_dir(self):
        with tempfile.TemporaryDirectory() as fake_site_pkgs, tempfile.TemporaryDirectory() as xdg:
            site_root = Path(fake_site_pkgs).resolve()
            xdg_root = Path(xdg).resolve()
            with patch("src.config.PROJECT_ROOT", site_root):
                evaluation = load_evaluation(environ={"XDG_CACHE_HOME": str(xdg_root)})
                self.assertEqual(
                    [g.name for g in evaluation.groups],
                    ["b0", "b1", "ours_no_sec_weight", "ours_full"],
                )
                settings = load_settings(
                    environ={
                        "XDG_CACHE_HOME": str(xdg_root),
                        "CITELODE_BACKEND": "live",
                    }
                )
                self.assertEqual(settings.backend.mode, "live")
                self.assertEqual(
                    settings.backend.cache_path, xdg_root / "citelode" / "live.sqlite3"
                )
                self.assertEqual(settings.log_dir, xdg_root / "citelode" / "logs")
                self.assertTrue(settings.section_weighting)
                with self.assertRaisesRegex(ConfigError, "Cannot read"):
                    load_settings(
                        "nonexistent_custom.toml",
                        environ={"XDG_CACHE_HOME": str(xdg_root)},
                    )


@unittest.skipUnless(HAS_TRACK_B, "Track B services are not merged into this checkout")
class TestTrackBConfigurationRegistry(unittest.TestCase):
    def test_groups_match_actual_service_constructors_and_registered_tools(self):
        from src.servers.baseline_mcp import BaselineMCPService
        from src.servers.ours_mcp import OursMCPService

        expected = {
            "b0": ("raw_search", "raw_citations", "raw_fulltext"),
            "b1": ("raw_search", "raw_citations", "plain_bm25"),
            "ours_no_sec_weight": (
                "search_and_cluster",
                "expand_by_coupling",
                "locate_evidence",
            ),
            "ours_full": (
                "search_and_cluster",
                "expand_by_coupling",
                "locate_evidence",
            ),
        }
        with tempfile.TemporaryDirectory() as temporary:
            for group in load_evaluation(environ={}).groups:
                with self.subTest(group=group.name):
                    cls = (
                        BaselineMCPService
                        if group.service == "baseline"
                        else OursMCPService
                    )
                    service = cls(
                        FixtureBackend(),
                        log_dir=Path(temporary),
                        **group.service_kwargs(),
                    )
                    self.assertEqual(group.tool_names(service), expected[group.name])


if __name__ == "__main__":
    unittest.main()
