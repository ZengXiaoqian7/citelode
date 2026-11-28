"""Unit tests for `src.cli` (`citelode setup`, `citelode doctor`, `uvx` durability, and skill parity)."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.cli import (
    DEFAULT_UVX_FROM,
    bundled_skill_text,
    install_skill,
    is_ephemeral_uv_env,
    resolve_mcp_launcher,
    upsert_codex_mcp_block,
)
from src.cli import main as cli_main
from src.config import PROJECT_ROOT


class TestCiteLodeCLI(unittest.TestCase):
    def test_single_source_skill_loads_cleanly_and_exposes_argument_hint(self) -> None:
        canonical = (PROJECT_ROOT / "skills" / "citelode" / "SKILL.md").read_text(encoding="utf-8")
        self.assertEqual(bundled_skill_text(), canonical)
        self.assertIn("argument-hint:", canonical)
        self.assertIn("/citelode", canonical)

    def test_ephemeral_uvx_env_detection_distinguishes_cache_from_persistent_tools(self) -> None:
        self.assertTrue(
            is_ephemeral_uv_env(
                "/Users/alice/.cache/uv/archive-v0/9xYz/bin/python",
                environ={},
            )
        )
        self.assertTrue(
            is_ephemeral_uv_env(
                "/Users/alice/Library/Caches/uv/environments-v2/citelode-abc/bin/python",
                environ={},
            )
        )
        self.assertFalse(
            is_ephemeral_uv_env(
                "/Users/alice/.local/share/uv/tools/citelode/bin/python",
                environ={},
            )
        )
        self.assertFalse(
            is_ephemeral_uv_env(
                str(PROJECT_ROOT / ".venv" / "bin" / "python"),
                environ={},
            )
        )

    def test_uvx_launcher_writes_durable_uvx_command_and_copies_skill(self) -> None:
        cmd, args, env, ephemeral = resolve_mcp_launcher(
            backend="live",
            python_executable="/Users/alice/.cache/uv/archive-v0/ephem123/bin/python",
            environ={},
        )
        self.assertTrue(ephemeral)
        self.assertEqual(cmd, "uvx")
        self.assertEqual(
            args,
            ["--from", DEFAULT_UVX_FROM, "citelode-mcp", "--backend", "live"],
        )
        self.assertEqual(env, {})

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            codex_cfg = tmp / "codex" / "config.toml"
            codex_skills = tmp / "codex" / "skills"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_main(
                    [
                        "setup",
                        "codex",
                        "--uvx",
                        "--codex-config",
                        str(codex_cfg),
                        "--codex-skills-dir",
                        str(codex_skills),
                    ],
                    environ={"HOME": str(tmp), "OPENALEX_API_KEY": "secret"},
                )
            self.assertEqual(rc, 0)
            skill_dir = codex_skills / "citelode"
            self.assertFalse(skill_dir.is_symlink())
            self.assertTrue((skill_dir / "SKILL.md").is_file())
            cfg_text = codex_cfg.read_text(encoding="utf-8")
            self.assertIn('command = "uvx"', cfg_text)
            self.assertIn(DEFAULT_UVX_FROM, cfg_text)
            self.assertNotIn("secret", cfg_text)

    def test_upsert_codex_mcp_block_preserves_other_tables_and_never_leaks_api_key(self) -> None:
        existing = (
            'model = "gpt-5"\n\n'
            "[mcp_servers.other]\n"
            'command = "other-mcp"\n\n'
            "[mcp_servers.citelode]\n"
            'command = "/old/python"\n'
            'args = ["-m", "old"]\n\n'
            "[mcp_servers.citelode.env]\n"
            'PYTHONPATH = "/old"\n\n'
            "[profiles.work]\n"
            'approval_policy = "on-request"\n'
        )
        cmd, args, env, _ = resolve_mcp_launcher(
            backend="live",
            mailto="researcher@example.edu",
            use_uvx=False,
        )
        updated = upsert_codex_mcp_block(existing, cmd, args, env)
        self.assertIn('model = "gpt-5"', updated)
        self.assertIn("[mcp_servers.other]", updated)
        self.assertIn("[profiles.work]", updated)
        self.assertNotIn("/old/python", updated)
        self.assertIn("[mcp_servers.citelode]", updated)
        self.assertIn('CITELODE_OPENALEX_MAILTO = "researcher@example.edu"', updated)
        self.assertNotIn("OPENALEX_API_KEY", updated)

    def test_setup_claude_and_doctor_offline_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            claude_skills = tmp / "claude_home" / "skills"
            fake_claude = tmp / "fake_claude"
            fake_claude.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_claude.chmod(0o755)

            calls: list[list[str]] = []

            def fake_run(argv, **kwargs):
                calls.append(list(argv))
                return subprocess.CompletedProcess(argv, 0, stdout="added", stderr="")

            with (
                patch("src.cli.subprocess.run", side_effect=fake_run),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc_claude = cli_main(
                    [
                        "setup",
                        "claude",
                        "--scope",
                        "user",
                        "--claude-skills-dir",
                        str(claude_skills),
                    ],
                    environ={
                        "HOME": str(tmp),
                        "CITELODE_CLAUDE_BIN": str(fake_claude),
                        "OPENALEX_API_KEY": "must-not-be-written",
                    },
                )
            self.assertEqual(rc_claude, 0)
            self.assertTrue((claude_skills / "citelode" / "SKILL.md").is_file())
            self.assertEqual(len(calls), 2)
            self.assertNotIn("must-not-be-written", " ".join(calls[1]))

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_main(
                    ["doctor", "--backend", "fixture", "--json"],
                    environ={"HOME": str(tmp), "OPENALEX_API_KEY": "secret-token-xyz"},
                )
            self.assertEqual(rc, 0)
            raw = out.getvalue()
            self.assertNotIn("secret-token-xyz", raw)
            report = json.loads(raw)
            self.assertTrue(report["ok"])

    def test_install_skill_in_standalone_mode_copies_packaged_skill(self) -> None:
        with tempfile.TemporaryDirectory() as fake_site, tempfile.TemporaryDirectory() as home:
            fake_pkg_skill = Path(fake_site) / "_skill_data" / "SKILL.md"
            fake_pkg_skill.parent.mkdir(parents=True)
            fake_pkg_skill.write_text(bundled_skill_text(), encoding="utf-8")
            with patch("src.cli._WHEEL_SKILL_PATH", fake_pkg_skill):
                dest, mode = install_skill(
                    Path(home) / "skills",
                    project_root=Path(fake_site),
                )
            self.assertEqual(mode, "copy")
            self.assertTrue((dest / "SKILL.md").is_file())

    def test_doctor_live_probe_uses_isolated_temp_cache_not_existing_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            existing_cache = tmp / "existing_live.sqlite3"
            existing_cache.write_bytes(b"")
            captured: list[Path] = []

            class _FakeLive:
                def __init__(self, *, cache_path, **kwargs):
                    captured.append(Path(cache_path))

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return None

                def resolve_papers(self, ids):
                    return {ids[0]: object()}

            out = io.StringIO()
            with (
                patch("src.cli.LiveBackend", _FakeLive),
                contextlib.redirect_stdout(out),
            ):
                rc = cli_main(
                    ["doctor", "--backend", "live", "--live", "--json"],
                    environ={"HOME": str(tmp), "CITELODE_SQLITE_PATH": str(existing_cache)},
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(captured), 1)
            self.assertNotEqual(captured[0].resolve(), existing_cache.resolve())
            report = json.loads(out.getvalue())
            live_check = next(c for c in report["checks"] if c["name"] == "live_connectivity")
            self.assertEqual(live_check["status"], "OK")


if __name__ == "__main__":
    unittest.main()
