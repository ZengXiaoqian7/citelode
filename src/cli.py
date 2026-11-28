"""Unified CiteLode CLI (`citelode setup`, `citelode doctor`, `citelode mcp`, `citelode inspector`).

Provides zero-friction host integration for Claude Code and OpenAI Codex CLI alongside
environment/storage health checks. Automatically detects ephemeral `uvx` environments so host
configurations always receive durable launcher commands, and never writes `OPENALEX_API_KEY`
into host config files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from src.backends.fixture_backend import FixtureBackend
from src.backends.live_backend import LiveBackend
from src.config import (
    PROJECT_ROOT,
    ConfigError,
    is_source_checkout,
    load_settings,
)
from src.servers._runtime import has_mcp_sdk
from src.servers.ours_mcp import OursMCPService

DEFAULT_UVX_FROM = "git+https://github.com/ZengXiaoqian7/citelode"
_WHEEL_SKILL_PATH = Path(__file__).resolve().parent / "_skill_data" / "SKILL.md"
_TABLE_HEADER_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")


def bundled_skill_text(project_root: Optional[Path] = None) -> str:
    """Return canonical `SKILL.md` text from source checkout or packaged wheel data."""
    root = (project_root or PROJECT_ROOT).resolve()
    repo_skill = root / "skills" / "citelode" / "SKILL.md"
    if repo_skill.is_file():
        return repo_skill.read_text(encoding="utf-8")
    if _WHEEL_SKILL_PATH.is_file():
        return _WHEEL_SKILL_PATH.read_text(encoding="utf-8")
    raise FileNotFoundError("CiteLode SKILL.md asset is missing from installation")


def is_ephemeral_uv_env(
    python_executable: Optional[str | Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> bool:
    """Detect whether `python_executable` runs inside a transient `uvx` cache environment.

    Uses lexical absolute paths (`os.path.abspath`, never `.resolve()`) so venv `bin/python`
    symlinks are not chased out of `uv/archive-v0` or `uv/environments-v2` into base CPython.
    Persistent `uv tool install` environments (`uv/tools/...`) return `False`.
    """
    env = dict(os.environ if environ is None else environ)
    candidates = [os.path.abspath(os.path.expanduser(str(python_executable or sys.executable)))]
    if python_executable is None:
        candidates.append(os.path.abspath(sys.prefix))

    uv_cache = env.get("UV_CACHE_DIR", "").strip()
    norm_uv_cache = (
        os.path.abspath(os.path.expanduser(uv_cache)).replace("\\", "/").lower().rstrip("/")
        if uv_cache
        else ""
    )

    for raw in candidates:
        norm = raw.replace("\\", "/").lower()
        if "/uv/tools/" in norm:
            return False
        if (
            "/uv/archive-v" in norm
            or "/uv/environments-v" in norm
            or "/caches/uv/" in norm
            or "/.cache/uv/" in norm
        ):
            return True
        if norm_uv_cache and (norm == norm_uv_cache or norm.startswith(norm_uv_cache + "/")):
            return True
    return False


def install_skill(
    skills_root: str | Path,
    *,
    copy_files: bool = False,
    project_root: Optional[Path] = None,
) -> tuple[Path, str]:
    """Install `citelode/SKILL.md` into `skills_root` via symlink (repo) or durable copy."""
    root = (project_root or PROJECT_ROOT).resolve()
    repo_skill_dir = root / "skills" / "citelode"
    target_parent = Path(skills_root).expanduser()
    target_parent.mkdir(parents=True, exist_ok=True)
    dest = target_parent / "citelode"

    if not copy_files and is_source_checkout(root) and (repo_skill_dir / "SKILL.md").is_file():
        if dest.is_symlink() or dest.is_file():
            dest.unlink()
        if not dest.exists():
            try:
                dest.symlink_to(repo_skill_dir, target_is_directory=True)
                return dest, "symlink"
            except OSError:
                pass

    if dest.is_symlink() or dest.is_file():
        dest.unlink()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "SKILL.md").write_text(bundled_skill_text(root), encoding="utf-8")
    return dest, "copy"


def resolve_mcp_launcher(
    *,
    backend: str = "live",
    mailto: Optional[str] = None,
    snapshot_dir: Optional[str | Path] = None,
    config_path: Optional[str | Path] = None,
    cache_path: Optional[str | Path] = None,
    log_dir: Optional[str | Path] = None,
    python_executable: Optional[str | Path] = None,
    project_root: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
    use_uvx: Optional[bool] = None,
    uvx_from: str = DEFAULT_UVX_FROM,
) -> tuple[str, list[str], dict[str, str], bool]:
    """Build `(command, args, env, ephemeral_uvx)` for `citelode` MCP server."""
    root = (project_root or PROJECT_ROOT).resolve()
    py_exe = Path(os.path.abspath(os.path.expanduser(str(python_executable or sys.executable))))
    ephemeral = (
        bool(use_uvx)
        if use_uvx is not None
        else is_ephemeral_uv_env(python_executable=py_exe, environ=environ)
    )

    srv_args: list[str] = ["--backend", backend]
    if snapshot_dir:
        srv_args.extend(["--snapshot-dir", str(Path(snapshot_dir).expanduser().resolve())])
    if config_path:
        srv_args.extend(["--config", str(Path(config_path).expanduser().resolve())])
    if log_dir:
        srv_args.extend(["--log-dir", str(Path(log_dir).expanduser().resolve())])

    env: dict[str, str] = {}
    if mailto and mailto.strip():
        env["CITELODE_OPENALEX_MAILTO"] = mailto.strip()
    if cache_path:
        env["CITELODE_SQLITE_PATH"] = str(Path(cache_path).expanduser().resolve())

    if ephemeral:
        return "uvx", ["--from", uvx_from, "citelode-mcp", *srv_args], env, True

    bin_name = "citelode-mcp.exe" if os.name == "nt" else "citelode-mcp"
    sibling_script = py_exe.parent / bin_name
    if sibling_script.is_file():
        return str(sibling_script), srv_args, env, False

    if is_source_checkout(root):
        env.setdefault("PYTHONPATH", str(root))
    return str(py_exe), ["-m", "src.servers.ours_mcp", *srv_args], env, False


def render_codex_mcp_block(
    command: str,
    args: Sequence[str],
    env: Mapping[str, str],
) -> str:
    """Render a TOML `[mcp_servers.citelode]` block with safe string escaping."""
    args_literal = ", ".join(json.dumps(str(a), ensure_ascii=False) for a in args)
    lines = [
        "[mcp_servers.citelode]",
        f"command = {json.dumps(command, ensure_ascii=False)}",
        f"args = [{args_literal}]",
        "startup_timeout_sec = 20",
        "tool_timeout_sec = 120",
    ]
    if env:
        lines.append("")
        lines.append("[mcp_servers.citelode.env]")
        for key in sorted(env):
            lines.append(f"{key} = {json.dumps(str(env[key]), ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def upsert_codex_mcp_block(
    existing_toml: str,
    command: str,
    args: Sequence[str],
    env: Mapping[str, str],
) -> str:
    """Insert or replace `[mcp_servers.citelode]` (+ `.env`) while preserving other tables."""
    kept: list[str] = []
    skipping = False
    for line in existing_toml.splitlines():
        matched = _TABLE_HEADER_RE.match(line)
        if matched:
            header = matched.group(1).strip()
            skipping = header == "mcp_servers.citelode" or header.startswith(
                "mcp_servers.citelode."
            )
        if not skipping:
            kept.append(line)

    while kept and not kept[-1].strip():
        kept.pop()

    block = render_codex_mcp_block(command, args, env)
    if not kept:
        return block
    return "\n".join(kept) + "\n\n" + block


def format_claude_add_command(
    command: str,
    args: Sequence[str],
    env: Mapping[str, str],
    *,
    scope: str = "user",
    claude_bin: str = "claude",
) -> list[str]:
    """Build `claude mcp add` argv list."""
    cmd = [claude_bin, "mcp", "add", "--scope", scope, "citelode"]
    for key in sorted(env):
        cmd.extend(["-e", f"{key}={env[key]}"])
    cmd.extend(["--", command, *args])
    return cmd


def _shell_preview(argv: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(x)) for x in argv)


def _setup_command(
    args: argparse.Namespace,
    *,
    environ: Mapping[str, str],
) -> int:
    if args.backend == "snapshot" and not args.snapshot_dir:
        print("Error: --backend snapshot requires --snapshot-dir.", file=sys.stderr)
        return 2

    mailto = (
        args.mailto
        if args.mailto is not None
        else (environ.get("CITELODE_OPENALEX_MAILTO", "").strip() or None)
    )
    command, srv_args, env_vars, ephemeral_uvx = resolve_mcp_launcher(
        backend=args.backend,
        mailto=mailto,
        snapshot_dir=args.snapshot_dir,
        config_path=args.config,
        cache_path=args.cache_path,
        log_dir=args.log_dir,
        environ=environ,
        use_uvx=True if args.uvx else None,
        uvx_from=args.uvx_from,
    )
    force_copy_skill = bool(args.copy_skill or ephemeral_uvx)

    targets = ("claude", "codex") if args.target == "all" else (args.target,)
    home = Path(environ.get("HOME") or Path.home()).expanduser()

    for target in targets:
        if target == "claude":
            skills_root = (
                Path(args.claude_skills_dir).expanduser()
                if args.claude_skills_dir
                else (home / ".claude" / "skills")
            )
            claude_bin = environ.get("CITELODE_CLAUDE_BIN", "").strip() or shutil.which("claude")
            add_argv = format_claude_add_command(
                command,
                srv_args,
                env_vars,
                scope=args.scope,
                claude_bin=claude_bin or "claude",
            )
            if args.dry_run:
                print(f"[DRY-RUN] Claude skill target: {skills_root / 'citelode'}")
                print(f"[DRY-RUN] {_shell_preview(add_argv)}")
                continue

            dest, mode = install_skill(skills_root, copy_files=force_copy_skill)
            print(f"[OK] Installed Claude `/citelode` skill ({mode}): {dest}")
            if not claude_bin:
                print(
                    "[WARN] 'claude' CLI not found on PATH. Run once installed:\n  "
                    + _shell_preview(add_argv)
                )
                continue

            subprocess.run(
                [claude_bin, "mcp", "remove", "--scope", args.scope, "citelode"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            completed = subprocess.run(add_argv, capture_output=True, text=True, check=False)
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "").strip()
                print(
                    f"[FAIL] `claude mcp add` exited with {completed.returncode}: {detail}",
                    file=sys.stderr,
                )
                return 1
            print(f"[OK] Registered MCP server 'citelode' in Claude Code (scope={args.scope}).")

        elif target == "codex":
            skills_root = (
                Path(args.codex_skills_dir).expanduser()
                if args.codex_skills_dir
                else (home / ".codex" / "skills")
            )
            codex_cfg = (
                Path(args.codex_config).expanduser()
                if args.codex_config
                else (home / ".codex" / "config.toml")
            )
            existing = codex_cfg.read_text(encoding="utf-8") if codex_cfg.is_file() else ""
            updated = upsert_codex_mcp_block(existing, command, srv_args, env_vars)
            if args.dry_run:
                print(f"[DRY-RUN] Codex skill target: {skills_root / 'citelode'}")
                print(
                    f"[DRY-RUN] Codex config ({codex_cfg}):\n"
                    + render_codex_mcp_block(command, srv_args, env_vars).rstrip()
                )
                continue

            dest, mode = install_skill(skills_root, copy_files=force_copy_skill)
            codex_cfg.parent.mkdir(parents=True, exist_ok=True)
            codex_cfg.write_text(updated, encoding="utf-8")
            print(f"[OK] Installed Codex `$citelode` skill ({mode}): {dest}")
            print(f"[OK] Updated `[mcp_servers.citelode]` in {codex_cfg}")

    return 0


def _check_writable_parent(path: Path) -> bool:
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return os.access(probe, os.W_OK)


def _inspect_sqlite_cache(cache_path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "exists": cache_path.is_file(),
        "writable": _check_writable_parent(cache_path),
    }
    if cache_path.is_file():
        info["size_bytes"] = cache_path.stat().st_size
        try:
            conn = sqlite3.connect(cache_path.as_uri() + "?mode=ro", uri=True)
            try:
                row = conn.execute(
                    "SELECT COUNT(*) FROM live_cache WHERE namespace='papers'"
                ).fetchone()
                info["cached_papers"] = int(row[0]) if row else 0
            finally:
                conn.close()
        except sqlite3.Error:
            info["cached_papers"] = None
    return info


def run_doctor(
    args: argparse.Namespace,
    *,
    environ: Mapping[str, str],
) -> tuple[int, dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    failed = False

    def record(name: str, status: str, detail: str, **extra: Any) -> None:
        nonlocal failed
        if status == "FAIL":
            failed = True
        checks.append({"name": name, "status": status, "detail": detail, **extra})

    try:
        settings = load_settings(
            args.config,
            environ=environ,
            overrides={
                "backend.mode": args.backend,
                "backend.snapshot_dir": args.snapshot_dir,
            },
        )
        manifest = settings.to_manifest()
        record(
            "config",
            "OK",
            f"mode={settings.backend.mode}, section_weighting={settings.section_weighting}",
            runtime=manifest,
        )
    except ConfigError as exc:
        record("config", "FAIL", str(exc))
        return 1, {"ok": False, "checks": checks}

    sdk_label = "official mcp SDK" if has_mcp_sdk() else "zero-dep JSON-RPC stdio fallback"
    record("mcp_transport", "OK", sdk_label, has_mcp_sdk=has_mcp_sdk())

    if settings.backend.mode == "snapshot":
        snap_db = (
            settings.backend.snapshot_dir / "snapshot.sqlite3"
            if settings.backend.snapshot_dir
            else None
        )
        if snap_db and snap_db.is_file():
            size_mb = snap_db.stat().st_size / (1024 * 1024)
            record("storage", "OK", f"snapshot ready ({size_mb:.1f} MiB): {snap_db}")
        else:
            record("storage", "FAIL", f"snapshot.sqlite3 not found: {snap_db}")
    else:
        cache_info = _inspect_sqlite_cache(settings.backend.cache_path)
        log_ok = _check_writable_parent(settings.log_dir)
        if cache_info["writable"] and log_ok:
            if cache_info["exists"]:
                mb = cache_info["size_bytes"] / (1024 * 1024)
                papers = cache_info.get("cached_papers")
                p_str = f", {papers} cached papers" if papers is not None else ""
                detail = f"cache={settings.backend.cache_path} ({mb:.1f} MiB{p_str})"
            else:
                detail = f"cache={settings.backend.cache_path} (will be created on first query)"
            record("storage", "OK", detail, cache=cache_info, log_dir=str(settings.log_dir))
        else:
            record(
                "storage",
                "FAIL",
                f"unwritable cache ({settings.backend.cache_path}) or log_dir ({settings.log_dir})",
            )

    if settings.backend.mode == "live":
        if settings.backend.mailto or settings.openalex_api_key:
            polite = []
            if settings.backend.mailto:
                polite.append("mailto configured")
            if settings.openalex_api_key:
                polite.append("OPENALEX_API_KEY set")
            record("openalex_pool", "OK", ", ".join(polite))
        else:
            record(
                "openalex_pool",
                "INFO",
                "anonymous pool ready (optional: set CITELODE_OPENALEX_MAILTO or OPENALEX_API_KEY)",
            )

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            svc = OursMCPService(FixtureBackend(), log_dir=Path(tmpdir), session_id="doctor")
            tool_names = [t.name for t in svc.registered_tools()]
        skill_len = len(bundled_skill_text())
        record(
            "tools_and_skill",
            "OK",
            f"tools={tool_names}, SKILL.md={skill_len} chars",
            tools=tool_names,
        )
    except Exception as exc:
        record("tools_and_skill", "FAIL", str(exc))

    home = Path(environ.get("HOME") or Path.home()).expanduser()
    claude_skill = (home / ".claude" / "skills" / "citelode" / "SKILL.md").is_file()
    codex_skill = (home / ".codex" / "skills" / "citelode" / "SKILL.md").is_file()
    record(
        "host_skills",
        "OK" if (claude_skill or codex_skill) else "INFO",
        f"claude={'installed' if claude_skill else 'not linked'}, "
        f"codex={'installed' if codex_skill else 'not linked'}",
        claude_skill=claude_skill,
        codex_skill=codex_skill,
    )

    if args.live:
        t0 = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                probe_cache = (
                    settings.backend.cache_path
                    if settings.backend.cache_path.is_file()
                    else Path(tmpdir) / "probe.sqlite3"
                )
                with LiveBackend(
                    cache_path=probe_cache,
                    mailto=settings.backend.mailto,
                    api_key=settings.openalex_api_key,
                    timeout=10,
                    max_retries=1,
                ) as live:
                    resolved = live.resolve_papers(["oa:W2741809807"])
            ms = (time.perf_counter() - t0) * 1000.0
            if "oa:W2741809807" in resolved:
                record("live_connectivity", "OK", f"OpenAlex reachable ({ms:.0f} ms)")
            else:
                record("live_connectivity", "FAIL", "OpenAlex returned empty work response")
        except Exception as exc:
            record("live_connectivity", "FAIL", f"Live probe failed: {exc}")

    return (1 if failed else 0), {"ok": not failed, "checks": checks}


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "mcp":
        from src.servers.ours_mcp import main as mcp_main

        mcp_main(raw_argv[1:])
        return 0
    if raw_argv and raw_argv[0] == "inspector":
        from inspector_ui.server import main as inspector_main

        return inspector_main(raw_argv[1:])

    parser = argparse.ArgumentParser(
        prog="citelode",
        description="CiteLode host setup, health diagnostics, and server launcher.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser(
        "setup",
        help="Register CiteLode MCP server and install SKILL.md for Claude Code or Codex CLI.",
    )
    p_setup.add_argument(
        "target",
        choices=("claude", "codex", "all"),
        help="Target host agent CLI to configure.",
    )
    p_setup.add_argument(
        "--backend",
        choices=("live", "snapshot", "fixture"),
        default="live",
        help="Backend mode to mount (default: live).",
    )
    p_setup.add_argument(
        "--mailto",
        default=None,
        help="Optional contact email for OpenAlex polite pool (sets CITELODE_OPENALEX_MAILTO).",
    )
    p_setup.add_argument("--snapshot-dir", default=None, help="Snapshot directory for snapshot mode.")
    p_setup.add_argument("--config", default=None, help="Optional explicit runtime TOML path.")
    p_setup.add_argument("--cache-path", default=None, help="Optional explicit SQLite cache path.")
    p_setup.add_argument("--log-dir", default=None, help="Optional explicit trace log directory.")
    p_setup.add_argument(
        "--scope",
        choices=("user", "local", "project"),
        default="user",
        help="Claude Code MCP scope (default: user).",
    )
    p_setup.add_argument(
        "--uvx",
        action="store_true",
        help="Force durable `uvx --from ... citelode-mcp` launcher in host configuration.",
    )
    p_setup.add_argument(
        "--uvx-from",
        default=DEFAULT_UVX_FROM,
        help=f"Package source passed to `uvx --from` (default: {DEFAULT_UVX_FROM}).",
    )
    p_setup.add_argument("--codex-config", default=None, help="Override `~/.codex/config.toml` path.")
    p_setup.add_argument("--claude-skills-dir", default=None, help=argparse.SUPPRESS)
    p_setup.add_argument("--codex-skills-dir", default=None, help=argparse.SUPPRESS)
    p_setup.add_argument(
        "--copy-skill",
        action="store_true",
        help="Copy SKILL.md instead of creating a symlink.",
    )
    p_setup.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configuration actions without modifying files.",
    )

    p_doc = sub.add_parser(
        "doctor",
        help="Verify CiteLode configuration, cache storage, MCP tools, and optional live access.",
    )
    p_doc.add_argument("--config", default=None, help="Optional explicit runtime TOML path.")
    p_doc.add_argument(
        "--backend",
        choices=("fixture", "snapshot", "live"),
        default=None,
        help="Backend mode override for health check.",
    )
    p_doc.add_argument("--snapshot-dir", default=None, help="Snapshot directory override.")
    p_doc.add_argument(
        "--live",
        action="store_true",
        help="Perform a lightweight live OpenAlex connectivity check.",
    )
    p_doc.add_argument("--json", action="store_true", help="Print structured JSON report.")

    sub.add_parser("mcp", help="Run the CiteLode stdio MCP server (alias for `citelode-mcp`).")
    sub.add_parser(
        "inspector",
        help="Start the local trace & graph inspector UI (alias for `citelode-inspector`).",
    )

    args = parser.parse_args(raw_argv)
    env_map = dict(os.environ if environ is None else environ)

    if args.command == "setup":
        return _setup_command(args, environ=env_map)

    if args.command == "doctor":
        code, report = run_doctor(args, environ=env_map)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            for item in report["checks"]:
                print(f"[{item['status']:4s}] {item['name']}: {item['detail']}")
        return code

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
