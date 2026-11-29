import json
import subprocess
from unittest.mock import patch

import pytest

from eval.run_agentic import (
    FIXTURE_CLOSED_LOOP_QUERIES,
    ConfigError,
    _build_isolated_mcp_server_spec,
    _parse_claude_stream_json_output,
    build_latin_square_work_items,
    evaluate_four_arms,
    run_host_cli_arm_task,
)
from src.config import load_settings


def _stream_stdout(*, citelode_connected: bool = False) -> str:
    rows = [
        {
            "type": "system",
            "subtype": "init",
            "tools": (
                ["WebSearch", "WebFetch", "mcp__citelode__search_and_cluster"]
                if citelode_connected
                else ["WebSearch", "WebFetch"]
            ),
            "mcp_servers": (
                [{"name": "citelode", "status": "connected"}] if citelode_connected else []
            ),
            "skills": [],
            "slash_commands": [],
        },
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "WebSearch",
                        "input": {"query": "singable lyrics melody"},
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_mcp",
                        "name": "mcp__citelode__search_and_cluster",
                        "input": {"queries": ["x"]},
                    }
                ]
            },
        },
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "search result text"}],
                    }
                ]
            },
        },
        {
            "type": "result",
            "is_error": False,
            "num_turns": 2,
            "result": '{"recommended_ids": [], "notes": "done"}',
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    ]
    return "\n".join(json.dumps(row) for row in rows)


def test_stream_parser_extracts_native_web_tool_events():
    parsed = _parse_claude_stream_json_output(_stream_stdout())
    assert parsed["final_text"].startswith('{"recommended_ids"')
    assert parsed["total_tokens"] == 15
    assert len(parsed["native_tool_events"]) == 1
    assert parsed["available_tools"] == ["WebSearch", "WebFetch"]
    assert parsed["mcp_servers"] == []
    ev = parsed["native_tool_events"][0]
    assert ev["tool_name"] == "WebSearch"
    assert ev["inputs"]["query"] == "singable lyrics melody"
    assert ev["payload_tokens"] > 0


def test_bare_agent_claude_command_is_web_native_without_mcp(tmp_path):
    fake_claude = tmp_path / "fake_claude"
    fake_claude.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_claude.chmod(0o755)
    captured = {}

    def _mock_proc(cmd, *, cwd, env, timeout_sec):
        captured["cmd"] = list(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=_stream_stdout(), stderr="")

    with patch("eval.run_agentic._invoke_host_subprocess", side_effect=_mock_proc):
        rec, tools = run_host_cli_arm_task(
            "claude",
            "bare_agent",
            FIXTURE_CLOSED_LOOP_QUERIES[0],
            load_settings(environ={}),
            tmp_path / "logs",
            model=None,
            max_turns=0,
            timeout_sec=None,
            environ={"CITELODE_CLAUDE_BIN": str(fake_claude)},
            system_prompt_text="product prompt",
            allow_native_web=True,
        )
    cmd = captured["cmd"]
    assert tools == ()
    assert "stream-json" in cmd
    assert "--restricted" not in cmd
    assert "--safe-mode" not in cmd
    assert "--disable-slash-commands" in cmd
    assert "WebSearch,WebFetch" in cmd
    assert not any(item.startswith("mcp__citelode__") for item in cmd)
    assert rec.native_tool_call_count == 1
    assert rec.native_tool_counts == {"WebSearch": 1}
    assert rec.tool_call_count == 1
    assert rec.error_or_failure_reason is None


def test_bare_agent_requires_product_native_mode(tmp_path):
    with pytest.raises(ConfigError, match="bare_agent"):
        evaluate_four_arms(
            arms=["bare_agent"],
            backend_spec="fixture",
            driver="claude",
            log_dir=tmp_path / "logs",
            output_dir=tmp_path / "out",
            environ={},
        )


def test_live_cache_can_be_isolated_per_session(tmp_path):
    settings = load_settings(
        environ={"CITELODE_BACKEND": "live", "CITELODE_SQLITE_PATH": "data/cache/base.sqlite3"}
    )
    _cmd, _args, env, _tools = _build_isolated_mcp_server_spec(
        "ours_full",
        FIXTURE_CLOSED_LOOP_QUERIES[0],
        settings,
        tmp_path,
        "session_x",
        {"CITELODE_LIVE_CACHE_ISOLATION": "per-session"},
    )
    assert env["CITELODE_SQLITE_PATH"].endswith("live_caches/session_x.sqlite3")


def test_ours_full_product_prompt_includes_citelode_skill(tmp_path):
    fake_claude = tmp_path / "fake_claude"
    fake_claude.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_claude.chmod(0o755)
    captured = {}

    def _mock_proc(cmd, *, cwd, env, timeout_sec):
        captured["cmd"] = list(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=_stream_stdout(citelode_connected=True), stderr="")

    with patch("eval.run_agentic._invoke_host_subprocess", side_effect=_mock_proc):
        run_host_cli_arm_task(
            "claude",
            "ours_full",
            FIXTURE_CLOSED_LOOP_QUERIES[0],
            load_settings(environ={"CITELODE_BACKEND": "fixture"}),
            tmp_path / "logs",
            model=None,
            max_turns=0,
            timeout_sec=None,
            environ={"CITELODE_CLAUDE_BIN": str(fake_claude)},
            system_prompt_text="shared base prompt",
            allow_native_web=True,
        )
    cmd = captured["cmd"]
    prompt_arg = cmd[cmd.index("--system-prompt") + 1]
    assert "shared base prompt" in prompt_arg
    assert "Installed CiteLode Product Skill" in prompt_arg
    assert "search_and_cluster" in prompt_arg
    allowed_arg = cmd[cmd.index("--allowedTools") + 1]
    assert "mcp__citelode__search_and_cluster" in allowed_arg


def test_latin_square_interleaves_arms_within_tasks():
    tasks = FIXTURE_CLOSED_LOOP_QUERIES[:3]
    items = build_latin_square_work_items(["bare_agent", "ours_full"], tasks, 1)
    assert [(item[1], item[3].task_id) for item in items] == [
        ("bare_agent", tasks[0].task_id),
        ("ours_full", tasks[0].task_id),
        ("ours_full", tasks[1].task_id),
        ("bare_agent", tasks[1].task_id),
        ("bare_agent", tasks[2].task_id),
        ("ours_full", tasks[2].task_id),
    ]
