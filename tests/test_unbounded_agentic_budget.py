import json
import subprocess
from unittest.mock import patch

from eval.run_agentic import (
    FIXTURE_CLOSED_LOOP_QUERIES,
    evaluate_four_arms,
    run_host_cli_arm_task,
)
from src.config import load_settings


def test_unbounded_host_command_omits_max_turns_and_disables_wall_timeout(tmp_path):
    fake_claude = tmp_path / "fake_claude"
    fake_claude.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_claude.chmod(0o755)
    captured = {}

    def _mock_proc(cmd, *, cwd, env, timeout_sec):
        captured["cmd"] = list(cmd)
        captured["timeout_sec"] = timeout_sec
        stdout = json.dumps(
            {
                "type": "result",
                "is_error": False,
                "num_turns": 1,
                "result": '{"recommended_ids": [], "notes": "no candidates"}',
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    with patch("eval.run_agentic._invoke_host_subprocess", side_effect=_mock_proc):
        run_host_cli_arm_task(
            "claude",
            "ours_full",
            FIXTURE_CLOSED_LOOP_QUERIES[0],
            load_settings(group="ours_full", environ={}),
            tmp_path / "logs",
            model=None,
            max_turns=0,
            timeout_sec=None,
            environ={"CITELODE_CLAUDE_BIN": str(fake_claude)},
            system_prompt_text="unbounded test prompt",
        )

    assert "--max-turns" not in captured["cmd"]
    assert captured["timeout_sec"] is None


def test_unbounded_budget_policy_is_recorded(tmp_path):
    report = evaluate_four_arms(
        arms=["ours_full"],
        backend_spec="fixture",
        driver="scripted",
        log_dir=tmp_path / "logs",
        output_dir=tmp_path / "out",
        environ={},
        max_turns=0,
        timeout_sec=0,
    )
    assert report["max_turns"] is None
    assert report["timeout_sec"] is None
    assert report["budget_policy"] == "unbounded_agentic_budget"


def test_negative_budget_values_are_rejected(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="max_turns"):
        evaluate_four_arms(
            arms=["ours_full"],
            backend_spec="fixture",
            driver="scripted",
            log_dir=tmp_path / "logs",
            output_dir=tmp_path / "out",
            environ={},
            max_turns=-1,
        )
    with pytest.raises(ValueError, match="timeout_sec"):
        evaluate_four_arms(
            arms=["ours_full"],
            backend_spec="fixture",
            driver="scripted",
            log_dir=tmp_path / "logs2",
            output_dir=tmp_path / "out2",
            environ={},
            timeout_sec=-1,
        )
