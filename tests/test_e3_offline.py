import json
import subprocess
from unittest.mock import patch

from eval.run_agentic import (
    FIXTURE_CLOSED_LOOP_QUERIES,
    _parse_claude_cli_output,
    evaluate_four_arms,
    run_host_cli_arm_task,
)
from src.backends.fixture_backend import FixtureBackend
from src.config import load_settings
from src.servers.ours_mcp import OursMCPService


def test_returned_model_and_full_answer_and_real_tool_text_persisted(tmp_path):
    tmp_path = tmp_path / "host-中文-é"
    tmp_path.mkdir()
    answer = "Full final text\n" + json.dumps({"recommended_ids": ["oa:W_H2O_CONF"]})
    payload = {
        "type": "result",
        "result": answer,
        "modelUsage": {"claude-real-version": {"outputTokens": 10}},
    }
    assert _parse_claude_cli_output(json.dumps(payload))["model_id"] == "claude-real-version"
    rows = []

    def invoke(argv, **kwargs):
        with open(argv[argv.index("--mcp-config") + 1], encoding="utf-8") as stream:
            cfg = json.load(stream)
        args = cfg["mcpServers"]["citelode"]["args"]
        sid = args[args.index("--session-id") + 1]
        service = OursMCPService(FixtureBackend(), log_dir=tmp_path, session_id=sid)
        service.locate_evidence(["oa:W_H2O_CONF"], ["training-free"])
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    with (
        patch("eval.run_agentic.resolve_host_cli_binary", return_value="/offline/claude"),
        patch("eval.run_agentic._invoke_host_subprocess", side_effect=invoke),
        patch(
            "eval.run_agentic._collect_audit_rows", side_effect=AssertionError("posthoc forbidden")
        ),
    ):
        record, _ = run_host_cli_arm_task(
            "claude",
            "b1",
            FIXTURE_CLOSED_LOOP_QUERIES[0],
            load_settings(environ={}),
            tmp_path,
            model="requested-alias",
            max_turns=1,
            audit_rows=rows,
            environ={},
        )
    assert record.error_or_failure_reason is None, record.error_or_failure_reason
    assert record.final_text == answer and record.model_id == "claude-real-version"
    with open(record.run_artifact_path, encoding="utf-8") as stream:
        saved = json.load(stream)
    assert saved["final_text"] == answer and saved["tool_events"][0]["output_text"]
    assert rows == []


def test_repeats_counted_and_legacy_four_arms_retained(tmp_path):
    report = evaluate_four_arms(
        arms=["b0", "b1", "ours_full"],
        backend_spec="fixture",
        driver="scripted",
        tasks=FIXTURE_CLOSED_LOOP_QUERIES[:1],
        log_dir=tmp_path / "logs",
        output_dir=tmp_path / "output",
        environ={},
        repeats=2,
        neutral_system_prompt=True,
    )
    assert len(report["runs"]) == 6 and report["repeats"] == 2
    assert {r["repeat_index"] for r in report["runs"]} == {0, 1}


def test_snapshot_task_guard_crosses_real_mcp_argv_boundary(tmp_path):
    from dataclasses import replace

    from eval.build_refcompletion import SnapshotWriter
    from eval.run_agentic import _build_isolated_mcp_server_spec, _instantiate_task_backend
    from src.contracts import PaperNode

    writer = SnapshotWriter(tmp_path / "snapshot")
    writer.paper(PaperNode("oa:W1", "Hidden", pub_date="2025-01-01"))
    writer.close()
    settings = load_settings(
        environ={},
        overrides={"backend.mode": "snapshot", "backend.snapshot_dir": str(tmp_path / "snapshot")},
    )
    task = replace(
        FIXTURE_CLOSED_LOOP_QUERIES[0], target_paper_id="oa:W1", cutoff_date="2025-01-01"
    )
    backend, _ = _instantiate_task_backend(settings, task)
    assert not backend.resolve_papers(["oa:W1"])
    backend.close()
    _, argv, env, _ = _build_isolated_mcp_server_spec(
        "b0", task, settings, tmp_path, "bound", {"OPENALEX_API_KEY": "secret"}
    )
    assert argv[argv.index("--target-paper-id") + 1] == "oa:W1"
    assert argv[argv.index("--cutoff-date") + 1] == "2025-01-01"
    assert "OPENALEX_API_KEY" not in env
