from eval.run_e4_pool_audit import exact_signflip_p, score_runs, web_pdf_candidate


def test_exact_signflip_extremes():
    assert exact_signflip_p([1.0, 1.0, 1.0]) == 0.25
    assert exact_signflip_p([0.0, 0.0, 0.0]) == 1.0


def test_score_runs_task_level_precision_and_delta():
    summary = {
        "runs": [
            {"task_id": "t1", "arm": "bare_agent", "recommended_ids": ["a", "b"], "elapsed_ms": 10, "api_total_tokens": 100, "api_cost_usd": 1.0, "tool_call_count": 2},
            {"task_id": "t1", "arm": "ours_full", "recommended_ids": ["a", "c"], "elapsed_ms": 20, "api_total_tokens": 200, "api_cost_usd": 2.0, "tool_call_count": 1},
        ]
    }
    class Task:
        task_id = "t1"
    judgments = {
        ("t1", "a"): {"verdict": "STRICT_VALID"},
        ("t1", "b"): {"verdict": "PARTIAL_ONLY"},
        ("t1", "c"): {"verdict": "MISATTRIBUTION_TRAP"},
    }
    scored = score_runs(summary, [Task()], judgments, {"a": "a", "b": "b", "c": "c"})
    assert scored["arms"]["bare_agent"]["mean_strict_precision"] == 0.5
    assert scored["arms"]["ours_full"]["mean_strict_precision"] == 0.5
    assert scored["arms"]["ours_full"]["mean_trap_rate"] == 0.5
    assert scored["comparison"]["n_tasks"] == 1
    assert scored["comparison"]["precision_delta_mean"] == 0.0
    assert scored["comparison"]["tool_call_delta_mean"] == -1.0


def test_web_pdf_candidate_resolution():
    assert web_pdf_candidate("aclanthology:D12-1048") == ("acl", "https://aclanthology.org/D12-1048.pdf")
    assert web_pdf_candidate("https://aclanthology.org/2024.eacl-srw.22") == ("acl", "https://aclanthology.org/2024.eacl-srw.22.pdf")
    assert web_pdf_candidate("ceur-ws:Vol-1365/paper6") == ("ceur", "https://ceur-ws.org/Vol-1365/paper6.pdf")
    assert web_pdf_candidate("oa:W123") is None
