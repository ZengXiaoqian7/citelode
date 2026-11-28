from eval.run_cold_start import run_task


def test_empty_cache_no_retries_attempts_and_failure_preserved():
    calls = []

    def fail(url, headers, timeout):
        calls.append(url)
        raise OSError("secret must not be logged")

    ticks = iter([10.0, 12.5])
    result = run_task("q4", http_limit=3, transport=fail, clock=lambda: next(ticks))
    assert result["elapsed_seconds"] == 2.5
    assert result["status"] == "failed"
    assert result["http_attempts"] == 1 == len(calls)
    assert result["candidates"] == []
    assert "secret" not in str(result)
