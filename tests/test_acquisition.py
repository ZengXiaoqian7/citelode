from contextlib import contextmanager
from unittest.mock import patch

import pytest

from eval.acquisition import HTTPBudget
from src.backends import live_http
from src.backends.live_http import HTTPResponse


def test_budget_injected_slots_user_agent_redirect_and_secret_safety():
    slots = []
    seen = []

    @contextmanager
    def slot(url):
        slots.append(url)
        yield

    def transport(url, headers, timeout):
        seen.append(headers)
        if len(seen) == 1:
            return HTTPResponse(302, b"", {"Location": "https://arxiv.org/html/123"}, url)
        return HTTPResponse(200, b"{}", {}, url)

    b = HTTPBudget(2, transport=transport, slot=slot, mailto="research@example.org")
    b("https://api.openalex.org/works", {"Authorization": "Bearer not-for-logs"}, 1)
    assert len(slots) == 2
    assert all(h["User-Agent"] == "CiteLode/0.1 (mailto:research@example.org)" for h in seen)
    assert "Authorization" not in seen[1]
    assert "not-for-logs" not in str(b.records)
    with pytest.raises(RuntimeError):
        b("https://api.openalex.org/works", {}, 1)
    assert len(slots) == 2


def test_default_host_pacing_without_real_sleep(monkeypatch):
    ticks = [0.0]
    observed = []
    monkeypatch.setenv("CITELODE_OPENALEX_MAILTO", "lab@example.org")

    def transport(url, headers, timeout):
        observed.append(ticks[0])
        assert headers["User-Agent"].endswith("(mailto:lab@example.org)")
        return HTTPResponse(200, b"{}", {}, url)

    with (
        patch.dict(live_http._LAST_REQUEST, {}, clear=True),
        patch("src.backends.live_http.time.monotonic", side_effect=lambda: ticks[0]),
        patch(
            "src.backends.live_http.time.sleep",
            side_effect=lambda delay: ticks.__setitem__(0, ticks[0] + delay),
        ),
    ):
        b = HTTPBudget(7, transport=transport)
        for host in [
            "api.openalex.org",
            "api.openalex.org",
            "export.arxiv.org",
            "export.arxiv.org",
            "arxiv.org",
            "arxiv.org",
            "ar5iv.labs.arxiv.org",
        ]:
            b("https://" + host + "/works", {}, 1)
    assert observed == pytest.approx([0.0, 0.12, 0.12, 3.12, 3.12, 4.12, 4.12])
