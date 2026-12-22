"""Keep every test off the network and off real spending, whatever the shell or .env says."""

from __future__ import annotations

import pytest

from quielq_agent.servers.common import FAKE_TOOL_STAGES


@pytest.fixture(autouse=True)
def fake_tool_stages(monkeypatch):
    monkeypatch.setenv("QA_TOOL_STAGES", FAKE_TOOL_STAGES)
    for key in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(key, raising=False)
