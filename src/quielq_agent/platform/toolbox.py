"""The tools an agent can call: the MCP task servers and the fleet's own Python tools.

Each MCP server is a separate process holding only the keys it needs. Servers start on first use
and are shared by every chat with the same document scope, which keeps an 8 GB Mac comfortable.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError

from quielq_agent.config import PROJECT_ROOT, AgentConfig
from quielq_agent.platform.settings import Settings
from quielq_agent.tools import ToolContext, ToolRegistry

SERVERS = {name: f"quielq_agent.servers.tasks.{name}.server"
           for name in ("clock", "notes", "knowledge", "docs", "workspace", "comms")}  # fmt: skip
SCOPED = {"docs", "workspace"}  # both read documents, so both enforce an agent's scope
SECRET_ENDINGS = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")
SERVER_SECRETS = {
    "knowledge": {"TAVILY_API_KEY"},
    "docs": {"ANTHROPIC_API_KEY"},  # only for the scanned page reader, off by default
    "comms": {"QA_PHONE_BRIDGE_TOKEN"},
    "workspace": {"QA_PAGES_TOKEN"},
}
PUBLISH_TOOLS = {"publish_site", "open_published_site"}
CLOSE_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    hints: dict[str, Any] | None = None
    server: str | None = None  # None for the fleet's own Python tools

    def for_model(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.schema}


@dataclass
class ToolResult:
    text: str
    failed: bool = False


@dataclass
class AgentTools:
    """One agent's tools, and how to run them."""

    toolbox: Toolbox
    agent: AgentConfig
    tools: dict[str, Tool] = field(default_factory=dict)

    def schemas(self) -> list[dict]:
        return [self.tools[name].for_model() for name in sorted(self.tools)]  # a stable order keeps the cache

    async def call(self, name: str, args: dict, timeout_s: float) -> ToolResult:
        tool = self.tools[name]
        if tool.server:
            return await self.toolbox.call_server(tool.server, self.agent.documents, name, args, timeout_s)
        context = ToolContext(agent_name=self.agent.name, memory_dir=self.agent.memory_path)
        # Some of these block on the network, so they run off the event loop.
        run = asyncio.to_thread(lambda: asyncio.run(self.toolbox.registry.execute(name, args, context=context)))
        try:
            text = await asyncio.wait_for(run, timeout_s)
        except TimeoutError:
            return ToolResult(f"{name} took over {timeout_s:g} seconds", failed=True)
        return ToolResult(text, failed=text.startswith("error"))


def server_env(server: str, data_dir: Path, scope: list[str]) -> dict[str, str]:
    allowed = SERVER_SECRETS.get(server, set())
    env = {k: v for k, v in os.environ.items() if not k.endswith(SECRET_ENDINGS) or k in allowed}
    env.pop("QA_DOC_SCOPE", None)  # set only by an agent, never inherited
    if scope and server in SCOPED:
        env["QA_DOC_SCOPE"] = ",".join(scope)
    return env | {"QA_DATA_DIR": str(data_dir), "QA_WORKSPACE_LIVE": os.environ.get("QA_WORKSPACE_LIVE", "1")}


class Toolbox:
    def __init__(self, settings: Settings, registry: ToolRegistry):
        self.settings = settings
        self.registry = registry
        self._clients: dict[tuple[str, tuple[str, ...]], Client] = {}
        self._locks: dict[tuple[str, tuple[str, ...]], asyncio.Lock] = {}

    def switched_off(self) -> list[str]:
        """What is unavailable for want of a key, so nobody has to guess."""
        stage = os.environ.get("QA_TOOL_STAGES", "")
        off = []
        if not os.environ.get("TAVILY_API_KEY") and "search=" not in stage:
            off.append("Web search needs TAVILY_API_KEY")
        if not self._publishing():
            off.append("Publishing sites needs QA_PAGES_TOKEN and QA_PAGES_REPO")
        if not os.environ.get("QA_PHONE_BRIDGE_URL"):
            off.append("Messages and calls need QA_PHONE_BRIDGE_URL and QA_PHONE_BRIDGE_TOKEN")
        return off

    @staticmethod
    def _publishing() -> bool:
        return bool(os.environ.get("QA_PAGES_TOKEN") and os.environ.get("QA_PAGES_REPO"))

    def _hidden(self) -> set[str]:
        """Tools that could only pretend to work. The model never sees them."""
        hidden = {n for n, r in self.settings.policy["tools"].items() if r.get("permission") == "disabled"}
        if not self._publishing():
            hidden |= PUBLISH_TOOLS
        if not os.environ.get("TAVILY_API_KEY") and "search=" not in os.environ.get("QA_TOOL_STAGES", ""):
            hidden.add("search")
        return hidden

    async def for_agent(self, agent: AgentConfig) -> AgentTools:
        self.registry.validate_allow(agent.tools.allow)
        tools: dict[str, Tool] = {}
        for schema in self.registry.schemas_for(agent.tools.allow):
            f = schema["function"]
            tools[f["name"]] = Tool(f["name"], f["description"], f["parameters"])
        hidden = self._hidden()
        servers = [s for s in agent.servers if s != "comms" or os.environ.get("QA_PHONE_BRIDGE_URL")]
        for server, listed in zip(servers, await asyncio.gather(*(self._list(s, agent.documents) for s in servers)), strict=True):
            for t in listed:
                if t.name in tools:
                    raise ValueError(f"{agent.name}: two tools are called {t.name}")
                if t.name not in hidden:
                    a = t.annotations
                    hints = {"read_only": a.read_only_hint, "destructive": a.destructive_hint} if a else None
                    tools[t.name] = Tool(t.name, t.description or "", t.input_schema, hints, server)
        return AgentTools(self, agent, tools)

    async def _list(self, server: str, scope: list[str]):
        return await (await self._client(server, scope)).list_tools()

    async def _client(self, server: str, scope: list[str]) -> Client:
        key = (server, tuple(scope) if server in SCOPED else ())
        async with self._locks.setdefault(key, asyncio.Lock()):
            client = self._clients.get(key)
            if client is None or not client.is_connected():
                client = Client(StdioTransport(
                    command=sys.executable, args=["-m", SERVERS[server]], cwd=str(PROJECT_ROOT),
                    env=server_env(server, self.settings.data_dir, scope),
                    log_file=self.settings.data_dir / "servers.log",
                ))  # fmt: skip
                await client.__aenter__()
                self._clients[key] = client
            return client

    async def call_server(self, server: str, scope: list[str], name: str, args: dict, timeout_s: float) -> ToolResult:
        try:
            client = await self._client(server, scope)
            result = await client.call_tool(name, args, timeout=timeout_s)
        except ToolError as e:
            return ToolResult(str(e), failed=True)
        except Exception as e:  # noqa: BLE001, a tool that breaks is an answer the model can act on
            return ToolResult(f"{name} failed: {type(e).__name__}: {e}", failed=True)
        data = result.structured_content
        if data is None:
            return ToolResult("\n".join(getattr(c, "text", "") for c in result.content))
        failed = isinstance(data, dict) and bool(data.get("error"))
        return ToolResult(json.dumps(data, ensure_ascii=False), failed)

    async def refresh_documents(self) -> None:
        """Tell running document servers about new files. One that is not running indexes on start."""
        for (server, scope), client in list(self._clients.items()):
            if server == "docs" and client.is_connected():
                await self.call_server(server, list(scope), "index_documents", {}, 120.0)

    async def close(self) -> None:
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(CLOSE_TIMEOUT_S):
                for client in self._clients.values():
                    with contextlib.suppress(Exception):
                        await client.close()
        self._clients.clear()
