"""Everything the page and the terminal share: agents, chats, tools and spend."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable

from quielq_agent.config import AgentConfig, load_agent_config
from quielq_agent.platform.engine import Busy, Session
from quielq_agent.platform.models import Models
from quielq_agent.platform.settings import AGENTS_DIR, MODEL_PROVIDERS, ModelRef, Settings
from quielq_agent.platform.store import ChatStore
from quielq_agent.platform.toolbox import Toolbox
from quielq_agent.tools import default_registry

DEFAULT_AGENT = "via"


def load_agents() -> dict[str, AgentConfig]:
    """The fleet's chat agents, VIA first. Each is one file in fleet/agents."""
    agents = [load_agent_config(p) for p in sorted(AGENTS_DIR.glob("*.yaml"))]
    agents = [a for a in agents if a.chat]
    return {a.name: a for a in sorted(agents, key=lambda a: (a.name != DEFAULT_AGENT, bool(a.model), a.name))}


class Hub:
    def __init__(self, settings: Settings, emit: Callable[[dict], Awaitable[None]], models: Models | None = None):
        self.settings = settings
        self.agents = load_agents()
        for agent in self.agents.values():
            if agent.chat_model and agent.chat_model not in settings.models:
                raise ValueError(f"{agent.name}: chat_model {agent.chat_model} is not in configs/providers.yaml")
        self.store = ChatStore(settings.data_dir / "conversations")
        self.toolbox = Toolbox(settings, default_registry())
        self._models = models or Models(settings)
        self._emit = emit
        self._sessions: dict[str, Session] = {}

    def model_for(self, agent: AgentConfig) -> str:
        return agent.chat_model or self.settings.default_model

    def new_session(self, agent_name: str, model: str | None = None) -> Session:
        agent = self.agents[agent_name]
        return self._open(self.store.new(agent.name, self._listed(model or self.model_for(agent))))

    def session(self, chat_id: str) -> Session:
        return self._sessions.get(chat_id) or self._open(self.store.load(chat_id))

    def _open(self, chat) -> Session:
        if chat.agent not in self.agents:
            raise KeyError(f"the agent {chat.agent} no longer exists")
        if chat.model not in self.settings.models:  # taken off the list since
            chat.model = self.model_for(self.agents[chat.agent])
        session = Session(chat, self.agents[chat.agent], self.settings, self.store, self.toolbox, self._models, self._emit)
        self._sessions[chat.id] = session
        return session

    def _listed(self, model: str) -> str:
        if model not in self.settings.models:
            raise ValueError("pick one of the listed models")
        return model

    def set_model(self, session: Session, model: str) -> None:
        if session.running:
            raise Busy("wait for the reply, or press Stop, before changing the model")
        session.chat.model = self._listed(model)
        if session.chat.messages:
            self.store.save(session.chat)

    async def delete(self, chat_id: str) -> None:
        if session := self._sessions.pop(chat_id, None):
            await session.stop()
        self.store.delete(chat_id)

    def spend(self) -> list[dict]:
        ledger = self.settings.ledger()
        return [{"provider": p, "spent": ledger.spent_today(p), "cap": ledger.cap(p)} for p in MODEL_PROVIDERS]

    def overview(self) -> dict:
        return {
            "agents": [{"name": a.name, "title": a.display_name, "description": a.description,
                        "model": self.model_for(a)} for a in self.agents.values()],
            "models": [{"id": m, "title": title, "ready": self.settings.has_key(ModelRef.parse(m).provider)}
                       for m, title in self.settings.models.items()],
            "chats": self.store.list(), "spend": self.spend(), "off": self.toolbox.switched_off(),
            "documents": self.documents(),
        }  # fmt: skip

    def documents(self) -> list[str]:
        base = self.settings.data_dir / "documents"
        return sorted(str(p.relative_to(base)) for p in base.rglob("*")
                      if p.is_file() and not any(part.startswith(".") for part in p.relative_to(base).parts))  # fmt: skip

    async def watch_timers(self) -> None:
        """Say when a timer or alarm is due. Ones that passed before this start are old news."""
        path, since, told = self.settings.data_dir / "clock.json", time.time(), set()
        while True:
            items: dict = {}
            with contextlib.suppress(OSError, ValueError):  # none yet, or the server is mid write
                items = json.loads(path.read_text())
            for item in items.values():
                if since < item["fires_at"] <= time.time() and item["id"] not in told:
                    told.add(item["id"])
                    label = f"{item['label']} " if item.get("label") else ""
                    done = "alarm is going off" if item["kind"] == "alarm" else "timer is done"
                    await self._emit({"type": "timer", "text": f"Your {label}{done}."})
            await asyncio.sleep(1)

    async def close(self) -> None:
        for session in list(self._sessions.values()):
            await session.stop()
        await self.toolbox.close()
