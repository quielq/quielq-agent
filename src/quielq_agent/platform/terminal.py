"""The same agents in a terminal: type, watch the tools run, and answer y or n."""

from __future__ import annotations

import asyncio
import contextlib
import json

from quielq_agent.platform.hub import Hub
from quielq_agent.platform.settings import Settings

HELP = "/new  start over    /model  list or pick a model    /spend  today's cost    /quit"
ARG_CHARS = 160


def _short(value: object) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= ARG_CHARS else text[:ARG_CHARS] + "…"


class Terminal:
    def __init__(self, settings: Settings, agent: str, model: str | None):
        self.hub = Hub(settings, self.show)
        self.agent, self.model = agent, model
        self.session = self.hub.new_session(agent, model)

    async def show(self, event: dict) -> None:
        kind = event["type"]
        if kind == "text":
            print(event["text"], end="", flush=True)
        elif kind == "reply_end":
            print()
        elif kind == "tool_start":
            print(f"  · {event['name']} {_short(json.dumps(event['args'], ensure_ascii=False))}")
        elif kind == "tool_end" and event["status"] == "failed":
            print(f"    {_short(event['result'])}")
        elif kind == "approval":
            asyncio.create_task(self._ask(event))
        elif kind in ("notice", "error", "timer", "status"):
            print(f"[{event['text']}]")

    async def _ask(self, event: dict) -> None:
        print(f"\n{event['question']}")
        for key, value in event["args"].items():  # in full: this is what a yes agrees to
            print(f"    {key}: {value}")
        reply = await _read("Approve? [y/N] ")
        self.session.answer(event["id"], (reply or "").strip().lower() in ("y", "yes"))

    async def run(self) -> None:
        agent = self.hub.agents[self.agent]
        print(f"{agent.display_name} on {self.hub.settings.models[self.session.chat.model]}\n{HELP}")
        for line in self.hub.toolbox.switched_off():
            print(f"[{line}]")
        timers = asyncio.create_task(self.hub.watch_timers())
        try:
            while (text := await _read("\n> ")) is not None:
                text = text.strip()
                if text in ("/quit", "/exit", "exit", "quit"):
                    break
                if text.startswith("/"):
                    self._command(text)
                elif text:
                    await self._turn(text)
        finally:
            timers.cancel()
            await self.hub.close()

    async def _turn(self, text: str) -> None:
        task = self.session.start(text)
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:  # Ctrl-C stops the reply, not the program
            asyncio.current_task().uncancel()
            await self.session.stop()

    def _command(self, text: str) -> None:
        name, _, rest = text.partition(" ")
        models = list(self.hub.settings.models)
        if name == "/new":
            self.session = self.hub.new_session(self.agent, self.session.chat.model)
            print("[New chat]")
        elif name == "/model" and rest.strip().isdigit() and 0 < int(rest) <= len(models):
            self.hub.set_model(self.session, models[int(rest) - 1])
            print(f"[Now on {self.hub.settings.models[self.session.chat.model]}]")
        elif name == "/model":
            for i, m in enumerate(models, 1):
                print(f"  {'*' if m == self.session.chat.model else ' '} {i:2} {self.hub.settings.models[m]}")
            print("  Pick one with /model and its number.")
        elif name == "/spend":
            for s in self.hub.spend():
                print(f"  {s['provider']:<11} ${s['spent']:.4f} of ${s['cap']:.2f} today")
        else:
            print(HELP)


async def _read(prompt: str) -> str | None:
    """A line from the keyboard, or None at the end of input."""
    with contextlib.suppress(EOFError):
        return await asyncio.to_thread(input, prompt)
    return None


def chat(settings: Settings, agent: str, model: str | None) -> None:
    async def go():
        await Terminal(settings, agent, model).run()

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(go())
