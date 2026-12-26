"""The agent loop for one chat: ask the model, run its tools, repeat until it answers.

Every model call checks the daily cap first and records its cost after. Every tool call goes
through the policy, which runs it, refuses it, or waits for a person. The chat's history is only
ever added to, and always ends up valid: a stopped or crashed turn still answers each tool call.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from quielq_agent.config import AgentConfig
from quielq_agent.cost_ledger import SpendRefused
from quielq_agent.platform import addresses
from quielq_agent.platform.models import ModelError, Models, Reply
from quielq_agent.platform.policy import ChatPolicy
from quielq_agent.platform.settings import ModelRef, Settings
from quielq_agent.platform.store import CONTEXT_TAG, Chat, ChatStore, title_from
from quielq_agent.platform.toolbox import AgentTools, Toolbox, ToolResult
from quielq_agent.time_context import DEFAULT_TIMEZONE

STOPPED = "Not finished: the user pressed Stop."
INTERRUPTED = "Not finished: the platform stopped while this was open. It may or may not have run."
DECLINED = "The user declined this. It did not run. Do not try it again or work around it."
CUT_OFF = "Not run: the reply hit its length limit before this call was complete. Write long files in parts, using append."
BAD_JSON = "Not run: the arguments were not valid JSON. Send the call again."
LONG_CHAT_TOKENS = 100_000
Emit = Callable[[dict], Awaitable[None]]


class Busy(RuntimeError):
    """This chat is already working on something."""


class Session:
    """A live chat. ``emit`` gets every event, numbered so a page that reconnects can catch up."""

    def __init__(self, chat: Chat, agent: AgentConfig, settings: Settings, store: ChatStore,
                 toolbox: Toolbox, models: Models, emit: Emit):  # fmt: skip
        self.chat = chat
        self.agent = agent
        self.policy = ChatPolicy(settings.policy)
        self.seq = 0
        self.streaming = ""  # the reply so far, not yet in the history
        self.pending: dict[str, dict] = {}  # approvals on screen, by tool call id
        self._answers: dict[str, asyncio.Future[bool]] = {}
        self._settings = settings
        self._ledger = settings.ledger()
        self._store = store
        self._toolbox = toolbox
        self._models = models
        self._emit = emit
        self._task: asyncio.Task | None = None
        self._tools: AgentTools | None = None
        self._close_open_calls(INTERRUPTED)

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def snapshot(self) -> dict:
        return self.chat.summary() | {
            "items": self.chat.transcript(), "seq": self.seq, "running": self.running,
            "streaming": self.streaming, "pending": list(self.pending.values()),
        }  # fmt: skip

    def start(self, text: str) -> asyncio.Task:
        if self.running:
            raise Busy("still working on the last message")
        self._task = asyncio.create_task(self._turn(text))
        return self._task

    async def stop(self) -> None:
        if self.running:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    def answer(self, call_id: str, approved: bool) -> bool:
        future = self._answers.get(call_id)
        if future is None or future.done():
            return False
        future.set_result(approved)
        return True

    async def _send(self, kind: str, **data: Any) -> None:
        self.seq += 1
        await self._emit({"type": kind, "chat": self.chat.id, "seq": self.seq, **data})

    async def _turn(self, text: str) -> None:
        now = datetime.now(ZoneInfo(DEFAULT_TIMEZONE))
        # In the message, not the system prompt, so the cached start of the chat never changes.
        stamp = f"{CONTEXT_TAG}{now:%A, %B %d, %Y, %H:%M} ({DEFAULT_TIMEZONE})</context>"
        if not self.chat.messages:
            self.chat.title = title_from(text)
        self.chat.messages.append({"role": "user", "content": [{"type": "text", "text": stamp},
                                                               {"type": "text", "text": text}]})  # fmt: skip
        self._store.save(self.chat)
        try:
            await self._send("started", text=text, title=self.chat.title)
            await self._loop()
        except asyncio.CancelledError:
            if self.streaming.strip():  # keep what the person already read
                self.chat.messages.append({"role": "assistant", "content": [{"type": "text", "text": self.streaming}]})
            await self._send("notice", text="Stopped.")
        except (ModelError, SpendRefused) as e:
            await self._send("error", text=str(e))
        except Exception as e:  # noqa: BLE001, a bug must end the turn on screen, not hang it
            await self._send("error", text=f"Something broke: {type(e).__name__}: {e}")
        finally:
            self._close_open_calls(STOPPED)
            self.streaming = ""
            self.pending.clear()
            self._answers.clear()
            self._store.save(self.chat)
            await self._send("finished", **self.chat.summary())

    async def _loop(self) -> None:
        if self._tools is None:
            await self._send("status", text="Starting tools")
            self._tools = await self._toolbox.for_agent(self.agent)
        system = self.agent.load_system_prompt()
        for _ in range(self._settings.max_steps):
            reply = await self._ask(system)
            if reply.stop_reason == "refusal":
                await self._send("notice", text="The model declined this request. Rephrase it or pick another model.")
                return  # a refused reply is not kept: its content can be cut short
            if reply.content:
                self.chat.messages.append({"role": "assistant", "content": reply.content})
            self.streaming = ""
            await self._send("reply_end")
            calls = [b for b in reply.content if b["type"] == "tool_use"]
            if not calls and reply.stop_reason != "pause_turn":
                if reply.stop_reason == "max_tokens":
                    await self._send("notice", text="The reply hit its length limit. Say “continue” for the rest.")
                elif not reply.content:
                    await self._send("notice", text="The model sent an empty reply. Try again or pick another model.")
                if self.chat.prompt_tokens > LONG_CHAT_TOKENS:
                    await self._send("notice", text="This chat is getting long, so each message costs more. "
                                                    "Start a new chat for a new topic.")  # fmt: skip
                return
            for call in calls:
                if reply.stop_reason == "max_tokens":
                    result = ToolResult(CUT_OFF, failed=True)
                elif call["id"] in reply.bad_calls:
                    result = ToolResult(BAD_JSON, failed=True)
                else:
                    result = await self._run(call)
                self._add_result(call["id"], result)
                await self._send("tool_end", id=call["id"], result=result.text,
                                 status="failed" if result.failed else "done")  # fmt: skip
            self._store.save(self.chat)
        await self._send("notice", text=f"Stopped after {self._settings.max_steps} steps. Say “continue” to carry on.")

    async def _ask(self, system: str) -> Reply:
        ref = ModelRef.parse(self.chat.model)
        self._ledger.authorize(ref.provider)

        async def on_text(text: str) -> None:
            self.streaming += text
            await self._send("text", text=text)

        try:
            reply = await self._models.stream(ref, system, self._tools.schemas(), self.chat.messages, on_text)
        except asyncio.CancelledError:
            self._charge(ref, self._models.estimate(ref, system, self.chat.messages, self.streaming))
            raise
        self._charge(ref, reply.costs)
        self.chat.prompt_tokens = reply.prompt_tokens
        await self._send("usage", usd=self.chat.usd, prompt_tokens=reply.prompt_tokens)
        return reply

    def _charge(self, ref: ModelRef, costs: list[tuple[str, int, float]]) -> None:
        for kind, units, usd in costs:
            self._ledger.record(ref.provider, kind, units, usd, run_id=self.chat.id)
            self.chat.usd += usd

    async def _run(self, call: dict) -> ToolResult:
        name, args, call_id = call["name"], call["input"], call["id"]
        await self._send("tool_start", id=call_id, name=name, args=args)
        tool = self._tools.tools.get(name)
        if tool is None:
            return ToolResult(f"there is no tool called {name}", failed=True)
        decision = self.policy.decide(name, args, tool.hints, addresses.known(self.chat.messages))
        if decision.verdict == "refuse":
            return ToolResult(f"Blocked: {decision.reason}", failed=True)
        if decision.verdict == "ask":
            if not await self._approved(call_id, name, args, decision.question):
                return ToolResult(DECLINED, failed=True)
            self.policy.approved(name, args)
        return await self._tools.call(name, args, self.policy.timeout_s(name))

    async def _approved(self, call_id: str, name: str, args: dict, question: str) -> bool:
        """Wait for the person, for as long as they need. Stop also ends the wait."""
        self._answers[call_id] = asyncio.get_running_loop().create_future()
        self.pending[call_id] = {"id": call_id, "name": name, "args": args, "question": question}
        await self._send("approval", **self.pending[call_id])
        try:
            approved = await self._answers[call_id]
        finally:
            self.pending.pop(call_id, None)
            self._answers.pop(call_id, None)
        await self._send("answered", id=call_id, approved=approved)
        return approved

    def _add_result(self, call_id: str, result: ToolResult) -> None:
        block = {"type": "tool_result", "tool_use_id": call_id, "content": result.text or "(no output)"}
        if result.failed:
            block["is_error"] = True
        last = self.chat.messages[-1]
        # All the results of one reply go back in one message, as the API expects.
        if last["role"] == "user" and last["content"][0]["type"] == "tool_result":
            last["content"].append(block)
        else:
            self.chat.messages.append({"role": "user", "content": [block]})

    def _close_open_calls(self, reason: str) -> None:
        """Answer any tool call left hanging: a history with one is refused by every model."""
        for i in range(len(self.chat.messages) - 1, -1, -1):
            message = self.chat.messages[i]
            if message["role"] == "assistant":
                answered = {b.get("tool_use_id") for m in self.chat.messages[i + 1:] for b in m["content"]}
                for b in message["content"]:
                    if b["type"] == "tool_use" and b["id"] not in answered:
                        self._add_result(b["id"], ToolResult(reason, failed=True))
                return
