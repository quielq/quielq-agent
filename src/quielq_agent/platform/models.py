"""One streaming call to a model, on Anthropic directly or through OpenRouter.

Conversations are kept in Anthropic's message format, whichever model wrote them, so a chat can
change model half way. OpenRouter requests are converted on the way out and back.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import anthropic
import openai

from quielq_agent.platform.settings import ModelRef, Settings

OPENROUTER_URL = "https://openrouter.ai/api/v1"
TOOL_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
OnText = Callable[[str], Awaitable[None]]


class ModelError(RuntimeError):
    """A model call failed, in words the person can act on."""


@dataclass
class Reply:
    content: list[dict]
    stop_reason: str  # end_turn | tool_use | max_tokens | refusal | pause_turn | ...
    # (kind, units, usd), one line each in the ledger.
    costs: list[tuple[str, int, float]] = field(default_factory=list)
    prompt_tokens: int = 0
    # Tool calls whose arguments were not valid JSON. They must not run.
    bad_calls: set[str] = field(default_factory=set)

    @property
    def usd(self) -> float:
        return sum(usd for _, _, usd in self.costs)


def _http_message(provider: str, e: Any) -> str:
    status = getattr(e, "status_code", None)
    if status in (401, 403):
        key = "ANTHROPIC_API_KEY" if provider == "Anthropic" else "OPENROUTER_API_KEY"
        return f"{provider} refused the key. Check {key} in .env, then restart."
    if status == 402:
        return f"{provider} says the account is out of credits."
    if status == 404:
        return f"{provider} does not know this model. Pick another one."
    if status == 429:
        return f"{provider} is rate limiting this key. Wait a minute and try again."
    if status and status >= 500:
        return f"{provider} is having trouble ({status}). Try again shortly."
    return f"{provider} rejected the request: {getattr(e, 'message', e)}"


class Models:
    """``anthropic_client`` and ``openrouter_client`` are injectable, so tests never spend."""

    def __init__(self, settings: Settings, anthropic_client=None, openrouter_client=None):
        self._settings = settings
        self._anthropic = anthropic_client
        self._openrouter = openrouter_client

    async def stream(self, ref: ModelRef, system: str, tools: list[dict], messages: list[dict], on_text: OnText) -> Reply:
        if ref.provider == "anthropic":
            return await self._claude(ref, system, tools, messages, on_text)
        return await self._via_openrouter(ref, system, tools, messages, on_text)

    def _price(self, ref: ModelRef) -> dict:
        return self._settings.providers["prices"][ref.provider]["by_model"][ref.model]

    def estimate(self, ref: ModelRef, system: str, messages: list[dict], text: str) -> list[tuple[str, int, float]]:
        """The rough cost of a call that was stopped. Providers bill it but report no usage, so
        without this the daily cap would miss it. About four characters make a token."""
        price = self._price(ref)
        n_in, n_out = (len(system) + len(json.dumps(messages))) // 4, len(text) // 4
        return [("llm_input_tokens_est", n_in, n_in * price["input_per_token"]),
                ("llm_output_tokens_est", n_out, n_out * price["output_per_token"])]

    # Anthropic

    async def _claude(self, ref, system, tools, messages, on_text) -> Reply:
        if self._anthropic is None:
            if not self._settings.has_key("anthropic"):
                raise ModelError("ANTHROPIC_API_KEY is not set. Add it to .env, then restart.")
            self._anthropic = anthropic.AsyncAnthropic()
        cfg = self._settings.providers["providers"]["anthropic"]
        request: dict[str, Any] = {
            "model": ref.model, "max_tokens": cfg["max_tokens"], "system": system, "messages": messages,
            "output_config": {"effort": cfg["effort"]},
            # Caches the tools, the system prompt and the chat so far, so a long build stays cheap.
            "cache_control": {"type": "ephemeral"},
        }  # fmt: skip
        if tools:
            request["tools"] = tools
        try:
            try:
                message = await self._claude_once(request, on_text)
            except anthropic.BadRequestError as e:
                # Thinking is only valid in the exact chat, prompt and tools that produced it. Editing
                # an agent's prompt breaks that for its old chats, so send those without the thinking.
                if "thinking" not in str(e).lower() or not _has_thinking(messages):
                    raise
                message = await self._claude_once(request | {"messages": without_thinking(messages)}, on_text)
        except anthropic.APIConnectionError as e:
            raise ModelError("Could not reach Anthropic. Check the connection and try again.") from e
        except anthropic.APIStatusError as e:
            raise ModelError(_http_message("Anthropic", e)) from e
        u = message.usage
        read, write = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
        prompt = u.input_tokens + read + write
        price = self._price(ref)
        long = price.get("long_prompt")
        times = long["times"] if long and prompt > long["over_tokens"] else 1
        costs = [(kind, n, n * price[rate] * times) for kind, n, rate in (
            ("llm_input_tokens", u.input_tokens, "input_per_token"),
            ("llm_cache_write_tokens", write, "cache_write_per_token"),
            ("llm_cache_read_tokens", read, "cache_read_per_token"),
            ("llm_output_tokens", u.output_tokens, "output_per_token"),
        ) if n]  # fmt: skip
        return Reply(message.to_dict()["content"], message.stop_reason or "end_turn", costs, prompt)

    async def _claude_once(self, request: dict, on_text: OnText):
        async with self._anthropic.messages.stream(**request) as stream:
            async for text in stream.text_stream:
                await on_text(text)
            return await stream.get_final_message()

    # OpenRouter

    async def _via_openrouter(self, ref, system, tools, messages, on_text) -> Reply:
        if self._openrouter is None:
            if not self._settings.has_key("openrouter"):
                raise ModelError("OPENROUTER_API_KEY is not set. Add it to .env, then restart.")
            import os

            self._openrouter = openai.AsyncOpenAI(base_url=OPENROUTER_URL, api_key=os.environ["OPENROUTER_API_KEY"])
        request: dict[str, Any] = {
            "model": ref.model, "messages": to_openai(system, messages), "stream": True,
            "max_tokens": self._settings.providers["providers"]["openrouter"]["max_tokens"],
            "stream_options": {"include_usage": True},
        }  # fmt: skip
        if tools:
            request["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""), "parameters": t["input_schema"],
            }} for t in tools]  # fmt: skip
        text, calls, finish, usage = "", {}, None, None
        try:
            async for chunk in await self._openrouter.chat.completions.create(**request):
                usage = chunk.usage or usage
                for choice in chunk.choices:
                    finish = choice.finish_reason or finish
                    if choice.delta.content:
                        text += choice.delta.content
                        await on_text(choice.delta.content)
                    for part in choice.delta.tool_calls or []:
                        call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
                        call["id"] = part.id or call["id"]
                        if part.function:
                            call["name"] = part.function.name or call["name"]
                            call["arguments"] += part.function.arguments or ""
        except openai.APIConnectionError as e:
            raise ModelError("Could not reach OpenRouter. Check the connection and try again.") from e
        except openai.APIStatusError as e:
            raise ModelError(_http_message("OpenRouter", e)) from e
        except openai.APIError as e:  # an error sent in the middle of the stream
            raise ModelError(f"OpenRouter stopped the reply: {e.message}") from e
        if finish == "error":
            raise ModelError("OpenRouter stopped the reply: the model's host failed. Try again or pick another model.")

        content: list[dict] = [{"type": "text", "text": text}] if text.strip() else []
        bad = set()
        for _, call in sorted(calls.items()):
            # Claude refuses ids with other characters, and the chat may move to Claude later.
            call_id = call["id"] if TOOL_ID.match(call["id"]) else f"call_{uuid.uuid4().hex[:20]}"
            try:
                args = json.loads(call["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise ValueError
            except ValueError:
                args = {}
                bad.add(call_id)
            content.append({"type": "tool_use", "id": call_id, "name": call["name"], "input": args})
        stop = {"length": "max_tokens", "content_filter": "refusal"}.get(finish or "", "tool_use" if calls else "end_turn")
        prompt = usage.prompt_tokens if usage else 0
        return Reply(content, stop, self._openrouter_costs(ref, usage), prompt, bad)

    def _openrouter_costs(self, ref: ModelRef, usage) -> list[tuple[str, int, float]]:
        if usage is None:
            return []
        price = self._price(ref)
        n_in, n_out = usage.prompt_tokens, usage.completion_tokens
        usd_in, usd_out = n_in * price["input_per_token"], n_out * price["output_per_token"]
        real = getattr(usage, "cost", None)  # what OpenRouter charged, when it says
        if isinstance(real, (int, float)) and usd_in + usd_out > 0:
            usd_in, usd_out = (x * real / (usd_in + usd_out) for x in (usd_in, usd_out))
        return [("llm_input_tokens", n_in, usd_in), ("llm_output_tokens", n_out, usd_out)]


THINKING = ("thinking", "redacted_thinking")


def _has_thinking(messages: list[dict]) -> bool:
    return any(b["type"] in THINKING for m in messages for b in m["content"])


def without_thinking(messages: list[dict]) -> list[dict]:
    kept = [m | {"content": [b for b in m["content"] if b["type"] not in THINKING]} for m in messages]
    return [m for m in kept if m["content"]]


def to_openai(system: str, messages: list[dict]) -> list[dict]:
    """The chat in OpenAI's format. Thinking stays behind: only the model that wrote it can read it."""
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        text = "\n\n".join(b["text"] for b in m["content"] if b["type"] == "text")
        if m["role"] == "assistant":
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                     for b in m["content"] if b["type"] == "tool_use"]  # fmt: skip
            if text or calls:
                out.append({"role": "assistant", "content": text or None} | ({"tool_calls": calls} if calls else {}))
            continue
        out += [{"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]}
                for b in m["content"] if b["type"] == "tool_result"]  # fmt: skip
        if text:
            out.append({"role": "user", "content": text})
    return out
