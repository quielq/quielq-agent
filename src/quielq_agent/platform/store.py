"""Chats on disk: one JSON file each under data/conversations."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

CHAT_ID = re.compile(r"^[0-9a-f]{12}$")
TITLE_CHARS = 60
CONTEXT_TAG = "<context>"


@dataclass
class Chat:
    id: str
    agent: str
    model: str
    title: str = "New chat"
    created: float = 0.0
    updated: float = 0.0
    usd: float = 0.0
    prompt_tokens: int = 0
    messages: list[dict] = field(default_factory=list)  # Anthropic's format, only ever added to

    def summary(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "messages"}

    def transcript(self) -> list[dict]:
        """What the screen shows: text and tool calls, without thinking or the date line."""
        items: list[dict] = []
        calls: dict[str, dict] = {}
        for m in self.messages:
            for b in m["content"]:
                if b["type"] == "text" and not b["text"].startswith(CONTEXT_TAG):
                    items.append({"kind": m["role"], "text": b["text"]})
                elif b["type"] == "tool_use":
                    call = {"kind": "tool", "id": b["id"], "name": b["name"], "args": b["input"], "status": "running"}
                    calls[b["id"]] = call
                    items.append(call)
                elif b["type"] == "tool_result" and b["tool_use_id"] in calls:
                    calls[b["tool_use_id"]] |= {"result": b["content"],
                                                "status": "failed" if b.get("is_error") else "done"}  # fmt: skip
        return items


class ChatStore:
    def __init__(self, folder: Path):
        self._folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def new(self, agent: str, model: str) -> Chat:
        now = time.time()
        return Chat(id=uuid.uuid4().hex[:12], agent=agent, model=model, created=now, updated=now)

    def _path(self, chat_id: str) -> Path:
        if not CHAT_ID.match(chat_id):
            raise KeyError(chat_id)
        return self._folder / f"{chat_id}.json"

    def save(self, chat: Chat) -> None:
        chat.updated = time.time()
        path = self._path(chat.id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(chat), ensure_ascii=False))
        tmp.replace(path)

    def load(self, chat_id: str) -> Chat:
        try:
            return Chat(**json.loads(self._path(chat_id).read_text()))
        except (OSError, ValueError, TypeError) as e:
            raise KeyError(chat_id) from e

    def list(self) -> list[dict]:
        found = []
        for path in self._folder.glob("*.json"):
            try:
                found.append(self.load(path.stem).summary())
            except KeyError:
                continue  # a damaged file must not hide the others
        return sorted(found, key=lambda c: -c["updated"])

    def delete(self, chat_id: str) -> None:
        self._path(chat_id).unlink(missing_ok=True)


def title_from(text: str) -> str:
    line = " ".join(text.split())
    return line if len(line) <= TITLE_CHARS else line[: TITLE_CHARS - 1].rsplit(" ", 1)[0] + "…"
