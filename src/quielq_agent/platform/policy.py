"""What runs, what waits for a yes, and what is refused. Decided here, never by the model.

The voice agent read each action aloud and listened for "yes". Here the same question goes on
screen with the exact arguments, and only the Approve button (or y in the terminal) answers it.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any, Literal

from quielq_agent.platform import addresses
from quielq_agent.servers import command_policy

KEYS = {"permission", "timeout_s", "question", "guard"}
UNLISTED = "Careful: {what} is not on the list of known programs. "


@dataclass(frozen=True)
class Decision:
    verdict: Literal["run", "ask", "refuse"]
    question: str = ""
    reason: str = ""


@dataclass
class ChatPolicy:
    """The policy for one chat: it remembers what was approved, and what was refused."""

    config: dict
    critical: int = 0
    services: dict[str, str] = field(default_factory=dict)  # service name to the approved command
    opened: set[str] = field(default_factory=set)  # addresses approved in this chat

    def __post_init__(self):
        for name, rule in self.config["tools"].items():
            if unknown := set(rule) - KEYS:
                raise ValueError(f"{name}: unknown tool policy keys {sorted(unknown)}")

    def rule(self, tool: str) -> dict:
        return self.config["tools"].get(tool, {})

    def timeout_s(self, tool: str) -> float:
        return float(self.rule(tool).get("timeout_s", self.config["defaults"]["timeout_s"]))

    @property
    def locked(self) -> bool:
        return self.critical >= self.config["containment"]["after_critical"]

    def decide(self, tool: str, args: dict[str, Any], hints: dict[str, Any] | None,
               known: Collection[str] = ()) -> Decision:  # fmt: skip
        """``known`` is the addresses that came from the person or a search (platform/addresses.py)."""
        rule = self.rule(tool)
        if rule.get("permission") == "disabled":
            return Decision("refuse", reason="this tool is switched off")
        if self.locked and tool in self.config["containment"]["tools"]:
            return Decision("refuse", reason="Too many dangerous commands, so this is locked until a new chat.")
        if rule.get("guard") == "address":
            address = addresses.normal(str(args.get("url") or ""))
            if address and (address in known or address in self.opened):
                return Decision("run")
            return Decision("ask", self._question(tool, rule, args))
        warning = ""
        if guard := rule.get("guard"):
            command = str(args.get("command") or "")
            checked = command_policy.check(command) if command or guard == "command" else None
            if checked and checked.verdict == command_policy.REFUSE:
                self.critical += checked.severity == command_policy.CRITICAL
                return Decision("refuse", reason=f"{checked.reason} Do not retry this or a variation of it.")
            if checked and checked.verdict == command_policy.RUN and guard == "command":
                return Decision("run")
            if checked and checked.unlisted:
                warning = UNLISTED.format(what=", ".join(checked.unlisted))
            if guard == "service" and self._approved_service(args):
                return Decision("run")
            return Decision("ask", warning + self._question(tool, rule, args))
        if rule.get("permission") == "auto":
            return Decision("run")
        if rule.get("permission") == "ask" or not _harmless(hints or {}):
            return Decision("ask", self._question(tool, rule, args))
        return Decision("run")

    def approved(self, tool: str, args: dict[str, Any]) -> None:
        if self.rule(tool).get("guard") == "service" and args.get("command"):
            self.services[str(args.get("name"))] = str(args["command"])
        if self.rule(tool).get("guard") == "address" and (address := addresses.normal(str(args.get("url") or ""))):
            self.opened.add(address)

    def _approved_service(self, args: dict) -> bool:
        """Starting again with a command already approved in this chat needs no second yes."""
        known = self.services.get(str(args.get("name")))
        return (known is not None and args.get("action") in ("start", "restart")
                and args.get("command") in (None, known))  # fmt: skip

    def _question(self, tool: str, rule: dict, args: dict) -> str:
        fields = {k: "" if v is None else v for k, v in args.items()}
        if command := str(fields.get("command", "")):
            fields["command_words"] = command_policy.check(command).words
        if "url" in fields:
            fields["site"] = addresses.site(str(fields["url"]))
        try:
            text = str(rule["question"]).format(**fields)
        except (KeyError, IndexError, ValueError):
            text = f"Run {tool.replace('_', ' ')}?"
        return text[:1].upper() + text[1:]


def _harmless(hints: dict) -> bool:
    if hints.get("read_only"):
        return True
    return hints.get("read_only") is False and hints.get("destructive") is False
