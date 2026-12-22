"""``quielq``: the chat page. ``quielq chat``: the same agents in the terminal."""

from __future__ import annotations

import argparse
import sys

from quielq_agent.config import ConfigError
from quielq_agent.platform.hub import DEFAULT_AGENT, load_agents
from quielq_agent.platform.settings import SettingsError, load_settings

PORT = 8780


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="quielq", description="Your agents, in a chat page or the terminal.")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-open", action="store_true", help="print the page's address without opening it")
    commands = ap.add_subparsers(dest="command")
    chat = commands.add_parser("chat", help="chat in this terminal")
    chat.add_argument("--agent", default=DEFAULT_AGENT)
    chat.add_argument("--model", help="provider:model, from configs/providers.yaml")
    args = ap.parse_args(argv)
    try:
        settings = load_settings()
        agents = load_agents()
        if args.command == "chat":
            if args.agent not in agents:
                raise ConfigError(f"no agent called {args.agent}. There is {', '.join(agents)}")
            if args.model and args.model not in settings.models:
                raise ConfigError(f"{args.model} is not in configs/providers.yaml")
    except (ConfigError, SettingsError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 1
    if args.command == "chat":
        from quielq_agent.platform.terminal import chat as run_chat

        run_chat(settings, args.agent, args.model)
    else:
        from quielq_agent.platform.web import serve

        serve(settings, args.port, not args.no_open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
