# quielq-agent

A standalone personal AI agent fleet.

A typed version of [quielq-full-duplex-voice-agent](https://github.com/quielq/quielq-full-duplex-voice-agent):
the same tools and the same choice of models, in a chat page or the terminal instead of by voice.
Claude is the default and is called directly. OpenRouter models are in the picker.

## Setup

```bash
uv sync
cp .env.example .env   # then put ANTHROPIC_API_KEY in .env
```

`OPENROUTER_API_KEY` adds the OpenRouter models and `TAVILY_API_KEY` adds web search. Both are optional.

## Run

```bash
uv run quielq                         # the chat page, at http://127.0.0.1:8780
uv run quielq chat                    # the same agents in the terminal
uv run quielq chat --agent research --model openrouter:openai/gpt-oss-120b
```

The page listens on this computer only, and needs the private address that `quielq` opens or prints.

## Agents

| Agent | For |
|---|---|
| VIA | Research, documents, files, code, websites, notes and timers |
| Documents | Answers from your documents, with the page or sheet they came from |
| Research | Web search and your own research notes |
| Writer | Drafts and edits, saved as Word files |

An agent is a YAML file in `fleet/agents/` plus a prompt in `fleet/prompts/`. Set `chat: false` to keep one out of
the page.

## What it may do

Reading and writing inside its own workspace runs by itself. Commands that change something, publishing, and
messages wait for you to approve them. Web pages open by themselves only when you typed the address or a search
found it; any other address asks first, because an address can carry private text out. Dangerous commands are refused, and a chat locks after three of them. The rules
are in `configs/tool_policy.yaml` and are enforced in code, not by the prompt.

## Models and cost

`configs/providers.yaml` holds the default model, the picker, the prices and the daily caps ($5 each for Anthropic,
OpenRouter and Tavily, $1 for reading scanned pages). A call that would pass a cap is refused before it is made.

## Your data

Everything is under `data/`, which git ignores: chats, documents, the workspace, notes and the cost ledger. Messages
and what the tools read go to the model provider you picked.

## The Ollama command line

The first version still works, with `OLLAMA_API_KEY` in `.env`:

```bash
uv run python -m quielq_agent.cli --config fleet/agents/research.yaml
```

## Test

```bash
uv run pytest
```

No test needs a key or spends money.
