# ADR-001: A typed platform from the voice agent, with Claude as the default

Date: Dec 22, 2026. Status: accepted. Built and merged in https://github.com/quielq/quielq-agent/pull/3.

## Context

The original plan was to grow a small Ollama cloud runtime one agent at a time, with plain Python tools, no code from
other repositories, and shell access only for a later `dev` agent reachable over Tailscale.

By December, the voice agent (https://github.com/quielq/quielq-full-duplex-voice-agent) already had much of what the
plan still listed as future work: sandboxed files and shell, document search with sources, web research, notes, timers,
a command policy, approvals and spending caps. Building those again would have cost time and lost tested behavior.

## Decision

1. **Reuse the voice agent's tool servers.** They are copied into `src/quielq_agent/servers/` and run as local MCP
   processes. This replaces the plan's rules against copying code and against an MCP client.
2. **Claude Haiku 5.5, called directly, is the default for chat.** Sonnet 5.6, Opus 5.6 and seven OpenRouter models are
   in the picker. This replaces "Ollama cloud only" for chat.
3. **Keep the Ollama runtime for now, without new features.** It still runs the command line and the `ops-watch`
   scheduler. Decide whether to keep it when scheduled runs move to the platform.
4. **VIA covers the planned `dev` agent.** It has the shell and file tools, so a separate `dev` agent is dropped. A
   read-only GitHub check can be added to VIA if it is needed.
5. **Shell access depends on code, not on the network path alone.** The page listens on 127.0.0.1 and its API needs a
   token. Commands run in a sandbox with no network. Reads run, changes ask, dangerous commands are refused, and three
   refusals lock the chat's riskier tools.
6. **Spending is capped per provider per day,** not per agent.

## Ollama and the current setup

Prices are per million tokens, input then output, checked Dec 22, 2026.

| | Ollama cloud runtime | Current platform |
|---|---|---|
| Models | Open models | Claude directly, plus open and closed models through OpenRouter |
| GPT-OSS 120B | $0.15 / $0.60 | $0.09 / $0.36 through OpenRouter |
| Default chat model | GPT-OSS 120B for Research and Writer | Haiku 5.5, $0.10 / $0.50, five times that when a prompt passes 100K tokens |
| Fixed cost | None on pay as you go; Pro is $20 a month with $60 of credits | None |
| Web search | Included with the same key | Tavily key, $0.008 a search in our ledger |
| Data handling | Ollama states zero retention and no training | Depends on the provider, and through OpenRouter on the host behind it |
| Models on your own hardware | Ollama supports it, this repo does not use it | No |
| Tools here | A few Python functions | Documents, sandboxed shell, websites, notes, timers |
| Approvals | A record is written, with no way to approve it | An Approve button, checked in code |
| Spending cap here | None | Daily, checked before each call |
| Scheduled runs | Yes | Not yet |

At the plan's estimate of 6M input and 0.6M output tokens a month, list prices give about $1.26 for GPT-OSS 120B on
Ollama, $0.76 for it on OpenRouter, and $0.90 for Haiku 5.5 with prompts under 100K tokens and no caching. Models use
different numbers of tokens for the same work, so this is a guide and not a measured comparison.

Quality was not compared here. In the voice agent's ADR-025, Haiku 5.5 passed 61 of 64 cases and GPT-OSS 120B passed 194
of 205. Those were different suites, and that GPT-OSS run was on Groq.

## Alternatives

- **Stay on Ollama and rebuild the tools.** One key, open models and included search, but it repeats finished work.
- **Add Ollama to the chat picker.** Possible later. The GPT-OSS models are already there through OpenRouter, so it adds
  a third provider for little gain today.
- **Remove Ollama now.** Simpler, but `ops-watch` would stop working before its replacement exists.
- **Keep a separate `dev` agent on Tailscale.** A second shell agent to secure, for work VIA already does.

## Consequences

- There are two runtimes until scheduled runs move to the platform.
- The tool servers are a copy, so fixes in the voice agent must be brought over by hand.
- `limits` in an agent's YAML is accepted but not enforced. A per-agent cap is still to be built.
- **Web addresses can carry private text.** A hidden instruction in a page or document could try to send text out
  inside an address. So code, not the prompt, decides what opens: an address the person typed or a search returned
  opens, and any other waits for Approve with the full address on screen (`platform/addresses.py`).
- **What that does not cover.** Search words still go to the search provider. A page VIA builds can contact other sites
  once a person approves opening it. Scheduled runs on the Ollama runtime have no approvals, so they must not be given
  private documents. `daily-brief` still gets no web fetching.
- The page is for this computer only. Hosting it elsewhere needs real sign-in, HTTPS and a new decision on shell access.

## Sources

- https://ollama.com/pricing, https://docs.ollama.com/cloud and https://docs.ollama.com/cloud/faq, Dec 22, 2026.
- `configs/providers.yaml` for Claude, OpenRouter and Tavily prices, Dec 22, 2026.
- Voice agent ADR-025 (Haiku) and ADR-040 (OpenRouter).
