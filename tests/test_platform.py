"""The typed platform, end to end against real tool servers and a scripted model. Nothing is paid for."""

import asyncio
import copy
import json
from types import SimpleNamespace

import httpx
import pytest

from quielq_agent.platform import hub as hub_module
from quielq_agent.platform.addresses import known, written_in
from quielq_agent.platform.engine import DECLINED, STOPPED
from quielq_agent.platform.hub import Hub, load_agents
from quielq_agent.platform.models import Models, Reply, to_openai, without_thinking
from quielq_agent.platform.policy import ChatPolicy
from quielq_agent.platform.settings import ModelRef, SettingsError, load_settings
from quielq_agent.platform.web import build_app, page_token

HAIKU = ModelRef("anthropic", "claude-haiku-5-5")
GPT = ModelRef("openrouter", "openai/gpt-oss-120b")


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr("quielq_agent.platform.settings.load_dotenv", lambda *_: None)
    return load_settings(tmp_path)


def text(words):
    return Reply([{"type": "text", "text": words}], "end_turn", [("llm_output_tokens", 10, 0.001)], 100)


def call(name, args, call_id="t1", stop="tool_use"):
    return Reply([{"type": "tool_use", "id": call_id, "name": name, "input": args}], stop, [], 100)


class Script(Models):
    """Replays replies, and keeps what each call was sent."""

    def __init__(self, settings, *replies):
        super().__init__(settings)
        self.replies, self.sent, self.refs = list(replies), [], []

    async def stream(self, ref, system, tools, messages, on_text):
        self.sent.append(copy.deepcopy(messages))
        self.refs.append(ref)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            reply = await reply(on_text)
        for b in reply.content:
            if b["type"] == "text":
                await on_text(b["text"])
        return reply


class Run:
    """A hub that records events and answers approvals."""

    def __init__(self, settings, *replies, approve=True):
        self.events, self.approve = [], approve
        self.models = Script(settings, *replies)
        self.hub = Hub(settings, self.emit, self.models)

    async def emit(self, event):
        self.events.append(event)
        if event["type"] == "approval" and self.approve is not None:
            asyncio.get_running_loop().call_soon(self.hub.session(event["chat"]).answer, event["id"], self.approve)

    def kinds(self):
        return [e["type"] for e in self.events]

    def of(self, kind):
        return [e for e in self.events if e["type"] == kind]


def valid(messages):
    """Every tool call is answered in the very next message, as both APIs require."""
    for i, m in enumerate(messages):
        ids = {b["id"] for b in m["content"] if b["type"] == "tool_use"}
        if ids:
            assert {b.get("tool_use_id") for b in messages[i + 1]["content"]} >= ids
    return True


# Settings


def test_claude_direct_is_the_default_for_every_agent(settings):
    assert settings.default_model == "anthropic:claude-haiku-5-5"
    agents = load_agents()
    assert list(agents)[0] == "via" and {"documents", "research", "writer"} <= set(agents)
    assert "ops-watch" not in agents


def test_a_model_without_a_price_stops_the_start(settings):
    settings.providers["models"]["openrouter:new/model"] = "New"
    with pytest.raises(SettingsError, match="no price"):
        settings.check()


# Policy


def test_policy_runs_reads_asks_changes_and_refuses_danger(settings):
    policy = ChatPolicy(settings.policy)
    assert policy.decide("bash", {"command": "ls -la"}, None).verdict == "run"
    ask = policy.decide("bash", {"command": "python3 build.py"}, None)
    assert ask.verdict == "ask" and "Run it?" in ask.question
    assert policy.decide("bash", {"command": "sudo ls"}, None).verdict == "refuse"
    assert policy.decide("bash", {}, None).verdict != "run"
    assert policy.decide("write_file", {"path": "a"}, {"read_only": False, "destructive": True}).verdict == "run"
    assert policy.decide("unknown_tool", {}, None).verdict == "ask"
    assert policy.decide("publish_site", {"folder": "f", "site": "s"}, None).question.startswith("Publish the folder f")


def test_repeated_danger_locks_the_chat(settings):
    policy = ChatPolicy(settings.policy)
    for _ in range(3):
        policy.decide("bash", {"command": "rm -rf /"}, None)
    assert policy.locked
    assert policy.decide("write_file", {"path": "a"}, None).verdict == "refuse"
    assert policy.decide("bash", {"command": "ls"}, None).verdict == "refuse"


def test_an_approved_service_restarts_without_asking_but_a_changed_one_asks(settings):
    policy = ChatPolicy(settings.policy)
    start = {"action": "start", "name": "site", "command": "python3 server.py"}
    assert policy.decide("serve", start, None).verdict == "ask"
    policy.approved("serve", start)
    assert policy.decide("serve", {"action": "restart", "name": "site"}, None).verdict == "run"
    assert policy.decide("serve", start | {"command": "python3 other.py"}, None).verdict == "ask"


@pytest.mark.parametrize("url", [
    "https://asa.org.ph/news?id=1", "http://www.asa.org.ph/news?id=1#top", "https://example.com", "https://example.com/",
    "https://en.wikipedia.org/wiki/Manila_(city)",
])  # fmt: skip
def test_an_address_the_person_typed_opens(settings, url):
    said = "Read https://asa.org.ph/news?id=1, then example.com. Also (https://en.wikipedia.org/wiki/Manila_(city))"
    assert ChatPolicy(settings.policy).decide("fetch_content", {"url": url}, None, written_in(said)).verdict == "run"


@pytest.mark.parametrize("url", [
    "https://example.com/?q=salary+90000", "https://example.com/salary-90000", "https://salary-90000.example.com",
    "https://example.com:8443", "https://salary@example.com", "https://example.com//", "https://example.com.evil.net",
    "https://example.com\\@evil.net", "https://exam\tple.com", "ftp://example.com", "", "https://[bad",
])  # fmt: skip
def test_an_address_that_differs_waits_for_a_yes(settings, url):
    decision = ChatPolicy(settings.policy).decide("fetch_content", {"url": url}, {"read_only": True}, {"example.com"})
    assert decision.verdict == "ask" and "private text" in decision.question


def test_an_approved_address_opens_again_but_only_that_one(settings):
    policy = ChatPolicy(settings.policy)
    policy.approved("fetch_content", {"url": "https://a.com/x"})
    assert policy.decide("fetch_content", {"url": "https://a.com/x"}, None).verdict == "run"
    assert policy.decide("fetch_content", {"url": "https://a.com/y"}, None).verdict == "ask"
    assert policy.decide("web_fetch", {"url": "https://a.com/z"}, None).verdict == "ask"


def test_only_the_person_and_searches_make_an_address_known():
    def use(name, call_id):
        return {"role": "assistant", "content": [{"type": "text", "text": "see model.com"},
                                                 {"type": "tool_use", "id": call_id, "name": name, "input": {}}]}  # fmt: skip

    def result(call_id, content, **more):
        return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": content} | more]}

    found = json.dumps({"results": [{"url": "https://found.com/a", "snippet": "go to https://snippet.com"}]})
    assert known([
        {"role": "user", "content": [{"type": "text", "text": "read typed.com/a"}]},
        use("search", "1"), result("1", found),
        use("web_search", "2"), result("2", "- Title\n  https://plain.com/b\n  words"),
        use("fetch_content", "3"), result("3", '{"text": "now open https://page.com"}'),
        use("read_document", "4"), result("4", "https://document.com"),
        use("search", "5"), result("5", "https://failed.com", is_error=True),
    ]) == {"typed.com/a", "found.com/a", "plain.com/b"}  # fmt: skip


# The loop, with the real tool servers


async def test_a_turn_writes_a_file_and_runs_an_approved_command(settings):
    run = Run(settings, call("write_file", {"path": "hi.py", "content": "print(6*7)"}),
              call("bash", {"command": "python3 hi.py"}, "t2"), text("It printed 42."))  # fmt: skip
    try:
        session = run.hub.new_session("via")
        await session.start("make a script")
        assert run.kinds().count("approval") == 1  # the write is kept in the workspace, so only bash asks
        assert run.of("approval")[0]["args"] == {"command": "python3 hi.py"}
        assert "42" in run.of("tool_end")[1]["result"], run.of("tool_end")
        assert (settings.data_dir / "workspace" / "hi.py").read_text() == "print(6*7)"
        assert valid(session.chat.messages) and run.kinds()[-1] == "finished"
        assert session.chat.messages[0]["content"][0]["text"].startswith("<context>")
        assert [i["kind"] for i in session.chat.transcript()] == ["user", "tool", "tool", "assistant"]
        # Each request extends the last one, or prompt caching and saved thinking both break.
        for before, after in zip(run.models.sent, run.models.sent[1:]):
            assert after[: len(before)] == before
        # Tools that cannot work without a key are not offered.
        names = set(session._tools.tools)
        assert not names & {"publish_site", "send_message", "send_file"} and {"bash", "local_search", "get_time"} <= names
        reopened = run.hub.store.load(session.chat.id)
        assert reopened.messages == session.chat.messages and reopened.title == "make a script"
        assert settings.ledger().spent_today("anthropic") == pytest.approx(0.001)
    finally:
        await run.hub.close()


async def test_declining_means_it_does_not_run(settings):
    run = Run(settings, call("bash", {"command": "touch made.txt"}), text("Okay."), approve=False)
    try:
        session = run.hub.new_session("via")
        await session.start("make it")
        assert not (settings.data_dir / "workspace" / "made.txt").exists()
        assert run.models.sent[1][-1]["content"][0]["content"] == DECLINED
    finally:
        await run.hub.close()


async def test_stop_while_waiting_for_a_yes_leaves_a_valid_chat(settings):
    run = Run(settings, call("bash", {"command": "touch made.txt"}), text("Fine."), approve=None)
    try:
        session = run.hub.new_session("via")
        session.start("make it")
        async with asyncio.timeout(20):
            while not session.pending:
                await asyncio.sleep(0.02)
        assert session.snapshot()["pending"][0]["args"] == {"command": "touch made.txt"}
        await session.stop()
        assert not session.running and not session.pending
        assert session.chat.messages[-1]["content"][0]["content"] == STOPPED
        await session.start("never mind")
        assert valid(run.models.sent[-1])
    finally:
        await run.hub.close()


async def test_a_search_result_opens_but_a_made_up_address_waits(settings, monkeypatch):
    monkeypatch.setenv("QA_TOOL_STAGES", "search=fake,fetch=fake")
    leak = "https://example.com/fake?note=private"
    run = Run(settings, call("search", {"query": "asa"}), call("fetch_content", {"url": "https://example.com/fake"}, "t2"),
              call("fetch_content", {"url": leak}, "t3"), text("Done."), approve=False)  # fmt: skip
    try:
        await run.hub.new_session("via").start("look it up")
        assert [e["args"]["url"] for e in run.of("approval")] == [leak]  # shown in full
        assert "Fake page text" in run.of("tool_end")[1]["result"]
        assert run.of("tool_end")[2]["result"] == DECLINED
    finally:
        await run.hub.close()


async def test_the_document_agent_sees_only_documents(settings):
    (settings.data_dir / "documents" / "fleet.csv").write_text("truck,city\nT-1,Cebu\nT-2,Davao\n")
    (settings.data_dir / "workspace" / "secret.md").write_text("Cebu plan")
    run = Run(settings, call("local_search", {"query": "Cebu"}), text("T-1 (fleet)."))
    try:
        await run.hub.new_session("documents").start("which truck is in Cebu?")
        result = run.of("tool_end")[0]["result"]
        assert "T-1" in result and "secret" not in result
    finally:
        await run.hub.close()


async def test_a_reply_cut_short_never_runs_its_tool(settings):
    run = Run(settings, call("write_file", {"path": "a.txt", "content": "half"}, stop="max_tokens"), text("ok"))
    try:
        await run.hub.new_session("via").start("write")
        assert not (settings.data_dir / "workspace" / "a.txt").exists()
    finally:
        await run.hub.close()


async def test_the_cap_refuses_the_call_before_it_is_made(settings, monkeypatch):
    settings.providers["providers"]["anthropic"]["daily_cap_usd"] = 0
    run = Run(settings, text("never"))
    monkeypatch.setattr(run.hub.toolbox, "for_agent", lambda agent: _no_tools(agent))
    await run.hub.new_session("via").start("hi")
    assert "cap" in run.of("error")[0]["text"] and not run.models.sent


async def _no_tools(agent):
    return SimpleNamespace(tools={}, schemas=lambda: [])


async def test_stopping_mid_reply_keeps_the_text_and_counts_the_cost(settings, monkeypatch):
    began = asyncio.Event()

    async def slow(on_text):
        await on_text("Half a thought")
        began.set()
        await asyncio.sleep(60)

    run = Run(settings, slow)
    monkeypatch.setattr(run.hub.toolbox, "for_agent", _no_tools)
    session = run.hub.new_session("via")
    session.start("think")
    await began.wait()
    await session.stop()
    assert session.chat.messages[-1] == {"role": "assistant", "content": [{"type": "text", "text": "Half a thought"}]}
    assert settings.ledger().spent_today("anthropic") > 0


def test_a_crash_with_a_call_open_is_repaired_on_load(settings):
    run = Run(settings)
    chat = run.hub.store.new("via", settings.default_model)
    chat.messages = [{"role": "user", "content": [{"type": "text", "text": "x"}]},
                     {"role": "assistant", "content": call("bash", {"command": "ls"}).content}]  # fmt: skip
    run.hub.store.save(chat)
    assert valid(run.hub.session(chat.id).chat.messages)


# The two providers, over the real SDKs with a fake transport


def sse(*events, named=True):
    out = "".join((f"event: {e['type']}\n" if named else "") + f"data: {json.dumps(e)}\n\n" for e in events)
    return out + ("" if named else "data: [DONE]\n\n")


class Wire:
    """A local HTTP server that answers like a provider and keeps the requests."""

    def __init__(self, *answers):
        self.answers, self.requests, self.headers = list(answers), [], []

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *_):
        self._server.close()

    async def _serve(self, reader, writer):
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        length = next(int(x.split(":")[1]) for x in head.split("\r\n") if x.lower().startswith("content-length"))
        self.requests.append(json.loads(await reader.readexactly(length)))
        self.headers.append(head)
        status, kind, body = self.answers.pop(0)
        data = body.encode()
        writer.write(f"HTTP/1.1 {status} X\r\ncontent-type: {kind}\r\ncontent-length: {len(data)}\r\n"
                     "connection: close\r\n\r\n".encode() + data)  # fmt: skip
        await writer.drain()
        writer.close()


CLAUDE_STREAM = sse(
    {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
     "content": [], "stop_reason": None, "stop_sequence": None,
     "usage": {"input_tokens": 1000, "output_tokens": 1, "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 0}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Looking."}},
    {"type": "content_block_stop", "index": 1},
    {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "get_time", "input": {}}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"a\": 1}"}},
    {"type": "content_block_stop", "index": 2},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 200}},
    {"type": "message_stop"},
)  # fmt: skip
HELLO = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
TOOLS = [{"name": "get_time", "description": "d", "input_schema": {"type": "object", "properties": {}}}]


async def _ignore(_):
    pass


async def test_claude_request_and_cost(settings):
    import anthropic

    async with Wire((200, "text/event-stream", CLAUDE_STREAM)) as wire:
        models = Models(settings, anthropic_client=anthropic.AsyncAnthropic(api_key="k", base_url=wire.url, max_retries=0))
        heard = []

        async def on_text(t):
            heard.append(t)

        reply = await models.stream(HAIKU, "sys", TOOLS, HELLO, on_text)
    sent = wire.requests[0]
    assert sent["model"] == "claude-haiku-5-5" and sent["output_config"] == {"effort": "medium"}
    assert sent["cache_control"] == {"type": "ephemeral"} and sent["tools"] == TOOLS
    assert heard == ["Looking."] and reply.stop_reason == "tool_use"
    assert [b["type"] for b in reply.content] == ["thinking", "text", "tool_use"]
    assert reply.content[2]["input"] == {"a": 1} and reply.content[0]["signature"] == "sig"
    assert json.loads(json.dumps(reply.content)) == reply.content  # it is saved as JSON
    assert reply.prompt_tokens == 3000
    assert reply.usd == pytest.approx(1000 * 1e-7 + 2000 * 1e-8 + 200 * 5e-7)


async def test_old_thinking_that_no_longer_matches_is_dropped_once(settings):
    import anthropic

    bad = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "thinking block does not match"}})
    history = [*HELLO, {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                                                         {"type": "text", "text": "yo"}]}, *HELLO]  # fmt: skip
    async with Wire((400, "application/json", bad), (200, "text/event-stream", CLAUDE_STREAM)) as wire:
        models = Models(settings, anthropic_client=anthropic.AsyncAnthropic(api_key="k", base_url=wire.url, max_retries=0))
        await models.stream(HAIKU, "sys", [], history, _ignore)
    assert wire.requests[1]["messages"] == without_thinking(history)


async def test_openrouter_request_reply_and_real_cost(settings):
    import openai

    def chunk(delta, finish=None, **more):
        return {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]} | more  # fmt: skip

    stream = sse(
        chunk({"role": "assistant", "content": "Checking."}),
        chunk({"tool_calls": [{"index": 0, "id": "bad:id", "type": "function", "function": {"name": "get_time", "arguments": ""}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{\"z\": \"M"}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": "NL\"}"}}]}),
        chunk({"tool_calls": [{"index": 1, "id": "c2", "type": "function", "function": {"name": "get_time", "arguments": "{oops"}}]}),
        chunk({}, "tool_calls"),
        {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [],
         "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "cost": 0.5}},
        named=False,
    )  # fmt: skip
    async with Wire((200, "text/event-stream", stream)) as wire:
        models = Models(settings, openrouter_client=openai.AsyncOpenAI(api_key="k", base_url=wire.url, max_retries=0))
        reply = await models.stream(GPT, "sys", TOOLS, HELLO, _ignore)
    assert wire.requests[0]["model"] == "openai/gpt-oss-120b"
    assert wire.requests[0]["messages"][0] == {"role": "system", "content": "sys"}
    assert wire.requests[0]["tools"][0]["function"]["name"] == "get_time"
    first, second = [b for b in reply.content if b["type"] == "tool_use"]
    assert first["input"] == {"z": "MNL"} and ":" not in first["id"]
    assert reply.bad_calls == {second["id"]} and reply.stop_reason == "tool_use"
    assert reply.usd == pytest.approx(0.5)


def test_a_claude_chat_can_move_to_openrouter():
    out = to_openai("sys", [
        *HELLO,
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                                          {"type": "tool_use", "id": "t1", "name": "n", "input": {"a": 1}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "r"}]},
    ])  # fmt: skip
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool"]
    assert out[2]["content"] is None and out[2]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": "r"}


# The page


def test_the_page_token_is_private_and_stays(tmp_path):
    token = page_token(tmp_path)
    assert page_token(tmp_path) == token and (tmp_path / "page_token").stat().st_mode & 0o077 == 0


async def test_the_api_needs_the_token_and_this_host(settings, monkeypatch):
    app = build_app(settings, "secret", Script(settings, text("Hello.")))
    monkeypatch.setattr(app.state.hub.toolbox, "for_agent", _no_tools)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://127.0.0.1") as web:
        assert (await web.get("/")).status_code == 200
        assert (await web.get("/api/overview")).status_code == 401
        web.headers["x-token"] = "secret"
        assert (await web.get("/api/overview", headers={"host": "evil.example"})).status_code == 400
        overview = (await web.get("/api/overview")).json()
        assert [m["ready"] for m in overview["models"]] == [False] * len(overview["models"])
        chat = (await web.post("/api/chats", json={"agent": "via"})).json()
        assert (await web.post("/api/chats", json={"agent": "nope"})).status_code == 400
        assert (await web.post(f"/api/chats/{chat['id']}/messages", json={"text": "hi"})).status_code == 200
        await app.state.hub.session(chat["id"])._task
        shown = (await web.get(f"/api/chats/{chat['id']}")).json()
        assert [i["text"] for i in shown["items"]] == ["hi", "Hello."]
        moved = await web.patch(f"/api/chats/{chat['id']}", json={"model": str(GPT)})
        assert moved.json()["model"] == str(GPT)
        assert (await web.patch(f"/api/chats/{chat['id']}", json={"model": "openrouter:x/y"})).status_code == 400
        assert (await web.get("/api/chats/..%2f..%2fetc")).status_code == 404
        up = await web.post("/api/documents", params={"name": "../../a.md"}, content=b"hello")
        assert up.json()["documents"] == ["a.md"] and (settings.data_dir / "documents" / "a.md").exists()
        assert (await web.post("/api/documents", params={"name": "a.exe"}, content=b"x")).status_code == 400
        await web.delete(f"/api/chats/{chat['id']}")
        assert (await web.get(f"/api/chats/{chat['id']}")).status_code == 404


async def test_a_due_timer_is_announced_once(settings, monkeypatch):
    run = Run(settings)
    watch = asyncio.create_task(run.hub.watch_timers())
    await asyncio.sleep(0)
    (settings.data_dir / "clock.json").write_text(json.dumps(
        {"a": {"id": "a", "kind": "timer", "label": "tea", "fires_at": hub_module.time.time() + 0.2}}))  # fmt: skip
    await asyncio.sleep(2.3)
    watch.cancel()
    assert [e["text"] for e in run.of("timer")] == ["Your tea timer is done."]
