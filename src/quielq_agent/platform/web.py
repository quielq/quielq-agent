"""The chat page, served on this machine only.

An agent here can run commands and approve nothing itself, so the page must be hard to drive from
anywhere else. Every API call carries a token kept in data/, which no tool can read, and requests
from another site or host name are refused. A page an agent built and served has neither.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import os
import secrets
import webbrowser
from pathlib import Path

import uvicorn
from sse_starlette import EventSourceResponse
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from quielq_agent.platform.engine import Busy
from quielq_agent.platform.hub import Hub
from quielq_agent.platform.settings import Settings
from quielq_agent.servers.documents import DOCUMENT_TYPES

PAGE = Path(__file__).parent / "static" / "index.html"
MAX_UPLOAD_BYTES = 100_000_000
CSP = ("default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
       "img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")  # fmt: skip


def page_token(data_dir: Path) -> str:
    """One token for this install, so a bookmarked page keeps working after a restart."""
    path = data_dir / "page_token"
    if not path.is_file():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32))
    return path.read_text().strip()


class Broadcast:
    """Every open page gets every event."""

    def __init__(self):
        self._queues: set[asyncio.Queue] = set()

    async def __call__(self, event: dict) -> None:
        for queue in self._queues:
            queue.put_nowait(event)

    async def listen(self):
        queue: asyncio.Queue = asyncio.Queue()
        self._queues.add(queue)
        try:
            yield {"data": json.dumps({"type": "hello"})}
            while True:
                yield {"data": json.dumps(await queue.get(), ensure_ascii=False)}
        finally:
            self._queues.discard(queue)


def build_app(settings: Settings, token: str, models=None) -> Starlette:
    broadcast = Broadcast()
    hub = Hub(settings, broadcast, models)

    def guarded(handler):
        async def run(request: Request) -> Response:
            if not hmac.compare_digest(request.headers.get("x-token", "").encode(), token.encode()):
                return JSONResponse({"error": "Open the link the terminal printed when quielq started."}, 401)
            try:
                return await handler(request)
            except KeyError:
                return JSONResponse({"error": "That chat is gone."}, 404)
            except Busy as e:
                return JSONResponse({"error": str(e)}, 409)
            except ValueError as e:
                return JSONResponse({"error": str(e)}, 400)

        return run

    async def page(_: Request) -> Response:
        return HTMLResponse(PAGE.read_text(), headers={
            "Content-Security-Policy": CSP, "Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})  # fmt: skip

    @guarded
    async def overview(_: Request) -> Response:
        return JSONResponse(hub.overview())

    @guarded
    async def events(_: Request) -> Response:
        return EventSourceResponse(broadcast.listen())

    @guarded
    async def create(request: Request) -> Response:
        body = await request.json()
        if body.get("agent") not in hub.agents:
            raise ValueError("pick one of the listed agents")
        session = hub.new_session(body["agent"], body.get("model"))
        return JSONResponse(session.snapshot())

    @guarded
    async def chat(request: Request) -> Response:
        chat_id = request.path_params["id"]
        if request.method == "DELETE":
            await hub.delete(chat_id)
            return JSONResponse({"ok": True})
        session = hub.session(chat_id)
        if request.method == "PATCH":
            hub.set_model(session, str((await request.json()).get("model")))
        return JSONResponse(session.snapshot())

    @guarded
    async def message(request: Request) -> Response:
        text = str((await request.json()).get("text", "")).strip()
        if not text:
            raise ValueError("type a message first")
        hub.session(request.path_params["id"]).start(text)
        return JSONResponse({"ok": True})

    @guarded
    async def stop(request: Request) -> Response:
        await hub.session(request.path_params["id"]).stop()
        return JSONResponse({"ok": True})

    @guarded
    async def answer(request: Request) -> Response:
        body = await request.json()
        ok = hub.session(request.path_params["id"]).answer(str(body.get("call")), body.get("approved") is True)
        return JSONResponse({"ok": ok}, 200 if ok else 409)

    @guarded
    async def upload(request: Request) -> Response:
        """One document, sent as the raw request body, into data/documents."""
        name = Path(request.query_params.get("name", "")).name
        if not name or name.startswith("."):
            raise ValueError("that file has no usable name")
        if Path(name).suffix.lower() not in DOCUMENT_TYPES:
            raise ValueError(f"{name} is not a type I can read")
        target = settings.data_dir / "documents" / name
        if target.exists():
            raise ValueError(f"{name} is already in your documents")
        partial, size = target.with_name(f".{secrets.token_hex(6)}.part"), 0
        try:
            with open(partial, "wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise ValueError(f"{name} is over {MAX_UPLOAD_BYTES // 1_000_000} MB")
                    f.write(chunk)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
        await hub.toolbox.refresh_documents()
        return JSONResponse({"documents": hub.documents()})

    @contextlib.asynccontextmanager
    async def lifespan(_):
        timers = asyncio.create_task(hub.watch_timers())
        try:
            yield
        finally:
            timers.cancel()
            await hub.close()

    app = Starlette(
        routes=[
            Route("/", page),
            Route("/api/overview", overview),
            Route("/api/events", events),
            Route("/api/chats", create, methods=["POST"]),
            Route("/api/chats/{id}", chat, methods=["GET", "PATCH", "DELETE"]),
            Route("/api/chats/{id}/messages", message, methods=["POST"]),
            Route("/api/chats/{id}/stop", stop, methods=["POST"]),
            Route("/api/chats/{id}/answer", answer, methods=["POST"]),
            Route("/api/documents", upload, methods=["POST"]),
        ],
        # A name that resolves here but is not this machine's own means DNS rebinding.
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])],
        lifespan=lifespan,
    )
    app.state.hub = hub
    return app


def serve(settings: Settings, port: int, open_page: bool) -> None:
    token = page_token(settings.data_dir)
    url = f"http://127.0.0.1:{port}/#{token}"  # after the #, so it never reaches a log or another site
    print(f"quielq is running at {url}\nPress Ctrl-C to stop.", flush=True)
    if open_page:
        webbrowser.open(url)
    uvicorn.run(build_app(settings, token), host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=2)
