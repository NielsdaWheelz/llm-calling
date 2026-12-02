"""One authenticated model tool endpoint for the selected Codex writer."""

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
import socket
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .codex_app_server import CodexAppServerClient, CodexAppServerResponseError
from .errors import ProtocolDefect

if TYPE_CHECKING:
    from mcp.types import Tool

    from ._worker_codex import CodexWorker

NAMESPACE = "codex_tui"

ModelToolHandler = Callable[
    [str, dict[str, Any], str, str, str | None, CodexAppServerClient], Awaitable[str]
]


@dataclass(frozen=True)
class ModelTool:
    spec: Tool
    handler: ModelToolHandler


class ModelMount:
    def __init__(self, client: CodexAppServerClient, port: int, bearer: str) -> None:
        self.client = client
        self.config = {
            "url": f"http://127.0.0.1:{port}/mcp",
            "http_headers": {"Authorization": bearer},
            "default_tools_approval_mode": "approve",
        }
        self._owner: CodexWorker | None = None

    def bind(self, worker: CodexWorker) -> None:
        if self._owner is not None or worker.client is not self.client:
            raise ProtocolDefect("Codex model tools changed writer")
        self._owner = worker

    def owns_turn(self, thread_id: str, turn_id: str) -> bool:
        worker = self._owner
        if worker is None or not worker.connected or thread_id != worker.thread_id:
            return False
        turn = worker._active.get(turn_id)
        return turn is not None and turn.thread == thread_id


def _call_scope(meta: dict[str, Any]) -> tuple[str, str, str | None] | None:
    native = meta.get("x-codex-turn-metadata", {})
    if isinstance(native, str):
        try:
            native = json.loads(native)
        except ValueError:
            return None
    if not isinstance(native, dict):
        return None
    thread = meta.get("threadId", native.get("thread_id"))
    turn = meta.get("turnId", native.get("turn_id"))
    if (
        not isinstance(thread, str)
        or not thread
        or native.get("thread_id", thread) != thread
        or not isinstance(turn, str)
        or not turn
        or native.get("turn_id", turn) != turn
    ):
        return None
    call = meta.get("callId", meta.get("itemId"))
    return thread, turn, call if isinstance(call, str) and call else None


@asynccontextmanager
async def open_model_mount(
    client: CodexAppServerClient, cwd: Path, tools: Sequence[ModelTool]
) -> AsyncIterator[ModelMount | None]:
    if not tools:
        yield None
        return

    # A loaded thread ignores configuration overrides. The normal drain/reopen
    # boundary owns releasing it, including any queued or in-flight work.
    try:
        loaded = await client.request("thread/loaded/list", {"limit": 1})
        effective = await client.request("config/read", {"includeLayers": False, "cwd": str(cwd)})
    except CodexAppServerResponseError:
        yield None
        return
    config = effective.get("config") if isinstance(effective, dict) else None
    servers = config.get("mcp_servers", {}) if isinstance(config, dict) else None
    if (
        not isinstance(loaded, dict)
        or loaded.get("data") != []
        or loaded.get("nextCursor") is not None
        or not isinstance(servers, dict)
        or NAMESPACE in servers
    ):
        yield None
        return

    import uvicorn
    from mcp.server.lowlevel import Server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.server.transport_security import TransportSecuritySettings
    from mcp.types import CallToolResult, TextContent

    class LoopbackServer(uvicorn.Server):
        # The managed worker owns signals and native drain.
        @contextmanager
        def capture_signals(self):
            yield

    entries = {tool.spec.name: tool for tool in tools}
    if len(entries) != len(tools):
        raise ProtocolDefect("Codex model tools reused a name")
    server = Server(NAMESPACE)

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [tool.spec for tool in tools]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> CallToolResult:
        meta = server.request_context.meta
        scope = _call_scope(meta.model_dump(by_alias=True, exclude_none=True)) if meta else None
        selected = entries.get(name)
        output = None
        if scope is not None and selected is not None and mount.owns_turn(*scope[:2]):
            try:
                output = await selected.handler(name, arguments, *scope, client)
            except Exception:
                # Adapter failures and native RPC details stay off the model wire.
                pass
        return CallToolResult(
            isError=output is None,
            content=[
                TextContent(
                    type="text",
                    text=output or "This tool is unavailable for the selected Codex turn.",
                )
            ],
        )

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        bearer = "Bearer " + secrets.token_urlsafe(32)
        mount = ModelMount(client, port, bearer)
        secret = bearer.encode("ascii")
        manager = StreamableHTTPSessionManager(
            app=server,
            json_response=True,
            stateless=True,
            max_request_body_size=64 * 1024,
            security_settings=TransportSecuritySettings(allowed_hosts=[f"127.0.0.1:{port}"]),
        )

        async def app(scope, receive, send):
            if scope["path"] != "/mcp":
                status = 404
            elif not hmac.compare_digest(dict(scope["headers"]).get(b"authorization", b""), secret):
                status = 401
            else:
                await manager.handle_request(scope, receive, send)
                return
            await send({"type": "http.response.start", "status": status, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        http = LoopbackServer(
            uvicorn.Config(
                app,
                lifespan="off",
                ws="none",
                access_log=False,
                log_config=None,
                proxy_headers=False,
                timeout_graceful_shutdown=5,
            )
        )
        async with manager.run():
            running = asyncio.create_task(http.serve(sockets=[listener]))
            try:
                async with asyncio.timeout(5):
                    while not http.started:
                        if running.done():
                            await running
                            raise ProtocolDefect("Codex model tool endpoint failed to start")
                        await asyncio.sleep(0.01)
                yield mount
            finally:
                http.should_exit = True
                await running
