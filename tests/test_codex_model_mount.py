"""The local model tool transport belongs to one managed native writer."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest
from aiohttp import ClientSession

from provider_runtime.agent_runtime._codex_model_mount import ModelTool, open_model_mount
from provider_runtime.agent_runtime.codex_app_server import CodexAppServerClient

if TYPE_CHECKING:
    from provider_runtime.agent_runtime._worker_codex import CodexWorker

mcp = pytest.importorskip("mcp.types")


@pytest.mark.parametrize(
    ("loaded", "servers"),
    [(["existing"], {}), ([], {"codex_tui": {"enabled": False}})],
)
async def test_existing_native_owner_is_left_alone(tmp_path: Path, loaded, servers):
    request = AsyncMock(
        side_effect=[{"data": loaded, "nextCursor": None}, {"config": {"mcp_servers": servers}}]
    )
    client = cast(CodexAppServerClient, SimpleNamespace(request=request))
    async with open_model_mount(
        client,
        tmp_path,
        [
            ModelTool(
                mcp.Tool(
                    name="scoped",
                    inputSchema={"type": "object"},
                ),
                AsyncMock(),
            )
        ],
    ) as mount:
        assert mount is None


async def test_authenticated_model_call_requires_the_exact_live_turn(tmp_path: Path):
    request = AsyncMock(
        side_effect=[{"data": [], "nextCursor": None}, {"config": {"mcp_servers": {}}}]
    )
    client = cast(CodexAppServerClient, SimpleNamespace(request=request))
    turns = {"arrival": SimpleNamespace(thread="owner"), "sibling": SimpleNamespace(thread="child")}
    owner = cast(
        "CodexWorker",
        SimpleNamespace(client=client, connected=True, thread_id="owner", _active=turns),
    )
    handler = AsyncMock(return_value="owned result")
    spec = mcp.Tool(name="scoped", inputSchema={"type": "object"})

    async with open_model_mount(client, tmp_path, [ModelTool(spec, handler)]) as mount:
        assert mount is not None
        mount.bind(owner)
        url = str(mount.config["url"])
        headers: dict[str, Any] = {
            **cast(dict[str, str], mount.config["http_headers"]),
            "Accept": "application/json, text/event-stream",
        }
        async with ClientSession() as http:
            async with http.get(url) as reply:
                assert reply.status == 401

            async def call(meta: dict[str, Any]) -> dict[str, Any]:
                payload = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "scoped", "arguments": {}, "_meta": meta},
                }
                async with http.post(url, json=payload, headers=headers) as reply:
                    assert reply.status == 200
                    return (await reply.json())["result"]

            native = {"thread_id": "owner", "turn_id": "arrival"}
            for invalid in [
                {},
                {"threadId": "owner", "turnId": "sibling"},
                {"threadId": "child", "turnId": "sibling"},
                {"threadId": "another", "x-codex-turn-metadata": native},
            ]:
                assert (await call(invalid))["isError"]
            handler.assert_not_awaited()

            result = await call(
                {"x-codex-turn-metadata": json.dumps(native), "itemId": "native-call"}
            )
            assert result["content"] == [{"type": "text", "text": "owned result"}]
            handler.assert_awaited_once_with(
                "scoped", {}, "owner", "arrival", "native-call", client
            )

            turns.pop("arrival")
            assert (await call({"threadId": "owner", "turnId": "arrival"}))["isError"]
            assert handler.await_count == 1
