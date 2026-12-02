"""Loopback client for T3 Code v0.1.13 orchestration protocol 2.

Wire reference: pingdotgg/t3code@bc0f04da94f64b5e487c598761a43b4cf06b2ac9,
packages/contracts/src/{environmentHttp,orchestrationV2,rpc}.ts (MIT).
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import aiohttp


class T3Unavailable(Exception):
    pass


class T3RPC:
    def __init__(self, origin: str, token: str, http: aiohttp.ClientSession) -> None:
        self.origin = origin
        self.http = http
        self.headers = {"Authorization": "Bearer " + token, "X-T3-Orchestration-Protocol": "2"}

    async def _request(self, method: str, path: str, data: dict[str, Any] | None = None) -> Any:
        try:
            async with self.http.request(
                method,
                self.origin + path,
                headers=self.headers,
                allow_redirects=False,
                json=data,
            ) as response:
                if response.status != 200:
                    raise T3Unavailable
                return await response.json()
        except (aiohttp.ClientError, TimeoutError, ValueError) as error:
            raise T3Unavailable from error

    async def read(self, path: str, *, ticket: bool = False) -> Any:
        return await self._request("POST" if ticket else "GET", path)

    async def mutate_project(self, command: dict[str, Any]) -> None:
        await self._request("POST", "/api/projects/mutate", command)

    @asynccontextmanager
    async def request(
        self, tag: str, payload: dict[str, Any]
    ) -> AsyncIterator[aiohttp.ClientWebSocketResponse]:
        try:
            response = await self.read("/api/auth/websocket-ticket/rpc", ticket=True)
            async with self.http.ws_connect(
                self.origin.replace("http:", "ws:", 1) + "/ws",
                params={"orchestrationProtocol": "2", "wsTicket": response["ticket"]},
                max_msg_size=16 << 20,
                heartbeat=20,
            ) as socket:
                await socket.send_json(
                    {"_tag": "Request", "id": "1", "tag": tag, "payload": payload, "headers": []}
                )
                yield socket
        except (aiohttp.ClientError, TimeoutError, KeyError, TypeError, ValueError) as error:
            raise T3Unavailable from error

    async def call(self, tag: str, payload: dict[str, Any], *, first_snapshot: bool = False) -> Any:
        async with self.request(tag, payload) as socket:
            while True:
                frame = await socket.receive_json(timeout=5)
                if frame.get("requestId") != "1":
                    continue
                if first_snapshot and frame.get("_tag") == "Chunk":
                    await socket.send_json({"_tag": "Ack", "requestId": "1"})
                    for item in frame["values"]:
                        if item.get("kind") == "snapshot":
                            head = item["projection"]["thread"]
                            if "ids" in item:
                                head["id"] = item["ids"][head["id"]]
                            return head
                if frame.get("_tag") == "Exit":
                    result = frame["exit"]
                    if result.get("_tag") == "Success":
                        return result.get("value")
                    raise T3Unavailable

    async def subscribe_thread(self, thread: str) -> AsyncGenerator[dict[str, Any], None]:
        async with self.request(
            "orchestration.subscribeThread", {"threadId": thread, "acceptCompactIds": False}
        ) as socket:
            while True:
                frame = await socket.receive_json()
                if frame.get("requestId") != "1":
                    continue
                if frame["_tag"] == "Exit":
                    raise T3Unavailable
                if frame["_tag"] == "Chunk":
                    await socket.send_json({"_tag": "Ack", "requestId": "1"})
                    for value in frame["values"]:
                        yield value

    async def dispatch(self, command: dict[str, Any]) -> None:
        await self.call("orchestration.dispatchCommand", command)
