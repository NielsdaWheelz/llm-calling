"""Temporary exact Claude steering journey through a controlled native stream."""

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from provider_runtime.agent_runtime import _worker_claude
from provider_runtime.agent_runtime._claude_history import ClaudeHistory
from provider_runtime.agent_runtime._worker_claude import ClaudeWorker
from tests.test_passage_delivery_journey import conversation


@pytest.mark.parametrize("disposition", ["same_root", "next_root", "pending_result", "silent"])
async def test_steer_receives_the_actual_native_occurrence(tmp_path, monkeypatch, disposition):
    next_root = disposition == "next_root"
    monkeypatch.setattr(_worker_claude, "_STEER_CUSTODY_SECONDS", 0.1, raising=False)
    thread, initial, action = (str(uuid4()) for _ in range(3))
    journal = tmp_path / "native.jsonl"
    sent = []
    events = asyncio.Queue()

    def observe(row):
        with journal.open("a") as stream:
            stream.write(json.dumps({"sessionId": thread, **row}) + "\n")

    class Stream:
        async def receive_messages(self):
            while True:
                yield await events.get()

        async def query(self, stream):
            async for item in stream:
                identity = item["uuid"]
                sent.append(identity)
                if identity == action and disposition == "silent":
                    return
                if identity == initial or next_root:
                    if identity == action:
                        await events.put(
                            {
                                "type": "result",
                                "session_id": thread,
                                "user_message_uuids": [initial],
                                "subtype": "success",
                                "result": "done",
                            }
                        )
                        await events.put(
                            {
                                "type": "command_lifecycle",
                                "session_id": thread,
                                "command_uuid": initial,
                                "state": "completed",
                            }
                        )
                    observe(
                        {
                            "type": "user",
                            "uuid": identity,
                            "parentUuid": initial if identity == action else None,
                            "message": {"content": item["message"]["content"]},
                        }
                    )
                else:
                    observe(
                        {
                            "type": "attachment",
                            "uuid": action + "-journal",
                            "parentUuid": initial,
                            "attachment": {
                                "type": "queued_command",
                                "source_uuid": action,
                                "commandMode": "prompt",
                                "rowSource": "local",
                                "hostsOwnTurn": True,
                                "prompt": item["message"]["content"],
                            },
                        }
                    )
                if identity == action and next_root:
                    await events.put({"type": "user", "session_id": thread, "uuid": identity})
                    return
                if identity == action and disposition == "pending_result":
                    await events.put(
                        {
                            "type": "result",
                            "session_id": thread,
                            "user_message_uuids": [action],
                            "subtype": "success",
                            "result": "done",
                        }
                    )
                    return
                await events.put(
                    {
                        "type": "command_lifecycle",
                        "session_id": thread,
                        "command_uuid": identity,
                        "state": "started",
                    }
                )
                await events.put({"type": "user", "session_id": thread, "uuid": identity})

    native = Stream()
    client = SimpleNamespace(_query=native, query=native.query)
    terminal = SimpleNamespace(show=lambda text: None, interaction=None)
    provider = ClaudeWorker(
        SimpleNamespace(ClaudeSDKError=ValueError), client, terminal, thread, tmp_path
    )
    provider.history = ClaudeHistory(
        thread, tmp_path, lambda *_: journal if journal.exists() else None, lambda rows: rows
    )
    receiving = asyncio.create_task(provider._receive())
    try:
        async with asyncio.timeout(4), conversation(tmp_path, provider) as (_, call):
            view = await call("review-controls")
            shared = {"thread": thread, "epoch": view["epoch"], "scope": "note"}
            brief = "the identical words"
            first = await call(
                "review-input", action_id=initial, mode="direct", brief=brief, **shared
            )
            assert first["state"] == "accepted"
            args = dict(
                action_id=action, mode="direct", brief=brief, observed_root=initial, **shared
            )
            actual = await call("review-input", **args)
            if disposition == "silent":
                assert actual["state"] == "unknown"
                assert not provider.connected
                assert sent == [initial, action]
                return
            want = {
                "state": "steered",
                "actual_root": action if next_root else initial,
                "accepted_item": action + ("/0" if next_root else "-journal/0"),
            }
            if next_root:
                want["reason"] = "next_turn"
            assert actual == want
            assert await call("review-input", **args) == want
            assert await call("review-receipt", action_id=action, thread=thread) == want
            assert sent == [initial, action]
            if next_root:
                assert provider.busy()
                await events.put(
                    {
                        "type": "result",
                        "session_id": thread,
                        "user_message_uuids": [action],
                        "subtype": "success",
                        "result": "done",
                    }
                )
                while provider.busy():
                    await asyncio.sleep(0.01)
            if disposition == "pending_result":
                while (await call("review-controls"))["state"] != "idle":
                    await asyncio.sleep(0.01)
        state = tmp_path / "managed-worker.sock.json"
        worker = json.loads(state.read_text())
        entry = worker["entries"][action]
        entry.update(state="claimed")
        for key in ("actual_root", "accepted_item", "reason"):
            entry.pop(key, None)
        state.write_text(json.dumps(worker))
        async with asyncio.timeout(4), conversation(tmp_path, provider) as (_, call):
            assert await call("review-receipt", action_id=action, thread=thread) == want
            assert sent == [initial, action]
    finally:
        receiving.cancel()
        await asyncio.gather(receiving, return_exceptions=True)
