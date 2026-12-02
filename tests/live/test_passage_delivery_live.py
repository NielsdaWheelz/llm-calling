"""Temporary live identity journeys through the managed worker socket."""

import asyncio
import os
import shutil
from pathlib import Path
from uuid import uuid4

import pytest

from provider_runtime.agent_runtime._worker_claude import ClaudeWorker
from provider_runtime.agent_runtime._worker_codex import CodexWorker
from tests.test_passage_delivery_journey import conversation

pytestmark = pytest.mark.live_provider


class Terminal:
    def show(self, text):
        pass

    async def approve(self, message):
        return '"command": "sleep 12"' in message


@pytest.mark.parametrize("provider", ["codex", "claude"])
async def test_proven_provider_item_for_each_start_steer_and_queue(tmp_path, provider):
    if os.getenv("SKID_PASSAGE_DELIVERY_LIVE") != "1":
        pytest.skip("set SKID_PASSAGE_DELIVERY_LIVE=1")
    executable = Path(shutil.which(provider) or "")
    terminal = Terminal()
    config = (
        CodexWorker.open(executable, tmp_path, terminal, None, None, "never", "read-only")
        if provider == "codex"
        else ClaudeWorker.open(executable, tmp_path, terminal, None, None, None)
    )
    async with asyncio.timeout(85), config as session, conversation(tmp_path, session) as (_, call):
        first = str(uuid4())
        start = (
            "typed [1] 👩🏻‍💻\n[1]\n> source text\n"
            "Run Bash command 'sleep 12' before answering OK. Use no other tools."
        )
        same = "typed [1] 👩🏻‍💻\n[1]\n> source text\nAfter the tool, say OK."
        target = await call("review-controls")
        shared = {"thread": session.thread_id, "epoch": target["epoch"], "scope": "note"}

        first_result = await call(
            "review-input", action_id=first, mode="direct", brief=start, **shared
        )
        assert first_result["state"] == "accepted"
        root = first_result["actual_root"]
        steered = []
        for _ in range(2):
            action = str(uuid4())
            result = await call(
                "review-input",
                action_id=action,
                mode="direct",
                observed_root=root,
                brief=same,
                **shared,
            )
            assert result["state"] == "steered"
            if result["actual_root"] != root:
                assert provider == "claude" and result["reason"] == "next_turn"
            else:
                assert result.get("reason", "") == ""
            steered.append(action)

        queued = None
        if provider == "codex":
            queued = str(uuid4())
            queue_result = await call(
                "review-input",
                action_id=queued,
                mode="queue",
                observed_root=root,
                brief=same,
                **shared,
            )
            assert queue_result == {"state": "queued"}

        async def receipt(action):
            while True:
                seen = await call("review-receipt", thread=session.thread_id, action_id=action)
                if seen.get("accepted_item"):
                    return seen
                assert seen["state"] in ("queued", "accepted", "steered")
                await asyncio.sleep(0.15)

        actions = [first, *steered, *([queued] if queued else [])]
        received = [await receipt(action) for action in actions]
        assert len({r["accepted_item"] for r in received}) == len(received)
        assert received[1]["actual_root"] == root
        assert received[-1]["actual_root"] != root
        for action, observed in zip(actions, received, strict=True):
            assert (
                await session.accepted_item(action, observed["actual_root"])
                == observed["accepted_item"]
            )
        for action, text in zip(actions, [start, *([same] * (len(actions) - 1))], strict=True):
            match = await receipt(action)
            cursor = ""
            while True:
                page = await session.page(cursor)
                found = [
                    block["visibleText"]
                    for block in page["blocks"]
                    if block["source"]["item"] == match["accepted_item"]
                ]
                if found:
                    assert found == [text]
                    assert (
                        found[0].encode().index(b"\n[1]\n") + 1
                        == text.encode().index(b"\n[1]\n") + 1
                    )
                    break
                cursor = page["next_cursor"]
                assert cursor
