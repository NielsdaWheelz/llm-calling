"""Temporary socket journey for delayed native start receipts and child results."""

import asyncio
import base64
import hashlib
import json
from uuid import uuid4

import pytest

from provider_runtime.agent_runtime._claude_history import ClaudeHistory
from provider_runtime.agent_runtime.worker import Outcome
from tests.test_passage_delivery_journey import conversation


@pytest.mark.parametrize("proof", ["early", "late", "restart"])
async def test_exact_claude_start_proof_never_replays_input_and_preserves_live_result(
    tmp_path, proof
):
    thread, action, aside = (str(uuid4()) for _ in range(3))
    journal = tmp_path / "native.jsonl"
    text = "historical background\n\nquestion"
    effects = []
    released = asyncio.Event()
    results = tmp_path / "jobs"
    results.mkdir()

    def record_native_input():
        row = {
            "type": "user",
            "sessionId": thread,
            "uuid": action,
            "parentUuid": None,
            "message": {"content": text},
        }
        journal.write_text(json.dumps(row) + "\n")

    class Provider:
        can_steer = True
        connected = True
        thread_id = thread
        root_id = None

        def busy(self):
            return False

        async def capture_settings(self):
            return {"model": "claude-fixture"}

        async def run(self, prompt, admitted, action=None):
            effects.append((action, prompt))
            self.root_id = action
            if proof == "early":
                record_native_input()
            try:
                await released.wait()
                return Outcome("answered", answer="answer after early receipt")
            finally:
                self.root_id = None

        async def delivery_position(self, identity):
            return history.delivery_position(identity)

        async def accepted_item(self, identity, root):
            found = await self.delivery_position(identity)
            return found[1] if found and found[0] == root else ""

    history = ClaudeHistory(
        thread, tmp_path, lambda *_: journal if journal.exists() else None, lambda rows: rows
    )
    provider = Provider()
    manifest = {
        "actionId": action,
        "length": len(text.encode()),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    staged = tmp_path / "review-passages" / "staged" / aside
    staged.mkdir(parents=True)
    (staged / f"{action}.json").write_text(json.dumps({"sealed": True, "manifest": manifest}))
    (staged / f"{action}.input").write_text(text)
    key = hashlib.sha256(f"review aside {aside}".encode()).digest()[:16]
    socket_name = base64.urlsafe_b64encode(key).decode().rstrip("=")
    request = {
        "action_id": action,
        "thread": thread,
        "mode": "direct",
        "scope": "child",
        "want_result": True,
        "sealed_input": {
            "asideId": aside,
            "manifest": manifest,
            "effectiveModel": "claude-fixture",
        },
    }
    want = {"state": "accepted", "actual_root": action, "accepted_item": action + "/0"}
    result = results / f"review-{action}.result"

    async with asyncio.timeout(3.5), conversation(results, provider, socket_name) as (_, call):
        submitted = await call("review-input", **request)
        if proof == "early":
            assert submitted == want
        else:
            assert submitted == {"state": "claimed"}
        if proof == "late":
            record_native_input()
            assert await call("review-receipt", action_id=action, thread=thread) == want
        if proof != "restart":
            assert not result.exists()
            released.set()
            while not result.exists():
                await asyncio.sleep(0.01)
            header, payload = result.read_bytes().split(b"\n", 1)
            assert json.loads(header)["state"] == "answered"
            assert payload == b"answer after early receipt"
    if proof == "restart":
        record_native_input()
        async with conversation(results, provider, socket_name) as (_, call):
            assert await call("review-receipt", action_id=action, thread=thread) == want
            assert not result.exists()
    assert effects == [(action, text)]
