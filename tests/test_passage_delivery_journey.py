"""Temporary passage delivery journey over the worker's Unix socket and real TTY."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from provider_runtime.agent_runtime.worker import Outcome, Worker


class Provider:
    can_steer = False
    connected = True
    thread_id = "test-thread"
    root_id = None

    def __init__(self):
        self.effects = []
        self.release = asyncio.Event()

    def busy(self):
        return False

    async def run(self, text, admitted, action=None):
        self.effects.append((action, text))
        self.root_id = f"root-{len(self.effects)}"
        admitted(self.root_id, f"user-{len(self.effects)}")
        await self.release.wait()
        self.root_id = None
        return Outcome("answered", answer="done")

    async def interrupt(self, expected=None):
        self.release.set()


@asynccontextmanager
async def conversation(tmp_path, provider, socket_name="worker.sock"):
    with (
        TemporaryDirectory(prefix="delivery-", dir="/tmp") as socket_dir,
        create_pipe_input() as tty,
        create_app_session(input=tty, output=DummyOutput()),
    ):
        path = Path(socket_dir) / socket_name
        worker = Worker(tmp_path)
        serving = asyncio.create_task(worker.serve(path, provider))
        try:
            async with asyncio.timeout(5):
                while not path.is_socket():
                    if serving.done():
                        serving.result()
                    await asyncio.sleep(0.01)

            async def call(op, **body):
                reader, writer = await asyncio.open_unix_connection(path)
                try:
                    writer.write(json.dumps({"op": op, **body}).encode() + b"\n")
                    await writer.drain()
                    return json.loads(await reader.readline())
                finally:
                    writer.close()
                    await writer.wait_closed()

            yield tty, call
        finally:
            worker.closed.set()
            await serving


async def test_shared_editor_replay_and_revision_are_checked_at_admission(tmp_path):
    provider = Provider()
    async with conversation(tmp_path, provider) as (_, call):
        view = await call("review-controls")
        editor = view["editor"]
        epoch = view["epoch"]
        edit = dict(
            edit_id=str(uuid4()),
            thread=provider.thread_id,
            epoch=epoch,
            edit={
                "editor": editor["id"],
                "expectedRevision": editor["revision"],
                "start": 0,
                "end": 0,
                "segments": [{"text": "left👩🏻‍💻right"}],
                "caret": 5,
            },
        )
        applied = await call("managed-editor", **edit)
        assert applied["state"] == "applied"
        assert await call("managed-editor", **edit) == applied
        refused = await call(
            "review-input",
            action_id=str(uuid4()),
            thread=provider.thread_id,
            epoch=epoch,
            mode="direct",
            scope="main",
            editor_revision=editor["revision"],
            brief="left👩🏻‍💻right",
        )
        assert refused == {"state": "refused", "reason": "editor_changed"}
        assert not provider.effects

        action = str(uuid4())
        inputs = dict(
            action_id=action,
            thread=provider.thread_id,
            epoch=epoch,
            mode="direct",
            scope="main",
            editor_revision=applied["editor"]["revision"],
            brief="left👩🏻‍💻right",
        )
        expected = {"state": "accepted", "actual_root": "root-1", "accepted_item": "user-1"}
        assert await call("review-input", **inputs) == expected
        assert await call("review-input", **inputs) == expected
        assert provider.effects == [(action, "left👩🏻‍💻right")]
        assert (await call("review-controls"))["editor"]["segments"] == []

    async with conversation(tmp_path, provider) as (_, call):
        assert (await call("review-controls"))["editor"]["segments"] == []
        assert await call("review-receipt", action_id=action, thread=provider.thread_id) == expected


async def test_tty_enter_without_gateway_retains_draft_and_never_dispatches(tmp_path):
    provider = Provider()
    async with conversation(tmp_path, provider) as (tty, call):
        tty.send_text("keep it\r")
        async with asyncio.timeout(2):
            while True:
                view = await call("review-controls")
                if view.get("editor", {}).get("pending"):
                    break
                await asyncio.sleep(0.02)
        assert view["editor"]["segments"] == [{"text": "keep it"}]
        assert not provider.effects


async def test_cancelled_pending_input_cannot_fire_after_gateway_recovers(tmp_path):
    provider = Provider()
    async with conversation(tmp_path, provider) as (tty, call):
        tty.send_text("still here\r")
        async with asyncio.timeout(2):
            while True:
                view = await call("review-controls")
                state = view["editor"]
                if state.get("pending"):
                    break
                await asyncio.sleep(0.02)
        action = state["pending"]
        shared = dict(action_id=action, thread=provider.thread_id, epoch=view["epoch"])
        assert await call(
            "managed-pending-cancel", editor_revision=state["revision"], **shared
        ) == {"state": "cancelled"}
        result = await call(
            "review-input",
            mode="direct",
            scope="main",
            editor_revision=state["revision"],
            brief="still here",
            **shared,
        )
        assert result == {"state": "refused", "reason": "draft_kept"}
        assert not provider.effects
        assert (await call("review-controls"))["editor"]["segments"] == [{"text": "still here"}]


def test_queued_deliveries_keep_acceptance_order_on_restart(tmp_path):
    from provider_runtime.agent_runtime._worker_review import ReviewInputs

    path = tmp_path / "worker.json"
    inputs = ReviewInputs(path, "thread", lambda: None)
    actions = ("ffffffff-ffff-4fff-bfff-ffffffffffff", "11111111-1111-4111-8111-111111111111")
    for action in actions:
        _, fresh = inputs.reserve(
            {"action_id": action, "thread": "thread", "mode": "queue", "scope": "note"}
        )
        assert fresh
        inputs.queue(action, action)
    reopened = ReviewInputs(path, "thread", lambda: None)
    assert tuple(action for action, _ in reopened.queued()) == actions


async def test_initial_peer_uses_idle_admission_and_never_enters_twice(tmp_path):
    class SteeringProvider(Provider):
        can_steer = True

        def __init__(self):
            super().__init__()
            self.steers = []
            self.external_turn = True

        def busy(self):
            return self.external_turn

        async def steer(self, text, action):
            self.steers.append(text)
            return self.root_id, "peer-item"

    provider = SteeringProvider()
    denied = {"state": "failed", "reason": "initial_not_ready"}
    async with asyncio.timeout(4), conversation(tmp_path, provider) as (_, call):
        same = {"mode": "initial", "brief": "start once"}
        assert await call("peer", **same) == denied
        assert not provider.effects

        provider.external_turn = False
        assert await call("peer", **same) == {"state": "accepted"}
        assert await call("peer", **same) == denied
        assert await call("peer", brief="normal peer still steers") == {"state": "accepted"}
        while not provider.steers:
            await asyncio.sleep(0.01)
        provider.release.set()

        while (await call("review-controls"))["state"] != "idle":
            await asyncio.sleep(0.01)
        assert await call("peer", **same) == denied

    async with conversation(tmp_path, provider) as (_, call):
        assert await call("peer", **same) == denied
    assert provider.effects == [(None, "start once")]
    assert provider.steers == ["normal peer still steers"]


async def test_initial_peer_preserves_existing_draft(tmp_path):
    provider = Provider()
    async with asyncio.timeout(4), conversation(tmp_path, provider) as (tty, call):
        tty.send_text("leave this draft")
        while not (await call("review-controls"))["draft"]:
            await asyncio.sleep(0.01)
        refusal = {"state": "failed", "reason": "draft"}
        assert await call("peer", mode="initial", brief="start once") == refusal
        assert await call("peer", brief="ordinary peer") == refusal
        assert (await call("review-controls"))["editor"]["segments"] == [
            {"text": "leave this draft"}
        ]
        assert not provider.effects


async def test_initial_peer_fences_retry_after_admitted_capacity_refusal(tmp_path):
    class CapacityProvider(Provider):
        async def run(self, text, admitted, action=None):
            self.effects.append((action, text))
            admitted("root", "native-user-item")
            return Outcome("failed", "capacity_refused")

    provider = CapacityProvider()
    async with asyncio.timeout(4), conversation(tmp_path, provider) as (_, call):
        request = {"mode": "initial", "brief": "do not repeat this"}
        assert await call("peer", **request) == {"state": "accepted"}
        while (await call("review-controls"))["state"] != "idle":
            await asyncio.sleep(0.01)
        assert await call("peer", **request) == {"state": "failed", "reason": "initial_not_ready"}
    assert provider.effects == [(None, "do not repeat this")]
