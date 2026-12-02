"""Run a coding conversation in one tmux pane with one assignment slot."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import signal
import socket
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import UUID, uuid4

from ._context_transfer import valid_context_request
from ._limits import _MAX_FINAL_TEXT_BYTES
from ._review_items import bounded_page
from ._review_view import ReviewView, SeekBusy, WindowExpired
from ._worker_review import ReviewInputs, replace_file
from .codex_app_server import CodexAppServerResponseError
from .errors import AgentRuntimeDefect, AgentRuntimeError, SessionMismatch

_BRIEF_BYTES = 32 * 1024
_WIRE_BYTES = 6 * _BRIEF_BYTES + 1024  # The private JSON hop can escape every input byte.
type JobState = Literal["answered", "failed", "interrupted", "unknown"]
type Control = Literal["steer", "interrupt"]
LAUNCH_ENVIRONMENT = (
    "SKID_MANAGED_SOCKET",
    "SKID_MANAGED_RESULTS",
    "SKID_MANAGED_PROVIDER",
    "SKID_MANAGED_INPUT_KEY_FILE",
)
_PASSAGE_PROTOCOL = "1"


@dataclass(frozen=True)
class Outcome:
    state: JobState
    reason: str = ""
    answer: str = ""

    def __post_init__(self) -> None:
        try:
            size = len(self.answer.encode("utf-8"))
        except UnicodeError:
            size = -1
        reason = ""
        if size < 0 or "\0" in self.answer:
            reason = "invalid_final_answer"
        elif size > _MAX_FINAL_TEXT_BYTES:
            reason = "output_limit"
        elif self.state == "answered" and not self.answer.strip():
            reason = "no_final_answer"
        if reason:
            object.__setattr__(self, "answer", "")
            if self.state == "answered":
                object.__setattr__(self, "state", "failed")
                object.__setattr__(self, "reason", reason)


class Provider(Protocol):
    can_steer: bool

    @property
    def connected(self) -> bool: ...
    def busy(self) -> bool: ...
    @property
    def thread_id(self) -> str: ...
    @property
    def model(self) -> str: ...
    @property
    def root_id(self) -> str | None: ...
    async def capture_settings(self) -> dict[str, Any]: ...
    async def models(self) -> list[str]: ...
    async def page(self, cursor: str, direction: str = "asc") -> dict[str, Any]: ...
    def live_block(self) -> dict[str, Any] | None: ...
    async def run(
        self, text: str, admitted: Callable[[str, str], None], action: str | None = None
    ) -> Outcome: ...
    async def steer(self, text: str, action: str) -> tuple[str, str] | None: ...
    async def accepted_item(self, action: str, root: str) -> str: ...
    async def interrupt(self, expected: str | None = None) -> None: ...


class Worker:
    def __init__(self, results: Path, *, requested_model: str = "") -> None:
        from ._worker_terminal import WorkerTerminal

        self.results = results
        self.requested_model = requested_model
        self.socket_name = ""
        self.terminal = WorkerTerminal(self.submit_main, self.interrupt)
        self.tty_submission: asyncio.Task[None] | None = None
        self.provider: Provider
        self.turn: asyncio.Task[None] | None = None
        self.controls: dict[Control, asyncio.Task[None]] = {}
        self.job: str | None = None
        self.inputs: ReviewInputs
        self.review_actions: list[str] = []
        self.queue_wake: asyncio.TimerHandle | None = None
        self.review_changed: dict[str, asyncio.Event] = {}
        self.fenced: set[str] = set()
        self.finished = asyncio.Event()
        self.closed = asyncio.Event()
        self.view = ReviewView()

    async def serve(self, path: Path, provider: Provider) -> None:
        self.provider = provider
        self.socket = path
        self.socket_name = path.name
        self.inputs = ReviewInputs(
            self.results / f"managed-{path.name}.json", provider.thread_id, self.closed.set
        )
        self.editor = self.inputs
        self.terminal.attach(self.editor)
        key_file = os.getenv("SKID_MANAGED_INPUT_KEY_FILE")
        self.input_key = Path(key_file).read_text().strip() if key_file else ""
        self._drain_queue()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(path))
            try:
                path.chmod(0o600)
                async with await asyncio.start_unix_server(
                    self.request, sock=listener, limit=_WIRE_BYTES
                ) as server:
                    terminal = asyncio.create_task(self.terminal.run())
                    closed = asyncio.create_task(self.closed.wait())
                    tasks = (terminal, closed)
                    try:
                        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        if terminal in done:
                            terminal.result()
                    finally:
                        server.close()
                        all_tasks = [*tasks, *self.controls.values()]
                        if self.tty_submission is not None:
                            all_tasks.append(self.tty_submission)
                        if self.turn is not None:
                            all_tasks.append(self.turn)
                        for task in all_tasks:
                            task.cancel()
                        await asyncio.gather(*all_tasks, return_exceptions=True)
                        self.finished.set()
            finally:
                if self.queue_wake:
                    self.queue_wake.cancel()
                path.unlink(missing_ok=True)

    def submit_main(self, mode: str) -> None:
        if self.tty_submission is not None or self.editor.claimed() or not self.terminal.draft:
            return
        if self.editor.editor.get("unknownAction"):
            self.terminal.show(
                "delivery unknown · inspect the conversation before writing a fresh draft"
            )
            return
        controls = self._review_controls()
        if mode not in controls["available_modes"]:
            self.terminal.show("send unavailable · inspect the conversation")
            return
        root = controls["current_root"]
        pending = self.editor.editor.get("pending")
        if (
            pending is not None
            and pending["revision"] == self.terminal.revision
            and pending["mode"] == mode
            and pending["root"] == root
        ):
            action = pending["id"]
        else:
            action = str(uuid4())
            self.editor.prepare(action, mode, root)
        self.tty_submission = asyncio.create_task(self._submit_main(action, mode, root))

    async def _submit_main(self, action: str, mode: str, root: str) -> None:
        try:
            if not self.input_key:
                self.terminal.show("gateway offline · draft kept")
                return
            pending = self.editor.pending(action)
            if pending is None:
                return
            body = json.dumps(
                {
                    "socket": str(self.socket),
                    "actionId": action,
                    "mode": mode,
                    "epoch": self.editor.epoch,
                    "editorRevision": pending["revision"],
                    "observedRoot": root,
                }
            ).encode()

            def send() -> Any:
                client = HTTPConnection("127.0.0.1", 7341, timeout=32)
                try:
                    client.request(
                        "POST",
                        "/v1/internal/managed-submit",
                        body=body,
                        headers={
                            "Authorization": f"Bearer {self.input_key}",
                            "Content-Type": "application/json",
                        },
                    )
                    response = client.getresponse()
                    encoded = response.read(8193)
                    if len(encoded) > 8192:
                        raise ValueError("managed gateway reply exceeds its limit")
                    if response.status == 409:
                        return {"state": "refused", "reason": "draft or destination changed"}
                    if response.status != 200:
                        raise HTTPException("managed gateway did not return a receipt")
                    return json.loads(encoded)
                finally:
                    client.close()

            receipt = await asyncio.to_thread(send)
            if receipt["state"] == "refused":
                self.editor.abandon_pending(action)
                self.terminal.show(f"send refused · {receipt.get('reason', 'draft kept')}")
            elif receipt["state"] == "queued":
                self.terminal.show("queued for next turn")
            elif receipt["state"] == "unknown":
                self.terminal.show("delivery unknown · inspect the conversation")
        except (HTTPException, TimeoutError, OSError, ValueError, KeyError):
            self.terminal.show("gateway unavailable · draft kept")
        finally:
            self.tty_submission = None
            self.terminal.changed()

    def enter(self, text: str, job: str | None = None, *, initial: bool = False) -> str:
        if not _valid_brief(text):
            return "invalid_input"
        if (
            not self.provider.connected
            or self.closed.is_set()
            or (job is not None and job in self.fenced)
        ):
            return "unavailable"
        idle = self.turn is None
        self._drain_queue()
        if idle and self.turn is not None:
            return "busy"
        if self.terminal.interaction:
            return "dialog"
        if self.controls:
            return "busy"
        if self.turn is not None:
            if initial or job is not None or not self.provider.can_steer:
                return "busy"
            self.controls["steer"] = asyncio.create_task(
                self._control("steer", lambda: self.provider.steer(text, str(uuid4())))
            )
            return "accepted"
        if self.provider.busy() or initial and self.inputs.data.get("occupied"):
            return "busy"
        self.job = job
        self.finished = asyncio.Event()
        self.turn = asyncio.create_task(self._turn(text))
        return "accepted"

    def interrupt(self) -> None:
        if (
            self.provider.connected
            and "interrupt" not in self.controls
            and (self.turn is not None or self.provider.busy())
        ):
            self.controls["interrupt"] = asyncio.create_task(
                self._control("interrupt", self.provider.interrupt)
            )

    async def _control(
        self, name: Control, operation: Callable[[], Awaitable[tuple[str, str] | None]]
    ) -> None:
        try:
            result = await operation()
            if name == "steer" and result is None:
                self.terminal.show("steer refused · the turn ended")
        except (AgentRuntimeError, AgentRuntimeDefect, OSError, TimeoutError):
            self.terminal.show("provider control unconfirmed")
            if not self.provider.connected:
                self.closed.set()
        finally:
            del self.controls[name]
            self._drain_queue()

    def _record(
        self, action: str, state: str, *, root: str = "", item: str = "", reason: str = ""
    ) -> None:
        previous = self.inputs.entries[action]["state"]
        self.inputs.settle(action, state, root=root, item=item, reason=reason)
        self.terminal.changed()
        if (
            previous == "claimed"
            and state in ("accepted", "steered")
            and self.inputs.entries[action].get("want_result")
        ):
            self.review_actions.append(action)
        if event := self.review_changed.get(action):
            event.set()

    def _drain_queue(self) -> None:
        if self.queue_wake:
            self.queue_wake.cancel()
            self.queue_wake = None
        if self.turn is not None or self.controls or self.closed.is_set():
            return
        for action, entry in self.inputs.queued():
            if self.terminal.interaction or self.provider.busy():
                # No worker-owned turn will wake us for an unsolicited provider root.
                self.queue_wake = asyncio.get_running_loop().call_later(0.25, self._drain_queue)
                return
            if not self.provider.connected or entry["thread"] != self.provider.thread_id:
                self._record(action, "refused", reason="target_changed")
                continue
            text = entry["payload"]
            self._record(action, "claimed")  # custody persists through provider admission
            self.finished = asyncio.Event()
            self.turn = asyncio.create_task(self._turn(text, action))
            return

    async def _review_steer(self, text: str, action: str, expected_root: str) -> None:
        try:
            if self.provider.root_id != expected_root or self.terminal.interaction:
                self._record(action, "refused", reason="turn_changed")
                return
            if not self.provider.connected:
                self._record(action, "refused", reason="target_changed")
                return
            # Record the attempted boundary before the provider can take or move the input.
            self.inputs.entries[action]["steer_root"] = expected_root
            self.inputs.save()
            accepted = await self.provider.steer(text, action)
            if accepted is None:
                self._record(action, "refused", reason="turn_ended")
            else:
                root, item = accepted
                self._record(
                    action,
                    "steered",
                    root=root,
                    item=item,
                    reason="" if root == expected_root else "next_turn",
                )
        except (AgentRuntimeError, AgentRuntimeDefect, OSError, TimeoutError):
            self._record(action, "unknown")
            if not self.provider.connected:
                self.closed.set()
        finally:
            self.controls.pop("steer")
            self._drain_queue()

    def _review_controls(self) -> dict[str, Any]:
        interaction = self.terminal.pending_interaction
        root = self.provider.root_id or ""
        state = (
            "unavailable"
            if not self.provider.connected
            else "needs-input"
            if self.terminal.interaction
            else "working"
            if self.turn is not None or self.controls or self.provider.busy()
            else "idle"
        )
        modes = []
        if not interaction and self.provider.connected and not self.closed.is_set():
            if state == "working" and (root or self.turn is not None):
                modes.append("queue")
            if not self.controls and (
                state == "idle" or state == "working" and bool(root) and self.provider.can_steer
            ):
                modes.append("direct")
        return {
            "state": state,
            "draft": self.terminal.draft,
            "thread": self.provider.thread_id,
            "current_root": root,
            "available_modes": modes,
            "editor_revision": self.terminal.revision,
            "epoch": self.editor.epoch,
            "editor": self.editor.snapshot(),
            "pending_interaction": interaction,
            **({"interaction": interaction["kind"]} if interaction else {}),
        }

    async def _observe_native_start(self, action: str) -> None:
        entry = self.inputs.entries[action]
        locate = getattr(self.provider, "delivery_position", None)
        if (
            locate is None
            or not entry.get("start_dispatched")
            or entry["thread"] != self.provider.thread_id
            or entry["state"] not in ("claimed", "unknown", "accepted")
            or entry.get("accepted_item")
        ):
            return
        try:
            async with asyncio.timeout(0.8):
                position = await locate(action)
        except (AgentRuntimeError, AgentRuntimeDefect, OSError, TimeoutError):
            return
        if not position or position[0] != action or not position[1]:
            return
        if entry["state"] == "claimed":
            # Keep this accepting action attached to its active result producer.
            self._record(action, "accepted", root=action, item=position[1])
        elif entry["state"] == "unknown" or (
            entry["state"] == "accepted"
            and entry["actual_root"] == action
            and not entry.get("accepted_item")
        ):
            # Observation after restart cannot produce or attach a result.
            self.inputs.settle(action, "accepted", root=action, item=position[1])

    async def _review_input(self, request: dict[str, Any]) -> dict[str, Any]:
        action, mode = request["action_id"], request["mode"]
        scope = request.get("scope", "")
        destination_valid = True
        if "sealed_input" in request and action not in self.inputs.entries:
            try:
                async with asyncio.timeout(4):
                    settings = await self.provider.capture_settings()
                    destination_valid = (
                        settings.get("model") == request["sealed_input"]["effectiveModel"]
                    )
            except (AgentRuntimeError, AgentRuntimeDefect, OSError, TimeoutError):
                destination_valid = False
        self._drain_queue()
        entry, fresh = self.inputs.reserve(request)
        if not fresh:
            return self.inputs.receipt(entry)
        active_root = self.provider.root_id or ""
        if (
            request["thread"] != self.provider.thread_id
            or not self.provider.connected
            or self.closed.is_set()
            or scope in ("main", "note")
            and request.get("epoch") != self.editor.epoch
        ):
            self._record(action, "refused", reason="target_changed")
        elif not destination_valid:
            self._record(action, "refused", reason="model_changed")
        elif "sealed_input" in request and (
            self.turn is not None
            or self.controls
            or self.provider.busy()
            or self.editor.data.get("occupied")
            or any(
                key != action
                and prior["state"] in ("accepted", "steered", "unknown", "queued", "claimed")
                for key, prior in self.inputs.entries.items()
            )
        ):
            self._record(action, "refused", reason="child_first_input_only")
        elif self.terminal.interaction:
            self._record(action, "refused", reason="dialog")
        elif mode not in self._review_controls()["available_modes"]:
            self._record(action, "refused", reason="busy")
        elif request.get("observed_root", "") != active_root:
            self._record(action, "refused", reason="turn_changed")
        else:
            if "sealed_input" in request:
                from ._context_transfer import load_context

                try:
                    text = load_context(self.results, request, self.socket_name)
                except (OSError, ValueError):
                    self._record(action, "refused", reason="sealed_input_invalid")
                    return self.inputs.receipt(entry)
            else:
                text = request["brief"]
            if mode == "queue":
                self.inputs.queue(action, text)
                self.terminal.changed()
                self._drain_queue()
                return self.inputs.receipt(entry)
            event = self.review_changed[action] = asyncio.Event()
            starting = self.turn is None
            if starting:
                self.finished = asyncio.Event()
                self.turn = asyncio.create_task(self._turn(text, action))
            else:
                self.controls["steer"] = asyncio.create_task(
                    self._review_steer(text, action, active_root)
                )
            try:
                async with asyncio.timeout(2 if scope == "child" else 25):
                    if starting and getattr(self.provider, "delivery_position", None) is not None:
                        while not event.is_set():
                            try:
                                async with asyncio.timeout(0.25):
                                    await event.wait()
                            except TimeoutError:
                                await self._observe_native_start(action)
                    else:
                        await event.wait()
            except TimeoutError:
                pass
            finally:
                self.review_changed.pop(action)
        return self.inputs.receipt(entry)

    async def _turn(self, text: str, action: str | None = None) -> None:
        job = self.job
        prior = bool(self.inputs.data.get("occupied"))
        provider_admitted = False
        try:
            self.terminal.show("working…")
            self.inputs.data["occupied"] = True
            if action and self.provider.connected:
                self.inputs.entries[action]["start_dispatched"] = True
            self.inputs.save()
            try:

                def admitted(root: str, item: str = "") -> None:
                    nonlocal provider_admitted
                    provider_admitted = True
                    if action:
                        entry = self.inputs.entries[action]
                        if entry["state"] == "claimed" or (
                            entry["state"] == "accepted" and item and not entry.get("accepted_item")
                        ):
                            self._record(action, "accepted", root=root, item=item)

                outcome = (
                    await self.provider.run(text, admitted, action)
                    if self.provider.connected
                    else Outcome("failed", "unavailable")
                )
            except (AgentRuntimeError, AgentRuntimeDefect, OSError):
                outcome = Outcome("unknown", "provider_lost")
                self.closed.set()
            definitive_refusal = outcome.reason in (
                "busy",
                "provider_refused",
                "unavailable",
                "capacity_refused",
            )
            if (
                definitive_refusal
                and not prior
                and not provider_admitted
                and (action is None or self.inputs.entries[action]["state"] == "claimed")
            ):
                self.inputs.data["occupied"] = False
                self.inputs.save()
            if action and self.inputs.entries[action]["state"] == "claimed":
                if definitive_refusal:
                    self._record(action, "refused", reason=outcome.reason)
                else:
                    self._record(action, "unknown")
            if steer := self.controls.get("steer"):
                await asyncio.shield(steer)
            for review_action in self.review_actions:
                _seal(self.results / f"review-{review_action}.result", outcome)
            if job is not None:
                _seal(self.results / f"{job}.result", outcome)
            if outcome.answer:
                self.terminal.show(outcome.answer)
            if outcome.reason == "capacity_refused":
                self.terminal.show("model refused the input · shorten the included chat")
            elif outcome.state != "answered":
                self.terminal.show(
                    f"{outcome.state} · {outcome.reason}" if outcome.reason else outcome.state
                )
        except Exception:
            self.terminal.show("worker stopped · result unavailable")
            self.closed.set()
        finally:
            self.turn = None
            self.job = None
            self.review_actions.clear()
            self.finished.set()
            self._drain_queue()

    async def _view_page(self, request: dict[str, Any], account: str) -> dict[str, Any]:
        thread = self.provider.thread_id
        latest, cursor, seek = (
            request.get("latest", False),
            request.get("cursor", ""),
            request.get("seek"),
        )
        since = request.get("since", "")
        if (
            request.keys() - {"op", "account", "thread", "latest", "cursor", "seek", "since"}
            or not isinstance(latest, bool)
            or not isinstance(cursor, str)
            or not isinstance(since, str)
            or seek is not None
            and not isinstance(seek, dict)
            or int(latest) + int(bool(cursor)) + int(seek is not None) != 1
            or not latest
            and not request.get("thread")
            or since
            and not latest
        ):
            return {"state": "invalid"}
        if request.get("thread", thread) != thread:
            return {"state": "changed"}
        if not self.provider.connected:
            return {"state": "unavailable"}
        try:
            if seek is not None:
                page = await self.view.seek(self.provider.page, seek, account, thread)
            else:
                page = await self.view.page(self.provider.page, cursor, account)
        except SessionMismatch:
            return {"state": "changed"}
        except WindowExpired:
            return {"state": "expired"}
        except SeekBusy:
            return {"state": "busy"}
        except ValueError:
            return {"state": "invalid"}
        except (AgentRuntimeError, AgentRuntimeDefect, CodexAppServerResponseError, OSError):
            return {"state": "unavailable"}
        if latest and (block := self.provider.live_block()):
            source = block["source"]
            source["account"] = account
            for index, shown in enumerate(page["blocks"]):
                if shown["id"] == block["id"]:
                    if not shown["sealed"]:
                        page["blocks"][index] = block
                    break
            else:
                page["blocks"].append(block)
        controls = self._review_controls()
        page.update(controls)
        page["activity"] = controls["state"]
        page["state"] = "page"
        page["model"] = self.provider.model
        revision = hashlib.sha256(
            json.dumps(
                {
                    key: value
                    for key, value in page.items()
                    if key not in ("older_cursor", "newer_cursor")
                },
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        page["revision"] = revision
        if since:
            if since == revision:
                page.update(unchanged=True, blocks=[])
            else:
                page["reset"] = True
        if len(json.dumps(page, ensure_ascii=False).encode()) > 1 << 20:
            return {"state": "oversize"}
        return page

    async def request(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(5):
                request = json.loads(await reader.readline())
            if not isinstance(request, dict):
                return
            match request:
                case {"op": "passage-protocol"} if request.keys() == {"op"}:
                    response = {"protocol": _PASSAGE_PROTOCOL}
                case {"op": "review-controls"} if request.keys() == {"op"}:
                    response = self._review_controls()
                case {"op": "status"} if request.keys() == {"op"}:
                    controls = self._review_controls()
                    response = {
                        k: controls[k] for k in ("state", "draft", "interaction") if k in controls
                    }
                case {
                    "op": "managed-editor",
                    "edit_id": str(edit_id),
                    "thread": str(thread),
                    "epoch": str(epoch),
                    "edit": {
                        "editor": str(),
                        "expectedRevision": int(),
                        "start": int(),
                        "end": int(),
                        "segments": list(),
                        "caret": int(),
                    } as edit,
                } if _valid_uuid(edit_id) and _valid_uuid(epoch):
                    if thread != self.provider.thread_id:
                        response = {"state": "changed"}
                    else:
                        try:
                            response = self.editor.edit(edit_id, epoch, edit)
                            self.terminal.changed()
                        except ValueError:
                            response = {"state": "invalid"}
                case {
                    "op": "managed-pending",
                    "action_id": str(action),
                    "thread": str(thread),
                } if _valid_uuid(action):
                    if thread != self.provider.thread_id:
                        response = {"state": "changed"}
                    elif pending := self.editor.pending(action):
                        response = {
                            "state": "pending",
                            "epoch": self.editor.epoch,
                            "editor": self.editor.snapshot(),
                            "mode": pending["mode"],
                            "observed_root": pending["root"],
                            "editor_revision": pending["revision"],
                        }
                    else:
                        response = {"state": "missing"}
                case {
                    "op": "managed-pending-cancel",
                    "action_id": str(action),
                    "thread": str(thread),
                    "epoch": str(epoch),
                    "editor_revision": int(revision),
                } if _valid_uuid(action):
                    pending = self.editor.pending(action)
                    if (
                        thread != self.provider.thread_id
                        or epoch != self.editor.epoch
                        or pending is None
                        or pending["claimed"]
                        or revision != pending["revision"]
                    ):
                        response = {"state": "changed"}
                    else:
                        self.editor.abandon_pending(action)
                        self.terminal.changed()
                        response = {"state": "cancelled"}
                case {
                    "op": "interaction-answer",
                    "interaction_id": str(interaction),
                    "thread": str(thread),
                    "epoch": str(epoch),
                    "answer": str(answer),
                } if _valid_uuid(interaction):
                    ok = (
                        thread == self.provider.thread_id
                        and epoch == self.editor.epoch
                        and len(answer.encode()) <= _BRIEF_BYTES
                        and self.terminal.answer(interaction, answer)
                    )
                    response = {"state": "answered" if ok else "changed"}
                case {"op": "review-models", "thread": str(thread)} if request.keys() == {
                    "op",
                    "thread",
                }:
                    if thread != self.provider.thread_id or not self.provider.connected:
                        response = {"state": "changed"}
                    else:
                        try:
                            async with asyncio.timeout(3):
                                models = await self.provider.models()
                        except (
                            AgentRuntimeError,
                            AgentRuntimeDefect,
                            OSError,
                            TimeoutError,
                            CodexAppServerResponseError,
                        ):
                            response = {"state": "unavailable"}
                        else:
                            response = {"state": "ready", "thread": thread, "models": models}
                case {"op": "review-destination", "thread": str(thread)} if request.keys() == {
                    "op",
                    "thread",
                }:
                    if thread != self.provider.thread_id or not self.provider.connected:
                        response = {"state": "changed"}
                    else:
                        try:
                            settings = await self.provider.capture_settings()
                        except (AgentRuntimeError, AgentRuntimeDefect, OSError):
                            response = {"state": "unavailable"}
                        else:
                            response = {
                                "state": "ready",
                                "thread": thread,
                                "model": settings["model"],
                                "requested_model": self.requested_model,
                                "model_confirmed": (
                                    not self.requested_model
                                    or self.requested_model == settings["model"]
                                    or settings.get("model_aliases", {}).get(self.requested_model)
                                    == settings["model"]
                                ),
                            }
                case {
                    "op": "review-input",
                    "action_id": str(action),
                    "thread": str(),
                    "mode": mode,
                } if (
                    not request.keys()
                    - {
                        "op",
                        "action_id",
                        "thread",
                        "mode",
                        "brief",
                        "observed_root",
                        "editor_revision",
                        "want_result",
                        "scope",
                        "epoch",
                        "sealed_input",
                        "home",
                    }
                    and _valid_uuid(action)
                    and (
                        (
                            "sealed_input" not in request
                            and request.get("scope") in ("main", "note")
                            and isinstance(brief := request.get("brief"), str)
                            and _valid_brief(brief)
                        )
                        or ("brief" not in request and valid_context_request(request))
                    )
                    and isinstance(request.get("want_result", False), bool)
                    and mode in ("direct", "queue")
                ):
                    response = await self._review_input(request)
                case {
                    "op": "review-receipt",
                    "action_id": str(action),
                    "thread": str(thread),
                } if _valid_uuid(action):
                    entry = self.inputs.entries.get(action)
                    if entry is None:
                        response = {"state": "missing"}
                    elif thread != entry["thread"]:
                        response = {"state": "refused", "reason": "target_changed"}
                    else:
                        await self._observe_native_start(action)
                        observe_steer = getattr(self.provider, "delivery_position", None)
                        if (
                            entry["state"] == "unknown"
                            and entry.get("steer_root")
                            and thread == self.provider.thread_id
                            and observe_steer is not None
                        ):
                            try:
                                async with asyncio.timeout(0.8):
                                    observed = await observe_steer(action)
                                if observed:
                                    root, user = observed
                                    self.inputs.settle(
                                        action,
                                        "steered",
                                        root=root,
                                        item=user,
                                        reason="" if root == entry["steer_root"] else "next_turn",
                                    )
                            except (AgentRuntimeError, AgentRuntimeDefect, OSError, TimeoutError):
                                pass
                        if (
                            entry["state"] in ("accepted", "steered")
                            and not entry.get("accepted_item")
                            and thread == self.provider.thread_id
                            and self.provider.connected
                        ):
                            try:
                                async with asyncio.timeout(0.8):
                                    resolved = await self.provider.accepted_item(
                                        action, entry["actual_root"]
                                    )
                                if resolved and not entry.get("accepted_item"):
                                    self.inputs.settle(
                                        action,
                                        entry["state"],
                                        root=entry["actual_root"],
                                        item=resolved,
                                    )
                            except (AgentRuntimeError, AgentRuntimeDefect, OSError, TimeoutError):
                                pass
                        response = self.inputs.receipt(entry)
                case {"op": "review_page", "account": str(account)} if account:
                    reading = asyncio.create_task(self._view_page(request, account))
                    disconnect = asyncio.create_task(reader.read(1))
                    try:
                        await asyncio.wait(
                            (reading, disconnect), return_when=asyncio.FIRST_COMPLETED
                        )
                        if disconnect.done():
                            return
                        response = reading.result()
                    finally:
                        reading.cancel()
                        disconnect.cancel()
                        await asyncio.gather(reading, disconnect, return_exceptions=True)
                case {"op": "review_history", "thread": str()} if not request.keys() - {
                    "op",
                    "cursor",
                    "thread",
                }:
                    thread = self.provider.thread_id
                    if request.get("thread", thread) != thread:
                        response = {"state": "changed"}
                    else:
                        try:
                            response = await bounded_page(
                                self.provider.page, request.get("cursor", "")
                            )
                            response["thread"] = thread
                            if len(json.dumps(response, ensure_ascii=False).encode()) > 1024 * 1024:
                                response = {"state": "oversize"}
                        except SessionMismatch:
                            response = {"state": "changed"}
                        except (
                            AgentRuntimeError,
                            AgentRuntimeDefect,
                            CodexAppServerResponseError,
                            ValueError,
                            OSError,
                        ):
                            response = {"state": "unavailable"}
                case {"op": "submit", "job_id": str(job), "brief": str(brief)} if (
                    request.keys() == {"op", "job_id", "brief"}
                    and _valid_uuid(job)
                    and _valid_brief(brief)
                ):
                    state = self.enter(brief, job)
                    response = (
                        {"state": "accepted"}
                        if state == "accepted"
                        else {
                            "state": "failed",
                            "reason": "busy" if state == "dialog" else state,
                        }
                    )
                case {"op": "peer", "brief": str(brief)} if _valid_brief(brief) and (
                    request.keys() == {"op", "brief"}
                    or request.keys() == {"op", "brief", "mode"}
                    and request["mode"] == "initial"
                ):
                    initial = request.get("mode") == "initial"
                    state = "draft" if self.terminal.draft else self.enter(brief, initial=initial)
                    if state == "accepted":
                        response = {"state": "accepted"}
                    else:
                        reason = (
                            state
                            if state in ("draft", "dialog")
                            else ("initial_not_ready" if initial else "unknown")
                        )
                        response = {"state": "failed", "reason": reason}
                case {"op": "wait", "job_id": str(job)} if request.keys() == {
                    "op",
                    "job_id",
                } and _valid_uuid(job):
                    path = self.results / f"{job}.result"
                    if self.job == job:
                        finished = asyncio.create_task(self.finished.wait())
                        disconnect = asyncio.create_task(reader.read(1))
                        try:
                            await asyncio.wait(
                                (finished, disconnect), return_when=asyncio.FIRST_COMPLETED
                            )
                            if disconnect.done():
                                return
                        finally:
                            finished.cancel()
                            disconnect.cancel()
                            await asyncio.gather(finished, disconnect, return_exceptions=True)
                    if path.is_file():
                        response = {"state": "ready"}
                    else:
                        # A crash can leave a submit in another socket's receive
                        # buffer. The missing observation must fence that input.
                        self.fenced.add(job)
                        response = {"state": "missing"}
                case _:
                    return
            writer.write(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")
            await writer.drain()
        except (ValueError, TimeoutError, OSError):
            return
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass


def _valid_uuid(value: str) -> bool:
    try:
        return value == str(UUID(value))
    except ValueError:
        return False


def _valid_brief(brief: str) -> bool:
    return bool(brief) and "\0" not in brief and len(brief.encode("utf-8")) <= _BRIEF_BYTES


def _seal(path: Path, outcome: Outcome) -> None:
    answer = outcome.answer.encode("utf-8")
    header = {
        "state": outcome.state,
        "length": len(answer),
        "sha256": hashlib.sha256(answer).hexdigest(),
        **({"reason": outcome.reason} if outcome.reason else {}),
    }
    replace_file(path, json.dumps(header, separators=(",", ":")).encode() + b"\n", answer)


async def _run(options: argparse.Namespace) -> None:
    worker = Worker(options.results, requested_model=options.model or "")
    state = options.results / f"managed-{options.socket.name}.json"
    resume = json.loads(state.read_bytes())["thread"] if state.exists() else ""
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGHUP, signal.SIGTERM):
        loop.add_signal_handler(signum, worker.closed.set)
    command = options.executable or shutil.which(options.provider)
    if not command:
        raise FileNotFoundError
    if options.provider == "codex":
        from ._worker_codex import CodexWorker

        async with CodexWorker.open(
            Path(command),
            Path.cwd(),
            worker.terminal,
            options.model,
            options.effort,
            options.approval_policy,
            options.sandbox,
            resume,
        ) as provider:
            await worker.serve(options.socket, provider)
    else:
        from ._worker_claude import ClaudeWorker

        async with ClaudeWorker.open(
            Path(command),
            Path.cwd(),
            worker.terminal,
            options.model,
            options.effort,
            options.permission_mode,
            resume,
        ) as provider:
            await worker.serve(options.socket, provider)


def main() -> None:
    parser = argparse.ArgumentParser(description="run one managed coding conversation")
    parser.add_argument("--passage-protocol", action="version", version=_PASSAGE_PROTOCOL)
    parser.add_argument("provider", choices=("codex", "claude"))
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--executable")
    parser.add_argument("--model")
    parser.add_argument("--effort")
    parser.add_argument("--permission-mode")
    parser.add_argument("--approval-policy")
    parser.add_argument("--sandbox")
    options = parser.parse_args()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("attach a terminal to start a worker")
    if options.provider == "codex" and options.permission_mode:
        parser.error("--permission-mode applies to claude")
    if options.provider == "claude" and (options.sandbox or options.approval_policy):
        parser.error("--sandbox and --approval-policy apply to codex")
    try:
        asyncio.run(_run(options))
    except SessionMismatch:
        # Retain an authoritative refusal before the socket came up.
        replace_file(options.results / f"launch-{options.socket.name}.failed", b"refused\n")
        print("worker unavailable · conversation changed", file=sys.stderr)
        raise SystemExit(1) from None
    except (EOFError, KeyboardInterrupt):
        return
    except (AgentRuntimeError, AgentRuntimeDefect, ImportError, OSError, ExceptionGroup) as error:
        print(f"worker unavailable · {type(error).__name__}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
