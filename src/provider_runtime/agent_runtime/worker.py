"""Run one managed coding conversation and bind caller actions to provider work."""

from __future__ import annotations

import argparse
import asyncio
import errno
import fcntl
import hashlib
import json
import os
import socket
import sys
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4

from ._context_transfer import valid_context_request
from ._input_attachments import valid_attachment_request
from ._limits import _MAX_FINAL_TEXT_BYTES
from ._review_items import bounded_page
from ._review_view import ReviewView, SeekBusy, WindowExpired
from ._t3_rpc import T3Unavailable
from ._worker_review import ReviewInputs, replace_file
from .errors import (
    AgentRuntimeDefect,
    AgentRuntimeError,
    LaunchRefused,
    SessionMismatch,
)

_BRIEF_BYTES = 32 * 1024
_WIRE_BYTES = 6 * _BRIEF_BYTES + 1024  # The private JSON hop can escape every input byte.
type OutcomeState = Literal["answered", "failed", "interrupted", "unknown"]
if TYPE_CHECKING:
    from ._t3_worker import T3Thread


_PASSAGE_PROTOCOL = "1"
_SESSION_PROTOCOL = "managed-session/2"
_EXECUTION_BACKEND = "t3/0.1.13"


@dataclass(frozen=True)
class Outcome:
    state: OutcomeState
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


class Worker(ABC):
    """Serve the editor, receipts and reads for one T3 application thread."""

    def __init__(
        self,
        results: Path,
        *,
        requested_model: str = "",
    ) -> None:
        from ._worker_terminal import WorkerTerminal

        self.results = results
        self.requested_model = requested_model
        self.input_account = ""
        self.terminal = WorkerTerminal(self.submit_main, self._tty_control, self._tty_answer)
        self.tty_submission: asyncio.Task[None] | None = None
        self.provider: T3Thread
        self.inputs: ReviewInputs
        self.pending_work: dict[str, asyncio.Task[None]] = {}
        self.closed = asyncio.Event()
        self.view = self.terminal.review_view
        self.work_views: OrderedDict[str, ReviewView] = OrderedDict()

    @abstractmethod
    def _review_controls(self) -> dict[str, Any]: ...

    @abstractmethod
    async def _thread_references(self, request: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    async def _review_action(self, request: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    async def _review_input(self, request: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    async def _observe_binding(self, action: str) -> None: ...

    @abstractmethod
    async def _answer_interaction(self, request: dict[str, Any]) -> dict[str, Any]: ...

    async def serve(self, path: Path, provider: T3Thread) -> None:
        self.provider = provider
        self.socket = path
        self.inputs = ReviewInputs(
            self.results / f"managed-{path.name}.json",
            provider.thread_id,
            self.closed.set,
            account=self.input_account,
        )
        self.editor = self.inputs
        self.terminal.attach(self.editor)
        key_file = os.getenv("SKID_MANAGED_INPUT_KEY_FILE")
        self.input_key = Path(key_file).read_text().strip() if key_file else ""
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(path))
            try:
                path.chmod(0o600)
                async with await asyncio.start_unix_server(
                    self.request, sock=listener, limit=_WIRE_BYTES
                ) as server:
                    terminal = asyncio.create_task(self._run_terminal())
                    closed = asyncio.create_task(self.closed.wait())
                    tasks = (terminal, closed)
                    try:
                        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        if terminal in done:
                            terminal.result()
                    finally:
                        self.closed.set()
                        server.close()
                        all_tasks = [*tasks, *self.pending_work.values()]
                        if self.tty_submission is not None:
                            all_tasks.append(self.tty_submission)
                        for task in all_tasks:
                            task.cancel()
                        await asyncio.gather(*all_tasks, return_exceptions=True)
            finally:
                path.unlink(missing_ok=True)

    async def _run_terminal(self) -> None:
        await self.terminal.run()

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
            self.terminal.show(
                "send unavailable · " + controls["unavailable_modes"][mode].replace("_", " ")
            )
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
            receipt = await asyncio.to_thread(
                self._gateway,
                action,
                {"mode": mode, "editorRevision": pending["revision"], "observedRoot": root},
            )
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

    def _gateway(self, action: str, fields: dict[str, Any]) -> dict[str, Any]:
        if not self.input_key:
            raise OSError("gateway offline")
        body = json.dumps(
            {
                "sessionProtocol": _SESSION_PROTOCOL,
                "socket": str(self.socket),
                "epoch": self.editor.epoch,
                "actionId": action,
                **fields,
            }
        ).encode()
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
                return {"state": "refused", "reason": "destination changed"}
            if response.status != 200:
                raise HTTPException("gateway did not return a receipt")
            result = json.loads(encoded)
            if not isinstance(result, dict) or not isinstance(result.get("state"), str):
                raise ValueError("invalid gateway receipt")
            return result
        finally:
            client.close()

    async def _tty_answer(self, interaction: str, answer: str) -> None:
        await self._tty_request({"interactionId": interaction, "answer": answer})

    async def _tty_control(self) -> None:
        offered = {
            (action["operation"], action.get("target"))
            for action in self._review_controls()["available_actions"]
            if not action.get("reason")
        }
        root = self.provider.root_id
        if not root or ("work.stop", root) not in offered:
            self.terminal.show("interrupt unavailable for the current turn")
            return
        await self._tty_request({"operation": "work.stop", "targetId": root})

    async def _tty_request(self, fields: dict[str, str]) -> None:
        try:
            receipt = await asyncio.to_thread(self._gateway, str(uuid4()), fields)
            if receipt["state"] not in ("applied", "answered"):
                self.terminal.show(f"control {receipt['state']} · inspect the conversation")
        except (HTTPException, TimeoutError, OSError, ValueError):
            self.terminal.show("control unconfirmed · inspect the conversation")

    def _record(
        self, action: str, state: str, *, root: str = "", item: str = "", reason: str = ""
    ) -> None:
        self.inputs.settle(action, state, root=root, item=item, reason=reason)
        self.terminal.changed()

    def _track_result(self, action: str) -> None:
        entry = self.inputs.entries[action]
        if (
            entry["state"] in ("accepted", "steered")
            and entry.get("accepted_item")
            and (root := entry.get("actual_root"))
            and action not in self.pending_work
            and entry.get("want_result")
            and not (self.results / f"review-{action}.result").exists()
        ):
            self.pending_work[action] = asyncio.create_task(self._return_result(action, root))

    async def _return_result(self, action: str, root: str) -> None:
        try:
            outcome = await self.provider.result_for_turn(root)
            self._finish_result(action, root, outcome)
        except (
            AgentRuntimeError,
            AgentRuntimeDefect,
            T3Unavailable,
            OSError,
            TimeoutError,
        ):
            # A later observation may recover the same turn after reconnect.
            pass
        finally:
            self.pending_work.pop(action, None)

    def _finish_result(self, action: str, root: str, outcome: Outcome) -> None:
        if outcome.state == "unknown":
            return
        entry = self.inputs.entries[action]
        if entry.get("want_result"):
            path = self.results / f"review-{action}.result"
            if not path.exists():
                _seal(path, outcome, entry)

    async def _archive_page(
        self, cursor: str, direction: str, thread: str, work_id: str = ""
    ) -> dict[str, Any]:
        from ._review_items import in_conversation
        from ._review_view import child_cursor

        wrapped = cursor.startswith("child:")
        if wrapped:
            address = json.loads(cursor.removeprefix("child:"))
            if not (
                isinstance(address, list)
                and len(address) == 2
                and all(isinstance(v, str) for v in address)
            ):
                raise ValueError("invalid child cursor")
            child, cursor = address
            if not child or work_id and child != work_id:
                raise SessionMismatch("The cursor belongs to another child")
            work_id = child
        if not work_id:
            return await self.provider.page(cursor, direction)
        page = await self.provider.page(cursor, direction, work_id=work_id)
        for row in page["blocks"]:
            source = row["source"]
            if source.get("provider") == "codex":
                if source.get("nativeThread", source["thread"]) != work_id or source[
                    "thread"
                ] not in (thread, work_id):
                    raise SessionMismatch("The provider returned a different child thread")
            elif wrapped or row.get("workId") != work_id or source.get("thread") != thread:
                raise SessionMismatch("The provider returned a different work scope")
        page = {**page, "blocks": [in_conversation(row, thread) for row in page["blocks"]]}
        if wrapped:
            for key in ("next_cursor", "previous_cursor"):
                if position := page.get(key):
                    page[key] = child_cursor(work_id, position)
        return page

    async def _view_page(self, request: dict[str, Any], account: str) -> dict[str, Any]:
        from ._review_items import in_conversation

        thread = self.provider.thread_id
        latest = request.get("latest", False)
        cursor = request.get("cursor", "")
        seek = request.get("seek")
        since = request.get("since", "")
        delta = request.get("delta", False)
        work_id = request.get("work_id", "")
        if (
            request.keys()
            - {"op", "account", "thread", "latest", "cursor", "seek", "since", "delta", "work_id"}
            or not isinstance(latest, bool)
            or not isinstance(cursor, str)
            or not isinstance(since, str)
            or not isinstance(delta, bool)
            or not isinstance(work_id, str)
            or len(work_id.encode()) > 256
            or "\0" in work_id
            or work_id
            and not request.get("thread")
            or delta
            and not since
            or seek is not None
            and not isinstance(seek, dict)
            or int(latest) + int(bool(cursor)) + int(seek is not None) != 1
            or not latest
            and (not request.get("thread") or since or delta)
        ):
            return {"state": "invalid"}
        if request.get("thread", thread) != thread:
            return {"state": "changed"}

        view = self.view

        async def read(native: str, direction: str) -> dict[str, Any]:
            if self.provider.connected:
                return await self._archive_page(native, direction, thread)
            if native:
                raise WindowExpired
            return {"blocks": [], "next_cursor": ""}

        def live_rows() -> list[dict[str, Any]]:
            if not self.provider.connected:
                return []
            return [
                in_conversation({**row, "source": dict(row.get("source", {}))}, thread)
                for row in self.provider.live_blocks()
            ]

        try:
            view.pin(account, thread)
            view.bind_window(
                self.results, self.socket, resumed=bool(os.getenv("SKID_RESUME_THREAD"))
            )
            if view.cut_pending:
                return {"state": "unavailable"}
            if work_id:
                view.scopes = self.work_views
                salt = view.cursor_salt
                scoped = await self._work_view_page(
                    work_id, account, thread, latest, cursor, seek, since, delta
                )
                if view.cut_pending or salt != view.cursor_salt:
                    return {"state": "expired"}
                return scoped
            if latest:
                async with view.lock:
                    gaps: set[str] = set()
                    for _ in range(3):
                        generation = view.generation
                        connected = self.provider.connected
                        live = live_rows()
                        before = json.dumps(self._review_controls(), sort_keys=True)
                        head, gaps = await view.head(read, thread)
                        page = await view.page(read, "", account, head=head)
                        controls = self._review_controls()
                        if (
                            generation == view.generation
                            and connected == self.provider.connected
                            and live == live_rows()
                            and before == json.dumps(controls, sort_keys=True)
                        ):
                            view.show_live(page, live, account, thread, gaps)
                            break
                    else:
                        # A continuously advancing stream cannot provide a
                        # verified splice. Keep the native read and label the gap.
                        page = await view.page(read, "", account)
                        controls = self._review_controls()
                        gaps.add("snapshot_changed_during_read")
                    if not self.provider.connected:
                        gaps.add("provider_connection_lost")
                    if self.provider.thread_id != thread:
                        return {"state": "changed"}
                    if view.cut_pending:
                        return {"state": "unavailable"}
                    page.update(controls, activity=controls["state"], state="page")
                    page["model"] = self.provider.model
                    if gaps:
                        page.update(gaps=sorted(gaps), omitted_before=True)
                    if len(json.dumps(page, ensure_ascii=False).encode()) > (1 << 20) - 256:
                        return {"state": "oversize"}
                    return view.snapshot(page, since, delta)
            if seek is not None:
                head = ""
                if not seek.get("continuation") and not seek.get("cancel"):
                    head, _ = await view.head(read, thread)
                page = await view.seek(read, seek, account, thread, head=head)
            else:
                page = await view.page(read, cursor, account)
            if self.provider.thread_id != thread:
                return {"state": "changed"}
            if view.cut_pending:
                return {"state": "unavailable"}
            controls = self._review_controls()
            page.update(controls, activity=controls["state"], state="page")
            page["model"] = self.provider.model
            if len(json.dumps(page, ensure_ascii=False).encode()) > 1 << 20:
                return {"state": "oversize"}
            return page
        except SessionMismatch:
            return {"state": "unavailable" if work_id else "changed"}
        except WindowExpired:
            return {"state": "expired"}
        except SeekBusy:
            return {"state": "busy"}
        except ValueError:
            return {"state": "invalid"}
        except (AgentRuntimeError, AgentRuntimeDefect, T3Unavailable, OSError):
            return {"state": "unavailable"}

    async def _work_view_page(
        self,
        work_id: str,
        account: str,
        thread: str,
        latest: bool,
        cursor: str,
        seek: dict[str, Any] | None,
        since: str,
        delta: bool,
    ) -> dict[str, Any]:
        kind = next((row["kind"] for row in self.provider.work() if row["id"] == work_id), "")
        dashboard = kind in ("workflow", "phase")
        if not self.provider.connected or (
            (not dashboard and kind not in ("agent", "child", "subagent"))
            or (dashboard and not latest)
        ):
            return {"state": "unavailable"}
        if work_id not in self.work_views:
            self.work_views[work_id] = ReviewView()
            if len(self.work_views) > 8:
                self.work_views.popitem(last=False)
        self.work_views.move_to_end(work_id)
        view = self.work_views[work_id]

        async def read(native: str, direction: str) -> dict[str, Any]:
            return await self._archive_page(native, direction, thread, work_id)

        view.pin(account, thread)
        async with view.lock:
            if dashboard:
                epoch = self.editor.epoch
                try:
                    inspection = await self.provider.work_inspection(work_id)
                except (OSError, ValueError, SessionMismatch):
                    return {"state": "unavailable"}
                if epoch != self.editor.epoch or thread != self.provider.thread_id:
                    return {"state": "changed"}
                page = {
                    "state": "page",
                    "thread": thread,
                    "work_id": work_id,
                    "epoch": epoch,
                    "blocks": [],
                    "work_inspection": inspection,
                }
                return view.snapshot(page, since, delta)
            if seek is not None:
                page = await view.seek(read, seek, account, thread)
            else:
                page = await view.page(read, cursor, account)
            page.update(state="page", thread=thread, work_id=work_id, epoch=self.editor.epoch)
            return view.snapshot(page, since, delta) if latest else page

    def _review_focus(self, request: dict[str, Any]) -> dict[str, str]:
        viewer, sequence, focus = (request.get(key) for key in ("viewer", "sequence", "focus"))
        epoch = request.get("epoch")
        if (
            request.keys()
            != {"op", "session_protocol", "thread", "epoch", "viewer", "sequence", "focus"}
            or request["session_protocol"] != _SESSION_PROTOCOL
            or not _valid_uuid(request["thread"])
            or not isinstance(epoch, str)
            or not _valid_uuid(epoch)
            or not isinstance(viewer, str)
            or not _valid_uuid(viewer)
            or type(sequence) is not int
            or not 0 <= sequence < 2**53
            or focus not in ("focused", "blurred", "closed")
        ):
            return {"state": "invalid"}
        if request["thread"] != self.provider.thread_id or epoch != self.editor.epoch:
            return {"state": "changed"}
        return {"state": "unavailable"}

    async def request(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(5):
                request = json.loads(await reader.readline())
            if not isinstance(request, dict):
                return
            response: dict[str, Any]
            match request:
                case {"op": "session-retire-status"} if request.keys() == {"op"}:
                    response = {
                        "state": "blocked",
                        "thread": self.provider.thread_id,
                        "epoch": self.editor.epoch,
                        "reason": "native_drain_unverified",
                    }
                case {
                    "op": "session-retire",
                    "session_protocol": protocol,
                    "id": str(ident),
                    "thread": str(thread),
                    "epoch": str(epoch),
                } if (
                    protocol == _SESSION_PROTOCOL
                    and _valid_uuid(ident)
                    and _valid_uuid(epoch)
                    and request.keys() == {"op", "session_protocol", "id", "thread", "epoch"}
                ):
                    reason = (
                        "native_drain_unverified"
                        if thread == self.provider.thread_id and epoch == self.editor.epoch
                        else "target_changed"
                    )
                    response = {"state": "blocked", "reason": reason}
                case {"op": "session-protocol"} if request.keys() == {"op"}:
                    response = {
                        "session_protocol": _SESSION_PROTOCOL,
                        "execution_backend": _EXECUTION_BACKEND,
                    }
                    workspace = self.provider.review_workspace
                    if (
                        isinstance(workspace, str)
                        and 0 < len(workspace.encode()) <= 4096
                        and os.path.isabs(workspace)
                        and self.provider.connected
                        and not self.closed.is_set()
                    ):
                        response.update(
                            workspace=workspace,
                            thread=self.provider.thread_id,
                            epoch=self.editor.epoch,
                        )
                case {"op": "passage-protocol"} if request.keys() == {"op"}:
                    response = {"protocol": _PASSAGE_PROTOCOL}
                case {
                    "op": "review-input-history",
                    "session_protocol": protocol,
                    "thread": str(thread),
                    "epoch": str(epoch),
                    "query": str(query),
                } if (
                    protocol == _SESSION_PROTOCOL
                    and request.keys() - {"scope"}
                    == {"op", "session_protocol", "thread", "epoch", "query"}
                    and request.get("scope", "") in ("", "project", "session")
                    and len(query.encode()) <= 4096
                    and "\0" not in query
                ):
                    response = {
                        "state": "unavailable"
                        if thread == self.provider.thread_id and epoch == self.editor.epoch
                        else "changed"
                    }
                case {"op": "review-focus"}:
                    response = self._review_focus(request)
                case {
                    "op": "review-thread-references",
                    "thread": str(),
                    "epoch": str(epoch),
                    "query": str(query),
                } if (
                    request.keys() - {"candidates"} == {"op", "thread", "epoch", "query"}
                    and (
                        "candidates" not in request
                        or isinstance(request["candidates"], list)
                        and 0 < len(request["candidates"]) <= 50
                        and all(
                            isinstance(c, dict)
                            and set(c) == {"environmentId", "threadId", "title"}
                            and all(isinstance(v, str) for v in c.values())
                            for c in request["candidates"]
                        )
                    )
                    and _valid_uuid(epoch)
                    and len(query) <= 200
                ):
                    response = await self._thread_references(request)
                case {"op": "review-controls"} if request.keys() == {"op"}:
                    response = self._review_controls()
                case {"op": "status"} if request.keys() == {"op"}:
                    controls = self._review_controls()
                    response = {
                        k: controls[k]
                        for k in ("state", "draft", "interaction", "attention")
                        if k in controls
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
                } if (
                    request.get("session_protocol") == _SESSION_PROTOCOL
                    and _valid_uuid(edit_id)
                    and _valid_uuid(epoch)
                ):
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
                } if request.get("session_protocol") == _SESSION_PROTOCOL and _valid_uuid(action):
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
                    "op": "interaction-answer" | "interaction-answer-observe",
                    "action_id": str(answer_action),
                    "interaction_id": str(interaction),
                    "thread": str(thread),
                    "epoch": str(epoch),
                    "answer": str(answer),
                } if (
                    _valid_uuid(interaction)
                    and _valid_uuid(answer_action)
                    and request.get("session_protocol") == _SESSION_PROTOCOL
                ):
                    note = request.get("note", "")
                    if (
                        request.keys()
                        - {
                            "op",
                            "session_protocol",
                            "action_id",
                            "interaction_id",
                            "thread",
                            "epoch",
                            "answer",
                            "note",
                        }
                        or not isinstance(note, str)
                        or len(answer.encode()) + len(note.encode()) > _BRIEF_BYTES
                        or "\0" in answer
                        or "\0" in note
                    ):
                        response = {"state": "invalid"}
                    else:
                        if not note:
                            request.pop("note", None)
                        response = await self._answer_interaction(request)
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
                            T3Unavailable,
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
                                "effort": settings.get("effort"),
                                "workspace": self.provider.review_workspace,
                                "requested_model": self.requested_model,
                                "model_confirmed": (
                                    not self.requested_model
                                    or self.requested_model == settings["model"]
                                    or settings.get("model_aliases", {}).get(self.requested_model)
                                    == settings["model"]
                                ),
                            }
                case {
                    "op": "review-action",
                    "session_protocol": protocol,
                    "action_id": str(action),
                    "digest": str(digest),
                    "epoch": str(epoch),
                    "thread": str(thread),
                    "operation": str(operation),
                } if (
                    protocol == _SESSION_PROTOCOL
                    and _valid_uuid(action)
                    and _valid_uuid(epoch)
                    and _valid_digest(digest)
                    and thread
                    and operation
                    and isinstance(request.get("target_id", ""), str)
                    and isinstance(request.get("arguments", {}), dict)
                    and not request.keys()
                    - {
                        "op",
                        "session_protocol",
                        "action_id",
                        "digest",
                        "epoch",
                        "thread",
                        "operation",
                        "target_id",
                        "arguments",
                    }
                ):
                    response = await self._review_action(request)
                case {
                    "op": "review-input",
                    "action_id": str(action),
                    "thread": str(),
                    "mode": mode,
                } if (
                    not request.keys()
                    - {
                        "op",
                        "session_protocol",
                        "action_id",
                        "thread",
                        "mode",
                        "brief",
                        "observed_root",
                        "digest",
                        "editor_revision",
                        "want_result",
                        "scope",
                        "epoch",
                        "sealed_input",
                        "attachments",
                        "thread_references",
                        "home",
                    }
                    and _valid_uuid(action)
                    and (
                        request.get("session_protocol") == _SESSION_PROTOCOL
                        and _valid_digest(request.get("digest"))
                        and _valid_uuid(request.get("epoch", ""))
                    )
                    and (
                        (
                            "sealed_input" not in request
                            and request.get("scope") in ("main", "note")
                            and isinstance(brief := request.get("brief", ""), str)
                            and (
                                valid_attachment_request(request)
                                and (not brief or _valid_brief(brief))
                                if "attachments" in request
                                else _valid_brief(brief)
                            )
                        )
                        or (
                            "brief" not in request
                            and "attachments" not in request
                            and valid_context_request(request)
                        )
                    )
                    and isinstance(request.get("want_result", False), bool)
                    and (
                        "thread_references" not in request
                        or "sealed_input" not in request
                        and isinstance(request["thread_references"], list)
                        and 0 < len(request["thread_references"]) <= 64
                    )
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
                        await self._observe_binding(action)
                        self._track_result(action)
                        response = self.inputs.receipt(entry)
                case {
                    "op": "feedback-save",
                    "session_protocol": protocol,
                    "account": str(account),
                    "thread": str(thread),
                    "epoch": str(epoch),
                    "report": str(report),
                    "include_logs": bool(),
                } if request.keys() == {
                    "op",
                    "session_protocol",
                    "account",
                    "thread",
                    "epoch",
                    "report",
                    "include_logs",
                }:
                    if (
                        protocol != _SESSION_PROTOCOL
                        or not _valid_digest(account)
                        or not _valid_uuid(thread)
                        or not _valid_uuid(epoch)
                        or len(report.encode()) > _BRIEF_BYTES
                        or "\0" in report
                    ):
                        response = {"state": "invalid"}
                    else:
                        response = {"state": "unavailable"}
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
                        if response["state"] == "page":
                            from ._review_items import projection_version

                            response["codex_projection"] = projection_version("codex")
                            response["execution_backend"] = _EXECUTION_BACKEND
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
                            T3Unavailable,
                            ValueError,
                            OSError,
                        ):
                            response = {"state": "unavailable"}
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


def _valid_digest(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _valid_uuid(value: str) -> bool:
    try:
        return value == str(UUID(value))
    except (ValueError, TypeError, AttributeError):
        return False


def _valid_brief(brief: str) -> bool:
    return bool(brief) and "\0" not in brief and len(brief.encode("utf-8")) <= _BRIEF_BYTES


def _seal(path: Path, outcome: Outcome, entry: dict[str, Any]) -> None:
    answer = outcome.answer.encode("utf-8")
    header = {
        "state": outcome.state,
        "length": len(answer),
        "sha256": hashlib.sha256(answer).hexdigest(),
        **({"reason": outcome.reason} if outcome.reason else {}),
    }
    header.update(
        {k: entry[k] for k in ("action_id", "thread", "epoch", "actual_root", "accepted_item")}
    )
    header["digest"] = entry["request_digest"]
    replace_file(path, json.dumps(header, separators=(",", ":")).encode() + b"\n", answer)


def _check_additional_directories(options: argparse.Namespace) -> str | None:
    roots = options.add_dir
    try:
        if len(set(roots)) != len(roots) or any(
            not path.is_absolute() or path.resolve(strict=True) != path or not path.is_dir()
            for path in roots
        ):
            return "additional_directory_invalid"
    except (OSError, RuntimeError, ValueError):
        return "additional_directory_invalid"
    if options.provider == "claude" and roots and not options.trust_additional_dirs:
        from ._claude_trust import workspace_trusted

        if not all(workspace_trusted(path) for path in roots):
            return "additional_directory_trust_required"
    return None


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--t3-reference-catalog":
        from ._t3_conversations import catalog_main

        catalog_main(Path(sys.argv[2]))
        return
    if sys.argv[1:2] == ["--workspace-trust"]:
        from ._claude_trust import main as workspace_trust

        workspace_trust(sys.argv[2:])
        return
    if sys.argv[1:2] == ["--list-conversations"]:
        from ._retained_conversations import main as list_conversations

        list_conversations(sys.argv[2:])
        return
    from ._worker_qualification import ACCOUNT_OPERATIONS, load_qualification

    checking = sys.argv[1:2] == ["--check-executable"]
    parser = argparse.ArgumentParser(description="run one managed coding conversation")
    parser.add_argument("--session-protocol", action="version", version=_SESSION_PROTOCOL)
    parser.add_argument("--managed-execution", action="version", version=_EXECUTION_BACKEND)
    parser.add_argument("--passage-protocol", action="version", version=_PASSAGE_PROTOCOL)
    parser.add_argument("provider", choices=("codex", "claude"))
    if checking:
        parser.add_argument("executable", type=Path)
        parser.add_argument("--resume", action="store_true")
        parser.add_argument("--workspace", type=Path)
        parser.add_argument(
            "--account-operation", choices=sorted(set().union(*ACCOUNT_OPERATIONS.values()))
        )
    else:
        parser.add_argument("--socket", type=Path, required=True)
        parser.add_argument("--results", type=Path, required=True)
        parser.add_argument("--executable")
    parser.add_argument("--model")
    parser.add_argument("--effort")
    parser.add_argument("--add-dir", action="append", type=Path, default=[])
    parser.add_argument("--trust-additional-dirs", action="store_true")
    parser.add_argument("--worktree", action="store_true")
    parser.add_argument("--fork-from")
    parser.add_argument("--home-trust-launch")
    parser.add_argument("--permission-mode")
    parser.add_argument("--approval-policy")
    parser.add_argument("--sandbox")
    options = parser.parse_args(sys.argv[2:] if checking else None)
    if options.provider == "codex" and "CODEX_HOME" not in os.environ:
        # Direct invocation uses the personal account. The router sets named accounts.
        os.environ["CODEX_HOME"] = str(Path.home() / ".codex")
    if options.fork_from is not None and (
        options.provider != "codex" or not options.worktree or not _valid_uuid(options.fork_from)
    ):
        parser.error("a worktree fork requires a saved Codex conversation UUID")
    if options.home_trust_launch and (
        options.provider != "claude" or not _valid_uuid(options.home_trust_launch)
    ):
        parser.error("home trust requires a Claude launch UUID")
    if options.provider == "codex" and options.permission_mode:
        parser.error("--permission-mode applies to claude")
    if options.trust_additional_dirs and (options.provider != "claude" or not options.add_dir):
        parser.error("additional directory trust requires selected Claude directories")
    if options.provider == "claude" and (options.sandbox or options.approval_policy):
        parser.error("--sandbox and --approval-policy apply to codex")
    if checking:
        if not options.executable.is_absolute():
            parser.error("the provider executable must be an absolute path")
        if not options.executable.is_file() or not os.access(options.executable, os.X_OK):
            raise SystemExit(1)
        if operation := options.account_operation:
            if (
                operation not in ACCOUNT_OPERATIONS[options.provider]
                or options.resume
                or options.worktree
                or options.workspace is not None
                or options.home_trust_launch
                or options.add_dir
            ):
                raise SystemExit(1)
            grants = load_qualification(options.executable, options.provider, options)
            if operation not in grants:
                raise SystemExit(1)
            return
        # Session admission belongs to T3. The router still checks the selected
        # executable, local directories and Claude workspace consent here.
        if options.worktree:
            grants = load_qualification(options.executable, options.provider, options)
            if options.resume or options.fork_from or "worktree.create" not in grants:
                raise SystemExit(79)
        if refusal := _check_additional_directories(options):
            raise SystemExit(81 if refusal == "additional_directory_trust_required" else 82)
        if options.workspace is not None and options.provider == "claude":
            from ._claude_trust import workspace_trusted

            if not workspace_trusted(
                options.workspace, session_home=bool(options.home_trust_launch)
            ):
                raise SystemExit(77)
        return
    options.socket = options.socket.absolute()
    options.results = options.results.absolute()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("attach a terminal to start a worker")
    try:
        # The gateway owns conversations. This claim protects the socket and draft of
        # this worker lifetime, including the interval before the provider opens.
        lock = options.results / f"managed-{options.socket.name}.lock"
        with os.fdopen(os.open(lock, os.O_CREAT | os.O_RDWR, 0o600), "rb+") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if options.socket.exists():
                with socket.socket(socket.AF_UNIX) as probe:
                    probe.settimeout(1)
                    try:
                        probe.connect(str(options.socket))
                    except ConnectionRefusedError:
                        if not options.socket.is_socket():
                            raise
                        options.socket.unlink()
                    else:
                        raise OSError(errno.EADDRINUSE, "worker socket in use")
            if birth := os.environ.get("SKID_LAUNCH_ID"):
                if not _valid_uuid(birth):
                    raise LaunchRefused("invalid_launch_id")
                owner.seek(0)
                owner.write((birth + "\n").encode("ascii"))
                owner.truncate()
                owner.flush()
                os.fsync(owner.fileno())
            if os.getenv("SKID_MANAGED_EXECUTION") != _EXECUTION_BACKEND:
                raise LaunchRefused("managed_execution_mismatch")
            from ._t3_worker import serve

            asyncio.run(serve(options))
    except LaunchRefused as error:
        # This generation has made no native conversation admission or mutation.
        ident = os.environ.get("SKID_LAUNCH_ID", "")
        reason = error.code
        if _valid_uuid(ident):
            replace_file(
                options.results / f"launch-{options.socket.name}.failed",
                json.dumps({"id": ident, "state": "refused", "reason": reason}).encode(),
            )
        print(f"worker unavailable · {reason}", file=sys.stderr)
        raise SystemExit(1) from None
    except (EOFError, KeyboardInterrupt):
        return
    except (AgentRuntimeError, AgentRuntimeDefect, ImportError, OSError, ExceptionGroup) as error:
        print(f"worker unavailable · {type(error).__name__}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
