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
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NotRequired, Protocol, TypedDict
from uuid import UUID, uuid4

from . import _codex_task_references as task_references
from ._action_forms import WORKFLOW_START_GRANTS, describe_action
from ._claude_diagnostics import SESSION_DIAGNOSTIC_STARTED, SESSION_DIAGNOSTICS
from ._context_transfer import valid_context_request
from ._input_attachments import (
    CAPABILITY as _ATTACHMENTS_PROTOCOL,
)
from ._input_attachments import (
    CODEX_ROOT_QUESTION_STEER,
    ComposedInput,
    Input,
    attachment_grant,
    composed_digest,
    load_composed_input,
    valid_attachment_request,
)
from ._input_history import CAPABILITY as _INPUT_HISTORY_PROTOCOL
from ._input_history import InputBindings, TimedInput, read_admissions, read_history
from ._limits import _MAX_FINAL_TEXT_BYTES
from ._project_init import OPERATION as PROJECT_INIT
from ._review_items import bounded_page, visible_text
from ._review_view import ReviewView, SeekBusy, WindowExpired
from ._worker_review import ReviewInputs, replace_file
from .codex_app_server import CodexAppServerResponseError
from .errors import (
    AgentRuntimeDefect,
    AgentRuntimeError,
    IncompleteNativeAction,
    InvalidAgentRequest,
    LaunchRefused,
    ProtocolDefect,
    RecallNotSent,
    SessionMismatch,
    UnsupportedCapability,
)

_BRIEF_BYTES = 32 * 1024
_WIRE_BYTES = 6 * _BRIEF_BYTES + 1024  # The private JSON hop can escape every input byte.
type OutcomeState = Literal["answered", "failed", "interrupted", "unknown"]
if TYPE_CHECKING:
    from ._worker_codex import CodexWorker


LAUNCH_ENVIRONMENT = (
    "SKID_MANAGED_EXECUTION",
    "SKID_MANAGED_SOCKET",
    "SKID_MANAGED_RESULTS",
    "SKID_MANAGED_PROVIDER",
    "SKID_MANAGED_PROFILE",
    "SKID_MANAGED_INPUT_KEY_FILE",
    "SKID_RESUME_THREAD",
    "SKID_CHECKPOINT_DEADLINE_MS",
    "SKID_RESTORE_ARCHIVE",
    "SKID_RETAINED_ACCOUNT",
    "SKID_LAUNCH_ID",
)
_PASSAGE_PROTOCOL = "1"
_SESSION_PROTOCOL = "managed-session/2"
_EXECUTION_BACKEND = "t3/0.1.13"


class Attention(TypedDict):
    kind: Literal["sign_in", "usage_limit", "work_failure"]
    reason: Literal[
        "credential_unavailable",
        "credential_rejected",
        "quota_exhausted",
        "rate_limited",
        "provider_failed",
    ]
    resets_at: NotRequired[int]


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


class Provider(Protocol):
    permits: Callable[[str], bool]
    attachment_provider: str
    attention: Attention | None

    @property
    def can_steer(self) -> bool: ...

    @property
    def blocking_question(self) -> bool: ...

    @property
    def attachment_types(self) -> tuple[str, ...]: ...

    def validate_input(self, prompt: ComposedInput, operation: str, /) -> None: ...

    @property
    def connected(self) -> bool: ...
    def busy(self) -> bool: ...
    def input_blocked(self) -> bool: ...
    @property
    def thread_id(self) -> str: ...
    @property
    def model(self) -> str: ...
    @property
    def root_id(self) -> str | None: ...
    async def capture_settings(self) -> dict[str, Any]: ...
    async def unread_revision(self) -> str: ...
    async def prior_inputs(
        self, home: Path, account: str, threads: dict[str, InputBindings], project: str | None, /
    ) -> tuple[list[TimedInput], bool]: ...
    async def models(self) -> list[str]: ...
    async def page(
        self, cursor: str, direction: str = "asc", *, work_id: str = ""
    ) -> dict[str, Any]: ...
    def live_blocks(self) -> list[dict[str, Any]]: ...
    async def run(
        self, text: Input, admitted: Callable[[str, str], None], action: str | None = None
    ) -> Outcome: ...
    async def enqueue(
        self, text: Input, action: str, admitted: Callable[[str, str], None]
    ) -> Outcome: ...
    async def retire_if_idle(self) -> bool: ...
    async def result_for_turn(self, root: str, /) -> Outcome: ...
    async def delivery_position(
        self, action: str, expected: ComposedInput | None = None, root_hint: str = "", /
    ) -> tuple[str, str] | None: ...
    async def queued_item(
        self, action: str, payload_sha256: str, expected: ComposedInput | None = None, /
    ) -> str | None: ...
    async def recall_queued(
        self, action: str, payload_sha256: str, expected: ComposedInput | None = None, /
    ) -> str | None: ...
    async def delivery_status(self, action: str, root: str, /) -> str | None: ...
    def work(self) -> list[dict[str, Any]]: ...
    def available_actions(self) -> list[dict[str, Any]]: ...
    def commands_catalog(self) -> list[dict[str, str]]: ...
    def qualification_settings(self) -> dict[str, object]: ...
    async def initialize_project(
        self,
        args: dict[str, Any],
        action: str,
        /,
        on_native_reply: Callable[[str], None],
        *,
        preset_target: str = "",
    ) -> tuple[str, str, str]: ...
    async def act(
        self,
        operation: str,
        target_id: str,
        args: dict[str, Any],
        /,
        on_native_reply: Callable[[str], None],
    ) -> str: ...
    async def steer(self, text: Input, action: str) -> tuple[str, str] | None: ...


class Worker:
    def __init__(
        self,
        results: Path,
        *,
        requested_model: str = "",
        qualified_operations: frozenset[str] = frozenset(),
        additional_directories: tuple[str, ...] = (),
    ) -> None:
        from ._worker_terminal import WorkerTerminal

        self.results = results
        self.check_operations: Callable[[dict[str, object] | None], frozenset[str]] = (
            lambda _settings: qualified_operations
        )
        self.requested_model = requested_model
        self.additional_directories = additional_directories
        self.socket_name = ""
        self.input_history: Path | None = None
        self.input_account = ""
        self.terminal = WorkerTerminal(self.submit_main, self._tty_control, self._tty_answer)
        self.tty_submission: asyncio.Task[None] | None = None
        self.provider: Provider
        self.turn: asyncio.Task[None] | None = None
        self.steering: asyncio.Task[None] | None = None
        self.inputs: ReviewInputs
        self.pending_work: dict[str, asyncio.Task[None]] = {}
        self.provider_background_work: Callable[[], bool] = lambda: False
        self.binding_reads: dict[str, asyncio.Task[None]] = {}
        self.queue_task: asyncio.Task[None] | None = None
        self.review_changed: dict[str, asyncio.Event] = {}
        self.closed = asyncio.Event()
        self.retiring: str | None = None
        self.view = self.terminal.review_view
        self.work_views: OrderedDict[str, ReviewView] = OrderedDict()

    @property
    def qualified_operations(self) -> frozenset[str]:
        return self.check_operations(self.provider.qualification_settings())

    async def serve(self, path: Path, provider: Provider) -> None:
        self.provider = provider
        provider.permits = lambda op: (
            (
                not self.retiring
                or op in ("session.retire", "request.answer")
                or op.startswith("request.answer.")
            )
            and op in self.qualified_operations
            and (op != "thread.recap.automatic" or not self.closed.is_set())
        )
        self.terminal.answers_enabled = provider.permits
        self.socket = path
        self.socket_name = path.name
        self.inputs = ReviewInputs(
            self.results / f"managed-{path.name}.json",
            provider.thread_id,
            self.closed.set,
            account=self.input_account,
        )
        self.editor = self.inputs
        if reference_provider := self._task_reference_provider():
            reference_provider.task_reference_input = self._admitted_task_references
        self._wake_queue()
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
                    for action, entry in self.inputs.entries.items():
                        if entry.get("attachment_input"):
                            self._track_result(action)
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
                        all_tasks = [
                            *tasks,
                            *self.pending_work.values(),
                            *self.binding_reads.values(),
                        ]
                        if self.steering is not None:
                            all_tasks.append(self.steering)
                        if self.queue_task is not None:
                            all_tasks.append(self.queue_task)
                        if self.tty_submission is not None:
                            all_tasks.append(self.tty_submission)
                        if self.turn is not None:
                            all_tasks.append(self.turn)
                        for task in all_tasks:
                            task.cancel()
                        await asyncio.gather(*all_tasks, return_exceptions=True)
            finally:
                path.unlink(missing_ok=True)

    async def _run_terminal(self) -> None:
        from ._worker_terminal_focus import Focus

        thread, epoch = self.provider.thread_id, self.editor.epoch

        def report(viewer: str, sequence: int, focus: Focus) -> str:
            return self._review_focus(
                {
                    "op": "review-focus",
                    "session_protocol": _SESSION_PROTOCOL,
                    "thread": thread,
                    "epoch": epoch,
                    "viewer": viewer,
                    "sequence": sequence,
                    "focus": focus,
                }
            )["state"]

        await self.terminal.run(report if self.provider.permits("thread.recap.automatic") else None)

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

    async def _tty_answer(self, interaction: str, answer: str, note: str) -> None:
        fields = {"interactionId": interaction, "answer": answer}
        if note:
            fields["note"] = note
        await self._tty_request(fields)

    async def _tty_control(self, command: str) -> None:
        offered = {
            (action["operation"], action.get("target"))
            for action in self._review_controls()["available_actions"]
            if not action.get("reason")
        }
        if command == "queue.recall":
            target = self._recall_target()
            if self.inputs.draft_occupied() and (not target or not self.inputs.queued_note(target)):
                self.terminal.show("save or clear the current draft first")
                return
            if not target:
                command = "draft.restore"
                target = max(
                    (ident for op, ident in offered if op == command),
                    key=lambda ident: self.inputs.entries[ident]["queue_order"],
                    default="",
                )
            if not target or (command, target) not in offered:
                self.terminal.show("no queued message available to recall")
                return
        elif ("session.interrupt", self.provider.thread_id) in offered:
            command, target = "session.interrupt", self.provider.thread_id
        elif (root := self.provider.root_id) and ("work.stop", root) in offered:
            command, target = "work.stop", root
        else:
            self.terminal.show("interrupt unavailable for the current turn")
            return
        await self._tty_request({"operation": command, "targetId": target})

    async def _tty_request(self, fields: dict[str, str]) -> None:
        try:
            receipt = await asyncio.to_thread(self._gateway, str(uuid4()), fields)
            if receipt.get("reason") == "draft_kept":
                self.terminal.show(
                    "message recalled · clear the draft and use alt-up to restore it"
                )
            elif receipt.get("reason") == "note_kept":
                self.terminal.show("note recalled · restore it in the original composer")
            elif receipt["state"] not in ("applied", "answered"):
                self.terminal.show(f"control {receipt['state']} · inspect the conversation")
        except (HTTPException, TimeoutError, OSError, ValueError):
            self.terminal.show("control unconfirmed · inspect the conversation")

    def _record(
        self, action: str, state: str, *, root: str = "", item: str = "", reason: str = ""
    ) -> None:
        # A bound Claude journal item already contains the verified inline bytes.
        # Codex uses a local path and can bind the item before materializing its rollout.
        self.inputs.settle(
            action,
            state,
            root=root,
            item=item,
            reason=reason,
            attachments_consumed=bool(
                root
                and item
                and self.inputs.entries[action].get("attachment_input")
                and self.provider.attachment_provider == "Claude"
            ),
        )
        if self.inputs.entries[action].get("attachment_input"):
            self._track_result(action)
        self.terminal.changed()
        if event := self.review_changed.get(action):
            event.set()

    def _unbound_queue(self) -> str | None:
        return next(
            (
                action
                for action, entry in self.inputs.entries.items()
                if entry.get("queued")
                and entry["state"] == "unknown"
                and not entry.get("accepted_item")
            ),
            None,
        )

    def _wake_queue(self) -> None:
        if self.queue_task is None and "queue" in self.qualified_operations:
            self.queue_task = asyncio.create_task(self._dispatch_queue())

    def _attachment_types(self) -> dict[str, list[str]]:
        if (
            not self.provider.connected
            or self.closed.is_set()
            or self.retiring
            or self.provider.input_blocked()
        ):
            return {}
        grants = self.qualified_operations
        question = self.provider.blocking_question
        steer_operation = CODEX_ROOT_QUESTION_STEER if question else "steer"
        return {
            op: types
            for op in ("send", "steer", "queue")
            if op in grants
            and (not question or op == "queue" or op == "steer" and self.provider.can_steer)
            and (
                types := [
                    media
                    for media in self.provider.attachment_types
                    if attachment_grant(steer_operation if op == "steer" else op, media) in grants
                    and (
                        op != "send"
                        or self.provider.attachment_provider != "Codex"
                        or "steer" in grants
                        and attachment_grant("steer", media) in grants
                    )
                ]
            )
        }

    async def _load_attachments(self, request: dict[str, Any]) -> ComposedInput:
        return await asyncio.to_thread(
            load_composed_input,
            self.results,
            request,
            self.socket_name,
            self.provider.attachment_provider,
        )

    async def _dispatch_queue(self) -> None:
        try:
            while not self.closed.is_set() and self.provider.connected:
                if self.provider.input_blocked():
                    return
                # A lost enqueue can still be waiting inside Claude; another can coalesce with it.
                if uncertain := self._unbound_queue():
                    await self._observe_binding(uncertain)
                    if self._unbound_queue():
                        return
                waiting = (
                    (e["queue_order"], action, e)
                    for action, e in self.inputs.entries.items()
                    if e["state"] == "queued"
                )
                next_input = min(waiting, default=None)
                if next_input is None:
                    return
                _, action, entry = next_input
                if entry["thread"] != self.provider.thread_id:
                    self._record(action, "refused", reason="target_changed")
                    continue
                if staged := entry.get("attachment_input"):
                    try:
                        text = await self._load_attachments(staged)
                        if composed_digest(text) != entry["payload_sha256"]:
                            raise ValueError("queued input changed")
                        self.provider.validate_input(text, "queue")
                    except (OSError, ValueError, InvalidAgentRequest):
                        if entry["state"] == "queued":
                            self._record(action, "refused", reason="sealed_attachments_invalid")
                        continue
                else:
                    text = entry["payload"]
                if entry["state"] == "queued":
                    await self._turn(text, action, queued=True)
        finally:
            self.queue_task = None

    def _retirement_blocker(self, action: str = "") -> str:
        if not action and "session.retire" not in self.qualified_operations:
            return "native_drain_unverified"
        if (
            self.provider.busy()
            or self.turn
            or self.steering
            or self.terminal.interaction
            or self.tty_submission
            or self.pending_work
            or self.provider_background_work()
            or self.editor.editor.get("pending")
        ):
            return "work_pending"
        for ident, entry in self.inputs.entries.items():
            if ident == action:
                continue
            if entry["state"] in ("claimed", "queued", "unknown"):
                return "unsettled_input"
            if entry.get("want_result") and entry["state"] in ("accepted", "steered"):
                path = self.results / f"review-{ident}.result"
                if not path.exists() or path.stat().st_size:
                    return "unacknowledged_result"
        return ""

    async def _retire(self, ident: str, thread: str, epoch: str) -> dict[str, str]:
        if thread != self.provider.thread_id or epoch != self.editor.epoch:
            return {"state": "blocked", "reason": "target_changed"}
        attempts = self.inputs.data.setdefault("retirements", {})
        if previous := attempts.get(ident):
            if previous["epoch"] != epoch or previous["thread"] != thread:
                return {"state": "blocked", "reason": "target_changed"}
            return previous
        if self.retiring:
            return {"state": "blocked", "reason": "draining"}
        if reason := self._retirement_blocker():
            return {"state": "blocked", "reason": reason}
        receipt = {"id": ident, "thread": thread, "epoch": epoch, "state": "draining"}
        marker = self.results / f"managed-{self.socket_name}.retired.json"
        attempts[ident] = receipt
        self.inputs.save()
        replace_file(marker, json.dumps(receipt).encode())
        self.retiring = ident
        try:
            drained = await self.provider.retire_if_idle()
        except (
            AgentRuntimeError,
            AgentRuntimeDefect,
            CodexAppServerResponseError,
            OSError,
            TimeoutError,
        ):
            receipt["state"] = "unknown"
        else:
            receipt["state"] = "retired" if drained else "blocked"
        self.inputs.save()
        replace_file(marker, json.dumps(receipt).encode())
        if receipt["state"] == "blocked":
            self.retiring = None
        return receipt

    def _track_result(self, action: str) -> None:
        entry = self.inputs.entries[action]
        if (
            entry["state"] in ("accepted", "steered")
            and entry.get("accepted_item")
            and (root := entry.get("actual_root"))
            and action not in self.pending_work
            and (
                entry.get("attachment_input")
                or entry.get("want_result")
                and not (self.results / f"review-{action}.result").exists()
            )
        ):
            self.pending_work[action] = asyncio.create_task(self._return_result(action, root))

    async def _return_result(self, action: str, root: str) -> None:
        try:
            outcome = await self.provider.result_for_turn(root)
            self._finish_result(action, root, outcome)
        except (
            AgentRuntimeError,
            AgentRuntimeDefect,
            CodexAppServerResponseError,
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
        self.inputs.finish_attachments(action, root)
        entry = self.inputs.entries[action]
        if entry.get("want_result"):
            path = self.results / f"review-{action}.result"
            if not path.exists():
                _seal(path, outcome, entry)

    async def _review_steer(self, text: Input, action: str, expected_root: str) -> None:
        try:
            if self.retiring or "steer" not in self.qualified_operations:
                self._record(action, "refused", reason="control_unavailable")
                return
            if self.provider.root_id != expected_root:
                self._record(action, "refused", reason="turn_changed")
                return
            if not self.provider.can_steer:
                reason = "dialog" if self.terminal.interaction else "busy"
                self._record(action, "refused", reason=reason)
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
                if not root or not item:
                    self._record(action, "unknown")
                    return
                state = (
                    "steered"
                    if root == expected_root
                    else await self.provider.delivery_status(action, root)
                )
                if state not in ("steered", "accepted"):
                    self._record(action, "unknown", reason="outcome_unconfirmed")
                    return
                self._record(
                    action,
                    state,
                    root=root,
                    item=item,
                    reason="" if root == expected_root else "next_turn",
                )
                self._track_result(action)
        except UnsupportedCapability as error:
            self._record(action, "refused", reason=error.reason)
        except Exception:
            self._record(action, "unknown", reason="outcome_unconfirmed")
            if not self.provider.connected:
                self.closed.set()
        finally:
            self.steering = None

    def _recall_target(self) -> str:
        pending = self.inputs.queued()
        if not pending:
            return ""
        ident, entry = pending[-1]
        if entry.get("recalling") or (
            entry["state"] != "queued" and "queue.recall" not in self.qualified_operations
        ):
            return ""
        return ident

    async def _recall_queue(self, request: dict[str, Any]) -> None:
        action, target = request["action_id"], request.get("target_id", "")
        if request.get("arguments"):
            self.inputs.settle(action, "invalid", reason="invalid_arguments")
            return
        if not target or target != self._recall_target():
            self.inputs.settle(action, "refused", reason="queue_changed")
            return
        note = self.inputs.queued_note(target)
        if not note and self.inputs.draft_occupied():
            self.inputs.settle(action, "refused", reason="draft_occupied")
            return
        original = self.inputs.entries[target]
        revision = self.inputs.editor["revision"]
        if original["state"] == "queued":
            witness = "skid-queue/" + target
        else:
            try:
                staged = original.get("attachment_input")
                expected = await self._load_attachments(staged) if staged else None
            except (OSError, ValueError):
                self.inputs.settle(action, "refused", reason="sealed_attachments_invalid")
                return
            if not note and (
                self.inputs.draft_occupied() or revision != self.inputs.editor["revision"]
            ):
                self.inputs.settle(action, "refused", reason="draft_changed")
                return
            if target != self._recall_target():
                self.inputs.settle(action, "refused", reason="queue_changed")
                return
            original["recalling"] = action
            self.inputs.save()
            try:
                witness = await self.provider.recall_queued(
                    target, original["payload_sha256"], expected
                )
            except (RecallNotSent, UnsupportedCapability) as error:
                reason = error.code if isinstance(error, RecallNotSent) else "control_unavailable"
                original.pop("recalling", None)
                self.inputs.settle(action, "refused", reason=reason)
                return
            except Exception:
                if original["state"] in ("claimed", "unknown") and not original.get(
                    "accepted_item"
                ):
                    original.update(state="unknown", reason="recall_unconfirmed")
                self.inputs.settle(action, "unknown", reason="outcome_unconfirmed")
                return
            if not witness:
                original.pop("recalling", None)
                self.inputs.settle(action, "refused", reason="queue_changed")
                return
            if original.get("accepted_item"):
                self.inputs.settle(action, "unknown", reason="outcome_unconfirmed")
                return
        restored = self.inputs.recall(action, target, revision, witness, note=note)
        self.terminal.changed(restored_draft=restored)

    def _review_controls(self) -> dict[str, Any]:
        pending = self.terminal.pending_interactions
        interaction = pending[0] if pending else None
        root = self.provider.root_id or ""
        state = (
            "unavailable"
            if not self.provider.connected
            else "needs-input"
            if self.terminal.interaction
            else "working"
            if self.turn is not None or self.steering or self.provider.busy()
            else "idle"
        )
        verified = self.qualified_operations
        reasons: dict[str, str] = {}
        if not self.provider.connected or self.closed.is_set() or self.retiring:
            reasons = dict.fromkeys(("direct", "queue"), "session_unavailable")
        elif self.provider.input_blocked():
            reasons = dict.fromkeys(("direct", "queue"), "session_control_in_progress")
        else:
            if self._unbound_queue():
                reasons["queue"] = "previous_queue_unconfirmed"
            elif "queue" not in verified:
                reasons["queue"] = "queue_unverified"
            direct = "steer" if root or self.turn is not None else "send"
            if direct not in verified:
                reasons["direct"] = f"{direct}_unverified"
            elif self.steering:
                reasons["direct"] = "busy"
            elif state != "idle" and not (root and self.provider.can_steer):
                reasons["direct"] = "dialog" if interaction else "busy"
        modes = [mode for mode in ("queue", "direct") if mode not in reasons]
        work = self.provider.work().copy()
        native_ids = {row["id"] for row in work}
        for ident, entry in self.inputs.queued():
            if ident in native_ids:
                continue
            text = entry.get("payload") or entry.get("attachment_input", {}).get("brief", "")
            label = " ".join(visible_text(text[:160]).split()) or "Queued attachment"
            work.append(
                {
                    "id": ident,
                    "kind": "queued input",
                    "state": self.inputs.receipt(entry)["state"],
                    "label": label,
                }
            )
        offers = [
            describe_action(
                {
                    key: value
                    for key, value in item.items()
                    if key not in ("_grant", "_project_init")
                },
                "session is retiring"
                if self.retiring
                else "not verified for this provider build and profile"
                if item["operation"] != "workflow.start"
                and item.get("_grant", item["operation"]) not in verified
                else "",
            )
            for item in self.provider.available_actions()
        ]
        if self.provider.connected and not self.retiring:
            occupied = (
                "save or clear the current draft first" if self.inputs.draft_occupied() else ""
            )
            if recall := self._recall_target():
                offers.append(
                    describe_action(
                        {"operation": "queue.recall", "target": recall},
                        "" if self.inputs.queued_note(recall) else occupied,
                    )
                )
            for ident, entry in self.inputs.entries.items():
                if "recalled_draft" in entry:
                    offers.append(
                        describe_action({"operation": "draft.restore", "target": ident}, occupied)
                    )
        return {
            "state": state,
            "draft": self.terminal.draft,
            "thread": self.provider.thread_id,
            "additional_directories": self.additional_directories,
            "current_root": root,
            "session_protocol": _SESSION_PROTOCOL,
            "available_modes": modes,
            "unavailable_modes": reasons,
            "work": work,
            "commands": self.provider.commands_catalog(),
            "available_actions": offers,
            "editor_revision": self.terminal.revision,
            "epoch": self.editor.epoch,
            "editor": self.editor.snapshot(),
            "pending_interaction": interaction,
            "pending_interactions": pending,
            **({"interaction": interaction["kind"]} if interaction else {}),
            **(
                {"attention": self.provider.attention}
                if self.provider.connected and self.provider.attention
                else {}
            ),
        }

    async def _review_action(self, request: dict[str, Any]) -> dict[str, Any]:
        action = request["action_id"]
        entry, fresh = self.inputs.reserve(request)
        if not fresh:
            return self.inputs.receipt(entry)
        operation = request["operation"]
        target = request.get("target_id", "")
        verified = self.qualified_operations
        if request["thread"] != self.provider.thread_id or request["epoch"] != self.editor.epoch:
            self.inputs.settle(action, "refused", reason="target_changed")
        elif operation == "queue.recall" and not self.retiring and self.provider.connected:
            await self._recall_queue(request)
        elif operation == "draft.restore" and not self.retiring and self.provider.connected:
            if request.get("arguments"):
                self.inputs.settle(action, "invalid", reason="invalid_arguments")
            elif self.inputs.restore_recalled(action, target):
                self.terminal.changed(restored_draft=True)
        elif (
            self.retiring is not None
            or not self.provider.connected
            or (
                offer := next(
                    (
                        item
                        for item in self.provider.available_actions()
                        if item["operation"] == operation
                        and item.get("target", "") == target
                        and not item.get("reason")
                        and (
                            bool(verified.intersection(WORKFLOW_START_GRANTS.values()))
                            if operation == "workflow.start"
                            else item.get("_grant", operation) in verified
                        )
                    ),
                    None,
                )
            )
            is None
        ):
            self.inputs.settle(action, "refused", reason="control_unavailable")
        elif operation in (
            "thread.archive",
            "thread.delete",
            "thread.change_cwd",
            "claude.cwd.set",
        ) and (reason := self._retirement_blocker(action)):
            self.inputs.settle(action, "refused", reason=reason)
        else:
            saved_init = operation == "preset.command" and offer.get("_project_init") is True
            initializes_project = operation == PROJECT_INIT or saved_init

            def bind_native_id(native_id: str) -> None:
                if not isinstance(native_id, str) or not native_id:
                    raise ProtocolDefect("The provider did not identify this action")
                if entry.setdefault("native_id", native_id) != native_id:
                    raise ProtocolDefect("The provider identified a different action")

            def record_native_reply(native_id: str) -> None:
                # A native reply can precede confirmation of the requested effect.
                if operation == "claude.background.fork":
                    # The SDK copy and the supervisor job have separate identities.
                    if not _valid_uuid(native_id) or native_id == request["thread"]:
                        raise ProtocolDefect("Claude did not identify a distinct saved fork")
                    if entry.setdefault("saved_fork_root", native_id) != native_id:
                        raise ProtocolDefect("Claude identified a different saved fork")
                else:
                    bind_native_id(native_id)
                if initializes_project:
                    self.inputs.data["occupied"] = True
                self.inputs.save()

            try:
                try:
                    arguments = request.get("arguments", {})
                    if initializes_project:
                        native, state, reason = await self.provider.initialize_project(
                            arguments,
                            action,
                            record_native_reply,
                            **({"preset_target": target} if saved_init else {}),
                        )
                    else:
                        native = await self.provider.act(
                            operation, target, arguments, record_native_reply
                        )
                        state = "applied"
                        reason = (
                            SESSION_DIAGNOSTIC_STARTED if operation in SESSION_DIAGNOSTICS else ""
                        )
                except IncompleteNativeAction as error:
                    native, state, reason = error.native_id, "failed", error.code
                if native or not initializes_project or state != "unknown":
                    bind_native_id(native)
            except asyncio.CancelledError:
                self.inputs.settle(action, "unknown", reason="outcome_unconfirmed")
                raise
            except InvalidAgentRequest:
                self.inputs.settle(action, "invalid", reason="invalid_arguments")
            except UnsupportedCapability as error:
                self.inputs.settle(action, "refused", reason=error.reason)
            except AgentRuntimeError as error:
                if error.code in (
                    "native_history_referenced",
                    "import_source_changed",
                    "import_destination_changed",
                    "import_review_changed",
                    "workspace_trust_required",
                    "conversation_not_saved",
                    "background_permission_required",
                    "background_session_permissions",
                    "turn_ended_before_stop",
                ):
                    self.inputs.settle(action, "refused", reason=error.code)
                elif error.code in (
                    "background_writer_not_started",
                    "background_writer_unconfirmed",
                ):
                    self.inputs.settle(action, "unknown", reason=error.code)
                else:
                    self.inputs.settle(action, "unknown", reason="outcome_unconfirmed")
            except Exception:
                self.inputs.settle(action, "unknown", reason="outcome_unconfirmed")
            else:
                self.inputs.settle(action, state, reason=reason)
            finally:
                if any(entry["state"] == "queued" for entry in self.inputs.entries.values()):
                    self._wake_queue()
        return self.inputs.receipt(entry)

    async def _observe_binding(self, action: str) -> None:
        entry = self.inputs.entries[action]
        if (
            entry["thread"] != self.provider.thread_id
            or not self.provider.connected
            or entry.get("accepted_item")
            or entry["state"] not in ("claimed", "unknown", "accepted", "steered")
            or not (entry.get("start_dispatched") or entry.get("steer_root"))
        ):
            return
        read = self.binding_reads.get(action)
        if read is None:
            read = asyncio.create_task(self._read_binding(action, entry))
            self.binding_reads[action] = read
            read.add_done_callback(lambda _: self.binding_reads.pop(action, None))
        # Bound the status response, not the lifetime of a native history read.
        done, _ = await asyncio.wait((read,), timeout=0.8)
        if done:
            read.result()

    async def _read_binding(self, action: str, entry: dict[str, Any]) -> None:
        try:
            staged = entry.get("attachment_input")
            if staged:
                expected = await self._load_attachments(staged)
            elif isinstance(text := entry.get("payload"), str):
                expected = ComposedInput(text, ())
            else:
                expected = None
            if expected is not None and composed_digest(expected) != entry["payload_sha256"]:
                return
            if entry.get("queued") and entry.get("payload_sha256") and not entry.get("native_id"):
                # Check live custody before scanning the retained conversation.
                try:
                    pending = await self.provider.queued_item(
                        action, entry["payload_sha256"], expected
                    )
                except CodexAppServerResponseError:
                    pending = None
                if (
                    pending
                    and entry["state"] in ("claimed", "unknown")
                    and not entry.get("accepted_item")
                ):
                    entry["native_id"] = pending
                    self.inputs.save()
                    return
            hint = entry.get("actual_root") or entry.get("steer_root") or ""
            position = await self.provider.delivery_position(action, expected, hint)
            if not position or not all(position):
                return
            root, item = position
            if entry.get("actual_root") and entry["actual_root"] != root:
                return
            if entry.get("queued"):
                state = "accepted"
            elif entry.get("steer_root") == root:
                state = "steered"
            else:
                state = await self.provider.delivery_status(action, root)
        except (
            AgentRuntimeError,
            AgentRuntimeDefect,
            CodexAppServerResponseError,
            OSError,
            TimeoutError,
            ValueError,
        ):
            return
        if (
            state in ("accepted", "steered")
            and entry["state"] in ("claimed", "unknown", "accepted", "steered")
            and not entry.get("accepted_item")
        ):
            moved = entry.get("steer_root") and entry["steer_root"] != root
            self._record(action, state, root=root, item=item, reason="next_turn" if moved else "")
            self._wake_queue()

    def _task_reference_provider(self) -> CodexWorker | None:
        from ._worker_codex import CodexWorker

        provider = self.provider
        if (
            isinstance(provider, CodexWorker)
            and provider.connected
            and self.input_account
            and self.input_account == provider.feedback_account
            and provider.task_references_enabled
            and not self.closed.is_set()
            and not self.retiring
        ):
            return provider
        return None

    def _admitted_task_references(self, action: str) -> tuple[str, ...]:
        entry = self.inputs.entries.get(action, {})
        if (
            self._task_reference_provider()
            and entry.get("thread") == self.provider.thread_id
            and entry.get("input_account") == self.input_account
            and (entry.get("start_dispatched") or entry.get("steer_root"))
            and entry.get("state") in ("claimed", "unknown", "accepted", "steered")
        ):
            return tuple(entry.get("task_references", ()))
        return ()

    async def _review_input(self, request: dict[str, Any]) -> dict[str, Any]:
        action, mode = request["action_id"], request["mode"]
        scope = request.get("scope", "")
        composed = None
        brief = request.get("brief", "")
        references = request.get("task_references", [])
        attachments = request.get("attachments", [])
        operation = (
            "queue" if mode == "queue" else "steer" if request.get("observed_root") else "send"
        )
        attachment_types = self._attachment_types().get(operation, ()) if attachments else ()
        media_unavailable = any(part["mediaType"] not in attachment_types for part in attachments)
        rich_question = (
            mode == "direct"
            and self.provider.blocking_question
            and (bool(references) or media_unavailable)
        )
        references_valid = True
        if references and not rich_question and action not in self.inputs.entries:
            if reference_provider := self._task_reference_provider():
                try:
                    brief = await reference_provider.prepare_task_references(brief, references)
                except UnsupportedCapability:
                    references_valid = False
            else:
                references_valid = False
        attachment_error = ""
        if attachments and not rich_question and action not in self.inputs.entries:
            if media_unavailable:
                attachment_error = "attachment_type_unavailable"
            else:
                try:
                    composed = await self._load_attachments({**request, "brief": brief})
                    self.provider.validate_input(composed, operation)
                except InvalidAgentRequest:
                    attachment_error = "attachment_input_limit"
                except (OSError, ValueError):
                    attachment_error = "sealed_attachments_invalid"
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
            or self.steering
            or self.provider.busy()
            or self.editor.data.get("occupied")
            or any(
                key != action
                and prior["state"] in ("accepted", "steered", "unknown", "queued", "claimed")
                for key, prior in self.inputs.entries.items()
            )
        ):
            self._record(action, "refused", reason="child_first_input_only")
        elif unavailable := self._review_controls()["unavailable_modes"].get(mode):
            self._record(action, "refused", reason=unavailable)
        elif mode == "direct" and request.get("observed_root", "") != active_root:
            self._record(action, "refused", reason="turn_changed")
        elif rich_question:
            self._record(action, "refused", reason="question_text_only")
        elif not references_valid or references and not self._task_reference_provider():
            self._record(action, "refused", reason="task_reference_unavailable")
        elif attachment_error:
            self._record(action, "refused", reason=attachment_error)
        else:
            if references:
                entry["task_references"] = references
            if composed is not None:
                text = composed
                self.inputs.bind_attachments(action, {**request, "brief": brief}, composed)
            elif "sealed_input" in request:
                from ._context_transfer import load_context

                try:
                    text = load_context(self.results, request, self.socket_name)
                except (OSError, ValueError):
                    self._record(action, "refused", reason="sealed_input_invalid")
                    return self.inputs.receipt(entry)
            else:
                text = brief
            if mode == "queue":
                self.inputs.admit_queue(action, text)
                self._wake_queue()
                return self.inputs.receipt(entry)
            event = self.review_changed[action] = asyncio.Event()
            starting = not active_root and self.turn is None
            if starting:
                self.turn = asyncio.create_task(self._turn(text, action))
            else:
                self.steering = asyncio.create_task(self._review_steer(text, action, active_root))
            try:
                async with asyncio.timeout(2 if scope == "child" else 25):
                    if starting:
                        while not event.is_set():
                            try:
                                async with asyncio.timeout(0.25):
                                    await event.wait()
                            except TimeoutError:
                                await self._observe_binding(action)
                    else:
                        await event.wait()
            except TimeoutError:
                pass
            finally:
                self.review_changed.pop(action)
        return self.inputs.receipt(entry)

    async def _turn(self, text: Input, action: str, *, queued: bool = False) -> None:
        prior = bool(self.inputs.data.get("occupied"))
        provider_admitted = False
        outcome_binding = None
        try:
            grants = self.qualified_operations
            if (
                self.retiring is not None
                or ("queue" if queued else "send") not in grants
                or not queued
                and self.provider.busy()
                and "steer" not in grants
            ):
                self._record(action, "refused", reason="control_unavailable")
                return
            self.terminal.show("working…")
            self.inputs.data["occupied"] = True
            entry = self.inputs.entries[action]
            if self.provider.connected:
                entry["start_dispatched"] = True
            if queued:
                entry["state"] = "claimed"
            self.inputs.save()
            try:

                def admitted(root: str, item: str = "", *, steered: bool = False) -> None:
                    nonlocal provider_admitted, outcome_binding
                    provider_admitted = True
                    if root and item:
                        outcome_binding = (root, item)
                        entry = self.inputs.entries[action]
                        if entry["state"] == "claimed" or (
                            entry["state"] == "accepted" and item and not entry.get("accepted_item")
                        ):
                            self._record(
                                action, "steered" if steered else "accepted", root=root, item=item
                            )

                if not self.provider.connected:
                    outcome = Outcome("failed", "unavailable")
                elif queued:
                    outcome = await self.provider.enqueue(text, action, admitted)
                else:
                    outcome = await self.provider.run(text, admitted, action)
            except UnsupportedCapability as error:
                outcome = Outcome("failed", error.reason)
            except (AgentRuntimeError, AgentRuntimeDefect, CodexAppServerResponseError, OSError):
                outcome = Outcome("unknown", "outcome_unconfirmed")
                if not self.provider.connected:
                    self.closed.set()
            definitive_refusal = outcome.reason in (
                "question_text_only",
                "busy",
                "provider_refused",
                "control_unavailable",
                "unavailable",
                "capacity_refused",
            )
            if (
                definitive_refusal
                and not prior
                and not provider_admitted
                and self.inputs.entries[action]["state"] == "claimed"
            ):
                self.inputs.data["occupied"] = False
                self.inputs.save()
            if self.inputs.entries[action]["state"] == "claimed":
                if definitive_refusal:
                    self._record(action, "refused", reason=outcome.reason)
                else:
                    self._record(action, "unknown")
            entry = self.inputs.entries[action]
            if outcome_binding == (entry.get("actual_root"), entry.get("accepted_item")) and entry[
                "state"
            ] in ("accepted", "steered"):
                self._finish_result(action, entry["actual_root"], outcome)
            if outcome.reason == "capacity_refused":
                self.terminal.show("model refused the input · shorten the included chat")
            elif outcome.state != "answered":
                self.terminal.show(
                    f"{outcome.state} · {outcome.reason}" if outcome.reason else outcome.state
                )
        except Exception:
            if self.inputs.entries[action]["state"] == "claimed":
                self._record(action, "unknown", reason="outcome_unconfirmed")
            self.terminal.show("turn outcome unconfirmed · inspect the conversation")
            if not self.provider.connected:
                self.closed.set()
        finally:
            if not queued:
                self.turn = None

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
        from ._worker_feedback import feedback_offers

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
                    # Freeze before reading the transcript. A later completion changes
                    # this native revision and cannot be cleared by this display.
                    read_revision = (
                        await self.provider.unread_revision()
                        if self.provider.connected and "thread.read" in self.qualified_operations
                        else ""
                    )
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
                    page.update(feedback_offers(self, account, thread, page["epoch"]))
                    page["model"] = self.provider.model
                    # A first visit to a retained root lacks a prior local window.
                    # The current native transcript can still be read and drawn.
                    if read_revision and gaps <= {"native_window_unavailable"}:
                        page["read_revision"] = read_revision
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
        except (AgentRuntimeError, AgentRuntimeDefect, CodexAppServerResponseError, OSError):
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
        inspect_work = getattr(self.provider, "work_inspection", None)
        dashboard = kind in ("workflow", "phase") and inspect_work is not None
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
            if dashboard and inspect_work is not None:
                epoch = self.editor.epoch
                try:
                    inspection = await inspect_work(work_id)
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

    async def _read_input_history(self, path: Path, query: str, scope: str) -> dict[str, Any]:
        provider = self.provider.attachment_provider
        workspace = getattr(self.provider, "review_workspace", None)
        if scope and provider != "Claude":
            return {"state": "unavailable"}
        target = None
        if scope == "session":
            target = "sessionId", self.provider.thread_id
        elif scope == "project":
            if not isinstance(workspace, str) or not workspace:
                return {"state": "unavailable"}
            target = "project", workspace
        recent: list[TimedInput] = []
        partial = False
        try:
            async with asyncio.timeout(1.75):
                threads, partial = await asyncio.to_thread(
                    read_admissions,
                    self.results,
                    self.input_account,
                    self.provider.thread_id if scope == "session" else None,
                )
                if threads:
                    recent, limited = await self.provider.prior_inputs(
                        path.parent,
                        self.input_account,
                        threads,
                        workspace if scope == "project" else None,
                    )
                    partial |= limited
        except (
            AgentRuntimeError,
            AgentRuntimeDefect,
            CodexAppServerResponseError,
            OSError,
            TimeoutError,
            ValueError,
        ):
            partial = True
        try:
            matches = await asyncio.to_thread(
                read_history, path, provider, query, target, recent, partial
            )
        except OSError:
            return {"state": "unavailable"}
        if (
            not self.provider.connected
            or self.retiring
            or self.closed.is_set()
            or scope == "project"
            and workspace != getattr(self.provider, "review_workspace", None)
        ):
            return {"state": "changed"}
        return {
            "state": "ready",
            "thread": self.provider.thread_id,
            "epoch": self.editor.epoch,
            **matches,
        }

    def _review_focus(self, request: dict[str, Any]) -> dict[str, str]:
        from ._worker_codex import CodexWorker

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
        if self.retiring or self.closed.is_set() or not isinstance(self.provider, CodexWorker):
            return {"state": "unavailable"}
        return {"state": self.provider.recap_focus(viewer, sequence, focus)}

    async def _answer_interaction(self, request: dict[str, Any]) -> dict[str, Any]:
        prompt = next(
            (
                item
                for item in self.terminal.pending_interactions
                if item["id"] == request["interaction_id"]
            ),
            None,
        )
        return self.inputs.answer(
            request,
            prompt,
            lambda: self.terminal.answer(
                request["interaction_id"], request["answer"], request.get("note", "")
            ),
        )

    async def request(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        end_writer = False
        try:
            async with asyncio.timeout(5):
                request = json.loads(await reader.readline())
            if not isinstance(request, dict):
                return
            response: dict[str, Any]
            match request:
                case {"op": "session-retire-status"} if request.keys() == {"op"}:
                    reason = "draining" if self.retiring else self._retirement_blocker()
                    response = {
                        "state": "blocked" if reason else "ready",
                        "thread": self.provider.thread_id,
                        "epoch": self.editor.epoch,
                        **({"reason": reason} if reason else {}),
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
                    response = await self._retire(ident, thread, epoch)
                    if response["state"] == "retired":
                        self.closed.set()
                case {"op": "session-protocol"} if request.keys() == {"op"}:
                    response = {
                        "session_protocol": _SESSION_PROTOCOL,
                        "execution_backend": _EXECUTION_BACKEND,
                    }
                    if self._task_reference_provider():
                        response["review_task_references"] = task_references.CAPABILITY
                    workspace = getattr(self.provider, "review_workspace", None)
                    if (
                        isinstance(workspace, str)
                        and 0 < len(workspace.encode()) <= 4096
                        and os.path.isabs(workspace)
                        and self.provider.connected
                        and not self.closed.is_set()
                        and not self.retiring
                    ):
                        response.update(
                            workspace=workspace,
                            thread=self.provider.thread_id,
                            epoch=self.editor.epoch,
                        )
                    if (
                        self.input_history is not None
                        and self.provider.connected
                        and not self.closed.is_set()
                        and not self.retiring
                    ):
                        response.update(
                            review_input_history=_INPUT_HISTORY_PROTOCOL,
                            thread=self.provider.thread_id,
                            epoch=self.editor.epoch,
                        )
                    if types := self._attachment_types():
                        response.update(
                            review_attachments=_ATTACHMENTS_PROTOCOL,
                            attachment_types=types,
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
                    response = {"state": "changed"}
                    if (
                        self.input_history is not None
                        and thread == self.provider.thread_id
                        and epoch == self.editor.epoch
                        and self.provider.connected
                        and not self.retiring
                    ):
                        response = await self._read_input_history(
                            self.input_history, query, request.get("scope", "")
                        )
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
                    and (lookup := getattr(self, "_thread_references", None)) is not None
                ):
                    response = await lookup(request)
                case {"op": "review-controls"} if request.keys() == {"op"}:
                    if self._unbound_queue():
                        self._wake_queue()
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
                                "effort": settings.get("effort"),
                                "workspace": getattr(self.provider, "review_workspace", None),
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
                    end_writer = operation in ("thread.archive", "thread.delete") and getattr(
                        getattr(self.provider, "_native_controls", None),
                        "removal_dispatched",
                        False,
                    )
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
                        "task_references",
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
                    and (
                        "task_references" not in request
                        or "sealed_input" not in request
                        and task_references.valid_ids(request["task_references"], request["thread"])
                    )
                    and isinstance(request.get("want_result", False), bool)
                    and (
                        "thread_references" not in request
                        or getattr(self, "_thread_references", None) is not None
                        and "sealed_input" not in request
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
                    "include_logs": bool(include_logs),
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
                        from ._worker_feedback import stream_feedback

                        feedback = await stream_feedback(
                            self, writer, account, thread, epoch, report, include_logs
                        )
                        if feedback is None:
                            return
                        response = feedback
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
                            CodexAppServerResponseError,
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
            if end_writer:
                # The action receipt is durable and its reply has been flushed.
                self.closed.set()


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
    from ._worker_qualification import ACCOUNT_OPERATIONS, qualification_checker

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
            grants = qualification_checker(options.executable, options.provider, options)(None)
            if operation not in grants:
                raise SystemExit(1)
            return
        # Session admission belongs to T3. The router still checks the selected
        # executable, local directories and Claude workspace consent here.
        if options.worktree:
            grants = qualification_checker(options.executable, options.provider, options)(None)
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
