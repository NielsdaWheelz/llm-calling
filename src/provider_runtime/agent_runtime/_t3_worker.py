"""Adapt one Skid pane and its retained receipts to one T3-owned thread."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import aiohttp

from . import _t3_conversations as conversations
from ._claude_trust import workspace_trusted
from ._review_items import visible_text
from ._t3_actions import T3Actions
from ._t3_automation import T3Automation
from ._t3_launch import bound_thread, destination
from ._t3_projection import ThreadProjection
from ._t3_rpc import T3RPC, T3Unavailable
from ._worker_review import replace_file
from .errors import LaunchRefused, SessionMismatch
from .worker import _SESSION_PROTOCOL, Outcome, Worker, _valid_uuid

_ACTIVE = {"preparing", "starting", "running", "waiting"}
_APPROVALS = ("accept", "decline", "cancel")


def message_id(action: str, entry: dict[str, Any]) -> str:
    return f"skid:{action}:{entry['request_digest']}"


class T3Thread:
    def __init__(self, rpc: T3RPC, thread: str, member: dict[str, Any], provider: str) -> None:
        self.rpc = rpc
        self.environment_id = member["environment"]
        self.thread_id = thread
        self.member = member
        self.projection_lock = asyncio.Lock()
        self.attachment_provider = provider.title()
        self.attachment_types: tuple[str, ...] = ()
        self.connected = False
        self.permits = lambda operation: False
        self.view = ThreadProjection(thread, provider.lower())
        self.automation: T3Automation | None = None

    @property
    def projection(self) -> dict[str, Any]:
        return self.view.records

    @property
    def review_workspace(self) -> str:
        return self.member.get("worktreePath", self.member["workspace"])

    @property
    def selection(self) -> dict[str, Any]:
        return self.projection.get("thread", self.member)["modelSelection"]

    @property
    def model(self) -> str:
        return self.selection["model"]

    @property
    def root_id(self) -> str | None:
        return next(
            (run["id"] for run in self.projection.get("runs", []) if run["status"] in _ACTIVE),
            None,
        )

    def busy(self) -> bool:
        return self.root_id is not None

    def can_steer(self, run: dict[str, Any]) -> bool:
        if run.get("status") != "running":
            return False
        thread = next(
            (
                row
                for row in self.projection["providerThreads"]
                if row["id"] == run["providerThreadId"]
            ),
            {},
        )
        turns = next(
            (
                session["capabilities"]["turns"]
                for session in self.projection["providerSessions"]
                if session["id"] == thread.get("providerSessionId")
            ),
            {},
        )
        can_steer = turns.get("supportsActiveSteering") or (
            turns.get("supportsInterrupt") and turns.get("supportsSteeringByInterruptRestart")
        )
        return bool(can_steer) and any(
            turn["runAttemptId"] == run["activeAttemptId"] and turn["status"] == "running"
            for turn in self.projection["providerTurns"]
        )

    def qualification_settings(self) -> dict[str, object]:
        return {}

    async def capture_settings(self) -> dict[str, Any]:
        options = {row["id"]: row["value"] for row in self.selection.get("options", [])}
        return {
            "model": self.model,
            "effort": options.get("reasoningEffort", options.get("effort")),
        }

    async def models(self) -> list[str]:
        return [self.model]

    def validate(self, data: dict[str, Any]) -> None:
        if not bound_thread(data["thread"], self.thread_id, self.member):
            raise T3Unavailable

    async def read_projection(self) -> dict[str, Any]:
        async with self.projection_lock:
            data = await self.rpc.call(
                "orchestration.getThreadProjection", {"threadId": self.thread_id}
            )
            self.validate(data)
            return data

    async def updates(self) -> AsyncGenerator[dict[str, Any], None]:
        async with aclosing(self.rpc.subscribe_thread(self.thread_id)) as stream:
            async for frame in stream:
                if frame["kind"] == "snapshot":
                    self.validate(frame["projection"])
                yield frame

    async def begin(self, updates: AsyncGenerator[dict[str, Any], None]) -> None:
        async with asyncio.timeout(5):
            snapshot = await anext(updates)
        if snapshot["kind"] != "snapshot":
            raise T3Unavailable
        projection = snapshot["projection"]
        if self.view.records or snapshot.get("hasMoreHistory") or snapshot.get("historyCursor"):
            projection = await self.read_projection()
        self.view.replace(projection, snapshot["snapshotSequence"])
        self.view.blocks()
        self.connected = True

    def work(self) -> list[dict[str, Any]]:
        return self.automation.work() if self.automation is not None else []

    async def work_inspection(self, ident: str) -> dict[str, Any]:
        if self.automation is None:
            raise SessionMismatch("T3 automation unavailable")
        return await self.automation.inspect(ident)

    def live_blocks(self) -> list[dict[str, Any]]:
        # The upstream page already contains live and archived rows in one order.
        return []

    async def page(
        self, cursor: str, direction: str = "asc", *, work_id: str = ""
    ) -> dict[str, Any]:
        if work_id and self.automation and work_id in self.automation.local_children():
            return await self.automation.child_page(work_id, cursor, direction)
        try:
            return self.view.page(cursor, direction, work_id=work_id)
        except ValueError as error:
            raise SessionMismatch("T3 transcript position changed") from error

    async def detail(self, address: dict[str, str]) -> dict[str, Any]:
        async def read_item(thread: str, item: str, revision: str) -> dict[str, Any]:
            return await self.rpc.call(
                "orchestration.getTurnItem",
                {"threadId": thread, "itemId": item, "revision": revision},
            )

        return await self.view.detail(address, read_item)

    def approvals(self) -> dict[str, dict[str, Any]]:
        items = {
            (item["requestId"], item["nodeId"]): item
            for item in self.projection["turnItems"]
            if item["type"] == "approval_request"
        }
        prompts = {}
        for request in self.view.pending():
            item = items.get((request["id"], request["nodeId"]))
            if item is None or item["threadId"] != self.thread_id:
                continue
            ident = str(uuid5(NAMESPACE_URL, f"skid:t3:{self.thread_id}:{request['id']}"))
            options = item.get("options")
            choices = (
                [option["decision"] for option in options if option["decision"] in _APPROVALS]
                if options is not None
                else ["accept", "decline"]
            )
            if choices:
                prompts[ident] = {
                    "id": ident,
                    "kind": "approval",
                    "request_id": request["id"],
                    "work_id": request["runId"],
                    "choices": choices,
                    "message": visible_text(
                        item.get("prompt") or item.get("reason") or "Tool approval"
                    ),
                    "instructions": "Choose " + " or ".join(choices),
                    "allows_text": False,
                }
        return prompts

    def message_run(self, item: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        message = next(
            (
                m
                for m in self.projection["messages"]
                if m["threadId"] == self.thread_id and m["id"] == item and m["role"] == "user"
            ),
            None,
        )
        if message is None:
            return None
        run = next(
            (
                run
                for run in self.projection["runs"]
                if run["id"] == message["runId"]
                and run["threadId"] == self.thread_id
                and run["providerInstanceId"] == self.selection["instanceId"]
            ),
            None,
        )
        return (message, run) if run is not None else None

    async def result_for_turn(self, root: str) -> Outcome:
        run = next((r for r in self.projection["runs"] if r["id"] == root), None)
        if run is None:
            return Outcome("unknown")
        if run["status"] in ("interrupted", "cancelled"):
            return Outcome("interrupted", "t3_run_interrupted")
        if run["status"] == "failed":
            return Outcome("failed", "t3_run_failed")
        if run["status"] != "completed":
            return Outcome("unknown")
        attempt = max(
            (row for row in self.projection["attempts"] if row["runId"] == root),
            key=lambda row: row["attemptOrdinal"],
            default=None,
        )
        if attempt is None or attempt["status"] != "completed":
            return Outcome("unknown")
        turns = {
            row["id"]
            for row in self.projection["providerTurns"]
            if row["runAttemptId"] == attempt["id"]
        }
        if not turns:
            return Outcome("unknown")
        answer = next(
            (
                item["text"]
                for item in reversed(self.projection["turnItems"])
                if item["threadId"] == self.thread_id
                and item["runId"] == root
                and item["type"] == "assistant_message"
                and item["providerTurnId"] in turns
                and not item["streaming"]
                and item.get("delivery") != "async"
                and item.get("phase") not in {"commentary", "partial_answer"}
                and item["text"].strip()
            ),
            "",
        )
        return Outcome("answered", answer=answer)


class T3Worker(Worker):
    provider: T3Thread  # type: ignore[assignment]  # The native execution hooks are unreachable.

    def __init__(
        self,
        results: Path,
        thread: T3Thread,
        account: str,
        confirm_destination: Callable[[], Awaitable[bool]],
        updates: AsyncGenerator[dict[str, Any], None],
    ) -> None:
        super().__init__(
            results,
            requested_model=thread.model,
            qualified_operations=frozenset({"request.answer", "work.stop"}),
        )
        self.input_account = account
        self.confirm_destination = confirm_destination
        self.updates = updates
        self.mutation_lock = asyncio.Lock()
        self.approval_tasks: dict[str, asyncio.Task] = {}
        self.controls = T3Actions(self)
        thread.automation = self.controls.automation

    async def refresh(self) -> bool:
        if not self.provider.connected:
            return False
        try:
            data = await self.provider.read_projection()
            self.provider.view.replace(data, self.provider.view.sequence)
            await self.controls.refresh_catalogue(self.provider)
            return True
        except (T3Unavailable, KeyError, TypeError, ValueError):
            return False

    async def _run_terminal(self) -> None:
        watcher = asyncio.create_task(self.watch())
        catalogue = asyncio.create_task(self.watch_catalogue())
        try:
            await super()._run_terminal()
        finally:
            watcher.cancel()
            catalogue.cancel()
            await asyncio.gather(watcher, catalogue, return_exceptions=True)
            for task in self.approval_tasks.values():
                task.cancel()
            await asyncio.gather(*self.approval_tasks.values(), return_exceptions=True)

    async def watch_catalogue(self) -> None:
        # Schedules and workflows change independently of the current thread stream.
        while not self.closed.is_set():
            await asyncio.sleep(2)
            if self.provider.connected:
                await self.controls.refresh_catalogue(self.provider)

    async def watch(self) -> None:
        shown = {
            row["id"]
            for row in self.provider.view.blocks()
            if row["sealed"] and row["source"]["itemKind"] == "assistant_message"
        }

        def changed() -> None:
            self.provider.connected = True
            for action, entry in list(self.inputs.entries.items()):
                if "input_mode" in entry:
                    self.reconcile(action, entry)
                    self._track_result(action)
                elif entry.get("state") == "recorded":
                    self.reconcile_answer(action, entry)
                elif "t3_control" in entry:
                    self.controls.reconcile(action, entry)
            for row in self.provider.view.blocks():
                if (
                    row["sealed"]
                    and row["source"]["itemKind"] == "assistant_message"
                    and row["id"] not in shown
                ):
                    shown.add(row["id"])
                    self.terminal.show(row["visibleText"])
            self.update_approvals()

        updates = self.updates
        while not self.closed.is_set():
            try:
                async with aclosing(updates):
                    if not self.provider.connected:
                        await self.provider.begin(updates)
                    changed()
                    await self.provider.view.follow(updates, self.provider.read_projection, changed)
            except* (
                T3Unavailable,
                StopAsyncIteration,
                TimeoutError,
                KeyError,
                TypeError,
                ValueError,
            ):
                pass
            finally:
                self.provider.connected = False
                self.update_approvals()
                self.terminal.changed()
            await asyncio.sleep(2)
            updates = self.provider.updates()

    def update_approvals(self) -> None:
        prompts = self.pending()
        for ident, task in list(self.approval_tasks.items()):
            if task.done() or ident not in prompts:
                task.cancel()
                del self.approval_tasks[ident]
        for ident, prompt in prompts.items():
            if ident not in self.approval_tasks:
                self.approval_tasks[ident] = asyncio.create_task(
                    self.terminal.ask(
                        "approval",
                        prompt["message"],
                        prompt["instructions"],
                        prompt["choices"].__contains__,
                        operation="request.answer",
                        request_id=prompt["request_id"],
                        work_id=prompt["work_id"],
                        choices=prompt["choices"],
                        prompt_id=ident,
                        source_available=lambda ident=ident: bool(
                            (current := self.pending().get(ident))
                            and not current.get("answer_unavailable_reason")
                        ),
                    )
                )

    def pending(self) -> dict[str, dict[str, Any]]:
        if not self.provider.connected:
            return {}
        claimed = {
            e.get("interaction_id")
            for e in self.inputs.entries.values()
            if e["state"] in ("claimed", "recorded", "submitted", "unknown")
        }
        prompts = self.provider.approvals()
        for ident, prompt in prompts.items():
            if ident in claimed:
                prompt["answer_unavailable_reason"] = "previous response unconfirmed"
        return prompts

    def _review_controls(self) -> dict[str, Any]:
        pending = list(self.pending().values())
        root = self.provider.root_id or ""
        online = self.provider.connected
        active = next((r for r in self.provider.projection["runs"] if r["id"] == root), {})
        can_direct = online and (not root or self.provider.can_steer(active) and not pending)
        modes = (["direct"] if can_direct else []) + (["queue"] if online else [])
        work = [row for row in self.provider.view.work() if row["state"] in _ACTIVE | {"queued"}]
        return {
            "state": "needs-input"
            if pending
            else "working"
            if root and online
            else "idle"
            if online
            else "offline",
            "thread": self.provider.thread_id,
            "environment_id": self.provider.environment_id if online else "",
            "workspace": self.provider.review_workspace,
            "model": self.provider.model,
            "draft": self.terminal.draft,
            "session_protocol": _SESSION_PROTOCOL,
            "current_root": root,
            "available_modes": modes,
            "unavailable_modes": {
                mode: ("session_unavailable" if not online else "dialog" if pending else "busy")
                for mode in ("direct", "queue")
                if mode not in modes
            },
            "work": work + self.provider.work(),
            "available_actions": self.controls.offers(),
            "editor_revision": self.terminal.revision,
            "epoch": self.editor.epoch,
            "editor": self.editor.snapshot(),
            "pending_interaction": pending[0] if pending else None,
            "pending_interactions": pending,
            **({"interaction": "approval"} if pending else {}),
        }

    def _attachment_types(self) -> dict[str, list[str]]:
        return {}

    async def _view_page(self, request: dict[str, Any], account: str) -> dict[str, Any]:
        if "detail" not in request:
            return await super()._view_page(request, account)
        address = request["detail"]
        if (
            request.keys() != {"op", "account", "thread", "epoch", "detail"}
            or not isinstance(address, dict)
            or address.keys() != {"sourceThreadId", "sourceItemId", "revision"}
            or any(not isinstance(value, str) or not value for value in address.values())
        ):
            return {"state": "invalid"}
        if request["thread"] != self.provider.thread_id or request["epoch"] != self.editor.epoch:
            return {"state": "changed"}
        if not self.provider.connected:
            return {"state": "offline"}
        try:
            row = await self.provider.detail(address)
        except T3Unavailable:
            return {"state": "offline"}
        except (KeyError, ValueError):
            return {"state": "position_unavailable"}
        if not self.provider.connected:
            return {"state": "offline"}
        row["source"]["account"] = account
        return {
            "state": "page",
            "thread": self.provider.thread_id,
            "epoch": self.editor.epoch,
            "blocks": [row],
        }

    async def _thread_references(self, request: dict[str, Any]) -> dict[str, Any]:
        if request["thread"] != self.provider.thread_id or request["epoch"] != self.editor.epoch:
            return {"state": "changed"}
        try:
            rpc = self.provider.rpc
            env = self.provider.environment_id
            linked = await conversations.linked(rpc, env)
            if candidates := request.get("candidates"):
                # The computer roster locates the host. Its machine credential
                # never grants visibility to users whose native link was revoked.
                possible = [
                    (c["environmentId"], c["threadId"])
                    for c in candidates
                    if c["environmentId"] in linked
                ]
                found = await asyncio.gather(
                    *(conversations.linked_thread(rpc, peer, ident) for peer, ident in possible),
                    return_exceptions=True,
                )
                unavailable = {
                    c["environmentId"] for c in candidates if c["environmentId"] not in linked
                }
                unavailable.update(
                    peer
                    for (peer, _), result in zip(possible, found, strict=True)
                    if isinstance(result, BaseException)
                )
                accepted = [result for result in found if isinstance(result, dict)]
                return {
                    "state": "ready",
                    "environment_id": env,
                    "epoch": self.editor.epoch,
                    "thread": self.provider.thread_id,
                    "threads": accepted,
                    "unavailable_environments": sorted(unavailable),
                }
            rows = await conversations.catalog(rpc, env, self.provider.thread_id)
        except (T3Unavailable, KeyError, TypeError, ValueError):
            return {"state": "unavailable"}
        return {
            "state": "ready",
            "environment_id": self.provider.environment_id,
            "thread": self.provider.thread_id,
            "epoch": self.editor.epoch,
            "threads": conversations.search(rows, request["query"]),
            "linked_environments": linked,
        }

    async def _review_action(self, request: dict[str, Any]) -> dict[str, Any]:
        return await self.controls.apply(request)

    async def _review_input(self, request: dict[str, Any]) -> dict[str, Any]:
        action, mode = request["action_id"], request["mode"]
        async with self.mutation_lock:
            entry, fresh = self.inputs.reserve(request)
            if not fresh:
                return self.inputs.receipt(entry)
            expected = request.get("observed_root", "") if mode == "direct" else ""
            if (
                request["thread"] != self.provider.thread_id
                or request["epoch"] != self.editor.epoch
                or self.closed.is_set()
            ):
                self._record(action, "refused", reason="target_changed")
            elif request.keys() & {"attachments", "sealed_input", "task_references"}:
                self._record(action, "refused", reason="input_unavailable")
            elif not await self.confirm_destination():
                self._record(action, "refused", reason="t3_destination_changed")
            elif not self.provider.connected:
                self._record(action, "refused", reason="session_unavailable")
            elif mode == "direct" and expected != (self.provider.root_id or ""):
                self._record(action, "refused", reason="turn_changed")
            elif mode not in self._review_controls()["available_modes"]:
                self._record(action, "refused", reason="control_unavailable")
            else:
                context = None
                if selected := request.get("thread_references"):
                    try:
                        available = await conversations.selected_rows(
                            self.provider.rpc,
                            self.provider.environment_id,
                            self.provider.thread_id,
                            selected,
                        )
                        context = conversations.message_context(
                            request["brief"], selected, available
                        )
                    except (T3Unavailable, KeyError, TypeError, ValueError):
                        pass
                    if context is None:
                        self._record(action, "refused", reason="thread_reference_unavailable")
                        return self.inputs.receipt(entry)
                if mode == "queue":
                    dispatch = {"type": "queue_after_active"}
                elif expected:
                    # deliveryIntent would retarget the steer to the latest active run.
                    dispatch = {"type": "steer_active", "targetRunId": expected}
                else:
                    dispatch = {"type": "start_immediately"}
                entry.update(start_dispatched=True, steer_root=expected)
                item = message_id(action, entry)
                self.inputs.save()
                acknowledged = False
                try:
                    await self.provider.rpc.dispatch(
                        {
                            "type": "message.dispatch",
                            "commandId": "skid:input:" + action,
                            "threadId": self.provider.thread_id,
                            "messageId": item,
                            "createdBy": "user",
                            "creationSource": "web",
                            "modelSelection": self.provider.selection,
                            "text": request["brief"],
                            **({"context": context} if context is not None else {}),
                            "attachments": [],
                            "dispatchMode": dispatch,
                            **({"explicitQueue": True} if mode == "queue" else {}),
                        }
                    )
                except T3Unavailable:
                    pass
                else:
                    acknowledged = True
                if self.provider.connected:
                    self.reconcile(action, entry)
                    self._track_result(action)
                if entry["state"] == "claimed" and not acknowledged:
                    self._record(action, "unknown", reason="t3_admission_unconfirmed")
            return self.inputs.receipt(entry)

    async def _observe_binding(self, action: str) -> None:
        entry = self.inputs.entries[action]
        if self.provider.connected:
            if "t3_control" in entry:
                self.controls.reconcile(action, entry)
            elif "input_mode" in entry:
                self.reconcile(action, entry)

    def reconcile(self, action: str, entry: dict[str, Any]) -> None:
        if entry["state"] not in ("claimed", "unknown", "queued") or not entry.get(
            "start_dispatched"
        ):
            return
        item = message_id(action, entry)
        bound = self.provider.message_run(item)
        if bound is None:
            return
        message, run = bound
        root, status = run["id"], run["status"]
        queue = entry["input_mode"] == "queue"
        expected = "" if queue else entry.get("steer_root", "")
        same_root = bool(expected and expected == root)
        owns_run = run["userMessageId"] == item
        if status == "queued":
            if queue and owns_run and entry["state"] != "queued":
                self._record(action, "queued")
            return
        if expected and not same_root and not owns_run:
            return
        if status in ("failed", "interrupted", "cancelled", "rolled_back") and not run.get(
            "startedAt"
        ):
            self._record(
                action, "failed" if status == "failed" else "interrupted", reason="t3_run_ended"
            )
            return
        receiving_attempts = {
            attempt["id"]: attempt["reason"]
            for attempt in self.provider.projection["attempts"]
            if attempt["runId"] == root and attempt["rootNodeId"] == message["nodeId"]
        }
        receiving_turns = {
            turn["id"]: turn
            for turn in self.provider.projection["providerTurns"]
            if turn["runAttemptId"] in receiving_attempts
            and turn.get("startedAt")
            and not turn.get("promptDropped")
        }
        if not receiving_turns:
            return
        user_item = next(
            (
                row
                for row in self.provider.projection["turnItems"]
                if row["type"] == "user_message"
                and row["messageId"] == item
                and row["threadId"] == self.provider.thread_id
                and row["runId"] == root
                and row["nodeId"] == message["nodeId"]
            ),
            {},
        )
        reason = ""
        if same_root and not owns_run and (turn_id := user_item.get("providerTurnId")):
            turn = receiving_turns.get(turn_id)
            if (
                turn is None
                or turn["providerThreadId"] != user_item["providerThreadId"]
                or user_item.get("inputIntent") != "steer"
            ):
                return
            claude = any(
                thread["id"] == turn["providerThreadId"] and thread["driver"] == "claudeAgent"
                for thread in self.provider.projection["providerThreads"]
            )
            # T3 inserts the steer item as completed. Claude then marks it pending
            # until its adapter reports completion for this message.
            if user_item["status"] != "completed" or (
                claude and user_item["startedAt"] == user_item["completedAt"]
            ):
                if entry["state"] == "claimed" and (
                    status not in _ACTIVE or user_item["status"] == "cancelled"
                ):
                    self._record(action, "unknown", reason="t3_admission_unconfirmed")
                return
            reason = "t3_app_delivery"
        elif same_root:
            if not (
                (owns_run or user_item.get("inputIntent") == "steer")
                and any(
                    receiving_attempts[turn["runAttemptId"]] == "steering_restart"
                    for turn in receiving_turns.values()
                )
            ):
                return
        elif not owns_run and user_item.get("inputIntent") not in ("turn_start", "queued_turn"):
            return
        elif expected:
            reason = "t3_steer_follow_up"
        if self.editor.editor.get("unknownAction") == action:
            self.editor.editor.pop("unknownAction")
        self._record(
            action, "steered" if same_root else "accepted", root=root, item=item, reason=reason
        )

    async def _answer_interaction(self, request: dict[str, Any]) -> dict[str, Any]:
        action = request["action_id"]
        async with self.mutation_lock:
            prior = self.inputs.entries.get(action)
            if prior is not None or request["op"] == "interaction-answer-observe":
                if (
                    prior is not None
                    and prior.get("state") == "recorded"
                    and self.provider.connected
                ):
                    self.reconcile_answer(action, prior)
                return self.inputs.answer(request, None, lambda: "changed")
            if not self.provider.connected:
                return {"state": "unavailable"}
            prompt = self.pending().get(request["interaction_id"])
            if prompt is None:
                return {"state": "changed"}
            if prompt.get("answer_unavailable_reason"):
                return {"state": "unavailable"}
            if request.get("note") or request["answer"] not in prompt["choices"]:
                return {"state": "invalid"}
            receipt = self.inputs.answer(request, prompt, lambda: "recorded")
            if receipt["state"] != "recorded":
                return receipt
            entry = self.inputs.entries[action]
            entry["t3_decision"] = request["answer"]
            self.inputs.save()
            try:
                await self.provider.rpc.dispatch(
                    {
                        "type": "runtime-request.respond",
                        "commandId": "skid:answer:" + action,
                        "threadId": self.provider.thread_id,
                        "requestId": entry["native_id"],
                        "decision": request["answer"],
                    }
                )
            except T3Unavailable:
                return receipt
            entry["t3_responded"] = True
            self.inputs.save()
            if self.provider.connected:
                self.reconcile_answer(action, entry)
            return self.inputs.receipt(entry)

    def reconcile_answer(self, action: str, entry: dict[str, Any]) -> None:
        if entry.get("t3_responded") and any(
            request["id"] == entry["native_id"]
            and request["status"] == "resolved"
            and request.get("decision") == entry["t3_decision"]
            for request in self.provider.projection["runtimeRequests"]
        ):
            self.inputs.settle(action, "submitted")


async def _wait_for_worktree(thread: T3Thread) -> str:
    async with asyncio.timeout(10):
        while True:
            projection = await thread.rpc.call(
                "orchestration.getThreadProjection", {"threadId": thread.thread_id}
            )
            path = projection["thread"]["worktreePath"]
            if path is not None:
                cwd = Path(path)
                if not cwd.is_absolute() or not cwd.is_dir():
                    raise T3Unavailable
                return path
            await asyncio.sleep(0.15)


async def serve(options: argparse.Namespace) -> None:
    if (options.results / f"managed-{options.socket.name}.retired.json").exists():
        raise LaunchRefused("retirement_unconfirmed")
    requested = os.getenv("SKID_RESUME_THREAD", "")
    launch = os.getenv("SKID_LAUNCH_ID", "")
    path = options.results / f"t3-{options.socket.name}.json"
    if not _valid_uuid(launch) or (requested and not _valid_uuid(requested)):
        raise LaunchRefused("t3_launch_identity_unavailable")
    saved = None
    if requested:
        try:
            saved = json.loads(path.read_bytes())
            if not isinstance(saved, dict) or saved["thread"] != requested:
                raise ValueError
        except (OSError, KeyError, TypeError, ValueError):
            raise LaunchRefused("t3_resume_unverified") from None
    elif path.exists():
        raise SessionMismatch("T3 thread birth already reserved")

    trace = aiohttp.TraceConfig()

    async def refuse_redirect(*_args: Any) -> None:
        raise T3Unavailable

    trace.on_request_redirect.append(refuse_redirect)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=5), trust_env=False, trace_configs=[trace]
    ) as http:
        parent = os.getenv("SKID_T3_SIDE_PARENT", "")
        parent_environment = os.getenv("SKID_T3_SIDE_ENVIRONMENT", "")
        fork_source = None
        if parent or parent_environment:
            if not parent or not parent_environment or parent == (requested or launch):
                raise LaunchRefused("t3_fork_source_unverified")
            fork_source = (parent_environment, parent)
        fresh_launch = launch if not requested and fork_source is None else None
        if options.worktree and fresh_launch is None:
            raise LaunchRefused("t3_launch_options_unavailable")
        rpc, member = await destination(
            options, http, saved, fork_source=fork_source, fresh_launch=fresh_launch
        )
        thread = T3Thread(rpc, requested or launch, member, options.provider)
        binding = {**member, "thread": thread.thread_id}
        if saved is not None:
            saved_parent = saved.get("sideChatFrom")
            if saved_parent:
                binding["sideChatFrom"] = saved_parent
            if saved != binding or (parent and parent != saved_parent):
                raise LaunchRefused("t3_resume_unverified")
        else:
            if parent:
                binding["sideChatFrom"] = parent
            replace_file(path, json.dumps(binding).encode())
            launch_fields = {
                "commandId": "skid:launch:" + launch,
                "threadId": launch,
                "projectId": member["projectId"],
                "title": Path(member["workspace"]).name.strip() or "project",
                "modelSelection": thread.selection,
                "runtimeMode": member["runtimeMode"],
                "interactionMode": member["interactionMode"],
                "creationSource": "web",
            }
            try:
                if parent:
                    await rpc.dispatch(conversations.side_fork(parent, launch))
                elif options.worktree:
                    await rpc.call(
                        "orchestration.launchThread",
                        {
                            **launch_fields,
                            "workspaceStrategy": {"type": "worktree", "baseRef": "HEAD"},
                        },
                    )
                else:
                    await rpc.dispatch(
                        {
                            **launch_fields,
                            "type": "thread.create",
                            "branch": None,
                            "worktreePath": None,
                            "createdBy": "user",
                        }
                    )
            except T3Unavailable:
                pass
            if options.worktree:
                try:
                    member["worktreePath"] = await _wait_for_worktree(thread)
                    if options.provider == "claude" and not workspace_trusted(
                        Path(thread.review_workspace)
                    ):
                        raise T3Unavailable
                except (T3Unavailable, KeyError, OSError, TimeoutError, TypeError, ValueError):
                    raise SessionMismatch("T3 worktree birth unconfirmed") from None
                binding["worktreePath"] = member["worktreePath"]
                replace_file(path, json.dumps(binding).encode())

        async def confirm_destination() -> bool:
            # T3 resolves the stored project's cwd when input arrives.
            try:
                current_rpc, current = await destination(options, http, binding)
            except LaunchRefused:
                return False
            return current_rpc.origin == rpc.origin and current == member

        async with aclosing(thread.updates()) as updates:
            try:
                await thread.begin(updates)
                if not requested and (
                    thread.selection != member["modelSelection"]
                    or thread.projection["thread"]["runtimeMode"] != member["runtimeMode"]
                ):
                    raise T3Unavailable
                expected_parent = binding.get("sideChatFrom")
                if expected_parent and not conversations.matches_fork(
                    thread.projection["thread"], expected_parent
                ):
                    raise T3Unavailable
            except (
                T3Unavailable,
                StopAsyncIteration,
                TimeoutError,
                KeyError,
                TypeError,
                ValueError,
            ):
                if requested:
                    raise LaunchRefused("t3_resume_unverified") from None
                raise SessionMismatch("T3 thread birth unconfirmed") from None
            worker = T3Worker(
                options.results, thread, member["account"], confirm_destination, updates
            )
            await worker.controls.refresh_catalogue(thread)
            worker.view.bind_window(options.results, options.socket, resumed=bool(requested))
            loop = asyncio.get_running_loop()
            for signum in (signal.SIGHUP, signal.SIGTERM):
                loop.add_signal_handler(signum, worker.closed.set)
            await worker.serve(options.socket, thread)  # type: ignore[arg-type]
