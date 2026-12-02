"""Named Skid controls for local automation on T3 v0.1.13.

Wire and delegated identity reference: pingdotgg/t3code@bc0f04da94f64b5e487c598761a43b4cf06b2ac9
(packages/contracts and packages/provider-core/src/server/IdAllocator.ts, MIT).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from datetime import datetime
from time import monotonic
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import aiohttp

from ._action_forms import field, form
from ._review_items import block, visible_text
from ._t3_launch import _VERSION
from ._t3_rpc import T3RPC, T3Unavailable
from .errors import InvalidAgentRequest, SessionMismatch, UnsupportedCapability

if TYPE_CHECKING:
    from ._t3_worker import T3Thread, T3Worker

ACTIVE = {"preparing", "queued", "starting", "running", "waiting"}
WIRE_ERRORS = (T3Unavailable, KeyError, TypeError, ValueError, aiohttp.ClientError, TimeoutError)


async def snapshot(rpc: T3RPC, method: str) -> dict[str, Any]:
    """Take the initial snapshot of a stock Effect RPC stream."""
    try:
        async with asyncio.timeout(5):
            async with rpc.request(method, {}) as socket:
                while True:
                    frame = await socket.receive_json()
                    if frame.get("requestId") != "1":
                        continue
                    if frame.get("_tag") == "Chunk":
                        return frame["values"][0]
                    if frame.get("_tag") == "Exit":
                        raise T3Unavailable
    except (*WIRE_ERRORS, IndexError) as error:
        raise T3Unavailable from error


def arguments(args: dict[str, Any], required: set[str], optional: set[str] | None = None) -> None:
    if not required <= args.keys() <= required | (optional or set()):
        raise InvalidAgentRequest("Unexpected automation arguments")


def text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise InvalidAgentRequest("Expected nonempty text")
    return value.strip()


def question_choices(question: dict[str, Any]) -> list[str]:
    request = question.get("request")
    choices = request.get("choices", []) if isinstance(request, dict) else []
    return [
        value
        for choice in choices
        if isinstance(value := choice.get("value") if isinstance(choice, dict) else choice, str)
        and value
    ]


def show(value: Any, size: int = 4096) -> str:
    if value is None:
        return ""
    rendered = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return visible_text(rendered)[:size]


class T3Automation:
    def __init__(self, worker: T3Worker) -> None:
        self.worker = worker
        self.root = worker.results.parent / "t3"
        self.binary = self.root / "runtime" / "versions" / _VERSION / "t3"
        self.labs = False
        self.one_time = False
        self.tasks: dict[str, Any] | None = None
        self.workflows: dict[str, Any] = {}
        self.next_refresh = 0.0

    @property
    def thread(self) -> T3Thread:
        return self.worker.provider

    async def refresh(self, thread: T3Thread, config: dict[str, Any]) -> None:
        self.one_time = config["environment"]["capabilities"].get("oneTimeSchedules") is True
        enabled = config["settings"].get("workflowsEnabled") is True
        if enabled == self.labs and monotonic() < self.next_refresh:
            return
        self.labs = enabled
        self.next_refresh = monotonic() + 2
        tasks, workflows = await asyncio.gather(
            snapshot(thread.rpc, "scheduledTasks.subscribe"),
            snapshot(thread.rpc, "workflows.subscribe") if enabled else asyncio.sleep(0),
            return_exceptions=True,
        )
        self.tasks = tasks if isinstance(tasks, dict) else None
        self.workflows = workflows if isinstance(workflows, dict) else {}

    def parent_run(self, ident: str) -> dict[str, Any] | None:
        projection = self.thread.projection
        return next(
            (
                row
                for row in projection["runs"]
                if row["id"] == ident
                and row["status"] in ("running", "waiting")
                and row["rootNodeId"]
                and row["providerInstanceId"] == self.thread.selection["instanceId"]
            ),
            None,
        )

    def scoped_tasks(self, tasks: dict[str, Any]) -> dict[str, dict[str, Any]]:
        head = self.thread.projection["thread"]
        return {
            row["id"]: row
            for row in tasks["tasks"]
            if row["projectId"] == head["projectId"]
            and row["threadId"] == head["id"]
            and row["modelSelection"]["instanceId"] == head["providerInstanceId"]
            and row["schedule"]["type"] != "webhook"
        }

    def local_children(self) -> dict[str, dict[str, Any]]:
        return {
            row["childThreadId"]: row
            for row in self.thread.projection.get("subagents", [])
            if row["origin"] == "app_owned"
            and row["childThreadId"]
            and not row.get("remoteChild")
            and row["providerInstanceId"] == self.thread.selection["instanceId"]
        }

    async def child(self, ident: str) -> dict[str, Any]:
        if ident not in self.local_children():
            raise UnsupportedCapability("The selected child is unavailable")
        data = await self.thread.rpc.call("orchestration.getThreadProjection", {"threadId": ident})
        head, parent = data["thread"], self.thread.projection["thread"]
        if (
            head["id"] != ident
            or head["lineage"]["parentThreadId"] != parent["id"]
            or head["lineage"]["relationshipToParent"] != "subagent"
            or head["projectId"] != parent["projectId"]
            or head["providerInstanceId"] != parent["providerInstanceId"]
            or head["worktreePath"] != parent["worktreePath"]
            or head["deletedAt"] is not None
        ):
            raise UnsupportedCapability("The selected child changed")
        return data

    async def child_page(self, ident: str, cursor: str, direction: str) -> dict[str, Any]:
        try:
            data = await self.child(ident)
        except (UnsupportedCapability, *WIRE_ERRORS):
            raise SessionMismatch("T3 child is unavailable") from None
        messages = [
            row
            for row in data["messages"]
            if row["threadId"] == ident
            and row.get("runId")
            and not row["streaming"]
            and row["role"] in ("user", "assistant")
        ]
        if direction == "desc":
            messages.reverse()
        start = 0
        if cursor:
            try:
                start = next(index + 1 for index, row in enumerate(messages) if row["id"] == cursor)
            except StopIteration:
                raise SessionMismatch("T3 child transcript position changed") from None
        provider = self.thread.attachment_provider.lower()
        rows = []
        for message in messages[start : start + 16]:
            content = visible_text(message["text"])
            rows.append(
                {
                    **block(
                        provider,
                        ident if provider == "codex" else self.thread.thread_id,
                        message["runId"],
                        message["id"],
                        "userMessage" if message["role"] == "user" else "agentMessage",
                        hashlib.sha256(content.encode()).hexdigest(),
                        content,
                    ),
                    "workId": ident,
                }
            )
        return {
            "blocks": rows,
            "next_cursor": rows[-1]["id"] if start + len(rows) < len(messages) else "",
        }

    def schedule_forms(self, *, editing: bool = False) -> list[dict[str, Any]]:
        common = [
            field("title", "Title", required=not editing),
            field("prompt", "Prompt", required=not editing),
            field("enabled", "Enabled", "boolean"),
        ]
        forms = [
            form(
                *common,
                field("everyMinutes", "Every (minutes)", "integer", required=True, min=1),
                label="Interval",
            ),
            form(
                *common,
                field("timeOfDay", "Server local time (HH:MM)", required=True),
                field("weekdays", "Days (0 is Sunday)", "json"),
                label="Fixed time",
            ),
        ]
        if self.one_time:
            forms.append(
                form(
                    *common, field("runAt", "ISO time with UTC offset", required=True), label="Once"
                )
            )
        return [form(*common, label="Details", requireAny=True), *forms] if editing else forms

    def offers(self) -> list[dict[str, Any]]:
        thread = self.thread
        head = thread.projection["thread"]
        rows: list[dict[str, Any]] = []

        def offer(
            operation: str,
            target: str,
            label: str,
            *fields: dict[str, Any],
            scope: str,
            forms: list[dict[str, Any]] | None = None,
            current: str = "",
            reason: str = "",
        ) -> None:
            rows.append(
                {
                    "operation": operation,
                    "target": target,
                    "label": label,
                    "scope": scope,
                    "current": current,
                    "reason": reason,
                    "forms": (forms or [form(*fields)]) if not reason else [],
                }
            )

        if (root := thread.root_id) and self.parent_run(root):
            offer(
                "t3.task.delegate",
                root,
                "Delegate local task",
                field("prompt", "Task", required=True),
                field("title", "Title"),
                scope="Current turn · inherits this thread’s permissions",
            )

        for child_id, child in self.local_children().items():
            if child["status"] in ("pending", "running", "waiting"):
                offer("t3.task.stop", child_id, "Stop delegated child", scope="Selected child turn")
            else:
                offer(
                    "t3.task.follow_up",
                    child_id,
                    "Follow up with delegated child",
                    field("prompt", "Message", required=True),
                    scope="Selected child thread",
                )

        if self.tasks is not None:
            offer(
                "t3.schedule.create",
                thread.thread_id,
                "Schedule prompt",
                scope="This thread",
                forms=self.schedule_forms(),
            )
            for ident, task in self.scoped_tasks(self.tasks).items():
                activity = "Enabled" if task["enabled"] else "Disabled"
                if task["nextRunAt"]:
                    timing = "Next: " + task["nextRunAt"]
                else:
                    timing = "Last: " + task["lastRunStatus"]
                current = f"{activity} · {timing}"
                scope = show(task["title"], 150)
                offer(
                    "t3.schedule.edit",
                    ident,
                    "Edit schedule",
                    scope=scope,
                    forms=self.schedule_forms(editing=True),
                    current=current,
                )
                offer("t3.schedule.run", ident, "Run now", scope=scope, current=current)
                offer(
                    "t3.schedule.enable",
                    ident,
                    "Change schedule status",
                    field("enabled", "Enabled", "boolean", required=True),
                    scope=scope,
                    current=current,
                )
                offer("t3.schedule.delete", ident, "Delete schedule", scope=scope)
        start_reason = ""
        names = [row["name"] for row in self.workflows.get("workflows", [])]
        if not self.labs:
            start_reason = "Workflows are off in this environment’s Labs settings"
        elif head["runtimeMode"] != "full-access" or head["interactionMode"] != "default":
            start_reason = "Starting a local workflow requires owner-level access"
        elif not self.binary.is_file():
            start_reason = "The local T3 workflow CLI is unavailable"
        elif not names:
            start_reason = "No loaded local workflow definitions"
        offer(
            "t3.workflow.start",
            thread.thread_id,
            "Start local workflow",
            field("workflow", "Workflow", "choice", required=True, choices=names),
            field("input", "Input", "json"),
            scope="This T3 environment",
            reason=start_reason,
        )

        for run in self.workflows.get("runs", []):
            ident = run["runId"]
            if run["status"] == "paused" and not run["retired"]:
                offer("t3.workflow.resume", ident, "Resume workflow", scope="This T3 environment")
            if not run["endedAt"]:
                offer(
                    "t3.workflow.cancel",
                    ident,
                    "Cancel workflow",
                    field("reason", "Reason"),
                    scope="This T3 environment",
                )
        for ident in dict.fromkeys(q["runId"] for q in self.workflows.get("questions", [])):
            choices = {
                q["name"]: question_choices(q)
                for q in self.workflows["questions"]
                if q["runId"] == ident and question_choices(q)
            }
            if choices:
                questions = [
                    f"{q['name']}: {q['request'].get('title', '')}"
                    for q in self.workflows["questions"]
                    if q["runId"] == ident and q["name"] in choices
                ]
                offer(
                    "t3.workflow.answer",
                    ident,
                    "Answer workflow question",
                    field("name", "Question", "choice", required=True, choices=list(choices)),
                    field(
                        "choice",
                        "Decision",
                        "choice",
                        required=True,
                        dependsOn="name",
                        choicesBy=choices,
                    ),
                    field("reason", "Reason"),
                    scope="This T3 environment",
                    current=show(" · ".join(questions), 240),
                )
        return rows

    def work(self) -> list[dict[str, Any]]:
        rows = [
            {
                "id": row["runId"],
                "kind": "workflow",
                "state": row["status"],
                "label": show(row["title"], 150),
            }
            for row in self.workflows.get("runs", [])
        ]
        if self.tasks is not None:
            rows.extend(
                {
                    "id": row["id"],
                    "kind": "schedule",
                    "state": row["lastRunStatus"],
                    "label": show(row["title"], 150),
                }
                for row in self.scoped_tasks(self.tasks).values()
            )
        rows.extend(
            {
                "id": ident,
                "kind": "subagent",
                "state": task["status"],
                "label": show(task["title"] or "Delegated child", 150),
            }
            for ident, task in self.local_children().items()
        )
        return rows

    async def inspect(self, ident: str) -> dict[str, Any]:
        try:
            detail = await self.thread.rpc.call("workflows.get", {"runId": ident})
            run = detail["run"]
            if run["runId"] != ident or not self.labs:
                raise T3Unavailable
            steps = detail["steps"]
            return {
                "id": ident,
                "runId": ident,
                "kind": "workflow",
                "work": [
                    {
                        "id": ident,
                        "kind": "workflow",
                        "state": run["status"],
                        "label": show(run["title"], 150),
                        "detail": show(run["detail"]),
                    },
                    *[
                        {
                            "id": f"{ident}/phase/{index}",
                            "parentId": ident,
                            "kind": "phase",
                            "state": item["status"],
                            "label": show(item["name"], 150),
                            "detail": show(item["detail"]),
                            "output": show(item["result"]),
                        }
                        for index, item in enumerate(steps[:64])
                    ],
                ],
                "result": show(run["result"]),
                "omissions": ["Only the first 64 steps are displayed"] if len(steps) > 64 else [],
            }
        except WIRE_ERRORS:
            raise SessionMismatch("T3 workflow is unavailable") from None

    async def apply(self, operation: str, target: str, args: dict[str, Any], action: str) -> str:
        if operation == "t3.task.delegate":
            arguments(args, {"prompt"}, {"title"})
            parent = self.parent_run(target)
            if not parent:
                raise UnsupportedCapability("The selected parent run ended")
            head = self.thread.projection["thread"]
            command_id = "skid:delegate:" + action
            await self.thread.rpc.dispatch(
                {
                    "type": "delegated_task.request",
                    "commandId": command_id,
                    "parentThreadId": self.thread.thread_id,
                    "parentRunId": target,
                    "parentNodeId": parent["rootNodeId"],
                    "task": text(args["prompt"]),
                    **({"title": text(args["title"])} if "title" in args else {}),
                    "modelSelection": head["modelSelection"],
                    "runtimeMode": head["runtimeMode"],
                    "interactionMode": head["interactionMode"],
                    "completionWake": "always",
                    "createdBy": "user",
                    "creationSource": "web",
                }
            )
            # The published command receipt returns a sequence. The typed projection
            # joins the child to the exact command-derived node and immutable parent.
            ident = "node:delegated-task:" + quote(command_id, safe="")
            projection = await self.thread.read_projection()
            if not any(
                row["id"] == ident
                and row["origin"] == "app_owned"
                and row["runId"] == target
                and row["parentNodeId"] == parent["rootNodeId"]
                and row["childThreadId"]
                for row in projection["subagents"]
            ):
                raise T3Unavailable
            return ident
        if operation in ("t3.task.stop", "t3.task.follow_up"):
            return await self.control_child(operation, target, args, action)
        if operation.startswith("t3.schedule."):
            return await self.schedule(operation, target, args, action)
        return await self.workflow(operation, target, args, action)

    async def control_child(
        self, operation: str, target: str, args: dict[str, Any], action: str
    ) -> str:
        data = await self.child(target)
        head, parent = data["thread"], self.thread.projection["thread"]
        if (
            head["runtimeMode"] != parent["runtimeMode"]
            or head["interactionMode"] != parent["interactionMode"]
            or head["archivedAt"] is not None
        ):
            raise UnsupportedCapability("The child has a different permission or lifecycle state")
        task = self.local_children()[target]
        live = [row for row in data["runs"] if row["status"] in ACTIVE]
        rpc = self.thread.rpc
        command = {"commandId": "skid:child:" + action, "threadId": target}
        if operation == "t3.task.stop":
            arguments(args, set())
            item_ids = {
                item["id"]
                for item in self.thread.projection["turnItems"]
                if item["type"] == "subagent" and item["subagentId"] == task["id"]
            }
            spawned_runs = {
                transfer["targetRunId"]
                for transfer in data["contextTransfers"]
                if transfer["type"] == "subagent_spawn"
                and transfer["sourceThreadId"] == parent["id"]
                and transfer["targetThreadId"] == target
                and transfer["sourcePoint"].get("turnItemId") in item_ids
            }
            if len(live) != 1 or (
                live[0].get("delegatedTaskId") != task["id"] and live[0]["id"] not in spawned_runs
            ):
                raise UnsupportedCapability("The selected child turn is no longer active")
            ident = live[0]["id"]
            await rpc.dispatch(
                {**command, "type": "run.interrupt", "runId": ident, "holdQueue": True}
            )
        else:
            arguments(args, {"prompt"})
            if live:
                raise UnsupportedCapability("Wait for this child to finish")
            ident = command["commandId"]
            await rpc.dispatch(
                {
                    **command,
                    "type": "message.dispatch",
                    "messageId": ident,
                    "createdBy": "user",
                    "creationSource": "web",
                    "text": text(args["prompt"]),
                    "attachments": [],
                    "dispatchMode": {"type": "start_immediately"},
                }
            )
        for _ in range(12):
            current = await self.child(target)
            if operation == "t3.task.stop":
                if any(
                    row["id"] == ident and row["status"] in ("interrupted", "cancelled")
                    for row in current["runs"]
                ):
                    return ident
            elif any(
                row["id"] == ident and row["role"] == "user" and row["runId"]
                for row in current["messages"]
            ):
                return ident
            await asyncio.sleep(0.1)
        raise T3Unavailable

    def recurrence(self, args: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
        variants = args.keys() & {"everyMinutes", "timeOfDay", "runAt"}
        if len(variants) > 1 or "weekdays" in args and "timeOfDay" not in variants:
            raise InvalidAgentRequest("Choose one schedule")
        if "everyMinutes" in variants:
            minutes = args["everyMinutes"]
            if type(minutes) is not int or not 1 <= minutes <= (2**53 - 1) // 60_000:
                raise InvalidAgentRequest("Invalid interval")
            return {"type": "interval", "everyMs": minutes * 60_000}
        if "timeOfDay" in variants:
            value = text(args["timeOfDay"])
            if re.fullmatch(r"(?:[01]?\d|2[0-3]):[0-5]\d", value) is None:
                raise InvalidAgentRequest("Invalid local time")
            schedule: dict[str, Any] = {"type": "fixed_time", "timeOfDay": value.zfill(5)}
            if "weekdays" in args:
                days = args["weekdays"]
                if (
                    not isinstance(days, list)
                    or not days
                    or any(type(day) is not int or not 0 <= day <= 6 for day in days)
                ):
                    raise InvalidAgentRequest("Invalid weekdays")
                schedule["weekdays"] = sorted(set(days))
            return schedule
        if "runAt" in variants:
            if not self.one_time:
                raise UnsupportedCapability("One-time schedules are unavailable")
            try:
                value = datetime.fromisoformat(text(args["runAt"]))
                if value.tzinfo is None or "T" not in args["runAt"]:
                    raise ValueError
                return {"type": "once", "runAt": value.isoformat(timespec="milliseconds")}
            except ValueError:
                raise InvalidAgentRequest("Use an ISO time with a UTC offset") from None
        if not previous:
            raise InvalidAgentRequest("Choose when the schedule runs")
        return previous

    async def schedule(self, operation: str, target: str, args: dict[str, Any], action: str) -> str:
        rpc = self.thread.rpc
        creating = operation == "t3.schedule.create"
        tasks = (
            {} if creating else self.scoped_tasks(await snapshot(rpc, "scheduledTasks.subscribe"))
        )
        if not creating and target not in tasks:
            raise UnsupportedCapability("The selected schedule no longer belongs to this thread")
        if creating or operation == "t3.schedule.edit":
            arguments(
                args,
                {"title", "prompt"} if creating else set(),
                {"title", "prompt", "enabled", "everyMinutes", "timeOfDay", "runAt", "weekdays"},
            )
            if not args:
                raise InvalidAgentRequest("Choose a schedule change")
            head = self.thread.projection["thread"]
            previous = tasks.get(target, {})
            command_id = "skid:schedule:" + action
            ident = "scheduled-task:" + command_id if creating else target
            if creating and target != head["id"]:
                raise UnsupportedCapability("The selected conversation changed")
            enabled = args.get("enabled", previous.get("enabled", True))
            if type(enabled) is not bool:
                raise InvalidAgentRequest("Invalid enabled flag")
            parameters = {
                "title": text(args.get("title", previous.get("title"))),
                "prompt": text(args.get("prompt", previous.get("prompt"))),
                "enabled": enabled,
                "schedule": self.recurrence(args, previous.get("schedule", {})),
                "projectId": head["projectId"],
                "threadId": head["id"],
                "threadMode": previous.get("threadMode") or "continue",
                "workspaceStrategy": previous.get("workspaceStrategy") or {"type": "root"},
                "modelSelection": previous.get("modelSelection") or head["modelSelection"],
                "runtimeMode": previous.get("runtimeMode") or head["runtimeMode"],
                "interactionMode": previous.get("interactionMode") or head["interactionMode"],
            }
            options = (
                {"commandId": command_id} if creating else {"id": target, "requireExisting": True}
            )
            try:
                task = (await rpc.call("scheduledTasks.upsert", {**options, **parameters}))["task"]
            except T3Unavailable:
                if not creating:
                    raise
                task = self.scoped_tasks(await snapshot(rpc, "scheduledTasks.subscribe")).get(
                    ident, {}
                )
            if task.get("id") != ident:
                raise T3Unavailable
            expected, observed = parameters.pop("schedule"), task["schedule"]
            if expected.get("type") == observed.get("type") == "once":
                expected = {**expected, "runAt": datetime.fromisoformat(expected["runAt"])}
                observed = {**observed, "runAt": datetime.fromisoformat(observed["runAt"])}
            if observed != expected or any(task[key] != value for key, value in parameters.items()):
                raise T3Unavailable
            return ident

        if operation == "t3.schedule.enable":
            arguments(args, {"enabled"})
            enabled = args["enabled"]
            if type(enabled) is not bool:
                raise InvalidAgentRequest("Expected an enabled flag")
            result = await rpc.call("scheduledTasks.setEnabled", {"id": target, "enabled": enabled})
            if result["task"]["id"] == target and result["task"]["enabled"] is enabled:
                return target
        elif operation == "t3.schedule.run":
            arguments(args, set())
            result = await rpc.call("scheduledTasks.runNow", {"id": target})
            if (
                result["task"]["id"] == target
                and result["task"]["runCount"] > tasks[target]["runCount"]
            ):
                return target
        elif operation == "t3.schedule.delete":
            arguments(args, set())
            if (await rpc.call("scheduledTasks.delete", {"id": target}))["id"] == target:
                return target
        raise T3Unavailable

    async def workflow(self, operation: str, target: str, args: dict[str, Any], action: str) -> str:
        rpc = self.thread.rpc
        if (await rpc.call("server.getConfig", {}))["settings"]["workflowsEnabled"] is not True:
            raise UnsupportedCapability("Workflows are off in this environment’s Labs settings")
        if operation == "t3.workflow.start":
            arguments(args, {"workflow"}, {"input"})
            name = text(args["workflow"])
            current = await snapshot(rpc, "workflows.subscribe")
            head = self.thread.projection["thread"]
            if (
                target != self.thread.thread_id
                or head["runtimeMode"] != "full-access"
                or head["interactionMode"] != "default"
                or not any(item["name"] == name for item in current["workflows"])
            ):
                raise UnsupportedCapability("This local workflow cannot be started here")
            limits = await rpc.call(
                "server.getProviderRuntimeModeLimits",
                {"instanceId": head["providerInstanceId"], "cwd": self.thread.review_workspace},
            )
            if any(row["mode"] == "full-access" for row in limits["limits"]):
                raise UnsupportedCapability("Host policy prevents starting owner-level work")
            return await self.start_workflow(name, args.get("input", {}), action)

        current = await rpc.call("workflows.get", {"runId": target})
        run = current["run"]
        if run["runId"] != target or run["endedAt"]:
            raise UnsupportedCapability("The selected workflow already ended")
        values: dict[str, Any] = {"runId": target}
        if operation == "t3.workflow.answer":
            arguments(args, {"name", "choice"}, {"reason"})
            name, choice = text(args["name"]), text(args["choice"])
            questions = (await snapshot(rpc, "workflows.subscribe"))["questions"]
            question = next(
                (q for q in questions if q["runId"] == target and q["name"] == name), None
            )
            if question is None:
                raise UnsupportedCapability("The selected workflow question is closed")
            if choice not in question_choices(question):
                raise InvalidAgentRequest("Invalid workflow decision")
            if "reason" not in args and any(
                detail.get("value") == choice and detail.get("requireReason") is True
                for detail in question["request"].get("choiceDetails", [])
            ):
                raise InvalidAgentRequest("This decision needs a reason")
            values.update(name=name, choice=choice)
            method = "workflows.answer"
        elif operation == "t3.workflow.resume":
            arguments(args, set())
            if run["status"] != "paused" or run["retired"]:
                raise UnsupportedCapability("The selected workflow cannot be resumed")
            method = "workflows.resume"
        elif operation == "t3.workflow.cancel":
            arguments(args, set(), {"reason"})
            method = "workflows.cancel"
        else:
            raise UnsupportedCapability("Unknown workflow operation")
        if "reason" in args:
            values["reason"] = text(args["reason"])
        await rpc.call(method, values)
        for _ in range(12):
            observed = await rpc.call("workflows.get", {"runId": target})
            after = observed["run"]
            if after["runId"] != target:
                raise T3Unavailable
            if method == "workflows.answer":
                for step in observed["steps"]:
                    result = step["result"]
                    if (
                        step["name"] == values["name"]
                        and isinstance(result, dict)
                        and result.get("choice") == values["choice"]
                    ):
                        if result.get("reason") == values.get("reason"):
                            return target
            elif method == "workflows.resume" and after["updatedAt"] != run["updatedAt"]:
                return target
            elif method == "workflows.cancel" and after["status"] == "cancelled":
                return target
            await asyncio.sleep(0.1)
        raise T3Unavailable

    async def start_workflow(self, name: str, payload: Any, action: str) -> str:
        try:
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError):
            raise InvalidAgentRequest("Invalid workflow input") from None
        if len(data.encode()) > 32 << 10:
            raise InvalidAgentRequest("Workflow input is too large")
        process = await asyncio.create_subprocess_exec(
            self.binary,
            "workflow",
            "start",
            "--base-dir",
            self.root,
            "--key",
            "skid:" + action,
            "--input",
            data,
            "--json",
            "--",
            name,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env={key: os.environ[key] for key in ("HOME", "PATH", "TMPDIR") if key in os.environ}
            | {"T3CODE_TELEMETRY_ENABLED": "false", "T3CODE_LAN": "false"},
        )
        try:
            output, _ = await asyncio.wait_for(process.communicate(), 10)
            if process.returncode != 0:
                raise T3Unavailable
            reply = json.loads(output)
            ident = reply["run"]["runId"]
            detail = await self.thread.rpc.call("workflows.get", {"runId": ident})
            if detail["run"]["runId"] != ident or detail["run"]["workflow"] != name:
                raise T3Unavailable
            return ident
        except WIRE_ERRORS as error:
            raise T3Unavailable from error
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
