"""Project Claude's native task runs, workflow phases and runnable child identities."""

from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ._action_forms import WORKFLOW_LOCATIONS, WORKFLOW_START_GRANTS, field, form
from ._claude_commands import refresh_commands, reload_skills, workflow_catalog
from ._review_items import display_json, visible_text
from .errors import (
    InvalidAgentRequest,
    ProtocolDefect,
    SdkUnavailable,
    SessionMismatch,
    UnsupportedCapability,
)

if TYPE_CHECKING:
    from ._worker_claude import ClaudeWorker

_TASK_KINDS = {"local_workflow": "workflow", "local_agent": "subagent", "local_bash": "shell"}
_TERMINAL = {"completed", "failed", "killed", "stopped"}


def save_script(cwd: Path, receipt: dict[str, str], location: str, overwrite: bool) -> Path:
    """Publish the provider's exact run script under its documented workflow file contract."""
    name = receipt["workflowName"]
    if name in ("", ".", "..") or Path(name).name != name:
        raise InvalidAgentRequest("Claude returned an invalid workflow name")
    if location == "personal":
        profile = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
        directory = profile / "workflows"
    else:
        git = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "--show-toplevel"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        root = Path(git.stdout.strip()).resolve() if git.returncode == 0 else cwd
        if not cwd.is_relative_to(root):
            raise SessionMismatch("Claude's workflow project root changed")
        base = cwd
        while (
            base != root
            and not (base / ".claude/workflows").exists()
            and not (base / ".claude/workflows").is_symlink()
        ):
            base = base.parent
        directory = base / ".claude/workflows"
        if directory.parent.is_symlink() or directory.is_symlink():
            raise InvalidAgentRequest("Claude project workflows cannot use a symlinked location")
    target = directory / (name + ".js")
    if target.is_symlink():
        raise InvalidAgentRequest("Claude cannot save through a workflow file symlink")
    source = Path(receipt["scriptPath"]).read_bytes()
    if hashlib.sha256(source).hexdigest() != receipt["scriptSha256"]:
        raise SessionMismatch("The native run script changed before saving")
    directory.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.read_bytes() == source:
        return target
    descriptor, name = tempfile.mkstemp(dir=directory, prefix=".workflow-")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(source)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, target)
        else:
            try:
                os.link(temporary, target)
            except FileExistsError:
                raise InvalidAgentRequest(
                    "Workflow already exists; choose overwrite to replace it"
                ) from None
        if target.read_bytes() != source:
            raise SessionMismatch("The saved workflow does not match its native source")
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return target
    finally:
        temporary.unlink(missing_ok=True)


def workflow_start_offer(worker: ClaudeWorker) -> dict[str, Any]:
    catalog = workflow_catalog(worker.commands)
    forms = [
        form(
            field(
                key,
                "Workflow" if key == "name" else "Template",
                "choice",
                required=True,
                choices=catalog[key],
            ),
            field("input", "Workflow input"),
            label=label,
        )
        for key, label in (("name", "Saved workflow"), ("template", "Bundled template"))
        if worker.workflows_enabled and catalog[key] and worker.permits(WORKFLOW_START_GRANTS[key])
    ]
    if worker.workflows_enabled and worker.permits(WORKFLOW_START_GRANTS["objective"]):
        forms.append(form(field("objective", "Objective", required=True), label="New workflow"))
    offer = {"operation": "workflow.start", "label": "Start workflow", "forms": forms}
    if not forms:
        offer["reason"] = "no verified Claude workflow starts in this session"
    return offer


def work_stop_grant(tasks: ClaudeWork, target: str) -> str:
    if tasks.rows.get(target, {}).get("kind") == "workflow":
        return "workflow.stop"
    parent, sep, _ = target.rpartition("/agent/")
    if sep and tasks.rows.get(parent, {}).get("kind") == "workflow":
        return "workflow.stop.child"
    return "work.stop"


async def control_work(
    worker: ClaudeWorker, operation: str, target_id: str, args: dict[str, Any], timeout: float
) -> str:
    if operation == "workflow.start":
        branches = WORKFLOW_START_GRANTS.keys() & args.keys()
        if target_id or len(branches) != 1:
            raise InvalidAgentRequest("Choose a saved workflow, bundled template, or new objective")
        key = branches.pop()
        selected = args[key]
        argument = args.get("input", "")
        allowed = {key} if key == "objective" else {key, "input"}
        if (
            args.keys() - allowed
            or not isinstance(selected, str)
            or not selected.strip()
            or not isinstance(argument, str)
            or (key != "objective" and any(char.isspace() for char in selected))
        ):
            raise InvalidAgentRequest("Choose a saved workflow, bundled template, or new objective")
        grant = WORKFLOW_START_GRANTS[key]
        name = selected if key != "objective" else ""
        prompt = (
            f"/{name}" + (" " + argument if argument else "")
            if name
            else "Author and start a new local Claude workflow with the Workflow tool "
            "for this objective:\n" + selected
        )
        action = str(uuid4())
        async with worker.claude_controls.lock:
            if not worker.connected or not worker.permits(grant):
                raise UnsupportedCapability("This Claude workflow start is unavailable")
            if name and name not in workflow_catalog(worker.commands)[key]:
                raise UnsupportedCapability("Claude has no such workflow in this family")
            await worker._load_settings()
            if not worker.workflows_enabled:
                raise UnsupportedCapability("Claude workflows are disabled")
            await refresh_commands(worker)
            catalog = workflow_catalog(worker.commands)
            if name and name not in catalog[key]:
                raise UnsupportedCapability("Claude's workflow selection changed")
            await worker._send(action, prompt, "later", operation=grant)
        async with asyncio.timeout(timeout):
            while worker.connected:
                # A tool block may omit the client id even when an earlier block in the
                # same response carried it. The persisted call/result pair proves ownership.
                receipt = await asyncio.to_thread(worker.history.workflow_result, action, name)
                if receipt and (current := worker.tasks.current.get(receipt["taskId"])):
                    run, work = current
                    # The workflow archive and task stream have different run IDs.
                    # The native tool-use ID joins them on the originating turn.
                    if (
                        run
                        and worker.tasks.tool_owners.get(receipt["toolUseId"]) == work
                        and worker.tasks.rows[work]["kind"] == "workflow"
                        and (
                            name
                            or all(
                                receipt["workflowName"] not in names for names in catalog.values()
                            )
                        )
                    ):
                        if path := receipt.get("scriptPath"):
                            try:
                                source = await asyncio.to_thread(Path(path).read_bytes)
                            except OSError:
                                pass
                            else:
                                receipt["scriptSha256"] = hashlib.sha256(source).hexdigest()
                        worker.workflow_receipts[work] = receipt
                        return receipt["taskId"]
                changed = worker.changed
                try:
                    async with asyncio.timeout(0.2):
                        await changed.wait()
                except TimeoutError:
                    pass
        raise ProtocolDefect("Claude did not establish the workflow's native task identity")
    if operation == "workflow.save":
        location, overwrite = args.get("location"), args.get("overwrite", False)
        if (
            args.keys() - {"location", "overwrite"}
            or location not in WORKFLOW_LOCATIONS
            or not isinstance(overwrite, bool)
        ):
            raise InvalidAgentRequest("Choose a workflow location and optional overwrite")
        receipt = worker.workflow_receipts.get(target_id)
        if not receipt or "scriptSha256" not in receipt:
            raise UnsupportedCapability("Claude has no verified run script for this target")
        async with worker.claude_controls.lock:
            if not worker.connected or not worker.permits(operation):
                raise UnsupportedCapability("Saving this Claude workflow is unavailable")
            path = await asyncio.to_thread(save_script, worker.cwd, receipt, location, overwrite)
            if not worker.permits(operation):
                raise ProtocolDefect("The workflow was saved before its profile changed")
            await reload_skills(worker)
            if receipt["workflowName"] in workflow_catalog(worker.commands)["name"]:
                return str(path)
        raise ProtocolDefect("Claude did not discover the saved workflow")
    if args:
        raise InvalidAgentRequest("Stop takes an exact work target and no arguments")
    async with worker.claude_controls.lock:
        targets = (
            worker.tasks.background_shells()
            if operation == "background.stop"
            else worker.tasks.stoppable
        )
        native = targets.get(target_id)
        grant = work_stop_grant(worker.tasks, target_id) if operation == "work.stop" else operation
        if not native or not worker.connected or not worker.permits(grant):
            raise UnsupportedCapability("This Claude task is no longer stoppable")
        try:
            await worker.client.stop_task(native)
        except worker.sdk.ClaudeSDKError:
            raise SdkUnavailable("Claude did not confirm the stop request") from None
    async with asyncio.timeout(timeout):
        while worker.connected:
            state = worker.tasks.rows.get(target_id, {}).get("state")
            if state in ("stopped", "killed"):
                if (
                    operation == "background.stop"
                    and worker.tasks.current.get(native, ("", ""))[1] != target_id
                ):
                    break
                return native
            if state in ("failed", "completed", "unavailable"):
                break
            changed = worker.changed
            await changed.wait()
    raise ProtocolDefect("Claude did not report the requested task stopped")


class ClaudeWork:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, str]] = {}
        self.current: dict[str, tuple[str, str]] = {}
        self.stoppable: dict[str, str] = {}
        self.tool_owners: dict[str, str] = {}
        self.agent_owners: dict[str, str] = {}
        self.parents: dict[str, str] = {}
        self.background: set[str] = set()
        self.progress: dict[str, dict[str, Any]] = {}

    def visible(self) -> list[dict[str, str]]:
        result = []
        for key, row in self.rows.items():
            parent = self.parents.get(key)
            parent_key = self.current.get(parent, ("", ""))[1] if parent else ""
            result.append({**row, "parent_id": parent_key} if parent_key else row.copy())
        return result

    async def inspect(self, worker: ClaudeWorker, scope: str) -> dict[str, Any]:
        selected = self.rows.get(scope)
        if selected is None or selected["kind"] not in ("phase", "workflow"):
            raise SessionMismatch("Claude did not report this workflow scope")
        kind = selected["kind"]
        run = selected.get("parent_id", "") if kind == "phase" else scope
        task, _, execution = run.partition("/")
        if not execution:
            raise SessionMismatch("Claude did not report the exact workflow run")
        tools = [tool for tool, owner in self.tool_owners.items() if owner == run]
        history = worker.history
        if not worker.workspace_confirmed:
            raise SessionMismatch("The Claude workflow workspace is unconfirmed")
        data = (
            await asyncio.to_thread(history.workflow_inspection, task, tools[0])
            if len(tools) == 1
            else {}
        )
        if history is not worker.history or not worker.workspace_confirmed:
            raise SessionMismatch("The Claude workflow workspace changed")
        selected = self.rows.get(scope)
        if (
            not data
            or selected is None
            or selected["kind"] != kind
            or (kind == "phase" and selected.get("parent_id") != run)
        ):
            raise SessionMismatch("Claude did not retain this workflow scope")
        root = self.rows.get(run)
        if root is None or root["kind"] != "workflow":
            raise SessionMismatch("Claude did not report this workflow run")
        phases = (
            {
                key
                for key, row in self.rows.items()
                if row.get("parent_id") == run and row["kind"] == "phase"
            }
            if kind == "workflow"
            else set()
        )
        members = [
            selected,
            *(row for key, row in self.rows.items() if key in phases),
            *(
                row
                for row in self.rows.values()
                if row["kind"] == "subagent"
                and (row.get("parent_id") == scope or row.get("parent_id") in phases)
            ),
        ]
        child_counts: dict[str, tuple[int, int]] = {}
        for member in members:
            if member["kind"] != "subagent":
                continue
            group = member["parent_id"]
            for parent in {run, group}:
                complete, total = child_counts.get(parent, (0, 0))
                child_counts[parent] = (complete + (member["state"] == "completed"), total + 1)
        raw_progress = (
            {
                f"{run}/agent/{item['index']}": item
                for item in data.get("workflowProgress", [])
                if isinstance(item, dict)
                and item.get("type") == "workflow_agent"
                and type(item.get("index")) is int
            }
            if isinstance(data.get("workflowProgress"), list)
            else {}
        )
        result: dict[str, Any] = {
            "id": scope,
            "runId": run,
            "kind": kind,
            "work": [],
            "archiveId": data["archiveId"],
        }
        omissions: set[str] = set()
        budget = 192 * 1024

        def text(value: str, field: str) -> str:
            nonlocal budget
            value = visible_text(value)
            size = len(value.encode("utf-8"))
            if size > budget:
                omissions.add(field + " exceeds the review limit")
                return ""
            budget -= size
            return value

        if kind == "workflow":
            for field in ("script", "error"):
                if isinstance(value := data.get(field), str):
                    if bounded := text(value, field):
                        result[field] = bounded
                elif field == "script":
                    omissions.add("native run script unavailable")
            if "result" in data and data["result"] is not None:
                if value := text(display_json(data["result"]), "result"):
                    result["result"] = value
            if isinstance(logs := data.get("logs"), list) and logs:
                result["logs"] = [
                    log
                    for entry in logs
                    if (
                        log := text(
                            entry if isinstance(entry, str) else display_json(entry), "logs"
                        )
                    )
                ]
        status = data.get("status") or root["state"]
        for member in members:
            key = member["id"]
            progress = raw_progress.get(key) or self.progress.get(key, {})
            item = {field: member[field] for field in ("id", "kind", "state")}
            if key == run and status in _TERMINAL:
                item["state"] = status
            elif (
                member["kind"] == "subagent"
                and status in ("killed", "stopped")
                and member["state"] in ("pending", "running")
            ):
                # The native dashboard displays still-started rows as stopped after a run stop.
                item["state"] = "stopped"
            if key in child_counts:
                complete, total = child_counts[key]
                item["detail"] = f"{complete}/{total} agents"
            label = data.get("workflowName") if key == run else member.get("label")
            if isinstance(label, str) and label:
                item["label"] = text(label, "work label")
            if parent := member.get("parent_id"):
                item["parentId"] = parent
            native = task if key == run else progress.get("agentId")
            if isinstance(native, str) and native:
                item["nativeId"] = native
            for field, native_field in (("output", "resultPreview"), ("detail", "error")):
                if isinstance(value := progress.get(native_field), str) and (
                    bounded := text(value, field)
                ):
                    item[field] = bounded
            result["work"].append(item)
        if omissions:
            result["omissions"] = sorted(omissions)
        return result

    def background_shells(self) -> dict[str, str]:
        return {
            key: native
            for native, (run, key) in self.current.items()
            if run
            and key in self.background
            and self.rows[key]["kind"] == "shell"
            and self.rows[key]["state"] == "running"
        }

    def goal_deferring_tasks(self) -> set[str]:
        return {
            key
            for key in self.background
            if self.rows[key]["kind"] in ("shell", "subagent")
            and self.rows[key]["state"] == "running"
        }

    def owner(self, message: dict[str, Any]) -> str:
        return self.agent_owners.get(message.get("agent_id") or "", "") or self.tool_owners.get(
            message.get("parent_tool_use_id") or "", ""
        )

    def child_for_work(self, work: str) -> str | None:
        children = [child for child, owner in self.agent_owners.items() if owner == work]
        return children[0] if len(children) == 1 else None

    def apply(self, message: dict[str, Any]) -> str:
        subtype = message.get("subtype")
        if subtype == "background_tasks_changed":
            active = set()
            for task in message.get("tasks", []):
                if isinstance(task, dict) and task.get("ambient") is not True:
                    active.add(self._task(task))
            for key in self.background - active:
                if self.rows[key]["state"] in ("pending", "running"):
                    self.rows[key]["state"] = "unavailable"
                    self.stoppable.pop(key, None)
            self.background = active - {""}
            return ""
        if subtype not in ("task_started", "task_updated", "task_progress", "task_notification"):
            return ""
        if message.get("ambient") is True:
            return ""
        return self.update_task(message)

    def update_task(self, message: dict[str, Any]) -> str:
        key = self._task(message)
        if not key:
            return ""
        row = self.rows[key]
        for change in message.get("workflow_progress", []):
            if not isinstance(change, dict) or type(change.get("index")) is not int:
                continue
            index = change["index"]
            if change.get("type") == "workflow_phase":
                phase = f"{key}/phase/{index}"
                self.rows[phase] = {
                    "kind": "phase",
                    "id": phase,
                    "parent_id": key,
                    "state": "reported",
                    "label": str(change.get("title") or "workflow phase"),
                }
            elif change.get("type") == "workflow_agent":
                phase_index = change.get("phaseIndex")
                child = f"{key}/agent/{index}"
                state = change.get("state", "")
                native = change.get("agentId")
                self.progress[child] = {
                    **self.progress.get(child, {}),
                    **{
                        field: change[field]
                        for field in ("agentId", "resultPreview", "error")
                        if field in change
                    },
                }
                state = (
                    "stopped"
                    if change.get("skipped") is True
                    else "completed"
                    if state == "done"
                    else "failed"
                    if state == "error"
                    else "running"
                    if state == "start" and native
                    else "pending"
                    if state == "start"
                    else state
                )
                self.rows[child] = {
                    "kind": "subagent",
                    "id": child,
                    "state": str(state),
                    "parent_id": f"{key}/phase/{phase_index}" if type(phase_index) is int else key,
                    "label": str(change.get("label") or "workflow agent"),
                }
                if isinstance(native, str) and native:
                    self.agent_owners[native] = child
                if state == "running" and native and row["state"] not in _TERMINAL:
                    self.stoppable[child] = native
                else:
                    self.stoppable.pop(child, None)
        if row["state"] in _TERMINAL:
            for child in tuple(self.stoppable):
                if child == key or child.startswith(key + "/"):
                    del self.stoppable[child]
        return key

    def _task(self, packet: dict[str, Any]) -> str:
        native = packet.get("task_id")
        if not isinstance(native, str) or not native:
            return ""
        previous_run, previous_key = self.current.get(native, ("", ""))
        run = packet.get("run_id") or previous_run
        key = f"{native}/{run}" if run else native
        if previous_run and run < previous_run:
            return ""  # Claude defines chronological string ordering for run ids.
        if previous_key and previous_key != key:
            for work in tuple(self.stoppable):
                if work == previous_key or work.startswith(previous_key + "/"):
                    del self.stoppable[work]
        self.current[native] = run, key
        row = self.rows.setdefault(key, {"kind": "task", "id": key, "state": "running"})
        patch = packet.get("patch") or {}
        kind = packet.get("task_type")
        if isinstance(kind, str):
            row["kind"] = _TASK_KINDS.get(kind, kind)
        if (
            label := patch.get("description")
            or packet.get("workflow_name")
            or packet.get("description")
        ):
            row["label"] = label
        if status := patch.get("status") or packet.get("status"):
            row["state"] = status
        if parent := packet.get("parent_task_id"):
            self.parents[key] = parent
        if tool := packet.get("tool_use_id"):
            self.tool_owners[tool] = key
        if row["kind"] == "subagent":
            self.agent_owners[native] = key
        if row["state"] == "running" and row["kind"] in ("workflow", "subagent"):
            self.stoppable[key] = native
        else:
            self.stoppable.pop(key, None)
        return key
