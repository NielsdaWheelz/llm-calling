"""Discover native Claude commands and verify their journaled effects."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from . import _claude_controls
from ._action_forms import field, form
from ._claude_diagnostics import SESSION_DEBUG, SESSION_DIAGNOSTICS, SESSION_DOCTOR
from .errors import InvalidAgentRequest, ProtocolDefect, UnsupportedCapability

if TYPE_CHECKING:
    from ._worker_claude import ClaudeWorker

_CLEAR_GOAL = {"clear", "stop", "off", "reset", "none", "cancel"}
_WORKFLOW = " (dynamic workflow)"
_LOCAL_SKILL = {" (project)", " (user)"}
_DIAGNOSTIC_COMMANDS = {*SESSION_DIAGNOSTICS.values(), "checkup", "skill-doctor"}
_DIAGNOSTIC_FORMS = {
    SESSION_DOCTOR: (
        "Start /doctor (may read account history across projects)",
        "Optional arguments, including prompt-audit [path]",
        "Claude's setup checkup can inspect recent account transcripts across projects. "
        "Prompt audit can inspect instructions and configuration.",
    ),
    SESSION_DEBUG: (
        "Start /debug (session log and relevant daemon state)",
        "Optional issue description",
        "Claude enables this session's debug log and can inspect local daemon state, "
        "including other workers' prompts and environment.",
    ),
}


def workflow_catalog(commands: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    catalog: dict[str, list[str]] = {"name": [], "template": []}
    for name, row in sorted(commands.items()):
        if row.get("descriptionEnding") != _WORKFLOW:
            continue
        if row.get("builtin") is True:
            catalog["template"].append(name)
        elif ":" not in name:
            catalog["name"].append(name)
    return catalog


async def refresh_commands(worker: ClaudeWorker) -> None:
    _, reply = await _claude_controls._request(worker, "initialize")
    rows = reply.get("commands")
    if not isinstance(rows, list):
        raise ProtocolDefect("Claude did not provide its command catalog")
    worker.replace_commands(rows)


def command_actions(worker: ClaudeWorker) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = [
        {
            "operation": "skills.reload",
            "label": "Reload skills",
            "target": worker.thread_id,
            "forms": [form()],
        }
    ]
    if worker.commands.get("goal", {}).get("builtin") is True:
        inspect = {
            "operation": "goal.inspect",
            "label": "Read goal status",
            "target": worker.thread_id,
            "forms": [form()],
        }
        if worker.busy():
            inspect["reason"] = "wait_for_current_turn"
        actions.append(inspect)
        actions.append(
            {
                "operation": "goal.set",
                "target": worker.thread_id,
                "forms": [form(field("objective", "Completion condition", required=True))],
            }
        )
        if worker.goal and worker.goal["state"] == "active":
            clear = {"operation": "goal.clear", "target": worker.thread_id}
            if worker.busy():
                clear["reason"] = "wait_for_current_turn_or_interrupt"
            actions.append(clear)
    for operation, name in SESSION_DIAGNOSTICS.items():
        if worker.commands.get(name, {}).get("builtin") is not True:
            continue
        label, arguments, scope = _DIAGNOSTIC_FORMS[operation]
        actions.append(
            {
                "operation": operation,
                "label": label,
                "target": worker.thread_id,
                "scope": scope,
                "forms": [form(field("text", arguments))],
            }
        )
    # The native source suffix identifies project/personal prompt commands at
    # initialization. After the first input Claude also supplies its user-invocable skills.
    # The bundled send-to-project skill transfers material to a hosted project.
    # Bundled diagnostic names use their explicit actions. Local skills may share a name.
    skills = (worker.native_skills - {"send-to-project"} - _DIAGNOSTIC_COMMANDS) | {
        name
        for name, row in worker.commands.items()
        if row.get("descriptionEnding") in _LOCAL_SKILL
        and (name not in _DIAGNOSTIC_COMMANDS or row.get("builtin") is not True)
    }
    actions.extend(
        {
            "operation": "input.skill",
            "target": name,
            "label": "Run " + name,
            "forms": [form(field("text", "Arguments"))],
        }
        for name in sorted(skills)
        if worker.commands.get(name, {}).get("descriptionEnding") != _WORKFLOW
    )
    return actions


async def reload_skills(worker: ClaudeWorker) -> str:
    identifier, reply = await _claude_controls._request(worker, "reload_skills")
    rows = reply.get("skills")
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and isinstance(row.get("name"), str) and row["name"] for row in rows
    ):
        raise ProtocolDefect("Claude did not provide the reloaded skill list")
    await refresh_commands(worker)
    worker.native_skills = {row["name"] for row in rows} & worker.commands.keys()
    return identifier


async def run_command(
    worker: ClaudeWorker, operation: str, target: str, args: dict[str, Any], timeout: float
) -> str:
    if operation == "skills.reload":
        if args or target != worker.thread_id:
            raise InvalidAgentRequest("Reloading Claude skills takes the session and no arguments")
        async with worker.claude_controls.lock:
            if not worker.connected or not worker.permits(operation):
                raise UnsupportedCapability("Reloading Claude skills is unavailable")
            try:
                return await reload_skills(worker)
            except (TimeoutError, asyncio.CancelledError, ProtocolDefect):
                worker.connected = False
                raise
    diagnostic = SESSION_DIAGNOSTICS.get(operation)
    if operation == "input.skill" or diagnostic:
        argument = args.get("text", "")
        if args.keys() - {"text"} or not isinstance(argument, str):
            raise InvalidAgentRequest("Skill arguments must be text")
        if diagnostic and argument.lstrip().startswith("/"):
            first = argument.split(None, 1)[0]
            if first.startswith("/") and first[1:] in (
                worker.native_command_names | worker.commands.keys() | _DIAGNOSTIC_COMMANDS
            ):
                raise InvalidAgentRequest("Select one Claude diagnostic at a time")
        name = diagnostic or target
    elif operation == "goal.set":
        argument = args.get("objective")
        if (
            set(args) != {"objective"}
            or not isinstance(argument, str)
            or not argument.strip()
            or argument.strip().lower() in _CLEAR_GOAL
            or len(argument) > 4000
        ):
            raise InvalidAgentRequest("Claude needs a goal condition of up to 4,000 characters")
        name, argument = "goal", argument.strip()
    else:
        if args:
            raise InvalidAgentRequest("Reading or clearing a Claude goal takes no arguments")
        name, argument = "goal", "" if operation == "goal.inspect" else "clear"
    async with worker.claude_controls.lock:
        if not any(
            a["operation"] == operation and a["target"] == target and not a.get("reason")
            for a in command_actions(worker)
        ):
            raise UnsupportedCapability("This Claude command is unavailable")
        if operation == "goal.inspect":
            identifier, report = await worker.command_report(name, argument, operation)
            if not (
                report == "No goal set. Usage: `/goal <condition>`"
                or report.startswith(("Goal active: ", "Goal paused: "))
            ):
                raise UnsupportedCapability("Claude did not confirm its goal status")
            return identifier
        previous = worker.goal
        native = await worker.command_response(name, argument, operation, timeout)
        if diagnostic:
            return native["parentUuid"]
        if operation == "input.skill" and native.get("turnCompanion") is True:
            return native["uuid"]
        expected = (
            "Goal set: " + argument
            if operation == "goal.set"
            else "Goal cleared: " + previous["label"]
            if operation == "goal.clear" and previous
            else ""
        )
        if (
            expected
            and native.get("commandRun") == {"command": "goal", "args": argument}
            and native.get("content") == f"<local-command-stdout>{expected}</local-command-stdout>"
        ):
            return native["uuid"]
        raise UnsupportedCapability("Claude did not confirm the requested command")
