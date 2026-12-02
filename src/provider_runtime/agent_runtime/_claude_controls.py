"""Native controls for the qualified Claude Code stream-json protocol."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import subprocess
import unicodedata
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeGuard
from uuid import UUID, uuid4

from . import _claude_background, _claude_daemon, _claude_import, _claude_memory
from . import _claude_diagnostics as diagnostics
from ._action_forms import field as action_field
from ._action_forms import form
from ._claude_history import away_summary_block, saved_workspace
from ._limits import _MAX_FINAL_TEXT_BYTES
from ._review_items import display_json, visible_text
from ._worker_qualification import claude_requires_inference_route
from .errors import (
    AgentRuntimeError,
    IncompleteNativeAction,
    InvalidAgentRequest,
    ProtocolDefect,
    SdkUnavailable,
    SessionMismatch,
    UnsupportedCapability,
)

if TYPE_CHECKING:
    from ._input_attachments import ComposedInput
    from ._worker_claude import ClaudeWorker

_VERSION = "2.1.334"
_FILE_REWIND_NO_CHANGES = re.compile(
    r"Failed to rewind: (?:Error: )?No files were restored: "
    r"[1-9][0-9]* files? failed \(backup missing, or the file could not be updated\)"
    r"(?:, and [1-9][0-9]* paths? (?:was|were) skipped for link safety)?"
)
_FileVersion = tuple[int, int, int, int, int, int] | None
_FILE_REWIND_COPYING = (
    "The file backups are still being copied. Nothing was changed. Try again in a moment."
)
_MODES = ("default", "acceptEdits", "plan")
_IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}
_INSPECTIONS = {
    "claude.settings.inspect": ("Inspect Claude settings", "get_settings", {}),
    "claude.permissions.inspect": (
        "Inspect Claude permissions and directories",
        "list_permission_rules",
        {},
    ),
    "claude.sandbox.inspect": ("Inspect Claude sandbox", "get_sandbox_dialog", {}),
    "claude.hooks.inspect": ("Inspect Claude hooks", "get_hooks_listing", {}),
    "claude.context.inspect": (
        "Inspect Claude context",
        "get_context_usage",
        {"detail": "summary"},
    ),
    "claude.session_cost.inspect": ("Inspect Claude session cost", "get_session_cost", {}),
    "claude.usage.inspect": ("Inspect Claude usage", "get_usage", {"skip_behaviors": True}),
    "claude.mcp.inspect": ("Inspect Claude MCP connections", "mcp_status", {}),
    "claude.chrome.inspect": ("Inspect Claude in Chrome", "get_chrome_dialog", {}),
    "claude.status.inspect": ("Inspect Claude status", "get_status", {}),
    "claude.version.inspect": ("Inspect Claude version", "get_binary_version", {}),
}
_MCP_MUTATIONS = {
    "claude.mcp.toggle": "Set project MCP connection",
    "claude.mcp.reconnect": "Reconnect project MCP server",
}
_DAEMON_INSPECT = "claude.daemon.inspect"
_DAEMON_LABEL = "Inspect Claude local supervisor"
_DAEMON_START = "claude.daemon.start"
_DAEMON_STOP = "claude.daemon.stop_keep_workers"
_DAEMON_REAP = "claude.daemon.stop_with_workers"
_DAEMON_EFFECTS = {
    _DAEMON_START: ("Start Claude local supervisor", "confirm", "Start the foreground supervisor"),
    _DAEMON_STOP: (
        "Stop Claude supervisor and keep workers",
        "confirm",
        "Stop this supervisor and keep its background sessions running",
    ),
    _DAEMON_REAP: (
        "Stop Claude supervisor and end workers",
        "confirm_end_workers",
        "End this supervisor’s background workers and interrupt their work",
    ),
}
_MCP_STATES = {"connected", "failed", "needs-auth", "pending", "disabled"}
_PERMISSION_BEHAVIORS = ("allow", "ask", "deny")
_SANDBOX_MODES = ("regular", "disabled")
_PLUGIN_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*@[a-zA-Z0-9][a-zA-Z0-9_.-]*\Z")
_PLUGIN_PREVIEW = "claude.plugins.preview"
_MARKETPLACE_ADD = "claude.marketplace.add"
_PLUGIN_INSTALL = "claude.plugins.install"
_PLUGIN_SCOPES = {
    "user": "Claude account settings",
    "project": "Shared project settings",
    "local": "Private project settings",
}
_HOOK_EVENTS = ("PostToolUse",)
_IMPORT_SOURCES = ("codex", "gemini", "cursor")
_READ_RULE = re.compile(r"Read\([^()\x00-\x1f\x7f]+\)\Z")
_SCHEDULE_START = "claude.schedule.start"
_SCHEDULE_CANCEL = "claude.schedule.cancel"
_LOOP_RUN = "claude.loop.run"
_FAST_SET = "claude.fast.set"
_TAG = "claude.session.tag"
_CLEAR_TAG = "claude.session.clear_tag"
_SCHEDULE_TOOLS = {"CronCreate", "CronList", "CronDelete", "ScheduleWakeup"}
_CRON_ID = re.compile(r"[0-9a-f]{8}\Z")
_RECAP_REFUSALS = {
    "Nothing to recap yet — send a message first.",
    "Recap cancelled.",
    "Couldn't generate a recap. Run with --debug for details.",
}


@dataclass
class _Compaction:
    input_id: str
    result: asyncio.Future[str]
    started: bool = False
    admitted: bool = False
    boundary: str = ""


@dataclass
class _LoopStart:
    input_id: str
    prompt: str
    interval: str
    result: asyncio.Future[str]
    admitted: bool = False
    receipts: list[str] = field(default_factory=list)


@dataclass
class _ScheduleCancel:
    input_id: str
    target: str
    result: asyncio.Future[str]
    admitted: bool = False
    tool_id: str | None = None
    receipt: str = ""


@dataclass(frozen=True)
class _PluginSelection:
    path: Path
    marketplace: str
    scope: str
    account: Path
    workspace: Path
    marketplace_digest: bytes
    plugin: str = ""
    plugin_path: Path | None = None
    plugin_digest: bytes = b""

    @property
    def operation(self) -> str:
        return _PLUGIN_INSTALL if self.plugin else _MARKETPLACE_ADD

    @property
    def label(self) -> str:
        return (
            f"Install {self.plugin}" if self.plugin else f"Register marketplace {self.marketplace}"
        )

    @property
    def destination(self) -> str:
        root = f"account {self.account}" if self.scope == "user" else f"workspace {self.workspace}"
        return f"{_PLUGIN_SCOPES[self.scope]} ({self.scope}) · {root}"


@dataclass
class ControlState:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    mode: str | None = None
    effort: str | None = None
    compact: _Compaction | None = None
    loop_start: _LoopStart | None = None
    schedule_cancel: _ScheduleCancel | None = None
    schedule_hook_installed: bool = False
    schedule_calls: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    fast_mode: tuple[str, str | None] | None = None
    last_reported_fast_mode: dict[str, str | None] | None = None
    rewind_enabled: bool = False
    file_checkpointing: bool = False
    project_mcp: dict[str, str] = field(default_factory=dict)
    user_plugins: dict[str, bool] = field(default_factory=dict)
    plugin_review: tuple[str, _PluginSelection] | None = None
    sandbox_override: str | None = None
    output_style: str | None = None
    import_preview: _claude_import.Preview | None = None
    memory: _claude_memory.Dialog | None = None
    chrome_default: bool | None = None
    chrome_setup: bool = False
    daemon_selection: _claude_daemon.Selection | None = None


def _info(worker: ClaudeWorker) -> dict[str, Any]:
    query = worker.client._query
    return (query._initialization_result or {}) if query is not None else {}


def _choices(worker: ClaudeWorker) -> tuple[dict[str, tuple[str, tuple[str, ...]]], list[str]]:
    models = {}
    efforts = []
    for row in _info(worker).get("models", ()):
        if not isinstance(row, dict):
            continue
        alias, resolved = row.get("value"), row.get("resolvedModel")
        levels = (
            tuple(level for level in row.get("supportedEffortLevels", ()) if isinstance(level, str))
            if row.get("supportsEffort") is True
            else ()
        )
        if isinstance(alias, str) and isinstance(resolved, str):
            models[alias] = resolved, levels
        if resolved == worker.model:
            for level in levels:
                if level not in efforts:
                    efforts.append(level)
    return models, efforts


def _qualified_models(
    worker: ClaudeWorker, models: dict[str, tuple[str, tuple[str, ...]]]
) -> dict[str, tuple[str, str]]:
    choices = {}
    for alias, (resolved, efforts) in models.items():
        if resolved == worker.model:
            continue
        verified = {
            effort for effort in efforts if worker.permits(f"model.set.{alias}.{resolved}.{effort}")
        }
        if len(verified) == 1:
            choices[alias] = resolved, next(iter(verified))
    return choices


def _idle(worker: ClaudeWorker) -> bool:
    return not (
        worker.pending
        or worker.root
        or worker.busy()
        or worker.steering
        or worker.queued_payloads
        or worker.tasks.background
        or worker.tasks.stoppable
        or worker.terminal.interaction
    )


def _plugin_scopes(worker: ClaudeWorker, operation: str) -> tuple[str, ...]:
    if not worker.review_workspace or not worker.permits(operation):
        return ()
    return tuple(scope for scope in _PLUGIN_SCOPES if worker.permits(f"{operation}.{scope}"))


def available(worker: ClaudeWorker) -> list[dict[str, Any]]:
    info = _info(worker)
    if not worker.connected or info.get("claude_code_version") != _VERSION:
        return []
    state = worker.claude_controls
    target = worker.thread_id
    if state.lock.locked():
        return []
    models, effort = _choices(worker)
    actions: list[dict[str, Any]] = [{"operation": "side_question", "target": target}]
    if _idle(worker):
        actions.extend(_claude_memory.available(worker))
        if speed := state.fast_mode or _fast_state(info):
            actions.append(
                {
                    "operation": _FAST_SET,
                    "label": "Set fast mode for this session",
                    "target": target,
                    "current": speed[0],
                    "forms": [form(action_field("enabled", "Fast mode", "boolean", required=True))],
                }
            )
        if workspace := worker.review_workspace:
            actions.append(
                {
                    "operation": "claude.cwd.set",
                    "label": "Change working directory",
                    "target": target,
                    "current": workspace,
                    "forms": [form(action_field("cwd", "Absolute directory", required=True))],
                }
            )
        if worker.commands.get("loop", {}).get("builtin") is True:
            actions.append(
                {
                    "operation": _SCHEDULE_START,
                    "label": "Start fixed-interval Claude loop (runs /loop)",
                    "target": target,
                    "forms": [
                        form(
                            action_field("interval", "Interval (for example 5m)", required=True),
                            action_field("prompt", "Scheduled prompt", required=True),
                        )
                    ],
                }
            )
            actions.append(
                {
                    "operation": _LOOP_RUN,
                    "label": "Run self-paced Claude loop (runs /loop)",
                    "target": target,
                    "forms": [form(action_field("prompt", "Loop prompt", required=True))],
                }
            )
        for work_id, work in worker.tasks.rows.items():
            if work.get("kind") == "schedule":
                actions.append(
                    {
                        "operation": _SCHEDULE_CANCEL,
                        "label": f"Cancel Claude timer {work_id} · {work['label']}",
                        "target": work_id,
                        "forms": [form()],
                    }
                )
        if workspace and _native_id(target):
            if worker.commands.get("rename", {}).get("builtin") is True:
                actions.append(
                    {
                        "operation": "rename_conversation",
                        "label": "Rename conversation",
                        "target": target,
                        "forms": [form(action_field("name", "Name", required=True))],
                    }
                )
            actions.extend(
                (
                    {
                        "operation": _TAG,
                        "label": "Set saved conversation tag",
                        "target": target,
                        "forms": [form(action_field("tag", "Tag", required=True))],
                    },
                    {
                        "operation": _CLEAR_TAG,
                        "label": "Clear saved conversation tag",
                        "target": target,
                        "forms": [form()],
                    },
                )
            )
        actions.extend(
            {
                "operation": operation,
                "label": label,
                "target": target,
                "forms": (
                    [form(action_field("detail", "Show", "choice", choices=("summary", "full")))]
                    if operation == "claude.context.inspect"
                    else [form()]
                ),
            }
            for operation, (label, _, _) in _INSPECTIONS.items()
        )
        actions.append(
            {
                "operation": "claude.ide.setup",
                "label": "Show IDE setup instructions",
                "target": target,
                "forms": [form()],
            }
        )
        if state.chrome_setup:
            actions.append(
                {
                    "operation": "claude.chrome.setup",
                    "label": "Show Chrome extension link",
                    "target": target,
                    "forms": [form()],
                }
            )
        for operation, label in diagnostics.LABELS.items():
            if (
                operation == diagnostics.DOCTOR
                and worker.client.options.cli_path is not None
                or (
                    operation == diagnostics.HEAPDUMP
                    and worker.commands.get("heapdump", {}).get("builtin") is True
                )
                or operation == diagnostics.SKILL_DOCTOR
                and diagnostics.skill_doctor_available(worker)
            ):
                actions.append(
                    {"operation": operation, "label": label, "target": target, "forms": [form()]}
                )
        if state.chrome_default is not None and worker.client.options.cli_path is not None:
            actions.append(
                {
                    "operation": "claude.chrome.default",
                    "label": "Chrome by default · " + ("on" if state.chrome_default else "off"),
                    "target": target,
                    "forms": [
                        form(
                            action_field(
                                "enabled", "Use Chrome by default", "boolean", required=True
                            )
                        )
                    ],
                }
            )
        if worker.commands.get("import", {}).get("builtin") is True:
            actions.append(
                {
                    "operation": "claude.import.preview",
                    "label": "Preview configuration import",
                    "target": target,
                    "forms": [
                        form(
                            action_field(
                                "source", "From", "choice", required=True, choices=_IMPORT_SOURCES
                            )
                        )
                    ],
                }
            )
            if state.import_preview:
                preview = state.import_preview
                actions.append(
                    {
                        "operation": "claude.import.apply",
                        "label": preview.label,
                        "target": preview.source,
                        "forms": [
                            form(
                                action_field(
                                    "review_id",
                                    "Reviewed import",
                                    "choice",
                                    required=True,
                                    choices=[preview.review_id],
                                )
                            )
                        ],
                    }
                )
        if worker.client.options.cli_path is not None:
            actions.append(
                {
                    "operation": _DAEMON_INSPECT,
                    "label": _DAEMON_LABEL,
                    "target": target,
                    "scope": "local provider account",
                    "forms": [form()],
                }
            )
            if worker.review_workspace:
                actions.extend(
                    {
                        "operation": operation,
                        "label": label,
                        "target": target,
                        "scope": "local Claude background sessions",
                        "forms": [form()],
                    }
                    for operation, label in (
                        (_claude_background.INSPECT, "Inspect Claude background sessions"),
                        (_claude_background.FORK, "Fork into Claude background session"),
                    )
                )
            if selected := state.daemon_selection:
                operations = (
                    (_DAEMON_START,) if selected.pid is None else (_DAEMON_STOP, _DAEMON_REAP)
                )
                for operation in operations:
                    label, key, confirmation = _DAEMON_EFFECTS[operation]
                    actions.append(
                        {
                            "operation": operation,
                            "label": label,
                            "target": selected.target,
                            "scope": f"Local Claude account {visible_text(selected.account)}",
                            "forms": [
                                form(
                                    action_field(
                                        key,
                                        confirmation,
                                        "boolean",
                                        required=True,
                                        mustBeTrue=True,
                                    )
                                )
                            ],
                            **({"current": f"PID {selected.pid}"} if selected.pid else {}),
                        }
                    )
        if worker.commands.get("recap", {}).get("builtin") is True:
            actions.append(
                {
                    "operation": "claude.recap",
                    "label": "Generate session recap",
                    "target": target,
                    "forms": [form()],
                }
            )
        if worker.commands.get("output-style", {}).get("builtin") is True:
            styles = info.get("available_output_styles")
            choices = (
                [s for s in styles if isinstance(s, str) and s] if isinstance(styles, list) else []
            )
            if choices:
                actions.append(
                    {
                        "operation": "claude.output_style.set",
                        "label": "Set project-local output style",
                        "target": target,
                        "current": state.output_style or info.get("output_style"),
                        "forms": [
                            form(
                                action_field(
                                    "style", "Style", "choice", required=True, choices=choices
                                )
                            )
                        ],
                    }
                )
        actions.extend(
            (
                {
                    "operation": "claude.directory.register",
                    "label": "Register a nested working directory",
                    "scope": "inside the current folder or a launch-added folder",
                    "target": target,
                    "forms": [form(action_field("path", "Nested directory", required=True))],
                },
                {
                    "operation": "claude.permissions.directory",
                    "label": "Change session directory access",
                    "target": target,
                    "forms": [
                        form(
                            action_field("path", "Directory", required=True),
                            action_field("enabled", "Grant access", "boolean", required=True),
                        )
                    ],
                },
                {
                    "operation": "claude.permissions.rule",
                    "label": "Change session permission rule",
                    "target": target,
                    "forms": [
                        form(
                            action_field("rule", "Rule", required=True),
                            action_field(
                                "behavior",
                                "Behavior",
                                "choice",
                                required=True,
                                choices=_PERMISSION_BEHAVIORS,
                            ),
                            action_field("enabled", "Add rule", "boolean", required=True),
                        )
                    ],
                },
                {
                    "operation": "claude.permissions.saved_read_deny",
                    "label": "Save user file-read deny for next session",
                    "target": target,
                    "forms": [
                        form(
                            action_field("rule", "Read rule", required=True),
                            action_field("enabled", "Add rule", "boolean", required=True),
                        )
                    ],
                },
                {
                    "operation": "claude.sandbox.mode",
                    "label": "Change session sandbox",
                    "target": target,
                    "forms": [
                        form(
                            action_field(
                                "mode", "Mode", "choice", required=True, choices=_SANDBOX_MODES
                            )
                        )
                    ],
                    **({"current": state.sandbox_override} if state.sandbox_override else {}),
                },
                {
                    "operation": "claude.plugins.inspect",
                    "label": "Inspect installed Claude plugins",
                    "target": target,
                    "forms": [form()],
                },
                {
                    "operation": "claude.plugins.reload",
                    "label": "Reload Claude plugins",
                    "target": target,
                    "forms": [form()],
                },
                {
                    "operation": "claude.hooks.command",
                    "label": "Change user command hook",
                    "target": target,
                    "forms": [
                        form(
                            action_field(
                                "event", "Event", "choice", required=True, choices=_HOOK_EVENTS
                            ),
                            action_field("matcher", "Matcher", required=True),
                            action_field("command", "Command", required=True),
                            action_field("enabled", "Add hook", "boolean", required=True),
                        )
                    ],
                },
            )
        )
        if worker.permits(_PLUGIN_PREVIEW):
            forms = []
            for operation, label in (
                (_MARKETPLACE_ADD, "Register a marketplace"),
                (_PLUGIN_INSTALL, "Install a plugin"),
            ):
                if scopes := _plugin_scopes(worker, operation):
                    fields = [action_field("path", "Absolute marketplace directory", required=True)]
                    if operation == _PLUGIN_INSTALL:
                        fields.append(
                            action_field("plugin", "Plugin ID (name@marketplace)", required=True)
                        )
                    fields.append(
                        action_field(
                            "scope", "Native scope", "choice", required=True, choices=scopes
                        )
                    )
                    forms.append(form(*fields, label=label))
            if forms:
                actions.append(
                    {
                        "operation": _PLUGIN_PREVIEW,
                        "label": "Review a local Claude plugin change",
                        "target": target,
                        "forms": forms,
                    }
                )
        if state.plugin_review:
            review_id, selection = state.plugin_review
            if selection.scope in _plugin_scopes(worker, selection.operation):
                actions.append(
                    {
                        "operation": selection.operation,
                        "label": selection.label,
                        "current": visible_text(selection.destination),
                        "target": target,
                        "forms": [
                            form(
                                action_field(
                                    "review_id",
                                    "Reviewed change",
                                    "choice",
                                    required=True,
                                    choices=[review_id],
                                ),
                                action_field(
                                    "confirm",
                                    "Apply reviewed change",
                                    "boolean",
                                    required=True,
                                    mustBeTrue=True,
                                ),
                            )
                        ],
                    }
                )
        if state.user_plugins:
            actions.append(
                {
                    "operation": "claude.plugins.toggle",
                    "label": "Set installed user plugin",
                    "target": target,
                    "forms": [
                        form(
                            action_field(
                                "plugin",
                                "User plugin",
                                "choice",
                                required=True,
                                choices=sorted(state.user_plugins),
                            ),
                            action_field("enabled", "Enabled", "boolean", required=True),
                        )
                    ],
                }
            )
        for operation, label in _MCP_MUTATIONS.items():
            choices = sorted(
                name
                for name, status in state.project_mcp.items()
                if status
                in (
                    {"connected", "disabled"}
                    if operation == "claude.mcp.toggle"
                    else {"connected", "failed"}
                )
            )
            if choices:
                fields = [
                    action_field(
                        "server", "Project server", "choice", required=True, choices=choices
                    )
                ]
                if operation == "claude.mcp.toggle":
                    fields.append(action_field("enabled", "Enabled", "boolean", required=True))
                actions.append(
                    {
                        "operation": operation,
                        "label": label,
                        "target": target,
                        "forms": [form(*fields)],
                    }
                )
        if models:
            choices = _qualified_models(worker, models)
            actions.append(
                {
                    "operation": "model.set",
                    "target": target,
                    "choices": list(choices),
                    "current": worker.model,
                    **(
                        {"reason": "No verified model change for the current settings"}
                        if not choices
                        else {}
                    ),
                }
            )
        actions.append(
            {
                "operation": "mode.set",
                "target": target,
                "choices": list(_MODES),
                "current": state.mode or info.get("current_permission_mode"),
            }
        )
        if effort:
            actions.append(
                {
                    "operation": "effort.set",
                    "target": target,
                    "choices": effort,
                    **({"current": state.effort} if state.effort is not None else {}),
                }
            )
        if worker.orchestration is not None:
            actions.append(
                {
                    "operation": "workflow.orchestration",
                    "target": target,
                    "current": "on" if worker.orchestration else "off",
                }
            )
        actions.append({"operation": "fork_conversation", "target": target})
        if "compact" in worker.commands:
            actions.append({"operation": "compact", "target": target})
        if state.rewind_enabled:
            actions.append({"operation": "rewind_conversation", "target": target})
        if state.file_checkpointing:
            actions.append({"operation": "rewind_files", "target": target})
            if state.rewind_enabled:
                actions.append({"operation": "rewind_both", "target": target})
    return actions


def observe(worker: ClaudeWorker, message: dict[str, Any]) -> None:
    """Observe the native stream in the existing reader, before ordinary routing."""
    if (
        message.get("session_id") != worker.thread_id
        or message.get("agent_id")
        or message.get("parent_tool_use_id")
    ):
        return
    if not message.get("isReplay"):
        if (
            message.get("type") == "system"
            and message.get("subtype") == "away_summary"
            and not (message.get("isMeta") or message.get("isSidechain") or message.get("teamName"))
            and _native_id(identifier := message.get("uuid"))
            and isinstance(summary := message.get("content"), str)
            and summary.strip()
        ):
            row = away_summary_block(worker.thread_id, identifier, summary)
            worker.terminal.show(row["visibleText"])
            worker.terminal.review_view.observe(row, retain=True, rendered=True)
        _observe_schedules(worker, message)
        if (
            message.get("type") == "result"
            and message.get("subtype") == "success"
            and type(turns := message.get("num_turns")) is int
            and turns > 0
            and _native_id(identifier := message.get("uuid"))
            and (speed := _fast_state(message)) is not None
        ):
            worker.claude_controls.fast_mode = speed
            worker.claude_controls.last_reported_fast_mode = {
                "result_id": identifier,
                "state": speed[0],
                "disabled_reason": speed[1],
            }
    pending = worker.claude_controls.compact
    if pending is None or pending.result.done():
        return
    kind = message.get("type")
    subtype = message.get("subtype")
    if kind == "command_lifecycle" and message.get("command_uuid") == pending.input_id:
        state = message.get("state")
        if state == "started":
            pending.started = True
        elif state in ("cancelled", "discarded", "refused"):
            pending.result.set_result("")
    elif kind == "system" and subtype == "init" and pending.started:
        pending.admitted = message.get("user_message_uuids") == [pending.input_id]
        pending.boundary = ""
    elif kind == "system" and subtype == "compact_boundary" and pending.admitted:
        boundary = message.get("uuid")
        metadata = message.get("compact_metadata") or {}
        if _native_id(boundary) and metadata.get("trigger") == "manual":
            pending.boundary = boundary
    elif kind == "result" and message.get("user_message_uuids") == [pending.input_id]:
        pending.result.set_result(
            pending.boundary if subtype == "success" and message.get("is_error") is False else ""
        )


def _observe_schedules(worker: ClaudeWorker, message: dict[str, Any]) -> None:
    state = worker.claude_controls
    pending = state.loop_start
    cancel = state.schedule_cancel
    kind, subtype = message.get("type"), message.get("subtype")
    if kind == "system" and subtype == "init":
        state.schedule_calls.clear()
        if cancel and not cancel.result.done():
            cancel.admitted = message.get("user_message_uuids") == [cancel.input_id]
        if pending:
            pending.admitted = message.get("user_message_uuids") == [pending.input_id]
            if pending.admitted:
                pending.receipts.clear()
    if kind == "result":
        state.schedule_calls.clear()
        if (
            cancel
            and not cancel.result.done()
            and message.get("user_message_uuids") == [cancel.input_id]
        ):
            cancel.result.set_result(
                cancel.receipt
                if cancel.admitted and subtype == "success" and message.get("is_error") is False
                else ""
            )
        if (
            pending
            and not pending.result.done()
            and message.get("user_message_uuids") == [pending.input_id]
        ):
            receipt = ""
            if pending.admitted and subtype == "success" and message.get("is_error") is False:
                if len(pending.receipts) == 1:
                    receipt = pending.receipts[0]
                elif (
                    not pending.interval
                    and not pending.receipts
                    and type(turns := message.get("num_turns")) is int
                    and turns > 0
                    and _native_id(message.get("uuid"))
                ):
                    # A self-paced iteration can finish without arming a wakeup.
                    receipt = message["uuid"]
            pending.result.set_result(receipt)
    if kind not in ("assistant", "user"):
        return
    content = (message.get("message") or {}).get("content")
    if not isinstance(content, list):
        return
    native = message.get("tool_use_result")
    for block in content:
        if not isinstance(block, dict):
            continue
        if kind == "assistant" and block.get("type") == "tool_use":
            name, ident, inputs = block.get("name"), block.get("id"), block.get("input")
            if isinstance(name, str) and name in _SCHEDULE_TOOLS and isinstance(ident, str):
                if isinstance(inputs, dict):
                    state.schedule_calls[ident] = name, inputs
        if kind != "user" or block.get("type") != "tool_result":
            continue
        ident = block.get("tool_use_id")
        call = state.schedule_calls.pop(ident, None) if isinstance(ident, str) else None
        if not call or block.get("is_error") is True or not isinstance(native, dict):
            continue
        name, inputs = call
        rows = worker.tasks.rows
        key = native.get("id")
        if name == "ScheduleWakeup":
            if pending and pending.admitted:
                receipt, scheduled = message.get("uuid"), native.get("scheduledFor")
                pending.receipts.append(
                    receipt
                    if not pending.interval
                    and _native_id(receipt)
                    and (
                        native.get("stopped") is True
                        and inputs.get("stop") is True
                        or _epoch_ms(scheduled)
                        and inputs.get("prompt") == "/loop " + pending.prompt
                    )
                    else ""
                )
        elif name == "CronList":
            jobs = native.get("jobs")
            if isinstance(jobs, list) and all(isinstance(job, dict) for job in jobs):
                for work_id in tuple(rows):
                    if rows[work_id]["kind"] == "schedule":
                        del rows[work_id]
                for job in jobs:
                    _project_cron(worker, job)
        elif isinstance(key, str) and _CRON_ID.fullmatch(key):
            if name == "CronDelete" and inputs.get("id") == key:
                if rows.get(key, {}).get("kind") == "schedule":
                    del rows[key]
                if (
                    cancel
                    and cancel.admitted
                    and cancel.target == key
                    and ident == cancel.tool_id
                    and _native_id(receipt := message.get("uuid"))
                ):
                    cancel.receipt = receipt
            if name == "CronCreate":
                confirmed = _project_cron(worker, {**native, "prompt": inputs.get("prompt")})
                if pending and pending.admitted:
                    receipt = message.get("uuid")
                    pending.receipts.append(
                        receipt
                        if pending.interval
                        and confirmed
                        and inputs.get("prompt") == pending.prompt
                        and _native_id(receipt)
                        else ""
                    )


def _epoch_ms(value: object) -> bool:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value < float("inf")
    )


def _project_cron(worker: ClaudeWorker, job: dict[str, Any]) -> bool:
    key, caption, cadence = job.get("id"), job.get("prompt"), job.get("humanSchedule")
    next_fire = job.get("nextFireAt")
    if (
        isinstance(key, str)
        and _CRON_ID.fullmatch(key)
        and isinstance(caption, str)
        and isinstance(cadence, str)
        and job.get("recurring") is True
        and type(job.get("durable")) is bool
        and _epoch_ms(next_fire)
    ):
        scope = "session-only" if job.get("durable") is False else "saved in project"
        worker.tasks.rows[key] = {
            "kind": "schedule",
            "id": key,
            "state": "scheduled",
            "label": visible_text(f"{cadence} ({scope}) · {caption}"),
        }
        return True
    return False


def _fast_state(native: dict[str, Any]) -> tuple[str, str | None] | None:
    speed, reason = native.get("fast_mode_state"), native.get("fast_mode_disabled_reason")
    if speed not in ("off", "on", "cooldown"):
        return None
    return speed, (
        reason if isinstance(reason, str) and re.fullmatch(r"[a-z_]{1,64}", reason) else None
    )


async def _request(worker: ClaudeWorker, subtype: str, **inputs: Any) -> tuple[str, dict[str, Any]]:
    # The SDK's receiver already demultiplexes replies. Supply our request ID
    # because its convenience method drops the acknowledged provider ID.
    query = worker.client._query
    if query is None:
        raise SdkUnavailable("Claude control connection is unavailable")
    identifier = str(uuid4())
    ready = asyncio.Event()
    query.pending_control_responses[identifier] = ready
    try:
        async with asyncio.timeout(60):
            await query.transport.write(
                json.dumps(
                    {
                        "type": "control_request",
                        "request_id": identifier,
                        "request": {"subtype": subtype, **inputs},
                    }
                )
                + "\n"
            )
            await ready.wait()
        reply = query.pending_control_results.get(identifier)
        if isinstance(reply, Exception):
            # The pinned SDK turns correlated native error replies into plain Exceptions.
            if subtype == "rewind_files" and not inputs.get("dry_run") and type(reply) is Exception:
                message = str(reply).removeprefix("Error: ")
                if _FILE_REWIND_NO_CHANGES.fullmatch(message):
                    return identifier, {"canRewind": False}
                if message == f"Failed to rewind: {_FILE_REWIND_COPYING}":
                    return identifier, {"canRewind": False, "backupsPending": True}
            raise SdkUnavailable("Claude declined or could not confirm the control")
        if (
            not isinstance(reply, dict)
            or reply.get("subtype") != "success"
            or reply.get("request_id") != identifier
            or not isinstance(reply.get("response", {}), dict)
        ):
            raise ProtocolDefect("Claude did not acknowledge the exact control request")
        return identifier, reply.get("response", {})
    except worker.sdk.ClaudeSDKError:
        raise SdkUnavailable("Claude control connection failed") from None
    finally:
        query.pending_control_responses.pop(identifier, None)
        query.pending_control_results.pop(identifier, None)


def _argument(arguments: dict[str, Any], name: str) -> str:
    value = arguments.get(name)
    if (
        arguments.keys() != {name}
        or not isinstance(value, str)
        or not value.strip()
        or "\0" in value
    ):
        raise InvalidAgentRequest(f"Expected a single {name} value")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise InvalidAgentRequest(f"Expected UTF-8 {name}") from None
    return value


def _native_id(value: object) -> TypeGuard[str]:
    try:
        return isinstance(value, str) and str(UUID(value)) == value
    except ValueError:
        return False


def _object(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ProtocolDefect(f"Claude did not report {key}")
    return value


def _rows(data: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = data.get(key)
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ProtocolDefect(f"Claude did not report {key}")
    return value


def _fields(data: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {
        key: value
        for key in keys
        if (value := data.get(key)) is not None
        and (type(value) in (bool, int, float) or isinstance(value, str) and len(value) <= 4096)
    }


def _mcp_rows(worker: ClaudeWorker, reply: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [_fields(row, "name", "scope", "status") for row in _rows(reply, "mcpServers")]
    names = [row.get("name") for row in rows]
    if not all(isinstance(name, str) and name for name in names) or any(
        not isinstance(row.get("status"), str) or row["status"] not in _MCP_STATES for row in rows
    ):
        raise ProtocolDefect("Claude did not report MCP connection identities and states")
    worker.claude_controls.project_mcp = {
        row["name"]: row["status"]
        for row in rows
        if row.get("scope") == "project" and names.count(row["name"]) == 1
    }
    return rows


def _inspection(worker: ClaudeWorker, subtype: str, reply: dict[str, Any]) -> object:
    # Publish only the fields used by the controls. Raw settings, MCP configs,
    # hook commands, and native diagnostic messages can carry credentials.
    if subtype == "get_settings":
        sources = _rows(reply, "sources")
        speed = worker.claude_controls.fast_mode or _fast_state(_info(worker))
        return {
            "applied": _fields(
                _object(reply, "applied"),
                "model",
                "effort",
                "effortAuto",
                "advisor",
                "ultracode",
                "apiProvider",
                "outsideFileToolReadsBlocked",
                "outsideFileToolWritesBlocked",
            ),
            "sources": [_fields(source, "source") for source in sources],
            "permissionMode": worker.claude_controls.mode
            or _info(worker).get("current_permission_mode"),
            "observed_fast_mode": {"state": speed[0], "disabled_reason": speed[1]}
            if speed
            else None,
            "last_reported_fast_mode": worker.claude_controls.last_reported_fast_mode,
        }
    if subtype == "list_permission_rules":
        state = _object(reply, "state")
        return {
            **_fields(state, "originalCwd", "managedOnly"),
            "workspaceDirectories": [
                _fields(row, "path", "source") for row in _rows(state, "workspaceDirectories")
            ],
            "rules": [
                {
                    **_fields(row, "behavior", "source", "editability", "notInEffect"),
                    "tool": str(row.get("rule", "")).split("(", 1)[0],
                }
                for row in _rows(state, "rules")
            ],
        }
    if subtype == "get_sandbox_dialog":
        return {
            **_fields(
                reply,
                "supported",
                "locked",
                "overrides_locked",
                "enabled",
                "enabled_in_settings",
                "mode",
                "auto_allow_available",
                "no_sandbox_allowed",
                "unsandboxed_fallback",
            ),
            "dependencyErrors": len(_object(reply, "dependencies").get("errors", [])),
        }
    if subtype == "get_hooks_listing":
        return {
            "events": [_fields(row, "name", "hookCount") for row in _rows(reply, "events")],
            "hooks": [
                _fields(row, "event", "matcher", "source", "type") for row in _rows(reply, "hooks")
            ],
            "policy": _fields(
                _object(reply, "policy"),
                "disabledByPolicy",
                "managedOnly",
                "pluginOnly",
                "allDisabled",
                "policyHookCount",
            ),
        }
    if subtype == "get_context_usage":
        return {
            **_fields(
                reply,
                "model",
                "totalTokens",
                "maxTokens",
                "rawMaxTokens",
                "percentage",
                "autoCompactThreshold",
                "isAutoCompactEnabled",
            ),
            "categories": [_fields(row, "name", "tokens") for row in _rows(reply, "categories")],
        }
    if subtype == "get_usage":
        report = {
            "session": _fields(
                _object(reply, "session"),
                "total_cost_usd",
                "total_api_duration_ms",
                "total_duration_ms",
                "total_lines_added",
                "total_lines_removed",
            ),
            **_fields(reply, "subscription_type", "rate_limits_available"),
        }
        if reply.get("rate_limits_available") is True:
            limits = _object(reply, "rate_limits")
            report["rate_limits"] = {
                name: _fields(window, "utilization", "resets_at")
                for name in ("five_hour", "seven_day", "seven_day_opus", "seven_day_sonnet")
                if isinstance(window := limits.get(name), dict)
            }
        return report
    if subtype == "mcp_status":
        return _mcp_rows(worker, reply)
    if subtype == "get_chrome_dialog":
        keys = (
            "allowed",
            "subscriber",
            "wsl",
            "installed",
            "connected",
            "enabled_by_default",
            "at_startup",
        )
        if any(type(reply.get(key)) is not bool for key in keys):
            raise ProtocolDefect("Claude did not report its Chrome connection and settings")
        worker.claude_controls.chrome_default = (
            reply["enabled_by_default"]
            if reply["allowed"] and reply["subscriber"] and not reply["wsl"]
            else None
        )
        worker.claude_controls.chrome_setup = (
            worker.claude_controls.chrome_default is not None and not reply["installed"]
        )
        return {key: reply[key] for key in keys}
    if subtype == "get_status":
        sections = []
        for section in _rows(reply, "sections"):
            rows = [
                _fields(row, "label", "value")
                for row in _rows(section, "rows")
                if row.get("label")
                in (
                    "Version",
                    "Session ID",
                    "Session kind",
                    "cwd",
                    "Model",
                    "Setting sources",
                )
            ]
            sections.append({**_fields(section, "title"), "rows": rows})
        return {"sections": sections}
    if subtype == "get_binary_version":
        return _fields(reply, "version", "buildTime")
    if isinstance(cost := reply.get("text"), str) and 0 < len(cost) <= 4096:
        return cost
    raise ProtocolDefect("Claude did not report its session cost")


@contextmanager
def _confirm_mutation(worker: ClaudeWorker):
    try:
        yield
    except (asyncio.CancelledError, TimeoutError, ProtocolDefect, SdkUnavailable):
        worker.connected = False
        raise


async def _change_workspace(worker: ClaudeWorker, arguments: dict[str, Any]) -> str:
    from ._claude_trust import workspace_trusted

    value = _argument(arguments, "cwd")
    if (
        not Path(value).is_absolute()
        or len(os.fsencode(value)) > 4096
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise InvalidAgentRequest("Expected an absolute working directory")
    try:
        destination = Path(value).resolve(strict=True)
    except (OSError, RuntimeError):
        raise InvalidAgentRequest("The working directory is unavailable") from None
    if not destination.is_dir() or destination == worker.cwd:
        raise InvalidAgentRequest("Choose a different working directory")
    if not await asyncio.to_thread(workspace_trusted, destination):
        raise AgentRuntimeError("Claude requires workspace trust", code="workspace_trust_required")
    saved = await asyncio.to_thread(worker.sdk.get_session_info, worker.thread_id, str(worker.cwd))
    if saved is None or saved.session_id != worker.thread_id:
        raise AgentRuntimeError(
            "Claude has no saved conversation yet", code="conversation_not_saved"
        )
    locate = worker.history.locate
    source = await asyncio.to_thread(locate, worker.thread_id, str(worker.cwd))
    existing = await asyncio.to_thread(locate, worker.thread_id, str(destination))
    if source is None or existing is not None and existing != source:
        raise UnsupportedCapability("Claude has an ambiguous conversation location")
    if not worker.connected or not worker.permits("claude.cwd.set") or not _idle(worker):
        raise UnsupportedCapability("The Claude conversation changed")
    worker.workspace_confirmed = False
    with _confirm_mutation(worker):
        identifier, reply = await _request(worker, "set_cwd", path=str(destination))
        if reply.get("status") == "needs_trust" and reply.get("directory") == str(destination):
            worker.workspace_confirmed = True
            raise AgentRuntimeError(
                "Claude requires workspace trust", code="workspace_trust_required"
            )
        if (
            reply.get("status") != "ok"
            or reply.get("cwd") != str(destination)
            or reply.get("changed") is not True
            or reply.get("transcript_relocated") is not True
        ):
            raise ProtocolDefect("Claude did not confirm the working directory move")
        try:
            journal = await asyncio.to_thread(locate, worker.thread_id, str(destination))
            if journal is None or await asyncio.to_thread(
                saved_workspace, journal, worker.thread_id, None
            ) != str(destination):
                raise SessionMismatch("Claude did not save the new conversation location")
            # Destination project settings can change the effective qualification tuple.
            await worker._load_settings()
            await worker._refresh_workspace(destination)
        except (SessionMismatch, OSError, worker.sdk.ClaudeSDKError):
            raise ProtocolDefect("Claude did not confirm the saved working directory") from None
        worker.claude_controls.project_mcp.clear()
        worker.claude_controls.import_preview = None
        worker.claude_controls.plugin_review = None
        worker.claude_controls.output_style = None
    return identifier


async def _mcp_mutation(worker: ClaudeWorker, operation: str, arguments: dict[str, Any]) -> str:
    toggle = operation == "claude.mcp.toggle"
    enabled = arguments.get("enabled")
    if toggle and (arguments.keys() != {"server", "enabled"} or type(enabled) is not bool):
        raise InvalidAgentRequest("Expected a project server and a boolean enabled value")
    server = _argument({"server": arguments.get("server")} if toggle else arguments, "server")
    if server not in worker.claude_controls.project_mcp:
        raise UnsupportedCapability("Inspect MCP connections before choosing a project server")
    _, before = await _request(worker, "mcp_status")
    _mcp_rows(worker, before)
    current = worker.claude_controls.project_mcp.get(server)
    expected = "connected" if enabled is not False else "disabled"
    valid = (
        current == ("disabled" if enabled else "connected")
        if toggle
        else current in ("connected", "failed")
    )
    if not valid or not worker.connected or not worker.permits(operation) or not _idle(worker):
        raise UnsupportedCapability("The Claude MCP connection changed")
    with _confirm_mutation(worker):
        identifier, _ = await _request(
            worker,
            "mcp_toggle" if toggle else "mcp_reconnect",
            serverName=server,
            **({"enabled": enabled} if toggle else {}),
        )
        _, after = await _request(worker, "mcp_status")
        _mcp_rows(worker, after)
        if worker.claude_controls.project_mcp.get(server) != expected:
            raise ProtocolDefect("Claude did not confirm the requested MCP connection state")
    return identifier


async def _flags(worker: ClaudeWorker, section: str) -> dict[str, Any]:
    _, settings = await _request(worker, "get_settings")
    for source in _rows(settings, "sources"):
        if source.get("source") == "flagSettings":
            flags = _object(source, "settings").get(section, {})
            if not isinstance(flags, dict):
                raise ProtocolDefect(f"Claude did not report flag settings for {section}")
            return flags
    return {}


async def _register_directory(worker: ClaudeWorker, arguments: dict[str, Any]) -> str:
    value = _argument(arguments, "path")
    try:
        path = Path(value)
        if not path.is_absolute():
            raise ValueError
        path = path.resolve(strict=True)
        if not path.is_dir():
            raise ValueError
    except (OSError, RuntimeError, ValueError):
        raise InvalidAgentRequest("Expected an existing absolute nested directory") from None

    def matches(directory: object, selection: Path) -> bool:
        if not isinstance(directory, str) or not (reported := Path(directory)).is_absolute():
            return False
        try:
            return reported.samefile(selection)
        except (OSError, ValueError):
            return False

    _, before = await _request(worker, "list_permission_rules")
    state = _object(before, "state")
    directories = _rows(state, "workspaceDirectories")
    cwd = worker.review_workspace
    if not cwd or state.get("originalCwd") != cwd:
        raise UnsupportedCapability("Claude did not confirm the current working directory")
    roots = {cwd} | {
        row["path"]
        for row in directories
        if row.get("source") == "cliArg" and isinstance(row.get("path"), str)
    }
    if any(matches(row.get("path"), path) for row in directories) or not any(
        matches(root, parent) for parent in path.parents for root in roots
    ):
        raise UnsupportedCapability("Choose an unregistered directory inside a launch workspace")
    if not worker.connected or not worker.permits("claude.directory.register") or not _idle(worker):
        raise UnsupportedCapability("Claude cannot register the directory now")
    with _confirm_mutation(worker):
        identifier, result = await _request(
            worker,
            "register_repo_root",
            directory=str(path),
            reload_claude_md=True,
            reload_skills=True,
        )
        _, after = await _request(worker, "list_permission_rules")
        if not matches(result.get("directory"), path) or not any(
            row.get("source") == "session" and matches(row.get("path"), path)
            for row in _rows(_object(after, "state"), "workspaceDirectories")
        ):
            raise ProtocolDefect("Claude did not confirm the registered directory")
    return identifier


async def _change_permissions(
    worker: ClaudeWorker, operation: str, arguments: dict[str, Any]
) -> str:
    directory = operation == "claude.permissions.directory"
    name = "path" if directory else "rule"
    required = {name, "enabled"} if directory else {name, "enabled", "behavior"}
    enabled = arguments.get("enabled")
    behavior = arguments.get("behavior", "")
    if (
        arguments.keys() != required
        or type(enabled) is not bool
        or not isinstance(behavior, str)
        or not (directory or behavior in _PERMISSION_BEHAVIORS)
    ):
        raise InvalidAgentRequest("Expected one session permission change")
    key = "additionalDirectories" if directory else behavior
    value = _argument({name: arguments.get(name)}, name)
    if len(value) > 4096 or value != value.strip() or "\n" in value:
        raise InvalidAgentRequest("Expected one directory or rule")
    if directory:
        try:
            path = Path(value)
            if not path.is_absolute() or enabled and not path.is_dir():
                raise ValueError
            value = str(path.resolve())
        except (OSError, RuntimeError, ValueError):
            raise InvalidAgentRequest("Expected an absolute Claude working directory") from None
    flags = await _flags(worker, "permissions")
    items = flags.get(key, [])
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        raise ProtocolDefect("Claude did not report current session permissions")
    _, before = await _request(worker, "list_permission_rules")

    def observed(reply: dict[str, Any]) -> bool:
        state = _object(reply, "state")
        if directory:
            return any(row.get("path") == value for row in _rows(state, "workspaceDirectories"))
        return any(
            row.get("source") == "flagSettings"
            and row.get("behavior") == key
            and row.get("rule") == value
            and row.get("notInEffect") is not True
            for row in _rows(state, "rules")
        )

    if (
        (value in items) == enabled
        or observed(before) == enabled
        or _object(before, "state").get("managedOnly") is not False
        or not worker.connected
        or not worker.permits(operation)
        or not _idle(worker)
    ):
        raise UnsupportedCapability("Claude cannot apply that exact session permission change")
    update = [*items, value] if enabled else [item for item in items if item != value]
    with _confirm_mutation(worker):
        identifier, _ = await _request(
            worker, "apply_flag_settings", settings={"permissions": {**flags, key: update}}
        )
        _, after = await _request(worker, "list_permission_rules")
        if observed(after) != enabled:
            raise ProtocolDefect("Claude did not confirm the requested session permission change")
    return identifier


async def _change_saved_read_deny(worker: ClaudeWorker, arguments: dict[str, Any]) -> str:
    operation = "claude.permissions.saved_read_deny"
    enabled = arguments.get("enabled")
    if arguments.keys() != {"rule", "enabled"} or type(enabled) is not bool:
        raise InvalidAgentRequest("Expected one Read rule and a boolean enabled value")
    rule = _argument({"rule": arguments["rule"]}, "rule")
    if len(rule) > 4096 or not _READ_RULE.fullmatch(rule):
        raise InvalidAgentRequest("Expected one native Read rule")

    def saved_denies(settings: dict[str, Any]) -> list[str]:
        for row in _rows(settings, "sources"):
            if row.get("source") != "userSettings":
                continue
            permissions = _object(row, "settings").get("permissions", {})
            denies = permissions.get("deny", []) if isinstance(permissions, dict) else None
            if not isinstance(denies, list) or not all(isinstance(item, str) for item in denies):
                raise ProtocolDefect("Claude did not report saved user deny rules")
            return denies
        return []

    _, before = await _request(worker, "get_settings")
    rules = saved_denies(before)
    _, policy = await _request(worker, "list_permission_rules")
    if (
        rules.count(rule) != (0 if enabled else 1)
        or _object(policy, "state").get("managedOnly") is not False
        or not worker.connected
        or not worker.permits(operation)
        or not _idle(worker)
    ):
        raise UnsupportedCapability("Claude cannot apply that exact saved user rule change")
    payload = (
        {"op": "add", "destination": "userSettings", "behavior": "deny", "rules": [rule]}
        if enabled
        else {"op": "remove", "source": "userSettings", "behavior": "deny", "rule": rule}
    )
    expected = [*rules, rule] if enabled else [item for item in rules if item != rule]
    with _confirm_mutation(worker):
        result = await _cli_json(worker, "edit-permission-rules", "--json", payload=payload)
        if (
            not isinstance(result, dict)
            or result.get("ok") is not True
            or result.get("stored") != ([rule] if enabled else [])
        ):
            raise ProtocolDefect("Claude did not confirm the saved user rule write")
        identifier, after = await _request(worker, "get_settings")
        # Read the saved source here. The live permission snapshot can remain
        # unchanged until another native session starts.
        if saved_denies(after) != expected:
            raise ProtocolDefect("Claude did not report the exact saved user rule change")
    return identifier


async def _change_sandbox(worker: ClaudeWorker, arguments: dict[str, Any]) -> str:
    operation = "claude.sandbox.mode"
    mode = _argument(arguments, "mode")
    if mode not in _SANDBOX_MODES:
        raise InvalidAgentRequest("Claude did not advertise that sandbox mode")
    _, previous = await _request(worker, "get_sandbox_dialog")
    flags = await _flags(worker, "sandbox")
    prior_override = worker.claude_controls.sandbox_override
    if (
        previous.get("supported") is not True
        or previous.get("mode") == mode
        or previous.get("locked") is not False
        and (prior_override != previous.get("mode") or previous.get("policy_origins") != [])
        or mode == "disabled"
        and previous.get("no_sandbox_allowed") is not True
        or mode == "regular"
        and _object(previous, "dependencies").get("errors") != []
        or not worker.connected
        or not worker.permits(operation)
        or not _idle(worker)
    ):
        raise UnsupportedCapability("Claude cannot apply that sandbox mode in this session")
    enabled = mode == "regular"
    with _confirm_mutation(worker):
        identifier, _ = await _request(
            worker,
            "apply_flag_settings",
            settings={"sandbox": {**flags, "enabled": enabled, "autoAllowBashIfSandboxed": False}},
        )
        _, after = await _request(worker, "get_sandbox_dialog")
        if after.get("mode") != mode or after.get("enabled") is not enabled:
            raise ProtocolDefect("Claude did not confirm the requested sandbox mode")
        worker.claude_controls.sandbox_override = mode
    return identifier


async def _reload_plugins(worker: ClaudeWorker) -> tuple[str, list[dict[str, Any]]]:
    identifier, reply = await _request(
        worker, "reload_plugins", refuse_if_busy=True, hold_on_cache_impact=True
    )
    if reply.get("held") is True:
        raise UnsupportedCapability("Claude held plugin reload because its tool cache would change")
    if type(reply.get("error_count")) is not int or reply["error_count"] != 0:
        raise ProtocolDefect("Claude reported plugin reload errors")
    plugins = _rows(reply, "plugins")
    commands = _rows(reply, "commands")
    _mcp_rows(worker, reply)
    worker.replace_commands(commands)
    return identifier, [_fields(row, "source", "name", "version") for row in plugins]


async def _cli_json(
    worker: ClaudeWorker, *arguments: str, payload: dict[str, Any] | None = None
) -> Any:
    # Match the running SDK's installation, project and selected profile.
    options = worker.client.options
    try:
        result = await asyncio.to_thread(
            subprocess.run,
            [str(options.cli_path), *arguments],
            cwd=worker.cwd,
            env={**os.environ, **options.env},
            stdin=subprocess.DEVNULL if payload is None else None,
            input=None if payload is None else json.dumps(payload).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=True,
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise SdkUnavailable("Claude could not confirm the scoped CLI operation") from None


def _daemon_summary(worker: ClaudeWorker) -> tuple[str, _claude_daemon.Selection | None]:
    options = worker.client.options
    environment = {**os.environ, **options.env, "NO_COLOR": "1"}
    profile = Path(environment.get("CLAUDE_CONFIG_DIR", ""))
    try:
        result = subprocess.run(
            [str(options.cli_path), "daemon", "status"],
            cwd=worker.cwd,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise SdkUnavailable("Claude local supervisor observation unavailable") from None
    socket_dir = re.search(r"^ *sock dir: +(.+)$", result.stdout, re.M)
    matches_profile = (
        socket_dir is not None
        and Path(socket_dir[1]) == _claude_daemon.control_path(profile).parent
    )
    if (
        result.returncode == 1
        and result.stdout.startswith("not running\n")
        and re.search(r"^  control\.sock: unreachable \(connect ENOENT ", result.stdout, re.M)
    ):
        return (
            "Supervisor not running.",
            _claude_daemon.select(profile, None) if matches_profile else None,
        )
    if result.returncode == 0 and re.search(r"^  control\.sock: reachable$", result.stdout, re.M):
        pid = re.search(r"^pid: +([1-9][0-9]*)$", result.stdout, re.M)
        version = re.search(r"^version: +(\d+\.\d+\.\d+)$", result.stdout, re.M)
        if pid and version:
            selection = (
                _claude_daemon.select(profile, int(pid[1]))
                if matches_profile and version[1] == _VERSION
                else None
            )
            return f"Supervisor running · Claude {version[1]} · PID {pid[1]}.", selection
    raise SdkUnavailable("Claude local supervisor observation unavailable")


def _plugin_manifest(path: Path, root: Path) -> tuple[dict[str, Any], bytes]:
    if not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
        raise ValueError
    with path.open("rb") as manifest:
        data = manifest.read(_MAX_FINAL_TEXT_BYTES + 1)
    value = json.loads(data)
    if len(data) > _MAX_FINAL_TEXT_BYTES or not isinstance(value, dict):
        raise ValueError
    return value, hashlib.sha256(data).digest()


def _plugin_selection(
    path: str, plugin: str, scope: str, account: Path, workspace: Path
) -> _PluginSelection:
    try:
        source = Path(path)
        if not source.is_absolute() or len(os.fsencode(path)) > 4096 or not source.is_dir():
            raise ValueError
        source = source.resolve(strict=True)
        account = account.resolve()
        workspace = workspace.resolve(strict=True)
        manifest, digest = _plugin_manifest(source / ".claude-plugin/marketplace.json", source)
        name = manifest.get("name")
        if not isinstance(name, str) or not _PLUGIN_ID.fullmatch(f"plugin@{name}"):
            raise ValueError
        if not plugin:
            return _PluginSelection(source, name, scope, account, workspace, digest)
        plugin_name, _, marketplace = plugin.partition("@")
        entries = manifest.get("plugins")
        if marketplace != name or not isinstance(entries, list):
            raise ValueError
        matches = [
            row for row in entries if isinstance(row, dict) and row.get("name") == plugin_name
        ]
        if len(matches) != 1:
            raise ValueError
        entry = matches[0]
        relative = entry.get("source")
        if (
            not isinstance(relative, str)
            or (relative != "." and not relative.startswith("./"))
            or entry.get("dependencies")
        ):
            raise ValueError
        folder = (source / relative).resolve(strict=True)
        if (
            (folder == source and relative not in (".", "./"))
            or not folder.is_relative_to(source)
            or not folder.is_dir()
        ):
            raise ValueError
        plugin_file = folder / ".claude-plugin/plugin.json"
        plugin_digest = b""
        if plugin_file.exists() or plugin_file.is_symlink():
            metadata, plugin_digest = _plugin_manifest(plugin_file, folder)
            if metadata.get("name", plugin_name) != plugin_name or metadata.get("dependencies"):
                raise ValueError
        return _PluginSelection(
            source, name, scope, account, workspace, digest, plugin, folder, plugin_digest
        )
    except (OSError, RuntimeError, ValueError):
        raise InvalidAgentRequest(
            "Choose an exact local marketplace and a local plugin without dependencies"
        ) from None


async def _marketplace_rows(worker: ClaudeWorker) -> list[dict[str, Any]]:
    results = await _cli_json(worker, "plugin", "marketplace", "list", "--json")
    return _rows({"marketplaces": results}, "marketplaces")


def _native_directory_matches(value: object, directory: Path) -> bool:
    if not isinstance(value, str) or not (path := Path(value)).is_absolute():
        return False
    try:
        return path.resolve(strict=True) == directory
    except (OSError, RuntimeError, ValueError):
        return False


def _marketplace_matches(row: dict[str, Any], selection: _PluginSelection) -> bool:
    return (
        row.get("name") == selection.marketplace
        and row.get("source") == "directory"
        and _native_directory_matches(row.get("path"), selection.path)
        and _native_directory_matches(row.get("installLocation"), selection.path)
    )


async def _plugin_rows(worker: ClaudeWorker) -> list[dict[str, Any]]:
    return _rows({"plugins": await _cli_json(worker, "plugin", "list", "--json")}, "plugins")


def _plugin_at_scope(row: dict[str, Any], selection: _PluginSelection) -> bool:
    return (
        row.get("id") == selection.plugin
        and row.get("scope") == selection.scope
        and row.get("projectPath")
        == (None if selection.scope == "user" else str(selection.workspace))
    )


async def _check_plugin_selection(worker: ClaudeWorker, selection: _PluginSelection) -> None:
    marketplaces = await _marketplace_rows(worker)
    matches = [row for row in marketplaces if row.get("name") == selection.marketplace]
    if selection.plugin:
        if len(matches) != 1 or not _marketplace_matches(matches[0], selection):
            raise UnsupportedCapability("Register the selected local marketplace first")
        if any(_plugin_at_scope(row, selection) for row in await _plugin_rows(worker)):
            raise UnsupportedCapability("The plugin already exists at the selected scope")
    elif matches or any(
        row.get("source") == "directory"
        and _native_directory_matches(row.get("path"), selection.path)
        for row in marketplaces
    ):
        raise UnsupportedCapability("The marketplace name or path is already registered")


async def _preview_plugin(worker: ClaudeWorker, arguments: dict[str, Any]) -> str:
    worker.claude_controls.plugin_review = None
    if arguments.keys() not in ({"path", "scope"}, {"path", "scope", "plugin"}):
        raise InvalidAgentRequest("Expected a marketplace path and native scope")
    path = _argument({"path": arguments["path"]}, "path")
    if any(ord(char) < 32 or ord(char) == 127 for char in path):
        raise InvalidAgentRequest("Expected an absolute local marketplace directory")
    plugin = _argument({"plugin": arguments["plugin"]}, "plugin") if "plugin" in arguments else ""
    if plugin and not _PLUGIN_ID.fullmatch(plugin):
        raise InvalidAgentRequest("Expected the exact name@marketplace plugin ID")
    scope = _argument({"scope": arguments["scope"]}, "scope")
    operation = _PLUGIN_INSTALL if plugin else _MARKETPLACE_ADD
    if scope not in _plugin_scopes(worker, operation):
        raise UnsupportedCapability("Claude did not qualify this plugin scope")
    account, _ = _claude_import.account_paths(worker)
    selection = await asyncio.to_thread(_plugin_selection, path, plugin, scope, account, worker.cwd)
    await _check_plugin_selection(worker, selection)
    identifier, _ = await _request(worker, "get_settings")
    report = f"{selection.label}\nMarketplace directory · {selection.path}\n{selection.destination}"
    if selection.plugin_path:
        report += f"\nPlugin directory · {selection.plugin_path}\nLoads on next session start or native plugin reload."
    worker._show_output(visible_text(report))
    worker.claude_controls.plugin_review = identifier, selection
    return identifier


async def _apply_plugin_selection(
    worker: ClaudeWorker, operation: str, arguments: dict[str, Any]
) -> str:
    if arguments.keys() != {"review_id", "confirm"} or arguments["confirm"] is not True:
        raise InvalidAgentRequest("Confirm the reviewed plugin change")
    state = worker.claude_controls
    review = state.plugin_review
    if review is None or (review[0], review[1].operation) != (arguments["review_id"], operation):
        raise UnsupportedCapability("Review the plugin change again")
    state.plugin_review = None
    selection = review[1]
    await _check_plugin_selection(worker, selection)
    account, _ = _claude_import.account_paths(worker)
    try:
        current = await asyncio.to_thread(
            _plugin_selection,
            str(selection.path),
            selection.plugin,
            selection.scope,
            account,
            worker.cwd,
        )
    except InvalidAgentRequest:
        raise UnsupportedCapability("The reviewed plugin source changed") from None
    if current != selection:
        raise UnsupportedCapability("The reviewed plugin source or destination changed")
    scope = selection.scope
    if not worker.connected or not _idle(worker) or scope not in _plugin_scopes(worker, operation):
        raise UnsupportedCapability("Claude no longer qualifies the reviewed plugin change")

    with _confirm_mutation(worker):
        plugins = None
        if selection.plugin:
            result = await _cli_json(
                worker, "plugin", "install", "--scope", scope, "--json", selection.plugin
            )
            if (
                not isinstance(result, dict)
                or result.get("command") != "install"
                or result.get("outcome") != "ok"
                or result.get("plugin") != selection.plugin
                or result.get("pluginId") != selection.plugin
                or result.get("scope") != scope
            ):
                raise ProtocolDefect("Claude did not acknowledge the exact plugin install")
            assert selection.plugin_path is not None
            plugins = await _plugin_rows(worker)
            matches = [row for row in plugins if _plugin_at_scope(row, selection)]
            if (
                len(matches) != 1
                or not _native_directory_matches(
                    matches[0].get("readFromFolder"), selection.plugin_path
                )
                or matches[0].get("enabled") is not True
            ):
                raise ProtocolDefect(
                    "Claude did not confirm the enabled plugin at the selected scope and source"
                )
            report = f"Installed and enabled {selection.plugin}\n{selection.destination}\nLoads on next session start or native plugin reload."
        else:
            result = await _cli_json(
                worker,
                "plugin",
                "marketplace",
                "add",
                "--scope",
                scope,
                "--json",
                str(selection.path),
            )
            if (
                not isinstance(result, dict)
                or result.get("command") != "marketplace-add"
                or result.get("outcome") != "ok"
                or result.get("marketplace") != selection.marketplace
                or result.get("message")
                != f"Successfully added marketplace: {selection.marketplace} (declared in {scope} settings)"
            ):
                raise ProtocolDefect("Claude did not acknowledge the exact marketplace and scope")
            matches = [
                row
                for row in await _marketplace_rows(worker)
                if row.get("name") == selection.marketplace
            ]
            if len(matches) != 1 or not _marketplace_matches(matches[0], selection):
                raise ProtocolDefect("Claude did not confirm the registered marketplace path")
            report = f"Registered marketplace {selection.marketplace}\nMarketplace directory · {selection.path}\n{selection.destination}"
        identifier, settings = await _request(worker, "get_settings")
        if plugins is not None:
            _installed_plugins(worker, settings, plugins)
    worker._show_output(visible_text(report))
    return identifier


def _installed_plugins(
    worker: ClaudeWorker, settings: dict[str, Any], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    user = next(
        (
            _object(row, "settings")
            for row in _rows(settings, "sources")
            if row.get("source") == "userSettings"
        ),
        {},
    )
    enabled = user.get("enabledPlugins", {})
    if not isinstance(enabled, dict):
        raise ProtocolDefect("Claude did not report user plugin settings")
    worker.claude_controls.user_plugins = {
        plugin: row["enabled"]
        for row in rows
        if isinstance(plugin := row.get("id"), str)
        and _PLUGIN_ID.fullmatch(plugin)
        and row.get("scope") == "user"
        and type(row.get("enabled")) is bool
        and enabled.get(plugin) is row["enabled"]
        and sum(other.get("id") == plugin for other in rows) == 1
    }
    return [_fields(row, "id", "scope", "version", "enabled") for row in rows]


async def _toggle_plugin(worker: ClaudeWorker, arguments: dict[str, Any]) -> str:
    operation = "claude.plugins.toggle"
    enabled = arguments.get("enabled")
    if arguments.keys() != {"plugin", "enabled"} or type(enabled) is not bool:
        raise InvalidAgentRequest("Expected an installed user plugin and a boolean enabled value")
    plugin = _argument({"plugin": arguments.get("plugin")}, "plugin")
    if plugin not in worker.claude_controls.user_plugins:
        raise UnsupportedCapability("Inspect installed plugins before selecting a user plugin")
    _, settings = await _request(worker, "get_settings")
    _installed_plugins(worker, settings, await _plugin_rows(worker))
    if (
        worker.claude_controls.user_plugins.get(plugin) is not (not enabled)
        or not worker.connected
        or not worker.permits(operation)
        or not _idle(worker)
    ):
        raise UnsupportedCapability("The installed user plugin changed")
    verb = "enable" if enabled else "disable"
    with _confirm_mutation(worker):
        result = await _cli_json(worker, "plugin", verb, "--scope", "user", "--json", plugin)
        if (
            not isinstance(result, dict)
            or result.get("pluginId") != plugin
            or result.get("scope") != "user"
        ):
            raise ProtocolDefect("Claude did not confirm the exact user plugin")
        try:
            identifier, active = await _reload_plugins(worker)
        except UnsupportedCapability:
            # The account write already happened, but the session is still on
            # its previous plugin set.
            raise ProtocolDefect("Claude changed the user plugin but held session reload") from None
        _, settings = await _request(worker, "get_settings")
        _installed_plugins(worker, settings, await _plugin_rows(worker))
        if (
            worker.claude_controls.user_plugins.get(plugin) is not enabled
            or any(row.get("source") == plugin for row in active) is not enabled
        ):
            raise ProtocolDefect("Claude did not confirm user plugin activation")
    return identifier


async def _change_hook(worker: ClaudeWorker, arguments: dict[str, Any]) -> str:
    operation = "claude.hooks.command"
    enabled = arguments.get("enabled")
    if arguments.keys() != {"event", "matcher", "command", "enabled"} or type(enabled) is not bool:
        raise InvalidAgentRequest("Expected an event, matcher, command and boolean enabled value")
    event, matcher, command = (
        _argument({key: arguments[key]}, key) for key in ("event", "matcher", "command")
    )
    if event not in _HOOK_EVENTS or len(matcher) > 1024 or len(command) > 4096:
        raise InvalidAgentRequest("Claude did not qualify that user command hook")
    config = {"type": "command", "command": command}
    scope = "userSettings"

    def count(reply: dict[str, Any]) -> int:
        return sum(
            row.get("source") == scope
            and row.get("event") == event
            and row.get("editable") == {"matcher": matcher, "config": config}
            for row in _rows(reply, "hooks")
        )

    _, before = await _request(worker, "get_hooks_listing")
    policy = _object(before, "policy")
    if (
        any(
            policy.get(key) is not False
            for key in ("disabledByPolicy", "managedOnly", "pluginOnly", "allDisabled")
        )
        or count(before) != (0 if enabled else 1)
        or not worker.connected
        or not worker.permits(operation)
        or not _idle(worker)
    ):
        raise UnsupportedCapability("Claude cannot apply that exact user hook change")
    selection = {"event": event, "matcher": matcher}
    hook = {"op": "add" if enabled else "remove", "source": scope, **selection}
    with _confirm_mutation(worker):
        result = await _cli_json(
            worker,
            "edit-hook",
            "--json",
            payload={**hook, "hook": config}
            if enabled
            else {**hook, "target": {**selection, "hook": config}},
        )
        if not isinstance(result, dict) or result.get("ok") is not True:
            raise ProtocolDefect("Claude did not confirm the user hook settings write")
        if not enabled:
            try:
                await _reload_plugins(worker)
            except UnsupportedCapability:
                raise ProtocolDefect(
                    "Claude changed user settings but held the hook refresh"
                ) from None
        async with asyncio.timeout(5):
            while True:
                identifier, after = await _request(worker, "get_hooks_listing")
                if count(after) == int(enabled):
                    break
                await asyncio.sleep(0.15)
    return identifier


async def _fork(worker: ClaudeWorker) -> str:
    source = worker.thread_id
    cwd = str(worker.cwd)

    def fork() -> str:
        # Use the provider's local SDK session API. The same-named stream
        # request creates Remote Control sessions and is unavailable locally.
        before = worker.sdk.get_session_messages(source, cwd)
        if not before:
            raise UnsupportedCapability("Claude has no saved conversation to fork")
        tip = None
        if checkpoint := worker.history.fork_tip():
            (tip,) = checkpoint
            if tip is None:
                raise UnsupportedCapability("Claude has no retained conversation to fork")
            for index, row in enumerate(before):
                if row.uuid == tip:
                    before = before[: index + 1]
                    break
            else:
                raise UnsupportedCapability("Claude SDK did not read the active fork ancestry")
        try:
            result = worker.sdk.fork_session(source, cwd, up_to_message_id=tip)
        except (OSError, ValueError):
            raise SdkUnavailable("Claude could not confirm creating the local fork") from None
        branch = result.session_id
        if not _native_id(branch) or branch == source:
            raise ProtocolDefect("Claude did not return a distinct local fork ID")
        saved = worker.sdk.get_session_info(branch, cwd)
        messages = worker.sdk.get_session_messages(branch, cwd)
        if (
            saved is None
            or saved.session_id != branch
            or [(row.type, row.message) for row in messages]
            != [(row.type, row.message) for row in before]
        ):
            raise ProtocolDefect("Claude did not verify the saved fork contents")
        return branch

    return await asyncio.to_thread(fork)


async def _edit_saved_metadata(
    worker: ClaudeWorker, operation: str, thread: str, arguments: dict[str, Any]
) -> str:
    rename = operation == "rename_conversation"
    value = None
    if operation == _CLEAR_TAG:
        if arguments:
            raise InvalidAgentRequest("Clearing the saved tag takes no arguments")
    elif rename:
        value = _argument(arguments, "name").strip()
        if len(value.encode()) > 4096 or any(ord(ch) < 32 for ch in value):
            raise InvalidAgentRequest("Expected a single-line conversation name")
    else:
        value = _argument(arguments, "tag").strip()
        if (
            len(value) > 120
            or unicodedata.normalize("NFKC", value) != value
            or any(unicodedata.category(ch)[0] == "C" for ch in value)
        ):
            raise InvalidAgentRequest("Expected a tag of at most 120 characters in native form")

    cwd = worker.review_workspace
    home = Path(os.environ.get("CLAUDE_CONFIG_DIR", ""))
    if not cwd or not home.is_absolute():
        raise UnsupportedCapability("Claude has no verified saved workspace")

    def edit() -> str:
        saved = worker.sdk.get_session_info(thread, cwd)
        journal = worker.history.locate(thread, cwd)
        if (
            saved is None
            or saved.session_id != thread
            or journal is None
            or list((home / "projects").glob(f"*/{thread}.jsonl")) != [journal]
            or saved_workspace(journal, thread, saved.cwd) != cwd
            or worker.thread_id != thread
            or worker.review_workspace != cwd
            or not worker.connected
            or not _idle(worker)
            or not worker.permits(operation)
        ):
            raise UnsupportedCapability("Claude could not verify this saved conversation")
        before = saved.custom_title if rename else saved.tag
        if before == value:
            return thread
        try:
            if rename:
                worker.sdk.rename_session(thread, value, cwd)
            else:
                worker.sdk.tag_session(thread, value, cwd)
            after = worker.sdk.get_session_info(thread, cwd)
        except (OSError, ValueError):
            raise SdkUnavailable("Claude could not confirm the saved metadata change") from None
        if (
            after is None
            or after.session_id != thread
            or (after.custom_title if rename else after.tag) != value
            or worker.history.locate(thread, cwd) != journal
            or saved_workspace(journal, thread, after.cwd) != cwd
        ):
            raise ProtocolDefect("Claude did not confirm the exact saved metadata change")
        return thread

    return await asyncio.to_thread(edit)


async def _compact(worker: ClaudeWorker, arguments: dict[str, Any]) -> str:
    instructions = _argument(arguments, "instructions") if arguments else ""
    action = _Compaction(str(uuid4()), asyncio.get_running_loop().create_future())
    worker.claude_controls.compact = action
    try:
        async with asyncio.timeout(90):
            await worker._send(
                action.input_id,
                "/compact" + (" " + instructions if instructions else ""),
                operation="compact",
            )
            boundary = await action.result
        if not boundary:
            raise ProtocolDefect("Claude did not confirm the manual compaction boundary")
        return boundary
    finally:
        worker.claude_controls.compact = None


async def _recap(worker: ClaudeWorker, arguments: dict[str, Any]) -> str:
    if arguments:
        raise InvalidAgentRequest("A Claude session recap takes no arguments")
    command_id = str(uuid4())
    with _confirm_mutation(worker):
        async with asyncio.timeout(45):
            await worker._send(command_id, "/recap", operation="claude.recap")
            while worker.connected:
                _, row = await asyncio.to_thread(worker.history.command_state, command_id)
                if row:
                    identifier = row.get("uuid")
                    output = row.get("content")
                    if (
                        not _native_id(identifier)
                        or row.get("commandRun") != {"command": "recap", "args": ""}
                        or not isinstance(output, str)
                        or not output.startswith("<local-command-stdout>")
                        or not output.endswith("</local-command-stdout>")
                    ):
                        raise ProtocolDefect("Claude did not confirm the session recap")
                    recap = (
                        output.removeprefix("<local-command-stdout>")
                        .removesuffix("</local-command-stdout>")
                        .strip()
                    )
                    if not recap:
                        raise ProtocolDefect("Claude did not confirm the session recap")
                    if recap in _RECAP_REFUSALS or recap.startswith("/recap only runs when"):
                        raise UnsupportedCapability(recap)
                    return identifier
                await asyncio.sleep(0.15)
            raise SdkUnavailable("Claude disconnected before confirming the session recap")


async def _start_loop(worker: ClaudeWorker, operation: str, arguments: dict[str, Any]) -> str:
    interval = ""
    if operation == _SCHEDULE_START:
        if arguments.keys() != {"interval", "prompt"}:
            raise InvalidAgentRequest("Choose a fixed interval and a scheduled prompt")
        interval = _argument({"interval": arguments["interval"]}, "interval")
        if not re.fullmatch(r"[1-9][0-9]{0,3}[smhd]", interval):
            raise InvalidAgentRequest("Choose a fixed interval such as 5m")
    elif arguments.keys() != {"prompt"}:
        raise InvalidAgentRequest("Provide one self-paced loop prompt")
    prompt = _argument({"prompt": arguments["prompt"]}, "prompt").strip()
    if len(prompt.encode("utf-8")) > 4000:
        raise InvalidAgentRequest("A Claude loop prompt can be at most 4,000 bytes")
    if not interval and (
        re.match(r"[0-9]+[smhd](?:\s|$)", prompt)
        or re.search(r"\bevery\s+[0-9]+(?:[smhd]|\s+(?:seconds?|minutes?|hours?|days?))$", prompt)
    ):
        raise InvalidAgentRequest("Use the fixed-interval control for an explicit cadence")
    action = _LoopStart(str(uuid4()), prompt, interval, asyncio.get_running_loop().create_future())
    state = worker.claude_controls
    state.loop_start = action
    try:
        async with asyncio.timeout(90):
            await worker._send(
                action.input_id,
                "/loop " + (f"{interval} " if interval else "") + prompt,
                operation=operation,
            )
            if receipt := await action.result:
                return receipt
        raise ProtocolDefect("Claude did not confirm the requested loop")
    finally:
        state.loop_start = None


async def _cancel_schedule(worker: ClaudeWorker, target: str, arguments: dict[str, Any]) -> str:
    if arguments or not _CRON_ID.fullmatch(target):
        raise InvalidAgentRequest("Select one Claude timer without arguments")
    state = worker.claude_controls
    if not state.schedule_hook_installed:
        query = worker.client._query
        if query is None:
            raise SdkUnavailable("Claude control connection is unavailable")

        # The pinned local protocol registers SDK hooks on the existing connection.
        # A cancellation turn must pass the hook before any native tool can run.
        async def guard(
            data: dict[str, Any], tool_id: str | None, _context: object
        ) -> dict[str, Any]:
            cancel = state.schedule_cancel
            if cancel is None:
                return {}
            if (
                cancel.admitted
                and not cancel.result.done()
                and worker.connected
                and worker.permits(_SCHEDULE_CANCEL)
                and cancel.tool_id is None
                and tool_id
                and data.get("session_id") == worker.thread_id
                and not data.get("agent_id")
                and data.get("tool_name") == "CronDelete"
                and data.get("tool_input") == {"id": cancel.target}
            ):
                cancel.tool_id = tool_id
                return {}  # Claude's own permission checks still decide whether this tool runs.
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": "Only cancellation of the selected timer was requested.",
                }
            }

        callback_id = "managed_schedule_cancel"
        query.hook_callbacks[callback_id] = guard
        _, initialized = await _request(
            worker,
            "initialize",
            hooks={"PreToolUse": [{"matcher": "*", "hookCallbackIds": [callback_id]}]},
        )
        if initialized.get("claude_code_version") != _VERSION:
            raise ProtocolDefect("Claude did not confirm the timer control hook")
        state.schedule_hook_installed = True

    _, listing = await _request(worker, "get_hooks_listing")
    policy, hooks = listing.get("policy"), listing.get("hooks")
    if (
        not isinstance(policy, dict)
        or any(
            policy.get(key) is not False
            for key in ("disabledByPolicy", "managedOnly", "pluginOnly", "allDisabled")
        )
        or not isinstance(hooks, list)
        or any(not isinstance(hook, dict) or hook.get("event") == "PreToolUse" for hook in hooks)
    ):
        raise UnsupportedCapability(
            "Claude has restricted the hooks required for exact timer cancellation"
        )
    if not _idle(worker) or worker.tasks.rows.get(target, {}).get("kind") != "schedule":
        raise UnsupportedCapability("The selected Claude timer is unavailable")
    cancel = _ScheduleCancel(str(uuid4()), target, asyncio.get_running_loop().create_future())
    state.schedule_cancel = cancel
    with _confirm_mutation(worker):
        try:
            async with asyncio.timeout(45):
                await worker._send(
                    cancel.input_id,
                    f"Call the native CronDelete tool once with exactly this timer id: {target}. "
                    "Use no other tools.",
                    operation=_SCHEDULE_CANCEL,
                )
                receipt = await cancel.result
        except UnsupportedCapability:
            state.schedule_cancel = None
            raise
        if not receipt:
            raise ProtocolDefect("Claude did not confirm cancellation of the selected timer")
        state.schedule_cancel = None
        return receipt


async def _set_fast_mode(worker: ClaudeWorker, arguments: dict[str, Any]) -> str:
    enabled = arguments.get("enabled")
    if arguments.keys() != {"enabled"} or type(enabled) is not bool:
        raise InvalidAgentRequest("Choose whether to enable Claude fast mode")
    with _confirm_mutation(worker):
        identifier, _ = await _request(
            worker, "apply_flag_settings", settings={"fastMode": True if enabled else None}
        )
        # An empty native initialize gives the effective state of this same process
        # without sending a turn or changing its configured model or permissions.
        _, native = await _request(worker, "initialize")
        speed = _fast_state(native)
        if native.get("claude_code_version") != _VERSION or speed is None:
            raise ProtocolDefect("Claude did not report the effective fast mode")
        mode, reason = speed
        if enabled and mode == "off":
            await _request(worker, "apply_flag_settings", settings={"fastMode": None})
            _, restored = await _request(worker, "initialize")
            baseline = _fast_state(restored)
            if (
                restored.get("claude_code_version") != _VERSION
                or not baseline
                or baseline[0] != "off"
            ):
                raise ProtocolDefect("Claude did not confirm clearing the refused fast setting")
            worker.claude_controls.fast_mode = baseline
            notice = "Claude fast mode is unavailable" + (f" ({reason})" if reason else "")
            worker._show_output(notice)
            raise UnsupportedCapability(notice)
        worker.claude_controls.fast_mode = speed
        if not enabled and mode != "off":
            raise UnsupportedCapability("Claude kept fast mode active under its native settings")
        return identifier


async def _rewind(worker: ClaudeWorker, operation: str, arguments: dict[str, Any]) -> str:
    target = arguments.get("target_message_uuid")
    last_seen = arguments.get("last_seen_user_message_uuid")
    if (
        arguments.keys() != {"target_message_uuid", "last_seen_user_message_uuid"}
        or not _native_id(target)
        or not _native_id(last_seen)
    ):
        raise InvalidAgentRequest("Expected the target and latest visible Claude user message IDs")
    base = await asyncio.to_thread(worker.history.rewind_base, target)
    if (
        base is None
        or base[0] != last_seen
        or not worker.connected
        or not worker.permits(operation)
        or not _idle(worker)
    ):
        raise UnsupportedCapability("The Claude conversation changed")

    files = None
    if operation == "rewind_both":
        paths = await _preview_file_rewind(worker, operation, target)
        try:
            versions = await asyncio.to_thread(_file_rewind_versions, paths)
        except (OSError, ValueError):
            raise UnsupportedCapability("Claude checkpoint files could not be verified") from None
        if not worker.connected or not worker.permits(operation) or not _idle(worker):
            raise UnsupportedCapability("Claude file restore is no longer available")
        files = await _apply_file_rewind(worker, target, versions=versions)

    # Claude restores files before attempting the cut, including when it
    # explicitly reports that a missing backup prevented the file restore.
    view = worker.terminal.review_view
    try:
        if not worker.connected or not worker.permits(operation) or not _idle(worker):
            raise UnsupportedCapability("The Claude conversation changed")
        view.prepare_cut()
        identifier, reply = await _request(
            worker,
            "rewind_conversation",
            target_message_uuid=target,
            last_seen_user_message_uuid=last_seen,
        )
        if reply.get("rewound") is False:
            view.invalidate(lambda _: False)
            raise UnsupportedCapability("Claude refused this conversation rewind")
        if reply.get("rewound") is not True or reply.get("targetMessageUuid") != target:
            raise ProtocolDefect("Claude did not confirm the requested rewind")
    except UnsupportedCapability:
        if files and files[1] == "restored":
            worker._show_output("Claude restored files. Conversation unchanged.")
            raise IncompleteNativeAction(files[0], partial=True) from None
        if files and files[1] == "incomplete":
            raise ProtocolDefect(
                "Claude did not confirm file restoration. Conversation unchanged."
            ) from None
        raise
    except (asyncio.CancelledError, Exception):
        # A possible cut without usable readback cannot admit subsequent input.
        worker.connected = False
        raise

    # The journal can lag the acknowledged cut. Prove the new branch and
    # reconcile its retained view before admitting further input.
    with _confirm_mutation(worker):
        try:
            async with asyncio.timeout(5):
                while (
                    removed := await asyncio.to_thread(
                        worker.history.rewind_checkpoint, target, base[1]
                    )
                ) is None:
                    await asyncio.sleep(0.05)
                await worker.rewind_view(removed)
        except Exception as error:
            raise ProtocolDefect(
                "Claude acknowledged the rewind but its view could not be verified"
            ) from error
    if files and files[1] != "restored":
        file_notice = "Files unchanged." if files[1] == "unchanged" else "File restore incomplete."
        worker._show_output(f"Claude restored the conversation. {file_notice}")
        raise IncompleteNativeAction(identifier, partial=True)
    return identifier


async def _preview_file_rewind(worker: ClaudeWorker, operation: str, target: str) -> list[str]:
    if (
        await worker.delivery_position(target) != (target, f"{target}/0")
        or not worker.connected
        or not worker.permits(operation)
        or not _idle(worker)
    ):
        raise UnsupportedCapability("Claude has no current file checkpoint for that message")
    _, preview = await _request(worker, "rewind_files", user_message_id=target, dry_run=True)
    paths = preview.get("filesChanged")
    if (
        preview.get("canRewind") is not True
        or not isinstance(paths, list)
        or not paths
        or not all(isinstance(path, str) and path for path in paths)
        or preview.get("skippedLinks", 0) != 0
        or not worker.connected
        or not worker.permits(operation)
        or not _idle(worker)
    ):
        raise UnsupportedCapability("Claude did not confirm restorable file changes")
    return paths


def _file_rewind_versions(paths: Iterable[str]) -> dict[str, _FileVersion]:
    versions: dict[str, _FileVersion] = {}
    for path in paths:
        try:
            stat = os.lstat(path)
        except FileNotFoundError:
            versions[path] = None
            continue
        versions[path] = (
            stat.st_dev,
            stat.st_ino,
            stat.st_mode,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
    return versions


async def _apply_file_rewind(
    worker: ClaudeWorker, target: str, *, versions: dict[str, _FileVersion] | None = None
) -> tuple[str, Literal["restored", "unchanged", "incomplete"]]:
    with _confirm_mutation(worker):
        identifier, effect = await _request(worker, "rewind_files", user_message_id=target)
        can_rewind, skipped = effect.get("canRewind"), effect.get("skippedLinks")
        if can_rewind is True and type(skipped) is int and skipped == 0:
            if versions is not None:
                # Claude can omit a failed path from both the restore reply and
                # the subsequent diff. Every initially changed path must move.
                _, remaining = await _request(
                    worker, "rewind_files", user_message_id=target, dry_run=True
                )
                paths = remaining.get("filesChanged")
                if remaining.get("canRewind") is not True or not isinstance(paths, list):
                    raise ProtocolDefect("Claude did not report the remaining file changes")
                try:
                    current = await asyncio.to_thread(_file_rewind_versions, versions)
                except (OSError, ValueError):
                    raise ProtocolDefect("Claude checkpoint files could not be verified") from None
                if paths or any(current[path] == before for path, before in versions.items()):
                    return identifier, "incomplete"
            return identifier, "restored"
        if versions is not None:
            if effect.get("backupsPending") is True:
                raise UnsupportedCapability("Claude is still copying file backups")
            if can_rewind is False:
                return identifier, "unchanged"
            if can_rewind is True and type(skipped) is int and skipped > 0:
                return identifier, "incomplete"
        raise ProtocolDefect("Claude did not confirm a complete file restore")


async def apply(
    worker: ClaudeWorker,
    operation: str,
    target: str,
    arguments: dict[str, Any],
    on_native_reply: Callable[[str], None] | None = None,
) -> str:
    row = next(
        (
            a
            for a in available(worker)
            if a["operation"] == operation and a["target"] == target and not a.get("reason")
        ),
        None,
    )
    if row is None:
        raise UnsupportedCapability("Claude did not qualify this control for the target")
    state = worker.claude_controls
    async with state.lock:
        if worker.connected and (
            claude_requires_inference_route(operation) or operation in ("model.set", "effort.set")
        ):
            await worker._load_settings()
        if not worker.connected or not worker.permits(operation):
            raise UnsupportedCapability(
                "Claude did not qualify this control for the current profile"
            )
        if operation == "side_question":
            question = _argument(arguments, "question")
            identifier, reply = await _request(
                worker, "side_question", question=question, history=[]
            )
            answer = reply.get("response")
            if (
                reply.get("synthetic") is not False
                or not isinstance(answer, str)
                or not answer.strip()
            ):
                raise ProtocolDefect("Claude did not return a native side answer")
            worker._show_output("side answer · " + visible_text(answer))
            return identifier

        if not _idle(worker):
            raise UnsupportedCapability("Claude has active work")
        if operation in (_claude_memory.INSPECT, _claude_memory.SET, _claude_memory.OPEN):
            return await _claude_memory.apply(worker, operation, arguments, on_native_reply)
        if operation == "claude.cwd.set":
            return await _change_workspace(worker, arguments)
        if operation in (_SCHEDULE_START, _LOOP_RUN):
            with _confirm_mutation(worker):
                return await _start_loop(worker, operation, arguments)
        if operation == _SCHEDULE_CANCEL:
            return await _cancel_schedule(worker, target, arguments)
        if operation == _FAST_SET:
            return await _set_fast_mode(worker, arguments)
        if operation in ("rename_conversation", _TAG, _CLEAR_TAG):
            return await _edit_saved_metadata(worker, operation, target, arguments)
        if operation == _DAEMON_INSPECT:
            if arguments:
                raise InvalidAgentRequest("Inspection takes no arguments")
            identifier, _ = await _request(worker, "get_binary_version")
            if not worker.permits(operation):
                raise UnsupportedCapability("Claude no longer qualifies this control")
            state.daemon_selection = None
            summary, state.daemon_selection = await asyncio.to_thread(_daemon_summary, worker)
            worker._show_output(f"{_DAEMON_LABEL}\n{summary}")
            return identifier
        if operation in (_claude_background.INSPECT, _claude_background.FORK):
            if arguments:
                raise InvalidAgentRequest("This Claude background control takes no arguments")
            options = worker.client.options
            workspace = worker.review_workspace
            if options.cli_path is None or not workspace:
                raise UnsupportedCapability("Claude has no verified workspace")
            executable, cwd = str(options.cli_path), Path(workspace)
            if operation == _claude_background.INSPECT:
                identifier, _ = await _request(worker, "get_binary_version")
                if not worker.permits(operation):
                    raise UnsupportedCapability("Claude no longer qualifies this control")
                await _claude_background.inspect(worker, executable, cwd)
                return identifier
            with _claude_daemon.lock_profile(Path(os.environ.get("CLAUDE_CONFIG_DIR", ""))):
                from ._claude_trust import workspace_trusted

                if not await asyncio.to_thread(workspace_trusted, cwd):
                    raise AgentRuntimeError(
                        "Claude requires workspace trust", code="workspace_trust_required"
                    )
                if state.mode == "bypassPermissions":
                    _, settings = await _request(worker, "get_settings")
                    key = "skipDangerousModePermissionPrompt"
                    if not any(
                        entry.get("source") in ("userSettings", "policySettings")
                        and _object(entry, "settings").get(key) is True
                        for entry in _rows(settings, "sources")
                    ):
                        raise AgentRuntimeError(
                            "Claude requires background bypass acceptance",
                            code="background_permission_required",
                        )
                _, permissions = await _request(worker, "list_permission_rules")
                policy = _object(permissions, "state")
                saved = {"userSettings", "projectSettings", "localSettings", "policySettings"}
                if (
                    state.sandbox_override is not None
                    or any(
                        item.get("source") not in saved
                        for item in _rows(policy, "rules")
                        if item.get("notInEffect") is not True
                    )
                    or any(
                        item.get("path") != workspace and item.get("source") not in saved
                        for item in _rows(policy, "workspaceDirectories")
                    )
                ):
                    raise AgentRuntimeError(
                        "Claude cannot preserve this session's temporary permission changes",
                        code="background_session_permissions",
                    )
                if not worker.connected or not worker.permits(operation) or not _idle(worker):
                    raise UnsupportedCapability("Claude no longer qualifies this control")
                branch = await _fork(worker)
                if on_native_reply is not None:
                    # The saved root is known before admission of its first writer.
                    on_native_reply(branch)
                return await _claude_background.start(worker, executable, cwd, branch)
        if operation in _DAEMON_EFFECTS:
            _, key, _ = _DAEMON_EFFECTS[operation]
            if arguments.keys() != {key} or arguments[key] is not True:
                raise InvalidAgentRequest("Confirm the selected local supervisor operation")
            selected = state.daemon_selection
            options = worker.client.options
            if selected is None or options.cli_path is None or selected.target != target:
                raise UnsupportedCapability("Claude supervisor selection changed")
            state.daemon_selection = None
            effect, reaped = await asyncio.to_thread(
                _claude_daemon.act,
                selected,
                Path(options.cli_path),
                {**os.environ, **options.env},
                _VERSION,
                reap_workers=operation == _DAEMON_REAP,
            )
            account = f"Local Claude account {visible_text(effect.account)}."
            if operation == _DAEMON_START:
                state.daemon_selection = effect
                message = f"Claude supervisor started · PID {effect.pid}."
            elif operation == _DAEMON_REAP:
                message = (
                    f"Claude supervisor stopped · PID {effect.pid} · "
                    f"{reaped} background worker terminations reported by Claude."
                )
            else:
                message = f"Claude supervisor stopped · PID {effect.pid} · workers kept."
            worker._show_output(f"{message}\n{account}")
            return effect.target
        if operation in _INSPECTIONS:
            if operation == "claude.context.inspect" and arguments:
                detail = _argument(arguments, "detail")
                if detail == "full" and worker.commands.get("context", {}).get("builtin") is True:
                    identifier, _ = await worker.command_report("context", "all", operation)
                    return identifier
                if detail != "summary":
                    raise InvalidAgentRequest("Choose the context summary or full report")
            elif arguments:
                raise InvalidAgentRequest("Inspection takes no arguments")
            label, subtype, parameters = _INSPECTIONS[operation]
            identifier, reply = await _request(worker, subtype, **parameters)
            payload = display_json(_inspection(worker, subtype, reply))
            if len(payload.encode()) > _MAX_FINAL_TEXT_BYTES:
                raise ProtocolDefect("Claude inspection exceeded the visible output limit")
            worker._show_output(f"{label}\n{payload}")
            return identifier
        if operation in ("claude.chrome.setup", "claude.ide.setup"):
            if arguments:
                raise InvalidAgentRequest("Setup instructions take no arguments")
            if operation == "claude.chrome.setup":
                identifier, current = await _request(worker, "get_chrome_dialog")
                _inspection(worker, "get_chrome_dialog", current)
                if not state.chrome_setup:
                    raise UnsupportedCapability("Claude does not offer extension setup here")
                guide = "Install the Claude in Chrome extension in your browser.\nhttps://claude.ai/chrome"
            else:
                identifier, current = await _request(worker, "get_binary_version")
                if current.get("version") != _VERSION:
                    raise UnsupportedCapability("Claude’s setup instructions changed")
                guide = (
                    "Make sure your IDE has the Claude Code extension or plugin installed and is running.\n"
                    "For JetBrains IDEs, install the Claude Code plugin from the JetBrains Marketplace.\n"
                    "Restart your IDE completely. In a native Claude terminal, run /ide again.\n"
                    "https://code.claude.com/docs/en/jetbrains#installation"
                )
            worker._show_output(guide)
            return identifier
        if operation in diagnostics.LABELS:
            if arguments:
                raise InvalidAgentRequest("Diagnostics take no arguments")
            if operation == diagnostics.SKILL_DOCTOR:
                identifier, report = await diagnostics.skill_doctor(worker)
                worker._show_output(
                    "Local Claude skills · conversation history excluded\n" + report
                )
                return identifier
            if operation == diagnostics.DOCTOR:
                identifier, _ = await _request(worker, "get_binary_version")
                if not worker.permits(operation):
                    raise UnsupportedCapability("Claude no longer qualifies this diagnostic")
                summary = await asyncio.to_thread(diagnostics.doctor, worker)
            else:
                if worker.commands.get("heapdump", {}).get("builtin") is not True:
                    raise UnsupportedCapability("Claude no longer advertises heap diagnostics")
                artifacts = diagnostics.heap_artifacts(worker.thread_id)
                before = await asyncio.to_thread(diagnostics.heap_signatures, artifacts)
                native = await worker.command_response("heapdump", "", operation)
                output = native.get("content")
                identifier = native.get("uuid")
                if (
                    not _native_id(identifier)
                    or native.get("commandRun") != {"command": "heapdump", "args": ""}
                    or not isinstance(output, str)
                    or not output.startswith("<local-command-stdout>")
                    or not output.endswith("</local-command-stdout>")
                    or "Open the .heapsnapshot in Chrome DevTools" not in output
                ):
                    raise ProtocolDefect("Claude did not confirm the requested heap capture")
                summary = await asyncio.to_thread(
                    diagnostics.heap_readback, worker.thread_id, artifacts, before
                )
            worker._show_output(f"{diagnostics.LABELS[operation]}\n{display_json(summary)}")
            return identifier
        if operation == "claude.chrome.default":
            enabled = arguments.get("enabled")
            if set(arguments) != {"enabled"} or type(enabled) is not bool:
                raise InvalidAgentRequest("Choose whether to use Chrome by default")
            identifier, current = await _request(worker, "get_chrome_dialog")
            _inspection(worker, "get_chrome_dialog", current)
            if state.chrome_default is None or not worker.permits(operation) or not _idle(worker):
                raise UnsupportedCapability("Claude cannot change this Chrome preference")
            if state.chrome_default is enabled:
                return identifier
            edit = {"enabledByDefault": enabled}
            with _confirm_mutation(worker):
                reply = await _cli_json(worker, "edit-chrome-settings", "--json", payload=edit)
                if (
                    not isinstance(reply, dict)
                    or reply.get("ok") is not True
                    or reply.get("written") != edit
                ):
                    raise ProtocolDefect("Claude did not confirm the Chrome startup preference")
                async with asyncio.timeout(5):
                    while worker.connected:
                        identifier, current = await _request(worker, "get_chrome_dialog")
                        _inspection(worker, "get_chrome_dialog", current)
                        if state.chrome_default is enabled:
                            return identifier
                        await asyncio.sleep(0.15)
                raise ProtocolDefect("Claude did not report the new Chrome startup preference")
        if operation == "claude.import.preview":
            source = _argument(arguments, "source")
            if source not in _IMPORT_SOURCES:
                raise InvalidAgentRequest("Choose a native configuration source")
            state.import_preview = None
            identifier, digest, plan = await _claude_import.dry_run(worker, source)
            account, config_file = _claude_import.account_paths(worker)
            report = f"Import from {source} for Claude account {account}\n{plan}"
            if len(report.encode()) > _MAX_FINAL_TEXT_BYTES:
                raise ProtocolDefect("Claude import plan exceeded the visible output limit")
            try:
                preview = (
                    _claude_import.reviewed_plan(source, digest, plan, account, config_file)
                    if digest
                    else None
                )
            except UnsupportedCapability:
                worker._show_output(report)
                raise
            if preview:
                links = [
                    f"{logical} → {actual}"
                    for logical, actual in preview.destinations
                    if logical != actual
                ]
                if links:
                    report += "\nLinked import destinations\n" + "\n".join(links)
                if len(report.encode()) > _MAX_FINAL_TEXT_BYTES:
                    raise ProtocolDefect(
                        "Claude import destinations exceeded the visible output limit"
                    )
            worker._show_output(report)
            state.import_preview = preview
            return identifier
        if operation == "claude.import.apply":
            review_id = _argument(arguments, "review_id")
            preview = state.import_preview
            if not preview or (preview.source, preview.review_id) != (target, review_id):
                raise AgentRuntimeError(
                    "Preview the selected configuration before importing",
                    code="import_review_changed",
                )
            state.import_preview = None
            if (
                _claude_import.account_paths(worker) != (preview.account, preview.config_file)
                or not preview.destinations_match()
            ):
                raise AgentRuntimeError(
                    "An import destination changed. Preview the import again",
                    code="import_destination_changed",
                )
            try:
                with _confirm_mutation(worker):
                    identifier, report = await worker.command_report(
                        "import", f"{target} --yes={preview.digest}", operation
                    )
                    if _claude_import.changed_digest(report, preview.digest):
                        raise AgentRuntimeError(
                            "The source changed. Preview the import again",
                            code="import_source_changed",
                        )
                    preview.confirm(identifier, report)
            except (asyncio.CancelledError, TimeoutError, ProtocolDefect, SdkUnavailable):
                paths = "\n".join(str(actual) for _, actual in preview.destinations)
                worker._show_output(
                    f"Claude did not confirm the import. Check these destinations:\n{paths}"
                )
                raise
            return identifier
        if operation in _MCP_MUTATIONS:
            return await _mcp_mutation(worker, operation, arguments)
        if operation == "claude.directory.register":
            return await _register_directory(worker, arguments)
        if operation in ("claude.permissions.directory", "claude.permissions.rule"):
            return await _change_permissions(worker, operation, arguments)
        if operation == "claude.permissions.saved_read_deny":
            return await _change_saved_read_deny(worker, arguments)
        if operation == "claude.sandbox.mode":
            return await _change_sandbox(worker, arguments)
        if operation == "claude.hooks.command":
            return await _change_hook(worker, arguments)
        if operation == "claude.recap":
            return await _recap(worker, arguments)
        if operation == "claude.output_style.set":
            style = _argument(arguments, "style")
            if style not in _info(worker)["available_output_styles"]:
                raise InvalidAgentRequest("Claude did not advertise that output style")
            with _confirm_mutation(worker):
                identifier, _ = await _request(
                    worker,
                    "update_settings",
                    source="localSettings",
                    settings={"outputStyle": style},
                )
                _, settings = await _request(worker, "get_settings")
                local = [
                    _object(source, "settings").get("outputStyle")
                    for source in _rows(settings, "sources")
                    if source.get("source") == "localSettings"
                ]
                if local != [style] or _object(settings, "effective").get("outputStyle") != style:
                    raise ProtocolDefect("Claude did not confirm the project-local output style")
                state.output_style = style
            return identifier
        if operation == "claude.plugins.inspect":
            if arguments:
                raise InvalidAgentRequest("Plugin inspection takes no arguments")
            identifier, settings = await _request(worker, "get_settings")
            plugins = _installed_plugins(worker, settings, await _plugin_rows(worker))
            worker._show_output("Installed Claude plugins\n" + display_json(plugins))
            return identifier
        if operation == _PLUGIN_PREVIEW:
            return await _preview_plugin(worker, arguments)
        if operation in (_MARKETPLACE_ADD, _PLUGIN_INSTALL):
            return await _apply_plugin_selection(worker, operation, arguments)
        if operation == "claude.plugins.toggle":
            return await _toggle_plugin(worker, arguments)
        if operation == "claude.plugins.reload":
            if arguments:
                raise InvalidAgentRequest("Reloading plugins takes no arguments")
            with _confirm_mutation(worker):
                identifier, plugins = await _reload_plugins(worker)
            worker._show_output("Reloaded Claude plugins\n" + display_json(plugins))
            return identifier
        if operation == "fork_conversation":
            if arguments:
                raise InvalidAgentRequest("Fork takes no arguments")
            return await _fork(worker)
        if operation == "compact":
            with _confirm_mutation(worker):
                return await _compact(worker, arguments)
        if operation in ("rewind_conversation", "rewind_both"):
            return await _rewind(worker, operation, arguments)
        if operation == "rewind_files":
            message = _argument(arguments, "target_message_uuid")
            if not _native_id(message):
                raise InvalidAgentRequest("Expected a Claude user message ID")
            await _preview_file_rewind(worker, operation, message)
            identifier, _ = await _apply_file_rewind(worker, message)
            return identifier
        if operation == "workflow.orchestration":
            enabled = arguments.get("enabled")
            if arguments.keys() != {"enabled"} or type(enabled) is not bool:
                raise InvalidAgentRequest("Expected a single boolean enabled value")
            with _confirm_mutation(worker):
                identifier, _ = await _request(
                    worker, "apply_flag_settings", settings={"ultracode": enabled}
                )
                _, effect = await _request(worker, "get_settings")
                applied = effect.get("applied")
                if not isinstance(applied, dict):
                    raise ProtocolDefect("Claude did not report its orchestration setting")
                worker.observe_settings(applied)
                if worker.orchestration is not enabled:
                    raise ProtocolDefect(
                        "Claude did not confirm the requested orchestration setting"
                    )
            return identifier

        key = {"model.set": "model", "mode.set": "mode", "effort.set": "effort"}[operation]
        value = _argument(arguments, key)
        if value not in row["choices"]:
            raise InvalidAgentRequest(f"Claude did not advertise that {key} choice")
        if key == "mode":
            with _confirm_mutation(worker):
                identifier, effect = await _request(worker, "set_permission_mode", mode=value)
                if effect.get("mode") != value:
                    raise ProtocolDefect("Claude did not confirm the requested permission mode")
                state.mode = value
            return identifier

        expected_model = worker.model
        expected_effort = value if key == "effort" else None
        expected_provider = worker.model_provider
        expected_mode = state.mode
        if key == "model":
            models, _ = _choices(worker)
            selected = _qualified_models(worker, models).get(value)
            if selected is None:
                raise UnsupportedCapability("Claude no longer qualifies the selected model change")
            expected_model, expected_effort = selected
        with _confirm_mutation(worker):
            if key == "model":
                identifier, _ = await _request(
                    worker, "set_model", model=None if value == "default" else value
                )
            else:
                identifier, _ = await _request(
                    worker, "apply_flag_settings", settings={"effortLevel": value}
                )
            _, effect = await _request(worker, "get_settings")
            applied = effect.get("applied", {})
            if not isinstance(applied, dict) or not isinstance(applied.get("model"), str):
                raise ProtocolDefect("Claude did not report its effective settings")
            worker.observe_settings(applied)
            if worker.model != expected_model or state.effort != expected_effort:
                raise ProtocolDefect("Claude did not apply the requested setting")
            if key == "model" and (
                worker.model_provider != expected_provider
                or state.mode != expected_mode
                or (worker.enrolled_inference_route and not worker.permits("send"))
            ):
                raise ProtocolDefect(
                    "Claude did not enter the verified settings for the selected model"
                )
        return identifier


def input_content(prompt: str | ComposedInput) -> str | list[dict[str, Any]]:
    """Encode the execution host's verified bytes as ordinary native input."""
    if isinstance(prompt, str):
        return prompt
    return _input_blocks(prompt, encode=True)


def _input_blocks(prompt: ComposedInput, *, encode: bool) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    if prompt.text:
        blocks.append({"type": "text", "text": prompt.text})
    for attachment in prompt.attachments:
        kind, media, data = attachment.kind, attachment.media_type, attachment.data
        if not data or not (
            kind == "image"
            and media in _IMAGE_TYPES
            or kind == "document"
            and media == "application/pdf"
        ):
            raise InvalidAgentRequest("Claude did not qualify that attachment format")
        blocks.append(
            {
                "type": kind,
                "source": {
                    "type": "base64",
                    "media_type": media,
                    "data": base64.b64encode(data).decode("ascii") if encode else "",
                },
            }
        )
    # The provider replays user messages in the same bounded SDK stream.
    encoded_bytes = (
        sum(4 * ((len(a.data or b"") + 2) // 3) for a in prompt.attachments) if not encode else 0
    )
    if len(json.dumps(blocks)) + encoded_bytes > _MAX_FINAL_TEXT_BYTES:
        raise InvalidAgentRequest("Claude input exceeds its stream buffer")
    return blocks


def validate_input(prompt: ComposedInput) -> None:
    _input_blocks(prompt, encode=False)
