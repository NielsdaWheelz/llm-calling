"""The managed worker's Claude SDK conversation and native prompt acknowledgements."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import warnings
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from time import time
from types import ModuleType
from typing import Any
from uuid import uuid4

from . import _claude_background, _claude_controls, _claude_daemon, _project_init, claude_control
from ._action_forms import WORKFLOW_LOCATIONS
from ._claude_commands import command_actions, run_command
from ._claude_diagnostics import SESSION_DIAGNOSTICS
from ._claude_guidance import ClaudeApprovalGuidance
from ._claude_history import (
    command_block,
    compaction_block,
    content_blocks,
    saved_workspace,
)
from ._claude_project_init import ProjectInit
from ._claude_work import ClaudeWork, control_work, work_stop_grant, workflow_start_offer
from ._input_attachments import CLAUDE_TYPES, ComposedInput, Input, composed_digest, require_input
from ._input_history import InputBindings, TimedInput
from ._limits import _MAX_FINAL_TEXT_BYTES
from ._review_items import block as review_block
from ._worker_qualification import (
    CLAUDE_ENDPOINT_KEY,
    CLAUDE_ENROLLED_ENDPOINT,
    claude_requires_inference_route,
    enrolled_claude_inference_route,
)
from ._worker_terminal import WorkerTerminal
from .auth import LAUNCH_ENVIRONMENT
from .claude_sdk import ClaudePermissionRequests, ClaudeSdkAdapter, session_client
from .errors import (
    InvalidAgentRequest,
    LaunchRefused,
    ProtocolDefect,
    SdkUnavailable,
    SessionMismatch,
    UnsupportedCapability,
)
from .worker import Attention, Outcome

_STEER_CUSTODY_SECONDS = 90.0
# Suppress native model traffic before the worker owns input.
_STARTUP_ENV = {
    "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "0",
    "CLAUDE_CODE_RESUME_INTERRUPTED_TURN": "0",
}
_SDK_CHECKPOINTS = "CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING"
_NO_CHECKPOINTS = "CLAUDE_CODE_DISABLE_FILE_CHECKPOINTING"
_CHECKPOINT_REWINDS = ("rewind_files", "rewind_both")
_INIT_JOURNAL_ERRORS = (OSError, SessionMismatch, json.JSONDecodeError, UnicodeDecodeError)


@dataclass
class _Root:
    result: asyncio.Future[Outcome]
    admitted: Callable[[str, str], None]
    id: str
    partial: str = ""
    steered: set[str] = field(default_factory=set)
    bound: bool = False
    origin: dict[str, Any] | None = None
    observed: bool = False
    input_digest: str | None = None
    init: ProjectInit | None = None


@dataclass
class _Steer:
    action: str
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    ended: bool = False
    result: dict[str, Any] | None = None


class ClaudeWorker:
    async def unread_revision(self) -> str:
        return ""

    @property
    def can_steer(self) -> bool:
        return self.terminal.interaction is None

    blocking_question = False
    attachment_provider = "Claude"
    attachment_types = CLAUDE_TYPES

    @staticmethod
    def validate_input(prompt: ComposedInput, _operation: str) -> None:
        _claude_controls.validate_input(prompt)

    def __init__(
        self, sdk: ModuleType, client: Any, terminal: WorkerTerminal, thread: str, cwd: Path
    ) -> None:
        self.history = ClaudeSdkAdapter.session_history(thread, cwd)
        self.thread_id = thread
        self.cwd = cwd
        self.workspace_confirmed = True
        self.on_workspace: Callable[[Path], None] | None = None
        self.model = ""
        self.model_provider: str | None = None
        self.orchestration: bool | None = None
        self.interrupt_receipts = False
        self.checkpoints_wanted = False
        self.sdk = sdk
        self.client = client
        self.terminal = terminal
        self.root: _Root | None = None
        self.pending: dict[str, _Root] = {}
        self.completed: OrderedDict[str, Outcome] = OrderedDict()
        self.tasks = ClaudeWork()
        self.cut_children: dict[str, str] | None = None
        self.claude_controls = _claude_controls.ControlState(rewind_enabled=True)
        self.commands: dict[str, dict[str, Any]] = {}
        self.catalog_ready = False
        self.terminal_commands: set[str] = set()
        self.native_command_names: set[str] = set()
        self.native_skills: set[str] = set()
        self.workflows_enabled = False
        self.enrolled_inference_route = False
        self._flag_environment = _STARTUP_ENV.copy()
        self.goal: dict[str, Any] | None = None
        self.deferred_goal: tuple[str, set[str]] | None = None
        self.failed_goal_turn: str | None = None
        self.workflow_receipts: dict[str, dict[str, str]] = {}
        self.queued_payloads: dict[str, str] = {}
        self.native_queue: set[str] = set()
        self.changed = asyncio.Event()
        self.streams: dict[str, dict[str, Any]] = {}
        self.last_assistant: dict[str, str] = {}
        self.result_index: int | None = None
        self.steering: _Steer | None = None
        self.unowned: set[str] = set()
        self.synthetic = False
        self.connected = True
        self.attention: Attention | None = None
        self.permits: Callable[[str], bool] = lambda _: False

    @staticmethod
    async def check_account(executable: Path, cwd: Path) -> None:
        environment = {
            key: value for key, value in os.environ.items() if key not in LAUNCH_ENVIRONMENT
        }
        try:
            result = await asyncio.to_thread(
                subprocess.run,
                [str(executable), "auth", "status", "--json"],
                cwd=cwd,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            status = json.loads(result.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            raise LaunchRefused("provider_unavailable") from None
        if isinstance(status, dict):
            if result.returncode == 0 and status.get("loggedIn") is True:
                # auth status identifies the selected helper without running it.
                # SDK initialization would run it before live grants are checked.
                if status.get("apiKeySource") == "apiKeyHelper":
                    raise LaunchRefused("credential_route_unverified")
                return
            if result.returncode == 1 and status.get("loggedIn") is False:
                raise LaunchRefused("credential_unavailable")
        raise LaunchRefused("provider_unavailable")

    @classmethod
    @asynccontextmanager
    async def open(
        cls,
        executable: Path,
        cwd: Path,
        terminal: WorkerTerminal,
        model: str | None,
        effort: str | None,
        permission: str | None,
        resume: str = "",
        *,
        stopping: asyncio.Event,
        additional_dirs: tuple[Path, ...] = (),
        qualification: Callable[[Mapping[str, object] | None], frozenset[str]] | None = None,
        new_worktree: bool = False,
        on_workspace: Callable[[Path], None] | None = None,
        session_home: bool = False,
    ) -> AsyncIterator[ClaudeWorker]:
        if resume and terminal.review_view.cut_pending:
            # The journal bookmark has no control request ID. A resumed process
            # could do work before the worker can reconcile its view.
            raise SessionMismatch("The pending Claude rewind has no exact control acknowledgement")
        sdk = ClaudeSdkAdapter._load_sdk()
        guidance = ClaudeApprovalGuidance(
            lambda ident: terminal.answer_submitted(ident),
            lambda text, work: worker._show_output(text, work),
        )

        def closed(ident: str) -> None:
            guidance.decision_closed(ident)
            terminal.answer_closed(ident)

        thread = resume or str(uuid4())
        permissions = ClaudePermissionRequests(thread, guidance.decision_submitted, closed)

        # SDK permissions fire for asks. A profile's allowed rules or explicit
        # bypass still govern its normal tools.
        async def _permission(
            name: str,
            command: dict[str, Any],
            context: Any,
        ) -> Any:
            work_id = ""
            request_id = permissions.for_tool(context.tool_use_id)
            if child := context.agent_id:
                # The SDK dispatches controls concurrently with its ordinary message stream.
                # Wait only for system frames already received before this exact request.
                while worker.connected and permissions.awaiting_work(request_id):
                    await worker.changed.wait()
                if not worker.connected:
                    raise asyncio.CancelledError
                work_id = worker.tasks.agent_owners.get(child, "")
                if not work_id or worker.tasks.child_for_work(work_id) != child:
                    terminal.review_view.note_gap("provider_projection_unverified")
                    return sdk.PermissionResultDeny(
                        message="Claude did not identify the work that requested permission"
                    )
            scope = "child" if work_id else "root"
            if name == "AskUserQuestion":
                operation = f"request.answer.question.{scope}"
                result = await _ask(terminal, command, work_id, request_id, operation)
                permissions.prepare_answer(request_id, lambda: worker.permits(operation))
                return sdk.PermissionResultAllow(updated_input=result)
            details = json.dumps(command, ensure_ascii=False, indent=2)
            if name == "Workflow" and isinstance(script := command.get("script"), str):
                inputs = {k: v for k, v in command.items() if k != "script"}
                details = (
                    json.dumps(inputs, ensure_ascii=False, indent=2) + "\n\n" if inputs else ""
                ) + script
            heading = context.title or f"claude requested {name}"
            # Each tool's permission has its own effect. Unknown tools remain
            # visible and cannot inherit a grant issued for another tool.
            operation = f"request.answer.bash.{scope}" if name == "Bash" else ""
            root = worker.root
            init = root.init if root is not None else None
            init_tool = bool(
                init is not None
                and not child
                and request_id
                and context.tool_use_id
                and name in ("Write", "Edit")
                and init.selects(command.get("file_path"))
            )
            if init_tool:
                operation = _project_init.OPERATION

            def current_init_request() -> bool:
                # Steering changes attribution, while the same native ask stays pending.
                return (
                    init is not None
                    and root is not None
                    and worker.root is root
                    and worker.review_workspace == str(init.path.parent)
                )

            note_operation = operation + ".note" if name == "Bash" else ""
            choices = ("allow once", "deny")
            descriptions = []
            for suggestion in context.suggestions or ():
                destination = {
                    "session": "this session and its agents",
                    "localSettings": "local project settings, including future sessions",
                    "projectSettings": "shared project settings, including future sessions",
                    "userSettings": "account settings across projects",
                }.get(suggestion.destination, "destination not verified")
                descriptions.append(
                    f"suggested permission for {destination} (saving unavailable)\n"
                    + json.dumps(suggestion.to_dict(), ensure_ascii=False)
                )
            answer, note = await terminal.ask(
                "approval",
                "\n".join(
                    filter(
                        None,
                        [
                            heading,
                            context.description,
                            context.decision_reason,
                            details,
                            *descriptions,
                        ],
                    )
                ),
                " · ".join(choices),
                lambda value: value in choices,
                operation=operation,
                source_available=current_init_request if init_tool else None,
                work_id=work_id,
                request_id=request_id,
                choices=choices,
                allows_note=(lambda: worker.permits(note_operation))
                if note_operation and request_id and context.tool_use_id
                else False,
            )

            def enabled() -> bool:
                return (
                    worker.permits(operation)
                    and (not init_tool or current_init_request())
                    and (not note or worker.permits(note_operation))
                )

            permissions.prepare_answer(request_id, enabled)
            if init is not None and init_tool and answer == "deny" and enabled():
                init.denied = True
            if answer == "deny":
                return sdk.PermissionResultDeny(message=note or "permission denied by the owner")
            if note:
                guidance.prepare(request_id, context.tool_use_id, work_id, note, enabled)
            return sdk.PermissionResultAllow(updated_input=command)

        saved_cwd: str | None = None
        if resume:
            saved = await asyncio.to_thread(sdk.get_session_info, resume, str(cwd))
            history = ClaudeSdkAdapter.session_history(resume, cwd)
            journal = await asyncio.to_thread(history.locate, resume, str(cwd))
            if saved is None or saved.session_id != resume or journal is None:
                raise SessionMismatch(
                    "The requested Claude conversation is unavailable in this folder"
                )
            # A native resume may re-enter its saved checkout before the first
            # public SDK event, even when launched from the trusted main project.
            from ._claude_trust import workspace_trusted

            saved_cwd = await asyncio.to_thread(saved_workspace, journal, resume, saved.cwd)
            if not saved_cwd or not await asyncio.to_thread(
                workspace_trusted, Path(saved_cwd), session_home=session_home
            ):
                raise LaunchRefused("workspace_trust_required")
            if Path(saved_cwd).resolve(strict=True) != cwd:
                await cls.check_account(executable, Path(saved_cwd))
        options = sdk.ClaudeAgentOptions(
            session_id=None if resume else thread,
            resume=resume if resume else None,
            cli_path=executable,
            cwd=cwd,
            add_dirs=list(additional_dirs),
            model=model,
            effort=effort,
            permission_mode=permission,
            system_prompt={"type": "preset", "preset": "claude_code"},
            setting_sources=["user", "project", "local"],
            settings=json.dumps({"env": _STARTUP_ENV}),
            # The SDK overlays (rather than replaces) its child environment.
            env={**dict.fromkeys(LAUNCH_ENVIRONMENT, ""), _SDK_CHECKPOINTS: "false"},
            can_use_tool=_permission,
            hooks={
                event: [sdk.HookMatcher(matcher="Bash", hooks=[guidance.hook])]
                for event in ("PostToolUse", "PostToolUseFailure")
            },
            extra_args={
                "replay-user-messages": None,
                "forward-subagent-text": None,
                "include-hook-events": None,
                **({"worktree": None} if new_worktree else {}),
            },
            include_partial_messages=True,
            max_buffer_size=_MAX_FINAL_TEXT_BYTES + 64 * 1024,
        )
        # SDK-internal diagnostics can contain native output. The worker owns
        # the content-free failure message and the terminal owns visible output.
        sdk_logger = logging.getLogger(sdk.__name__)
        sdk_logger.addHandler(logging.NullHandler())
        sdk_logger.propagate = False
        client = session_client(
            options, cwd if session_home else None, permissions=permissions, guidance=guidance
        )
        worker = cls(sdk, client, terminal, thread, cwd)
        worker.on_workspace = on_workspace
        try:
            with warnings.catch_warnings():
                # The selected profile intentionally supplies the bypass if configured.
                warnings.simplefilter("ignore", sdk.CanUseToolShadowedWarning)
                async with AsyncExitStack() as resume_gate:
                    if resume:
                        profile = Path(os.environ.get("CLAUDE_CONFIG_DIR", ""))
                        # Checkpoint panes open together under the host's recovery deadline.
                        deadline = os.environ.get("SKID_CHECKPOINT_DEADLINE_MS")
                        wait = max(0.0, int(deadline) / 1000 - time()) if deadline else None
                        try:
                            await resume_gate.enter_async_context(
                                _claude_daemon.wait_for_profile(profile, stopping, timeout=wait)
                            )
                        except _claude_daemon.ProfileBusy:
                            raise LaunchRefused("native_writer_busy") from None
                        except UnsupportedCapability:
                            raise LaunchRefused("native_writer_unverified") from None
                        await _claude_background.check_resume(executable, cwd, resume)
                        if stopping.is_set():
                            raise LaunchRefused("launch_cancelled")
                    await client.connect()
        except sdk.ClaudeSDKError:
            raise SdkUnavailable("Claude worker could not start its native session") from None
        try:
            await worker._load_settings(pin_endpoint=True)
            await worker._model_choices()
            if additional_dirs:
                _, directory_rules = await _claude_controls._request(
                    worker, "list_permission_rules"
                )
                reported = {
                    row.get("path")
                    for row in directory_rules.get("state", {}).get("workspaceDirectories", [])
                    if row.get("source") == "cliArg"
                }
                if reported != {str(path) for path in additional_dirs}:
                    raise ProtocolDefect("Claude did not confirm the selected launch directories")
            if resume or new_worktree:
                await worker._refresh_workspace(
                    Path(saved_cwd).resolve(strict=True) if saved_cwd else None
                )
                if new_worktree and worker.cwd == cwd.resolve(strict=True):
                    raise SessionMismatch("Claude did not enter a new worktree")
            if resume:
                await worker.restore_rewind_view()
                worker.goal, _ = await asyncio.to_thread(worker.history.command_state)
            if qualification and qualification(worker.qualification_settings()).intersection(
                _CHECKPOINT_REWINDS
            ):
                await worker._configure_checkpoints()
            if resume:
                await worker._restore_children()
            async with asyncio.TaskGroup() as group:
                receiver = group.create_task(worker._receive(guidance, permissions))
                try:
                    yield worker
                finally:
                    receiver.cancel()
        finally:
            await client.disconnect()

    async def _send(
        self,
        prompt: str,
        text: Input,
        priority: str = "next",
        *,
        operation: str = "send",
        init: ProjectInit | None = None,
    ) -> None:
        content = (
            await asyncio.to_thread(_claude_controls.input_content, text)
            if isinstance(text, ComposedInput)
            else text
        )
        if not self.connected:
            raise SdkUnavailable("Claude is disconnected")
        raw = text.text if isinstance(text, ComposedInput) else text
        literal_slash = operation in ("send", "steer", "queue") and raw.lstrip().startswith("/")
        if literal_slash:
            name = raw.lstrip().split(None, 1)[0][1:]
            if name in self.commands or name in self.native_command_names:
                raise UnsupportedCapability("Use the dedicated control for this Claude command")
        checkpoints = self.claude_controls.file_checkpointing or any(
            self.permits(action) for action in _CHECKPOINT_REWINDS
        )
        if checkpoints or claude_requires_inference_route(operation):
            await self._load_settings()
        if not self.connected or not self.permits(operation):
            raise UnsupportedCapability("Claude input is unavailable for the current profile")
        if checkpoints:
            if not self.checkpoints_wanted or any(
                self.permits(action) for action in _CHECKPOINT_REWINDS
            ):
                await self._configure_checkpoints()
        if not self.connected or not self.permits(operation):
            raise UnsupportedCapability("Claude input is unavailable for the current profile")
        if operation in ("goal.clear", "goal.inspect") and self.busy():
            raise UnsupportedCapability(
                "Wait for the current Claude turn or explicitly interrupt it"
            )
        require_input(self.permits, operation, text)
        if init is not None:
            init.before = _project_init.instructions(init.path)
        if priority == "later":
            self.queued_payloads[prompt] = composed_digest(text)

        async def _input() -> AsyncIterator[dict[str, Any]]:
            yield {
                "type": "user",
                "uuid": prompt,
                "message": {"role": "user", "content": content},
                "parent_tool_use_id": None,
                "priority": priority,
                **({"client_composed": True} if literal_slash else {}),
            }

        try:
            if init is not None:
                init.dispatched = True
            await self.client.query(_input())
        except asyncio.CancelledError:
            self.connected = False
            raise
        except self.sdk.ClaudeSDKError:
            self.connected = False
            raise SdkUnavailable("Claude worker lost its native session") from None

    @property
    def root_id(self) -> str | None:
        return (
            self.root.id if self.root and self.root.bound and not self.root.result.done() else None
        )

    async def capture_settings(self) -> dict[str, Any]:
        await self._load_settings()
        choices = await self._model_choices()
        public = self.qualification_settings()
        public.pop("inference_route", None)
        return {**public, "model_aliases": choices}

    async def _load_settings(self, *, pin_endpoint: bool = False) -> dict[str, Any]:
        query = self.client._query._send_control_request
        effective = await query({"subtype": "get_settings"})
        settings = effective.get("effective")
        if (
            pin_endpoint
            and effective["applied"].get("apiProvider") == "firstParty"
            and enrolled_claude_inference_route(settings)
        ):
            # Native may reload project settings between requests in the same turn.
            self._flag_environment[CLAUDE_ENDPOINT_KEY] = CLAUDE_ENROLLED_ENDPOINT
            await query(
                {"subtype": "apply_flag_settings", "settings": {"env": self._flag_environment}}
            )
            effective = await query({"subtype": "get_settings"})
            settings = effective.get("effective")
        self.observe_settings(effective["applied"])
        self.enrolled_inference_route = (
            (pin_endpoint or self.enrolled_inference_route)
            and self._flag_environment.get(CLAUDE_ENDPOINT_KEY) == CLAUDE_ENROLLED_ENDPOINT
            and self.model_provider == "firstParty"
            and isinstance(settings, dict)
            and enrolled_claude_inference_route(settings)
            and settings.get("env", {}).get(CLAUDE_ENDPOINT_KEY) == CLAUDE_ENROLLED_ENDPOINT
        )
        self.checkpoints_wanted = self._checkpoints_allowed(settings)
        self.workflows_enabled = (
            isinstance(settings, dict) and settings.get("disableWorkflows") is not True
        )
        return settings if isinstance(settings, dict) else {}

    @staticmethod
    def _checkpoints_allowed(settings: Any) -> bool:
        if (
            not isinstance(settings, dict)
            or settings.get("fileCheckpointingEnabled", True) is not True
        ):
            return False
        env = settings.get("env", {})
        if not isinstance(env, dict):
            return False
        return all(
            str(value).lower() in ("", "0", "false", "off", "no")
            for value in (os.environ.get(_NO_CHECKPOINTS, ""), env.get(_NO_CHECKPOINTS, ""))
        )

    async def _configure_checkpoints(self) -> None:
        # Noninteractive Claude ignores the user's file-checkpoint preference. Its
        # session-only switch works after handshake, before the first ordinary input.
        if self.checkpoints_wanted == self.claude_controls.file_checkpointing:
            return
        requested = "true" if self.checkpoints_wanted else "false"
        query = self.client._query._send_control_request
        try:
            await query(
                {
                    "subtype": "apply_flag_settings",
                    # Native replaces the flag-level env object on this update.
                    "settings": {"env": {**self._flag_environment, _SDK_CHECKPOINTS: requested}},
                }
            )
            settings = await self._load_settings()
            if (settings.get("env") or {}).get(
                _SDK_CHECKPOINTS
            ) != requested or self.checkpoints_wanted != (requested == "true"):
                raise ProtocolDefect("Claude did not confirm its session file-checkpoint setting")
        except (asyncio.CancelledError, TimeoutError, ProtocolDefect, self.sdk.ClaudeSDKError):
            self.connected = False
            raise
        self.claude_controls.file_checkpointing = self.checkpoints_wanted

    def observe_settings(self, applied: dict[str, Any]) -> None:
        if not isinstance(applied.get("model"), str):
            raise ProtocolDefect("Claude did not report its effective model")
        self.model = applied["model"]
        self.model_provider = applied.get("apiProvider")
        self.claude_controls.effort = applied.get("effort")
        value = applied.get("ultracode")
        self.orchestration = (
            value if applied.get("ultracodeAvailable") is True and type(value) is bool else None
        )

    async def _refresh_workspace(self, expected: Path | None = None) -> None:
        # Native tools can remove the former cwd. Query this account from a stable
        # directory and identify the running SDK writer, including across worktrees.
        self.workspace_confirmed = False
        info = await self.client.get_server_info() or {}
        pid = info.get("pid")
        if type(pid) is not int or pid <= 0:
            raise SessionMismatch("Claude did not identify the SDK writer")
        try:
            rows = await claude_control.list_sessions(
                str(self.client.options.cli_path), cwd=Path.home()
            )
            row = claude_control.match_session(rows, self.thread_id, pid)
            if not row.cwd or not Path(row.cwd).is_absolute():
                raise SessionMismatch("Claude did not report its working directory")
            actual = Path(row.cwd).resolve(strict=True)
            if not actual.is_dir():
                raise SessionMismatch("Claude reported a missing working directory")
            if expected is not None and actual != expected:
                raise SessionMismatch("Claude did not enter the requested working directory")
            if actual != self.cwd:
                if self.on_workspace is not None:
                    self.on_workspace(actual)
                self.history = ClaudeSdkAdapter.session_history(self.thread_id, actual)
        except (claude_control.ClaudeControlError, OSError):
            raise SdkUnavailable("Claude could not confirm its working directory") from None
        self.cwd = actual
        self.workspace_confirmed = True

    @property
    def review_workspace(self) -> str | None:
        return str(self.cwd) if self.workspace_confirmed else None

    def qualification_settings(self) -> dict[str, object]:
        return {
            name: value
            for name, value in (
                ("model", self.model),
                ("model_provider", self.model_provider),
                ("effort", self.claude_controls.effort),
                ("permission_mode", self.claude_controls.mode),
                ("inference_route", "enrolled" if self.enrolled_inference_route else None),
            )
            if isinstance(value, str) and value
        }

    async def _model_choices(self) -> dict[str, str]:
        info = await self.client.get_server_info()
        if isinstance(info, dict):
            if self.claude_controls.mode is None:
                self.claude_controls.mode = info.get("current_permission_mode")
            if not self.catalog_ready:
                self.replace_commands(info.get("commands"))
        rows = info.get("models") if isinstance(info, dict) else None
        if not isinstance(rows, list):
            return {}
        return {
            row["value"]: row["resolvedModel"]
            for row in rows
            if isinstance(row, dict)
            and isinstance(row.get("value"), str)
            and isinstance(row.get("resolvedModel"), str)
            and row["value"] != "default"
        }

    async def models(self) -> list[str]:
        return list(await self._model_choices())

    def replace_commands(self, commands: Any) -> None:
        if not isinstance(commands, list):
            return
        self.commands = {
            row["name"]: row
            for row in commands
            if isinstance(row, dict) and isinstance(row.get("name"), str) and row["name"]
        }
        self.catalog_ready = True
        self.native_command_names = self.terminal_commands | self.commands.keys()
        self.native_skills.intersection_update(self.commands)

    def commands_catalog(self) -> list[dict[str, str]]:
        catalog = []
        for name in sorted((self.commands.keys() | self.native_command_names) - {"theme"}):
            row = self.commands.get(name, {"name": name})
            catalog.append(
                {
                    key: row[key]
                    for key in ("name", "description", "argumentHint")
                    if isinstance(row.get(key), str) and row[key]
                }
            )
        return catalog

    async def page(
        self, cursor: str, direction: str = "asc", *, work_id: str = ""
    ) -> dict[str, Any]:
        native = cursor.removeprefix("row:")
        if work_id:
            child = self.tasks.child_for_work(work_id)
            if child is None:
                raise SessionMismatch("Claude work does not identify one native child")
            if native and not native.startswith(f"agent:{child}/"):
                raise SessionMismatch("The cursor belongs to another Claude child")
            if not native:
                return await self._page_child(child, "", direction)
        if native.startswith("agent:"):
            child, separator, message = native.removeprefix("agent:").partition("/")
            if not separator or not message:
                raise SessionMismatch("Invalid Claude child cursor")
            return await self._page_child(child, message, direction)
        cancelled = Event()
        try:
            return await asyncio.to_thread(self.history.page, cursor, direction, cancelled.is_set)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def _page_child(self, child: str, message: str, direction: str) -> dict[str, Any]:
        rows = await self._child_items(child)
        if not rows:
            return {"blocks": [], "next_cursor": ""}
        keys = list(rows)
        step = -1 if direction == "desc" else 1
        if message and message not in rows:
            raise SessionMismatch("The native Claude child item is unavailable")
        index = keys.index(message) if message else len(keys) - 1 if step == -1 else 0

        def cursor(offset: int) -> str:
            other = index + offset
            return f"row:agent:{child}/{keys[other]}" if 0 <= other < len(keys) else ""

        blocks = rows[keys[index]]
        return {
            "blocks": blocks if step == 1 else list(reversed(blocks)),
            "next_cursor": cursor(step),
            "previous_cursor": cursor(-step),
        }

    def live_blocks(self) -> list[dict[str, Any]]:
        return list(self.streams.values())

    async def restore_rewind_view(self) -> None:
        removed = await asyncio.to_thread(self.history.rewind_removed)
        if removed:
            await self.rewind_view(removed)

    async def _retained_work(
        self,
    ) -> tuple[dict[str, str], list[dict[str, Any]], bool]:
        children, packets, complete = await asyncio.to_thread(self.history.retained_work)
        retained = self.terminal.review_view.child_scopes(self.thread_id)
        for child, scope in children.items():
            if scope == f"agent:{child}":
                children[child] = self.tasks.agent_owners.get(child) or retained.get(child) or scope
        return children, packets, complete

    async def rewind_view(self, removed: set[str]) -> None:
        view = self.terminal.review_view
        children, complete = self.cut_children, True
        if removed:
            children, _, complete = await self._retained_work()
        kept_work: set[str] = set()
        removed_work: set[str] = set()
        if children is not None:
            kept_work.update(children.values())
            for child, work in self.tasks.agent_owners.items():
                if child in children:
                    kept_work.add(work)
                else:
                    removed_work.add(work)

        def discarded(position: tuple[str, ...]) -> bool:
            provider, thread, turn, item, *_ = position
            if provider != "claude" or thread != self.thread_id:
                return False
            source = item.removeprefix("live:").partition("/")[0]
            if turn in removed or source in removed:
                return True
            if children is None:
                return False
            if source.startswith("agent:"):
                return source.removeprefix("agent:") not in children
            return (
                turn in removed_work or turn.startswith("agent:") or "/agent/" in turn
            ) and turn not in kept_work

        async with view.lock:
            if not complete:
                view.note_gap("provider_projection_unverified")
            self.cut_children = children
            if children is not None:
                for child, work in tuple(self.tasks.agent_owners.items()):
                    if child not in children:
                        del self.tasks.agent_owners[child]
                        self.tasks.rows.pop(work, None)
                        self.tasks.stoppable.pop(work, None)
                        self.tasks.background.discard(work)
                self.tasks.tool_owners = {
                    tool: work
                    for tool, work in self.tasks.tool_owners.items()
                    if work in self.tasks.rows
                }
            for scope, row in tuple(self.streams.items()):
                source = row["source"]
                if discarded(("claude", self.thread_id, source["turn"], row["id"])):
                    self.streams.pop(scope)
            view.invalidate(
                discarded,
                kept_children=(self.thread_id, set(children)) if children is not None else None,
            )

    async def _child_items(self, child: str) -> dict[str, list[dict[str, Any]]]:
        children = self.cut_children
        if children is not None or child not in self.tasks.agent_owners:
            if children is None or child not in children:
                children, _, _ = await self._retained_work()
                if child not in children:
                    raise SessionMismatch("The Claude child is outside the retained branch")
            members = await asyncio.to_thread(
                self.sdk.list_subagents, self.thread_id, str(self.cwd)
            )
            if members.count(child) != 1:
                raise SessionMismatch("The native Claude child is not unique")
        messages = await asyncio.to_thread(
            self.sdk.get_subagent_messages, self.thread_id, child, str(self.cwd)
        )
        owner = self.tasks.agent_owners.get(child) or (children or {}).get(child)
        if owner is None:
            owner = "agent:" + child
        return await asyncio.to_thread(self.history.child_records, child, owner, messages)

    async def _restore_children(self) -> None:
        # The SDK lists files left by any branch. The retained parent call and
        # result establish which child scopes can be reopened.
        try:
            retained = await asyncio.to_thread(
                self.sdk.list_subagents, self.thread_id, str(self.cwd)
            )
            children, packets, complete = await self._retained_work()
            if not complete:
                self.terminal.review_view.note_gap("provider_projection_unverified")
            for packet in packets:
                self.tasks.update_task(packet)
        except (OSError, ValueError):
            self.terminal.review_view.note_gap("provider_projection_unverified")
            return
        for child, count in Counter(retained).items():
            if count != 1:
                self.terminal.review_view.note_gap("provider_projection_unverified")
                continue
            if self.cut_children is not None and child not in self.cut_children:
                continue
            if child not in self.tasks.agent_owners and (key := children.get(child)) is not None:
                self.tasks.rows[key] = {
                    "id": key,
                    "kind": "subagent",
                    "state": "retained",
                    "label": child,
                }
                self.tasks.agent_owners[child] = key

    def live_block(self) -> dict[str, Any] | None:
        return next(iter(self.streams.values()), None)

    def work(self) -> list[dict[str, str]]:
        rows = self.tasks.visible()
        if self.goal:
            goal = self.goal.copy()
            if goal["state"] == "active" and not self.busy():
                if self.failed_goal_turn == goal["id"]:
                    goal["state"] = "waiting after a provider error"
                elif self.deferred_goal is not None:
                    occurrence, tasks = self.deferred_goal
                    if occurrence == goal["id"] and not tasks.isdisjoint(
                        self.tasks.goal_deferring_tasks()
                    ):
                        goal["state"] = "waiting for background work"
            rows.append(goal)
        if root := self.root_id:
            rows.insert(0, {"kind": "turn", "id": root, "state": "running"})
        return rows

    async def work_inspection(self, scope: str) -> dict[str, Any]:
        return await self.tasks.inspect(self, scope)

    def _has_project_init(self) -> bool:
        return self.commands.get("init", {}).get("builtin") is True

    def available_actions(self) -> list[dict[str, Any]]:
        if not self.connected:
            return []
        actions = [workflow_start_offer(self)]
        actions.extend(command_actions(self))
        if (
            self._has_project_init()
            and _claude_controls._idle(self)
            and (cwd := self.review_workspace)
        ):
            offer = _project_init.offer(self.thread_id, cwd)
            offer["label"] = "Run /init (initialize or update project instructions)"
            actions.append(offer)
        if self.interrupt_receipts and self.busy():
            actions.append(
                {"operation": "session.interrupt", "target": self.thread_id, "scope": "session"}
            )
        actions.extend(
            {"operation": "work.stop", "target": key, "_grant": work_stop_grant(self.tasks, key)}
            for key in self.tasks.stoppable
        )
        actions.extend(
            {"operation": "background.stop", "target": key, "label": "Stop background shell"}
            for key in self.tasks.background_shells()
        )
        actions.extend(
            {"operation": "workflow.save", "target": key, "choices": WORKFLOW_LOCATIONS}
            for key, receipt in self.workflow_receipts.items()
            if "scriptSha256" in receipt
        )
        return [*actions, *_claude_controls.available(self)]

    async def act(
        self,
        operation: str,
        target_id: str,
        args: dict[str, Any],
        on_native_reply: Callable[[str], None] | None = None,
    ) -> str:
        if operation == "session.interrupt":
            if args or target_id != self.thread_id:
                raise InvalidAgentRequest(
                    "Interrupt takes the exact Claude session and no arguments"
                )
            async with self.claude_controls.lock:
                if not self.connected or not self.interrupt_receipts or not self.permits(operation):
                    raise UnsupportedCapability("Claude session interrupt is unavailable")
                receipt, effect = await _claude_controls._request(self, "interrupt")
            if on_native_reply:
                on_native_reply(receipt)
            waiting = effect.get("still_queued")
            if (
                not isinstance(waiting, list)
                or not all(isinstance(item, str) for item in waiting)
                or effect.get("cancelled", []) != []
            ):
                raise ProtocolDefect(
                    "Claude did not confirm the queue-preserving session interrupt"
                )
            return receipt
        if operation in ("workflow.start", "workflow.save", "work.stop", "background.stop"):
            return await control_work(self, operation, target_id, args, _STEER_CUSTODY_SECONDS)
        if operation in (
            "goal.set",
            "goal.clear",
            "goal.inspect",
            "input.skill",
            "skills.reload",
            *SESSION_DIAGNOSTICS,
        ):
            return await run_command(self, operation, target_id, args, _STEER_CUSTODY_SECONDS)
        return await _claude_controls.apply(self, operation, target_id, args, on_native_reply)

    async def steer(self, text: Input, action: str) -> tuple[str, str] | None:
        original = self.root
        if (
            original is None
            or original.result.done()
            or self.steering is not None
            or self.claude_controls.lock.locked()
            or not self.permits("steer")
            or (bool(self.unowned) and not original.observed)
            or not self.connected
        ):
            return None
        steering = self.steering = _Steer(action)
        digest = composed_digest(text) if isinstance(text, ComposedInput) else None
        try:
            async with asyncio.timeout(_STEER_CUSTODY_SECONDS):
                async with self.claude_controls.lock:
                    await self._send(action, text, operation="steer")
                while self.connected:
                    await steering.changed.wait()
                    steering.changed.clear()
                    # Replayed input can precede its canonical journal append.
                    for _ in range(4):
                        position = await asyncio.to_thread(
                            self.history.delivery_position, action, digest
                        )
                        if position:
                            root_id, _ = position
                            receiving = (
                                original if root_id == original.id else self.pending.get(root_id)
                            )
                            if not receiving and root_id not in self.completed:
                                receiving = self._observe_root(root_id)
                            if receiving:
                                receiving.steered.add(action)
                                self.unowned.discard(action)
                                if steering.result is not None and not receiving.result.done():
                                    outcome = self._for_root(receiving, steering.result)
                                    if outcome is not None:
                                        self._finish(receiving, outcome)
                            return position
                        await asyncio.sleep(0.05)
                    if steering.ended:
                        break
            raise ProtocolDefect("Claude did not prove the delivered user item")
        except (TimeoutError, ProtocolDefect, SdkUnavailable):
            # No new input may overtake a native command of unknown disposition.
            self.connected = False
            raise
        finally:
            self.steering = None

    async def interrupt(self, expected: str | None = None) -> None:
        if expected and self.root_id != expected:
            raise ValueError("turn ended")
        if self.root is not None or self.busy():
            try:
                await self.client.interrupt()
            except self.sdk.ClaudeSDKError:
                raise SdkUnavailable("Claude worker lost its native session") from None

    def busy(self) -> bool:
        return (
            bool(self.unowned) or self.synthetic or bool(self.root and not self.root.result.done())
        )

    def input_blocked(self) -> bool:
        return self.claude_controls.lock.locked()

    async def retire_if_idle(self) -> bool:
        # SDK disconnect terminates its process. Its foreground idle state and
        # background-task snapshots provide no atomic drain or handoff receipt.
        return False

    async def delivery_position(
        self, action: str, expected: ComposedInput | None = None, root_hint: str = ""
    ) -> tuple[str, str] | None:
        # Claude may keep a steer for a later turn. Its journal identifies the receiver.
        digest = composed_digest(expected) if expected else None
        return await asyncio.to_thread(self.history.delivery_position, action, digest)

    async def queued_item(
        self, action: str, payload_sha256: str, expected: ComposedInput | None = None
    ) -> str | None:
        if (
            (expected is None or composed_digest(expected) == payload_sha256)
            and action in self.native_queue
            and self.queued_payloads.get(action) == payload_sha256
        ):
            return action
        return None

    async def recall_queued(
        self, action: str, payload_sha256: str, expected: ComposedInput | None = None
    ) -> str | None:
        async with self.claude_controls.lock:
            if not self.connected or not self.permits("queue.recall"):
                raise UnsupportedCapability("Claude queue recall is unavailable")
            if not await self.queued_item(action, payload_sha256, expected):
                return None
            _, effect = await _claude_controls._request(
                self, "cancel_async_message", message_uuid=action
            )
            if effect.get("cancelled") is True and effect.get("message_uuid") == action:
                return action
            if effect.get("cancelled") is False and "message_uuid" not in effect:
                return None
            raise ProtocolDefect("Claude did not confirm withdrawal of this exact queued message")

    async def prior_inputs(
        self, home: Path, account: str, threads: dict[str, InputBindings], project: str | None
    ) -> tuple[list[TimedInput], bool]:
        from ._retained_conversations import claude_rows

        def read() -> tuple[list[TimedInput], bool]:
            catalog = claude_rows(home, account, "", "", "", included_threads=set(threads))
            matches: list[TimedInput] = []
            partial = catalog["truncated"]
            for row in catalog["conversations"]:
                thread = row["conversation"]["thread"]
                history = (
                    self.history
                    if thread == self.thread_id
                    else ClaudeSdkAdapter.session_history(thread, Path(row["cwd"]))
                )
                try:
                    found, limited = history.prior_inputs(threads[thread], project)
                except FileNotFoundError:
                    # Deletion or relocation crossed the native catalog read.
                    partial = True
                    continue
                matches.extend(found)
                partial |= limited
            return sorted(matches, key=lambda item: item[0], reverse=True), partial

        return await asyncio.to_thread(read)

    async def accepted_item(self, action: str, root: str) -> str:
        position = await self.delivery_position(action)
        return position[1] if position and position[0] == root else ""

    async def delivery_status(self, action: str, root: str) -> str | None:
        position = await self.delivery_position(action)
        if not position or position[0] != root or not position[1]:
            return None
        return "accepted" if root == action else "steered"

    async def run(
        self,
        text: Input,
        admitted: Callable[[str, str], None],
        action: str | None = None,
    ) -> Outcome:
        if self.busy() or self.claude_controls.lock.locked():
            return Outcome("failed", "busy")
        return await self._submit(text, action or str(uuid4()), admitted, "next")

    async def initialize_project(
        self,
        args: dict[str, Any],
        action: str,
        on_native_reply: Callable[[str], None],
        *,
        preset_target: str = "",
    ) -> tuple[str, str, str]:
        if preset_target:
            raise UnsupportedCapability("Claude has no project initialization presets")
        path = _project_init.selected_file(args, self.review_workspace, "CLAUDE.md")
        init = ProjectInit(path)
        item = ""

        def admitted(_root: str, native: str) -> None:
            nonlocal item
            item = native
            on_native_reply(native)

        try:
            outcome = await self._submit("/init", action, admitted, "next", init=init)
        except SdkUnavailable:
            if not init.dispatched:
                raise
            outcome = Outcome("unknown", "provider_lost")
        if not init.dispatched:
            raise UnsupportedCapability("The provider refused project initialization")
        if item and not init.shared_turn and self.review_workspace == str(path.parent):
            try:
                results = await asyncio.to_thread(
                    self.history.project_init_results, action, path.parent
                )
            except _INIT_JOURNAL_ERRORS:
                init.journal_unavailable = True
            else:
                for name, _, result, command in results:
                    init.observe(name, result, command)
        return init.readback(outcome, item)

    async def enqueue(
        self, text: Input, action: str, admitted: Callable[[str, str], None]
    ) -> Outcome:
        return await self._submit(text, action, admitted, "later")

    async def _submit(
        self,
        text: Input,
        action: str,
        admitted: Callable[[str, str], None],
        priority: str,
        *,
        init: ProjectInit | None = None,
    ) -> Outcome:
        root = _Root(asyncio.get_running_loop().create_future(), admitted, action, init=init)
        if isinstance(text, ComposedInput):
            root.input_digest = composed_digest(text)
        try:
            async with self.claude_controls.lock:
                operation = "queue" if priority == "later" else "send"
                if init is not None:
                    operation = _project_init.OPERATION
                    if not self._has_project_init() or not _claude_controls._idle(self):
                        raise UnsupportedCapability(
                            "Claude project initialization is unavailable now"
                        )
                    await self._refresh_workspace(init.path.parent)
                    if self.cwd != init.path.parent or not _claude_controls._idle(self):
                        raise UnsupportedCapability(
                            "Claude work or project changed before initialization"
                        )
                if not self.connected or not self.permits(operation):
                    return Outcome("failed", "provider_refused")
                if priority == "next" and self.busy():
                    return Outcome("failed", "busy")
                self.pending[action] = root
                if priority == "next":
                    self.root = root
                try:
                    await self._send(action, text, priority, operation=operation, init=init)
                except UnsupportedCapability:
                    if init is not None:
                        raise
                    return Outcome("failed", "provider_refused")
            try:
                result = await root.result
            except SdkUnavailable:
                if init is None:
                    raise
                # The native journal can still witness the initiating item.
                result = Outcome("unknown", "provider_lost")
            if not root.bound:
                try:
                    position = await asyncio.to_thread(
                        self.history.delivery_position, action, root.input_digest
                    )
                except _INIT_JOURNAL_ERRORS:
                    if init is None:
                        raise
                    init.journal_unavailable = True
                    return result
                if position and position[0] == action:
                    admitted(*position)
                elif init is None or result.state != "unknown":
                    raise ProtocolDefect("Claude did not prove the initiating user item")
            return result
        finally:
            if init is not None:
                init.shared_turn = bool(root.steered or self.steering)
            self.pending.pop(action, None)
            if self.root is root:
                self.root = None

    async def result_for_turn(self, root: str) -> Outcome:
        pending = self.pending.get(root)
        if pending is not None:
            return await asyncio.shield(pending.result)
        return self.completed.get(root, Outcome("unknown", "provider_result_unavailable"))

    def _observe_root(self, root_id: str, origin: dict[str, Any] | None = None) -> _Root:
        root = _Root(
            asyncio.get_running_loop().create_future(),
            lambda *_: None,
            root_id,
            bound=True,
            origin=origin,
            observed=True,
        )
        self.pending[root_id] = self.root = root
        return root

    def _finish(self, root: _Root, outcome: Outcome) -> None:
        self.completed[root.id] = outcome
        # Accepted results are sealed by the worker. Bridge its handoff to independent steers.
        if len(self.completed) > 32:
            self.completed.popitem(last=False)
        root.result.set_result(outcome)
        if root.observed:
            self.pending.pop(root.id, None)
            if self.root is root:
                self.root = None

    async def _receive(
        self, guidance: ClaudeApprovalGuidance, permissions: ClaudePermissionRequests
    ) -> None:
        try:
            await self._read_stream(guidance, permissions)
        except Exception:
            self._show_output("provider connection lost")
            self.terminal.review_view.note_gap("provider_connection_lost")
        else:
            self.terminal.review_view.note_gap("provider_connection_lost")
        finally:
            self.connected = False
            guidance.disconnected()
            self.changed.set()
            if self.steering:
                self.steering.changed.set()
            for root in self.pending.values():
                if not root.result.done():
                    if root.observed:
                        root.result.set_result(Outcome("unknown", "provider_lost"))
                    else:
                        root.result.set_exception(SdkUnavailable("Claude ended the result stream"))

    async def _read_stream(
        self, guidance: ClaudeApprovalGuidance, permissions: ClaudePermissionRequests
    ) -> None:
        # The pinned SDK's typed decoder drops command receipts, workflow detail and origin.
        query = self.client._query
        assert query is not None
        error_item = ""
        async for message in query.receive_messages():
            kind = message.get("type")
            thread = message.get("session_id")
            if thread and thread != self.thread_id:
                if kind == "system" and message.get("subtype") == "init":
                    raise SessionMismatch("Claude opened a different conversation")
                continue
            if thread != self.thread_id:
                continue
            if kind == "user" and not message.get("isReplay"):
                guidance.tool_result(message)
            _claude_controls.observe(self, message)
            if kind == "system" and message.get("subtype") == "commands_changed":
                self.replace_commands(message.get("commands"))
            if kind == "system" and message.get("subtype") == "init":
                self.terminal_commands = {
                    name
                    for name in message.get("terminal_slash_commands", ())
                    if isinstance(name, str)
                }
                self.interrupt_receipts = "interrupt_receipt_v1" in (
                    message.get("capabilities") or ()
                )
                self.native_command_names = {
                    name
                    for field in ("slash_commands", "terminal_slash_commands", "skills")
                    for name in message.get(field, ())
                    if isinstance(name, str)
                }
                self.native_skills = {
                    name for name in message.get("skills", ()) if isinstance(name, str)
                }
            if (
                kind == "system"
                and message.get("subtype") == "init"
                and isinstance(message.get("permissionMode"), str)
            ):
                self.claude_controls.mode = message["permissionMode"]
            nested = bool(message.get("agent_id") or message.get("parent_tool_use_id"))
            tool = message.get("tool_use_result")
            if (
                not nested
                and not message.get("isReplay")
                and (
                    kind == "user"
                    and isinstance(tool, dict)
                    and "worktreePath" in tool
                    or kind == "system"
                    and message.get("subtype") == "init"
                    and isinstance(message.get("cwd"), str)
                    and message["cwd"] != str(self.cwd)
                    or kind == "result"
                    and not self.workspace_confirmed
                )
            ):
                try:
                    await self._refresh_workspace()
                except (SessionMismatch, SdkUnavailable):
                    # The conversation can finish while its directory is unknown.
                    # A subsequent root result or workspace event checks again.
                    pass
            echoes = message.get("user_message_uuids")
            if not isinstance(echoes, list):
                echoes = (
                    [message.get("user_message_uuid")] if message.get("user_message_uuid") else []
                )
            automatic = self.root if self.root and self.root.origin else None
            if (
                not nested
                and not echoes
                and kind == "stream_event"
                and (message.get("event") or {}).get("type") == "message_start"
                and automatic is None
            ):
                active = await asyncio.to_thread(self.history.active_automatic)
                if active:
                    automatic = self._observe_root(*active)
            origin = message.get("origin") or {}
            auto_result = bool(
                automatic
                and automatic.origin
                and automatic.origin.get("runId")
                and automatic.origin["runId"] == origin.get("runId")
                and automatic.origin.get("kind") == origin.get("kind")
            )
            key = ""
            if kind == "system":
                key = self.tasks.apply(message)
                permissions.system_projected += 1
            if key:
                for child, work in self.tasks.agent_owners.items():
                    if work == key or work.startswith(key + "/agent/"):
                        self.terminal.review_view.remember_child_scope(self.thread_id, child, work)
            display_roots = echoes or ([automatic.id] if automatic else [])
            if not display_roots and not nested and kind in ("user", "assistant"):
                if isinstance(item := message.get("uuid"), str):
                    turn = await asyncio.to_thread(self.history.turn_for_item, item)
                    if turn:
                        display_roots = [turn]
            self._display(message, display_roots, key or self.tasks.owner(message))
            self.changed.set()
            self.changed = asyncio.Event()
            if nested:
                continue
            self._observe_attention(message)
            if (
                kind == "assistant"
                and not message.get("isReplay")
                and message.get("error")
                and isinstance(item := message.get("uuid"), str)
            ):
                error_item = item
            command = message.get("command_uuid") if kind == "command_lifecycle" else None
            state = message.get("state") if command else None
            if isinstance(command, str):
                if state == "queued" and command in self.queued_payloads:
                    self.native_queue.add(command)
                elif state in ("started", "completed", "cancelled", "discarded", "refused"):
                    self.native_queue.discard(command)
                    self.queued_payloads.pop(command, None)
            root = self.pending.get(command) if command else None
            if state == "started" and isinstance(command, str):
                if root is not None:
                    self.root = root
                else:
                    self.unowned.add(command)
            if isinstance(command, str) and state in (
                "completed",
                "cancelled",
                "discarded",
                "refused",
            ):
                self.unowned.discard(command)
                if root and not root.result.done() and state != "completed":
                    root.result.set_exception(ProtocolDefect("Claude did not deliver the command"))
            if (
                kind == "stream_event"
                and not echoes
                and (message.get("event") or {}).get("type") == "message_start"
            ):
                self.synthetic = True
            if kind == "result":
                self.synthetic = False
                self.unowned.difference_update(echoes)
                await self._observe_goal_result(message, error_item)
                error_item = ""
            if (steering := self.steering) and (
                command == steering.action
                or kind == "user"
                and message.get("uuid") == steering.action
                or steering.action in echoes
            ):
                steering.ended |= (
                    state in ("completed", "cancelled", "discarded", "refused") or kind == "result"
                )
                if kind == "result":
                    steering.result = message
                steering.changed.set()
            relevant = set(echoes)
            if automatic and auto_result:
                relevant.add(automatic.id)
            if kind == "user" and message.get("isReplay"):
                relevant.add(message.get("uuid"))
            for root in tuple(self.pending.values()):
                if not relevant.intersection({root.id, *root.steered}) or root.result.done():
                    continue
                if not root.bound:
                    position = await asyncio.to_thread(
                        self.history.delivery_position, root.id, root.input_digest
                    )
                    if position and position[0] == root.id:
                        root.admitted(*position)
                        root.bound = True
                outcome = self._for_root(root, message, automatic is root and auto_result)
                if outcome is not None:
                    self._finish(root, outcome)

    async def _observe_goal_result(self, message: dict[str, Any], error_item: str) -> None:
        failed = message.get("is_error") is True and message.get("terminal_reason") == "api_error"
        self.goal, warning = await asyncio.to_thread(
            self.history.goal_after_turn, error_item if failed else ""
        )
        if warning:
            self.terminal.show(warning["visibleText"])
            self.terminal.review_view.observe(warning, retain=True, rendered=True)
        if not self.goal or self.goal["state"] != "active":
            self.deferred_goal = self.failed_goal_turn = None
            return
        # Slash-command responses do not change the outcome of the last model turn.
        if not failed and not (type(turns := message.get("num_turns")) is int and turns > 0):
            return
        self.failed_goal_turn = self.goal["id"] if failed else None
        self.deferred_goal = None
        if message.get("terminal_reason") == "completed":
            # Claude skips its evaluator while a background shell or subagent is running.
            if running := self.tasks.goal_deferring_tasks():
                self.deferred_goal = self.goal["id"], running

    def _observe_attention(self, message: dict[str, Any]) -> None:
        if message.get("isReplay"):
            return
        match message.get("type"):
            case "rate_limit_event":
                info = message.get("rate_limit_info")
                if not isinstance(info, dict):
                    return
                allowed = ("allowed", "allowed_warning")
                status = info.get("status")
                overage_allowed = info.get("overageStatus") in allowed
                if status == "rejected" and not overage_allowed:
                    self.attention = {"kind": "usage_limit", "reason": "rate_limited"}
                    reset = info.get("resetsAt")
                    if type(reset) is int and 0 < reset < 253402300800:
                        self.attention["resets_at"] = reset
                elif (status in allowed or status == "rejected" and overage_allowed) and (
                    self.attention and self.attention["kind"] == "usage_limit"
                ):
                    self.attention = None
            case "assistant":
                error = message.get("error")
                if error == "authentication_failed":
                    self.attention = {"kind": "sign_in", "reason": "credential_rejected"}
                elif error == "rate_limit" and not (
                    self.attention and self.attention["kind"] == "usage_limit"
                ):
                    self.attention = {"kind": "usage_limit", "reason": "rate_limited"}
            case "result":
                if message.get("terminal_reason") in ("aborted_tools", "aborted_streaming"):
                    return
                if message.get("is_error") is not True and message.get("subtype") == "success":
                    self.attention = None
                elif message.get("api_error_status") == 401:
                    self.attention = {"kind": "sign_in", "reason": "credential_rejected"}
                elif message.get("api_error_status") == 429:
                    if not self.attention or self.attention["kind"] != "usage_limit":
                        self.attention = {"kind": "usage_limit", "reason": "rate_limited"}
                elif not self.attention or self.attention["kind"] == "work_failure":
                    self.attention = {"kind": "work_failure", "reason": "provider_failed"}

    def _show_output(self, text: str, work_id: str = "") -> None:
        self.terminal.show(text)
        self.terminal.review_view.observe_output("claude", self.thread_id, work_id, text)

    async def command_response(
        self, name: str, argument: str, operation: str, timeout: float = _STEER_CUSTODY_SECONDS
    ) -> dict[str, Any]:
        """Wait for the journal entry attached to this exact native input."""
        action = str(uuid4())
        await self._send(
            action, "/" + name + (" " + argument if argument else ""), "later", operation=operation
        )
        diagnostic = SESSION_DIAGNOSTICS.get(operation)
        try:
            async with asyncio.timeout(timeout):
                while self.connected:
                    self.goal, entry = await asyncio.to_thread(
                        self.history.command_state, action, diagnostic=diagnostic
                    )
                    if entry:
                        return entry
                    changed = self.changed
                    try:
                        async with asyncio.timeout(0.15):
                            await changed.wait()
                    except TimeoutError:
                        pass
        except (TimeoutError, asyncio.CancelledError):
            self.connected = False
            raise
        raise ProtocolDefect("Claude did not confirm the command")

    async def command_report(self, name: str, argument: str, operation: str) -> tuple[str, str]:
        entry = await self.command_response(name, argument, operation)
        run = entry.get("commandRun") or {}
        output, identifier = entry.get("content"), entry["uuid"]
        if (
            run.get("command") != name
            or run.get("args") != argument
            or not isinstance(output, str)
            or not output.startswith("<local-command-stdout>")
            or not output.endswith("</local-command-stdout>")
        ):
            raise ProtocolDefect("Claude did not provide the requested local command report")
        turn = await asyncio.to_thread(self.history.turn_for_item, identifier)
        if not turn:
            raise ProtocolDefect("Claude did not identify the report's conversation position")
        row = command_block(self.thread_id, turn, identifier, output)
        self.terminal.show(row["visibleText"])
        self.terminal.review_view.observe(row, retain=True, rendered=True)
        return identifier, row["visibleText"]

    def _display(self, message: dict[str, Any], echoes: list[str], owner: str) -> None:
        kind, item = message.get("type"), message.get("uuid")
        agent = message.get("agent_id")
        if owner and isinstance(agent, str) and self.tasks.agent_owners.get(agent) == owner:
            turn = agent
            if item:
                item = f"agent:{agent}/{item}"
        else:
            turn = (echoes[0] if echoes else "") or message.get("run_id") or owner
        scope = owner or "main"
        view = getattr(self.terminal, "review_view", None)
        if kind == "stream_event":
            event = message.get("event") or {}
            if event.get("type") == "message_start":
                self.streams.pop(scope, None)
                if item:
                    row = review_block(
                        "claude",
                        self.thread_id,
                        turn or item,
                        f"live:{item}",
                        "assistant",
                        None,
                        "",
                    )
                    if owner:
                        row["workId"] = owner
                    self.streams[scope] = row
            elif event.get("type") == "content_block_delta":
                delta = event.get("delta") or {}
                row = self.streams.get(scope)
                if row and delta.get("type") == "text_delta":
                    row["visibleText"] += delta.get("text", "")
            return
        if kind == "assistant":
            self.streams.pop(scope, None)
            local = message.get("local_command_run")
            if isinstance(local, dict) and local.get("command") == "heapdump":
                return  # The diagnostic action projects this private output separately.
        if not item:
            return
        if kind in ("assistant", "user"):
            content = message.get("message", {}).get("content", [])
            # A replayed user row is canonical only after history establishes its receiving turn.
            if not turn:
                if not owner:
                    return
            texts = []
            for row in content_blocks(
                self.thread_id,
                turn,
                item,
                kind,
                content,
                tool_result=message.get("tool_use_result"),
            ):
                if owner:
                    row["workId"] = owner
                item_kind = row["source"]["itemKind"]
                rendered = item_kind != "user" and not message.get("isReplay")
                if rendered:
                    self.terminal.show(row["visibleText"])
                if rendered and item_kind == "assistant":
                    texts.append(row["visibleText"])
                if view:
                    view.observe(row, retain=bool(owner), rendered=rendered)
            if texts:
                self.last_assistant[scope] = "\n".join(texts)
            return
        if kind == "result":
            if message.get("isReplay"):
                return
            work_id = owner or turn or ""
            self.streams.pop(scope, None)
            index = message.get("result_index")
            if type(index) is int and not owner:
                if self.result_index is not None and index > self.result_index + 1 and view:
                    view.note_gap("provider_projection_unverified")
                    self._show_output(
                        f"claude omitted {index - self.result_index - 1} result(s)", work_id
                    )
                self.result_index = index
            private_output = message.get("local_command") == "heapdump"
            answer = None if private_output else message.get("result")
            previous = self.last_assistant.pop(scope, None)
            if isinstance(answer, str) and answer and answer != previous:
                self._show_output(answer, work_id)
            reason = message.get("terminal_reason")
            subtype = message.get("subtype")
            if not private_output and (
                reason and reason != "completed" or message.get("is_error") or subtype != "success"
            ):
                details = [str(reason or subtype or "provider stopped")]
                if type(status := message.get("api_error_status")) is int:
                    details.append(f"http {status}")
                for value in [
                    message.get("startup_failure_reason"),
                    *(message.get("errors") or []),
                ]:
                    if (
                        isinstance(value, str)
                        and value
                        and value != answer
                        and value not in details
                    ):
                        details.append(value)
                detail = " · ".join(details)
                self._show_output(detail, work_id)
            # Streaming result usage covers the main turn. The per-model breakdown
            # and estimated cost are running totals and include child agents.
            shown = {
                label: message[key]
                for key, label in (
                    ("usage", "main_turn_usage"),
                    ("modelUsage", "cumulative_model_usage"),
                    ("total_cost_usd", "cumulative_estimated_cost_usd"),
                    ("duration_ms", "duration_ms"),
                    ("duration_api_ms", "duration_api_ms"),
                    ("num_turns", "num_turns"),
                )
                if message.get(key) is not None
            }
            if shown and view and turn and isinstance(item, str):
                row = review_block(
                    "claude",
                    self.thread_id,
                    turn,
                    item + "/usage",
                    "usage",
                    None,
                    json.dumps(shown),
                )
                if owner:
                    row["workId"] = owner
                view.observe(row, retain=True)
            return
        subtype = message.get("subtype")
        if not owner and not (
            kind == "system"
            and not (agent or message.get("parent_tool_use_id"))
            and subtype
            in ("status", "compact_boundary", "hook_started", "hook_progress", "hook_response")
        ):
            return
        if not view:
            return
        status = (message.get("patch") or {}).get("status") or message.get("status")
        description = message.get("summary") or message.get("description")
        if subtype == "compact_boundary":
            if not message.get("isReplay"):
                row = compaction_block(self.thread_id, item)
                self.terminal.show(row["visibleText"])
                view.observe(row, retain=True, rendered=True)
            return
        elif subtype in ("hook_started", "hook_progress", "hook_response"):
            stdout, stderr = message.get("stdout"), message.get("stderr")
            output = message.get("output")
            stdout_or_output = stdout or output
            if isinstance(stdout_or_output, str) and stdout_or_output.lstrip().startswith("{"):
                # Native structured hook stdout can include model-only context.
                try:
                    payload = json.loads(stdout_or_output)
                except ValueError:
                    payload = None
                output = "\n".join(
                    part
                    for part in (
                        payload.get("systemMessage") if isinstance(payload, dict) else None,
                        stderr,
                    )
                    if isinstance(part, str) and part
                )
            elif not isinstance(output, str) or not output:
                output = "\n".join(
                    value for value in (stdout, stderr) if isinstance(value, str) and value
                )
            description = "\n".join(
                value
                for value in (
                    message.get("hook_name"),
                    message.get("hook_event"),
                    message.get("outcome"),
                    output,
                )
                if isinstance(value, str) and value
            )
        if not description and status:
            description = str(status)
        if isinstance(description, str) and description and not message.get("isReplay"):
            self._show_output(description, owner or turn or "")
        for child in message.get("workflow_progress", []):
            if child.get("type") != "workflow_agent" or type(child.get("index")) is not int:
                continue
            child_id = f"{owner}/agent/{child['index']}"
            if type(attempt := child.get("attempt")) is not int:
                continue
            parts = [
                f"{label}: {child[key]}"
                for label, key in (
                    ("prompt preview", "promptPreview"),
                    ("result preview", "resultPreview"),
                    ("error", "error"),
                )
                if child.get(key)
            ]
            if not parts:
                continue
            row = review_block(
                "claude",
                self.thread_id,
                child_id,
                f"{child_id}/attempt/{attempt}",
                "status",
                None,
                "\n".join(parts),
            )
            row["workId"] = child_id
            view.observe(row, retain=True)

    def _for_root(
        self, root: _Root, message: dict[str, Any], automatic: bool = False
    ) -> Outcome | None:
        if (
            message.get("session_id") != self.thread_id
            or message.get("parent_tool_use_id")
            or message.get("agent_id")
        ):
            return None
        echoes = message.get("user_message_uuids") or [message.get("user_message_uuid")]
        if not automatic and (
            not isinstance(echoes, list) or not set(echoes).intersection({root.id, *root.steered})
        ):
            return None
        kind = message.get("type")
        if kind == "assistant":
            text = [
                p["text"]
                for p in message.get("message", {}).get("content", [])
                if p.get("type") == "text"
            ]
            if text:
                root.partial = "\n".join(text)
        if kind != "result":
            return None
        reason = message.get("terminal_reason") or ""
        if reason in ("aborted_streaming", "aborted_tools"):
            return Outcome("interrupted", reason, root.partial)
        if message.get("is_error") is True or message.get("subtype") != "success":
            return Outcome(
                "failed",
                reason
                or (message.get("subtype") if message.get("subtype") != "success" else None)
                or (
                    "rate_limited" if message.get("api_error_status") == 429 else "provider_failed"
                ),
                root.partial,
            )
        if root.init is not None:
            root.init.completed = True
            if not root.steered and self.steering is None:
                root.init.observe_denials(message.get("permission_denials"))
        answer = message.get("result")
        return Outcome("answered", answer=answer if isinstance(answer, str) else "")


async def _ask(
    terminal: WorkerTerminal,
    parameters: dict[str, Any],
    work_id: str,
    request_id: str | None,
    operation: str,
) -> dict[str, Any]:
    answers: dict[str, str] = {}
    for question in parameters["questions"]:
        prompt = question["question"]
        options = "\n".join(
            f"{option['label']} · {option['description']}" for option in question["options"]
        )
        multiple = question.get("multiSelect") is True

        answer, _ = await terminal.ask(
            "question",
            f"{prompt}\n{options}",
            "type choices separated by commas, or your own answer."
            if multiple
            else "type a choice or your own answer.",
            lambda value: bool(value.strip()),
            work_id=work_id,
            operation=operation,
            request_id=request_id or "",
            choices=[option["label"] for option in question["options"]],
            allows_text=True,
        )
        answers[prompt] = answer
    return {**parameters, "answers": answers}
