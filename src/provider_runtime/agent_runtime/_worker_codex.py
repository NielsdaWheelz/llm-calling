"""The managed worker's single-writer Codex conversation."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, ExitStack, aclosing, asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from . import _codex_task_references as task_references
from . import _codex_worker_controls as controls
from . import _project_init
from ._action_forms import GOAL_STATUSES, goal_form
from ._codex_decisions import command_choices, mcp_choices, mcp_family, policy_effect
from ._codex_model_mount import NAMESPACE, ModelTool, open_model_mount
from ._codex_visible import assistant_markdown, delegated_output
from ._codex_worktree import CodexWorktreeLaunch, checkout_guard
from ._codex_worktree_creation import WorktreeCreation
from ._input_attachments import (
    CODEX_ROOT_QUESTION_STEER,
    IMAGE_TYPES,
    ComposedInput,
    Input,
    base64_part_digest,
    composed_digest,
    native_digest,
    require_input,
)
from ._input_history import InputBindings, TimedInput, native_input_text
from ._limits import _MAX_MESSAGE_BYTES
from ._review_items import block, codex_file_change, display_json, tool_content, visible_text
from ._worker_terminal import WorkerTerminal
from .auth import LAUNCH_ENVIRONMENT
from .codex_app_server import (
    CodexAppServerClient,
    CodexAppServerConfig,
    CodexAppServerResponseError,
    CodexConnectionUnavailable,
    CodexNotification,
    CodexRequestId,
    CodexServerRequest,
    CodexThread,
    managed_codex_endpoint,
)
from .codex_control import codex_quota_reset
from .errors import (
    AgentRuntimeDefect,
    AgentRuntimeError,
    InvalidAgentRequest,
    LaunchRefused,
    ProtocolDefect,
    RecallNotSent,
    SessionMismatch,
    UnsupportedCapability,
)
from .worker import Attention, Outcome


@dataclass
class _Turn:
    id: str
    thread: str
    source_profile: dict[str, object] | None
    done: asyncio.Future[Outcome] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )
    items: dict[str, dict[str, Any]] = field(default_factory=dict)
    answer: str = ""
    final_item: str = ""
    progress: dict[str, str] = field(default_factory=dict)
    input_vetoed: bool = False
    review: bool = False
    review_delegate: str | None = None
    task_references: tuple[str, ...] = ()


@dataclass
class _Admission:
    text: Input
    queued: bool
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    observed: tuple[_Turn, str] | None = None
    ended_turns: set[str] = field(default_factory=set)
    previous_turn: str | None = None
    queue_id: str | None = None
    recall: Literal["unknown", "recalled"] | None = None

    @property
    def needs_receipt_check(self) -> bool:
        return bool(self.ended_turns) or self.recall == "unknown"


class CodexWorker:
    attachment_provider = "Codex"

    @property
    def can_steer(self) -> bool:
        turn = self._active.get(self.root_id or "")
        if turn is not None and turn.review:
            return False
        pending = self.client.pending_callbacks
        if not any(request.kind == "permission" for request in pending):
            return self.terminal.interaction is None
        if len(pending) != 1 or turn is None:
            return False
        request = pending[0]
        mode = self.effective.get("collaborationMode")
        return (
            request.method == "item/tool/requestUserInput"
            and request.params.get("isBlocking") is True
            and request.params.get("threadId") == self.thread.id
            and request.params.get("turnId") == turn.id
            and isinstance(mode, dict)
            and mode.get("mode") == "plan"
            and turn.source_profile == self.qualification_settings()
            and self.permits("request.answer.question.root")
            and self.permits(CODEX_ROOT_QUESTION_STEER)
        )

    @property
    def blocking_question(self) -> bool:
        return any(
            request.method == "item/tool/requestUserInput"
            and request.params.get("isBlocking") is True
            for request in self.client.pending_callbacks
        )

    def _check_direct_input(self, text: Input, action: str, *, steering: bool) -> None:
        if not self.can_steer:
            raise UnsupportedCapability("Codex cannot accept direct input during this work")
        if self.blocking_question:
            if (
                self.task_reference_input(action)
                or isinstance(text, ComposedInput)
                and not steering
            ):
                raise UnsupportedCapability(
                    "this input is unavailable during the Codex question",
                    reason="question_text_only",
                )
            require_input(
                self.permits, CODEX_ROOT_QUESTION_STEER, text, reason="question_text_only"
            )
        elif steering:
            require_input(self.permits, "steer", text)

    @property
    def review_workspace(self) -> str | None:
        cwd = self.effective.get("cwd")
        return cwd if isinstance(cwd, str) else None

    def __init__(
        self,
        client: CodexAppServerClient,
        thread: CodexThread,
        terminal: WorkerTerminal,
        effort: str | None,
    ) -> None:
        self.client = client
        self.permits: Callable[[str], bool] = lambda _operation: False
        self.thread = thread
        self.terminal = terminal
        self.view = terminal.review_view
        self.effort = effort
        self.effective = dict(thread.settings)
        metadata = self.effective["thread"]
        if isinstance(metadata, dict):
            self.effective["environments"] = metadata.get("environments")
        self.rerouted = False
        self.attention: Attention | None = None
        self.daemon_cli: tuple[Path, Path] | None = None
        self.feedback_account = ""
        self.task_references_enabled = False
        self.worktree_creation: WorktreeCreation | None = None
        self.task_reference_input: Callable[[str], tuple[str, ...]] = lambda _: ()
        self.warnings: deque[tuple[str, str]] = deque(maxlen=20)
        self.quota_reset: int | None = None
        self.root_id: str | None = None
        self._active: dict[str, _Turn] = {}
        self._last_turn: dict[str, dict[str, Any]] = {}
        self._native_controls: controls._Controls | None = None
        self._requests: dict[CodexRequestId, asyncio.Task[None]] = {}
        self._waiting: dict[str, _Admission] = {}
        self._threads: dict[str, dict[str, Any]] = {}
        self._hooks: dict[tuple[str, str], dict[str, str]] = {}
        self._goal: dict[str, Any] | None = None
        self._goals_available = False
        self._reader = asyncio.create_task(self._receive())
        if isinstance(metadata, dict):
            for native in metadata.get("turns", []):
                if native.get("status") == "inProgress":
                    self._event("turn/started", {"threadId": thread.id, "turn": native})

    @classmethod
    @asynccontextmanager
    async def open(
        cls,
        executable: Path,
        cwd: Path,
        terminal: WorkerTerminal,
        model: str | None,
        effort: str | None,
        approval: str | None,
        sandbox: str | None,
        resume: str = "",
        *,
        additional_dirs: tuple[Path, ...] = (),
        worktree: CodexWorktreeLaunch | None = None,
        model_worktree_grants: frozenset[str] = frozenset(),
        worktree_gate: Path | None = None,
        restore_archive: bool = False,
        retained_account: str = "",
        owner_fd: int | None = None,
        on_native_start: Callable[[int, str, Path], None] | None = None,
    ) -> AsyncIterator[CodexWorker]:
        environment = {
            key: value for key, value in os.environ.items() if key not in LAUNCH_ENVIRONMENT
        }
        native_home = Path(environment.get("CODEX_HOME", str(Path.home() / ".codex")))
        async with (
            managed_codex_endpoint(executable, environment, owner_fd=owner_fd) as endpoint,
            CodexAppServerClient(
                CodexAppServerConfig(
                    endpoint=endpoint,
                    request_policy="ask_owned",
                    experimental_api=True,
                    callbacks=True,
                    stock_observations=True,
                    managed_session=True,
                    client_name="skid",
                    client_title="skid",
                )
            ) as client,
            # A caller's admission failure is not a failed MCP serving task.
            aclosing(AsyncExitStack()) as model_mount_stack,
        ):
            if on_native_start is not None:
                from .claude_control import ClaudeControlError, process_start_identity

                try:
                    start = process_start_identity(endpoint.process.pid)
                except ClaudeControlError:
                    raise SessionMismatch("cannot verify the Codex app-server process") from None
                on_native_start(endpoint.process.pid, start, endpoint.path)
            await cls.check_account(client)
            config: dict[str, object] = {}
            if effort:
                config["model_reasoning_effort"] = effort
            if reply := os.getenv("SKID_REPLY_TO"):
                config["shell_environment_policy.set.SKID_REPLY_TO"] = reply
            allocation = ExitStack()
            if worktree is not None:
                model_mount_stack.callback(allocation.close)
                try:
                    worktree.lease = allocation.enter_context(
                        checkout_guard(worktree.record.parent / "worktree-operations.lock")
                    )
                except BlockingIOError:
                    raise LaunchRefused("worktree_removal_in_progress") from None
                cwd = await worktree.create(client, native_home)
            settings: dict[str, object] = dict(cwd=str(cwd), model=model, config=config)
            if not resume:
                settings.update(approvalPolicy=approval, sandbox=sandbox)
            workspace_roots = list(dict.fromkeys(map(str, (cwd, *additional_dirs))))
            if additional_dirs:
                settings["runtimeWorkspaceRoots"] = workspace_roots
            version = str(client.metadata.get("userAgent", "")).split(" ", 1)[0]
            reference_build = version.endswith("/0.171.0")
            from ._retained_conversations import scope, uuid
            from .archive import ArchiveError

            account = ""
            try:
                account = scope("Codex", native_home)
            except (ArchiveError, OSError):
                pass  # no account proof means no native feedback export
            registrations = native_home / ".provider-runtime" / "codex-task-references"
            fork_from = worktree.fork_from if worktree is not None else ""
            dynamic_reader = bool(
                reference_build and account and uuid(resume) and (registrations / resume).is_file()
            )
            model_tools: list[ModelTool] = []
            mounted_reader = bool(
                reference_build and account and uuid(resume) and not dynamic_reader
            )
            if mounted_reader:
                model_tools.append(task_references.model_tool(lambda: worker))
            creation = None
            if reference_build and account and model_worktree_grants and not fork_from:
                from ._codex_worktree_tools import attachment_reader, tools_available

                if await tools_available(client, native_home, cwd):
                    if "worktree.model.list" in model_worktree_grants:
                        model_tools.append(
                            attachment_reader(client, lambda: worker.permits("worktree.model.list"))
                        )
                    if (
                        "worktree.model.tools" in model_worktree_grants
                        and worktree_gate is not None
                    ):
                        creation = WorktreeCreation(
                            client,
                            native_home,
                            worktree_gate,
                            lambda: worker.permits("worktree.model.create"),
                        )
                        model_tools.extend(creation.tools())
            if resume and retained_account:
                from ._retained_conversations import codex_rows

                try:
                    page = await codex_rows(client, retained_account, str(cwd), "", resume)
                except ArchiveError:
                    raise controls.ArchiveSelectionUnavailable(
                        "retained_selection_changed"
                    ) from None
                rows = page["conversations"]
                if len(rows) != 1 or rows[0]["archived"] != restore_archive:
                    raise controls.ArchiveSelectionUnavailable("retained_selection_changed")
            if resume:
                await controls.read_before_resume(client, resume, cwd, restore=restore_archive)
            mount = await model_mount_stack.enter_async_context(
                open_model_mount(client, cwd, () if fork_from else model_tools)
            )
            if mount is not None:
                config[f"mcp_servers.{NAMESPACE}"] = mount.config
            try:
                if resume:
                    thread = await client.thread_resume(resume, **settings)
                    if thread.id != resume:
                        raise SessionMismatch("Codex resumed a different conversation")
                elif fork_from:
                    thread = await client.thread_fork(
                        fork_from, **settings, deferGoalContinuation=True, excludeTurns=True
                    )
                else:
                    thread = await client.thread_start(
                        **settings,
                        historyMode="paginated",
                        **({"dynamicTools": [task_references.SPEC]} if reference_build else {}),
                    )
            except CodexAppServerResponseError as error:
                if (
                    resume
                    and worktree is None
                    and not restore_archive
                    and error.method == "thread/resume"
                    and error.code == -32600
                    and error.detail == f"thread {resume} already has an active writer"
                ):
                    raise LaunchRefused("native_writer_active") from None
                data = error.data
                if (
                    not resume
                    and worktree is None
                    and isinstance(data, dict)
                    and data.get("reason") == "cloudConfigBundle"
                    and data.get("errorCode") == "Auth"
                    and data.get("action") == "relogin"
                ):
                    raise LaunchRefused("credential_rejected") from None
                if mount is not None:
                    raise ProtocolDefect("Codex rejected the selected conversation open") from None
                raise
            if additional_dirs and thread.settings.get("runtimeWorkspaceRoots") != workspace_roots:
                raise ProtocolDefect("Codex did not confirm the selected workspace roots")
            if worktree is not None:
                await worktree.bind(client, native_home, thread)
                allocation.close()
                worktree.lease = None
                os.chdir(cwd)
            worker = cls(client, thread, terminal, effort)
            worker.feedback_account = account
            if reference_build and account and uuid(thread.id) and not (resume or fork_from):
                try:
                    registrations.mkdir(mode=0o700, parents=True, exist_ok=True)
                    (registrations / thread.id).touch(mode=0o600)
                    dynamic_reader = True
                except OSError:
                    pass
            if mount is not None:
                mount.bind(worker)
                worker.worktree_creation = creation
            worker.task_references_enabled = dynamic_reader or (
                mounted_reader and mount is not None
            )
            if (home := environment.get("CODEX_HOME")) and Path(home).is_absolute():
                worker.daemon_cli = executable, Path(home).resolve()
            try:
                await controls.initialize(worker)
                try:
                    await worker.goal("get", {})
                except CodexAppServerResponseError:
                    # Unavailable under this effective profile, or not yet materialized.
                    pass
                yield worker
            finally:
                if worker.worktree_creation is not None:
                    await worker.worktree_creation.close()
                # The reader must remain available to deliver work and answer decisions
                # while native shutdown waits for an admission racing the idle sample.
                if not await client.drain_managed():
                    worker._reader.cancel()
                await asyncio.gather(worker._reader, return_exceptions=True)
                await controls.close(worker)
                for task in worker._requests.values():
                    task.cancel()
                await asyncio.gather(*worker._requests.values(), return_exceptions=True)

    @property
    def thread_id(self) -> str:
        return self.thread.id

    async def unread_revision(self) -> str:
        try:
            reply = await self.client.request(
                "thread/read", {"threadId": self.thread.id, "includeTurns": False}
            )
        except CodexAppServerResponseError:
            return ""
        if not isinstance(reply, dict):
            return ""
        returned = reply.get("thread")
        if not isinstance(returned, dict) or returned.get("id") != self.thread.id:
            return ""
        state = reply.get("readState")
        if isinstance(state, dict) and state.get("firstUnread") is not None:
            revision = state.get("revision")
            if isinstance(revision, str) and revision:
                return revision
        return ""

    @staticmethod
    async def check_account(client: CodexAppServerClient) -> None:
        try:
            account = await client.account()
        except CodexConnectionUnavailable:
            raise LaunchRefused("provider_unavailable") from None
        except CodexAppServerResponseError as error:
            if isinstance(error.data, dict) and error.data.get("action") == "relogin":
                raise LaunchRefused("credential_rejected") from None
            raise LaunchRefused("provider_unavailable") from None
        if (
            not isinstance(account, dict)
            or "account" not in account
            or type(account.get("requiresOpenaiAuth")) is not bool
        ):
            raise LaunchRefused("provider_unavailable")
        if account.get("account") is None and account["requiresOpenaiAuth"]:
            raise LaunchRefused("credential_unavailable")

    async def page(
        self, cursor: str, direction: str = "asc", *, work_id: str = ""
    ) -> dict[str, Any]:
        thread = work_id or self.thread.id
        if thread != self.thread_id and (
            thread not in self.client.children or self._history_mode(thread) is None
        ):
            await self._child_info(thread)
        mode = self._history_mode(thread)
        if mode is None:
            raise ProtocolDefect("Codex did not identify this thread's history format")
        try:
            return await _page(self.client, self.thread_id, thread, cursor, direction, mode)
        except CodexAppServerResponseError as error:
            if not controls.missing_fresh_memory_history(self, thread, cursor, error):
                raise
            return {"blocks": [], "next_cursor": ""}

    def _history_mode(self, thread: str) -> str | None:
        metadata = (
            self.effective.get("thread") if thread == self.thread_id else self._threads.get(thread)
        )
        mode = metadata.get("historyMode") if isinstance(metadata, dict) else None
        return mode if mode in ("legacy", "paginated") else None

    async def _child_info(self, thread: str) -> None:
        # A fork may replay activity from its source. Only native ancestry
        # establishes a child's identity, even when viewing a saved citation.
        chain: dict[str, tuple[str, dict[str, Any]]] = {}
        child = thread
        while child != self.thread.id:
            if child in chain:
                raise ProtocolDefect("Codex returned a cycle in the native child tree")
            try:
                result = await self.client.request(
                    "thread/read", {"threadId": child, "includeTurns": False}
                )
            except CodexAppServerResponseError as error:
                if error.code in (-32600, -32602):
                    raise SessionMismatch("unknown Codex child") from None
                raise
            info = result.get("thread") if isinstance(result, dict) else None
            if not isinstance(info, dict) or info.get("id") != child:
                raise ProtocolDefect("Codex returned a different thread")
            parent = self.client.child_parent(info)
            if parent is None:
                raise SessionMismatch("work is outside this Codex conversation")
            chain[child] = (parent, info)
            if parent in self.client.children:
                break
            child = parent
        for verified, (parent, info) in chain.items():
            self.client.children[verified] = parent
            self._threads[verified] = self._threads.get(verified, {}) | info

    async def _child_activity(self, child: str, state: str) -> None:
        try:
            await self._child_info(child)
        except SessionMismatch:
            return
        self._threads[child]["activity"] = state
        legacy = self._history_mode(child) == "legacy"
        try:
            page = await self.client.request(
                "thread/turns/list",
                {
                    "threadId": child,
                    "itemsView": "full" if legacy else "notLoaded",
                    "sortDirection": "desc",
                    "limit": 1,
                },
            )
        except CodexAppServerResponseError as error:
            if error.is_unmaterialized_history(child):
                return
            raise
        if not isinstance(page, dict) or not page["data"]:
            return
        native = page["data"][0]
        turn_id = native["id"]
        if native["status"] == "inProgress" and turn_id not in self._active:
            self._event("turn/started", {"threadId": child, "turn": native})
        final = native["status"] in ("completed", "interrupted", "failed")

        def observe(item: dict[str, Any], cutoff: str | None) -> None:
            if row := _row(self.thread_id, child, turn_id, item, cutoff, streaming=not final):
                self.view.observe(row, retain=False, conversation=self.thread_id, archival=True)
            if (
                item.get("type") == "agentMessage"
                and item.get("phase") == "final_answer"
                and turn_id in self._active
            ):
                self._active[turn_id].answer = item["text"]

        if legacy:
            for item, cutoff in _legacy_passage_items(native):
                observe(item, cutoff)
        else:
            async for _, item, _stamp in self._history_items(child, turn_id, chronological=True):
                observe(item, turn_id if final else None)
        if turn_id in self._active and final:
            self._event("turn/completed", {"threadId": child, "turn": native}, archival=True)
        self.terminal.changed()

    def live_blocks(self) -> list[dict[str, Any]]:
        rows = []
        for turn in self._active.values():
            for item in turn.items.values():
                if row := _row(self.thread_id, turn.thread, turn.id, item, None, streaming=True):
                    rows.append(row)
        return rows

    def live_block(self) -> dict[str, Any] | None:
        rows = self.live_blocks()
        return rows[-1] if rows else None

    async def capture_settings(self) -> dict[str, Any]:
        return {**controls.settings(self), "model": self.model}

    def qualification_settings(self) -> dict[str, object]:
        native = self.effective
        settings: dict[str, object] = {}
        profile = native.get("activePermissionProfile")
        if "activePermissionProfile" in native and (
            profile is None or isinstance(profile, dict) and isinstance(profile.get("id"), str)
        ):
            settings["permission_profile"] = display_json(profile)
        if isinstance(reviewer := native.get("approvalsReviewer"), str):
            settings["approvals_reviewer"] = reviewer
        if mode := self._history_mode(self.thread_id):
            settings["history_mode"] = mode
        if "serviceTier" in native and native["serviceTier"] is None:
            settings["service_tier"] = "default"
        for key, value in (
            ("model", self.model),
            ("model_provider", native.get("modelProvider")),
            ("effort", native.get("reasoningEffort")),
            ("service_tier", native.get("serviceTier")),
            ("approval_policy", native.get("approvalPolicy")),
            ("sandbox", native.get("sandbox")),
        ):
            if isinstance(value, str) and value:
                settings[key] = value
            elif isinstance(value, dict) and key in ("sandbox", "approval_policy"):
                # A mode name loses writable roots, network grants and granular approvals.
                settings[key] = display_json(value)
        if self._native_controls is not None:
            for key in (
                "goals",
                "wake_on_agent_messages",
                "in_app_local_automation",
                "default_mode_request_user_input",
            ):
                if key in self._native_controls.features:
                    settings[key] = "true" if self._native_controls.features[key] else "false"
        return settings

    async def models(self) -> list[str]:
        from .model_catalog import read_codex_model_catalog

        catalog = await read_codex_model_catalog(self.client)
        return [model.dispatch_model for model in catalog.models]

    def commands_catalog(self) -> list[dict[str, str]]:
        state = self._native_controls
        if state is None:
            return []
        return [
            {
                "name": skill["name"],
                **({"description": skill["description"]} if skill.get("description") else {}),
            }
            for skill in sorted(state.skills.values(), key=lambda item: item["name"])
            if skill["enabled"]
        ]

    @property
    def model(self) -> str:
        return str(self.effective.get("model") or "") if not self.rerouted else ""

    def _observe_settings(self, message: CodexNotification) -> None:
        if message.params.get("threadId") != self.thread.id:
            return
        if message.method == "model/rerouted":
            # A provider-selected safety route has no reproducible launch grant.
            self.rerouted = True
        elif message.method == "thread/settings/updated":
            values = message.params["threadSettings"]
            if not isinstance(values, dict):
                raise ProtocolDefect("Codex returned invalid native thread settings")
            for key in (
                "model",
                "modelProvider",
                "approvalPolicy",
                "approvalsReviewer",
                "cwd",
                "activePermissionProfile",
                "serviceTier",
                "multiAgentMode",
                "collaborationMode",
                "disabledPluginIds",
                "environments",
            ):
                if key in values:
                    self.effective[key] = values[key]
                else:
                    self.effective.pop(key, None)
            self.effective["reasoningEffort"] = values.get("effort")
            self.effective["sandbox"] = values["sandboxPolicy"]

    @property
    def connected(self) -> bool:
        return (
            self.client.usable
            and not self._reader.done()
            and not (self._native_controls and self._native_controls.removal_dispatched)
        )

    def busy(self) -> bool:
        return self.root_id is not None or self.input_blocked()

    def checkout_pending(self) -> bool:
        return self.worktree_creation is not None and self.worktree_creation.busy

    def input_blocked(self) -> bool:
        return controls.blocks_input(self)

    @property
    def attachment_types(self) -> tuple[str, ...]:
        state = self._native_controls
        model = state.models.get(self.model, {}) if state is not None else {}
        return IMAGE_TYPES if "image" in model.get("inputModalities", ()) else ()

    def validate_input(self, prompt: ComposedInput, operation: str) -> None:
        if not prompt.attachments or any(
            part.kind != "image" or part.media_type not in self.attachment_types
            for part in prompt.attachments
        ):
            raise InvalidAgentRequest("the current Codex model cannot receive this image")
        if operation == "queue":
            encoded_media = sum(
                4 * ((part.path.stat().st_size + 2) // 3) for part in prompt.attachments
            )
            encoded_text = len(json.dumps(prompt.text).encode())
            # Native queue receipts echo inline media in a bounded RPC frame.
            overhead = 4096 + 128 * len(prompt.attachments)
            if encoded_media + encoded_text + overhead > _MAX_MESSAGE_BYTES:
                raise InvalidAgentRequest("Codex queued input exceeds its reply buffer")

    async def prepare_task_references(self, text: str, ids: list[str]) -> str:
        return await task_references.prepare(self, text, ids)

    def require_permits(self, *operations: str) -> None:
        if not all(self.permits(operation) for operation in operations):
            raise UnsupportedCapability("Codex operation is unavailable under current settings")
        if controls.blocks_input(self) and any(
            operation in ("send", "steer", "queue", "queue.recall", "goal.set", "goal.clear")
            for operation in operations
        ):
            raise UnsupportedCapability("a Codex session operation is in progress")

    async def retire_if_idle(self) -> bool:
        if self.client.draining:
            return await self.client.drain_managed()
        if (
            self._active
            or self._waiting
            or self._requests
            or self.checkout_pending()
            or controls.blocks_input(self)
            or not self.connected
        ):
            return False
        queue = await self.client.request(
            "thread/queue/list", {"threadId": self.thread.id, "limit": 1}
        )
        if not isinstance(queue, dict) or not isinstance(queue.get("data"), list):
            raise ProtocolDefect("Codex returned invalid queue custody before retirement")
        if (
            queue["data"]
            or self._active
            or self._waiting
            or self._requests
            or self.checkout_pending()
            or controls.blocks_input(self)
        ):
            return False
        self.require_permits("session.retire")
        drained = await self.client.drain_managed()
        if drained:
            await asyncio.shield(self._reader)
        return drained

    async def run(
        self, text: Input, admitted: Callable[..., None], action: str | None = None
    ) -> Outcome:
        return await self._send("direct", text, action or str(uuid4()), admitted)

    async def initialize_project(
        self,
        args: dict[str, Any],
        action: str,
        on_native_reply: Callable[[str], None],
        *,
        preset_target: str = "",
    ) -> tuple[str, str, str]:
        state = self._native_controls
        if state is None:
            raise UnsupportedCapability("Codex controls have not been discovered")
        async with state.lock:
            environments = self.effective.get("environments")
            if environments is not None and (
                not isinstance(environments, list)
                or not environments
                or any(
                    not isinstance(environment, dict) or environment.get("environmentId") != "local"
                    for environment in environments
                )
            ):
                raise UnsupportedCapability("Project initialization requires local Codex tools")
            path = _project_init.selected_file(args, self.review_workspace, "AGENTS.md")
            native = await controls._require_idle(self)
            if native.get("cwd") != str(path.parent):
                raise UnsupportedCapability("Codex reported a different project folder")
            if preset_target:
                await controls.validate_project_init_preset(self, preset_target)
            before = _project_init.instructions(path)
            item = ""

            def admitted(_root: str, native: str, *, steered: bool = False) -> None:
                nonlocal item
                if steered:
                    raise ProtocolDefect("Codex attached project initialization to another turn")
                item = native
                on_native_reply(native)

            state.blocks_input = True
            self.terminal.changed()
            try:
                # This is the pinned TUI's /init asset and ordinary user-turn placement.
                prompt = (
                    Path(__file__).with_name("_codex_init_prompt.md").read_text(encoding="utf-8")
                )
                outcome = await self._send(
                    "direct",
                    prompt,
                    action,
                    admitted,
                    init_cwd=str(path.parent),
                    init_preset=bool(preset_target),
                )
                if self.review_workspace != str(path.parent):
                    raise ProtocolDefect("Codex changed projects during initialization")
                return _project_init.readback(path, before, outcome, item)
            finally:
                state.blocks_input = False
                self.terminal.changed()

    async def enqueue(self, text: Input, action: str, admitted: Callable[..., None]) -> Outcome:
        return await self._send("queue", text, action, admitted)

    async def _send(
        self,
        mode: str,
        text: Input,
        action: str,
        admitted: Callable[..., None],
        *,
        init_cwd: str | None = None,
        init_preset: bool = False,
    ) -> Outcome:
        def check_write() -> None:
            if init_cwd is not None:
                self.require_permits(_project_init.OPERATION)
                if init_preset:
                    self.require_permits(_project_init.PRESET_GRANT)
                if (
                    self.review_workspace != init_cwd
                    or self.root_id
                    or self._waiting.keys() != {action}
                ):
                    raise UnsupportedCapability(
                        "Codex work or project changed before initialization"
                    )
            elif mode == "queue":
                self.require_permits("queue")
                require_input(self.permits, "queue", text)
                # A queued submission starts a new turn. A veto in the current
                # turn cannot have been caused by this input.
                recorded.previous_turn = self.root_id
            else:
                self.require_permits("send", "steer")
                self._check_direct_input(text, action, steering=False)
                require_input(self.permits, "send", text)
                # A new automatic root can win after the last idle observation.
                require_input(self.permits, "steer", text)

        marker = action if mode == "direct" else None
        params: dict[str, Any] = {
            "threadId": self.thread.id,
            "clientUserMessageId": action,
            "input": (
                await asyncio.to_thread(_native_input, text, inline_images=True)
                if mode == "queue" and isinstance(text, ComposedInput)
                else _native_input(text)
            ),
        }
        with self._expect(
            action, text, queued=mode == "queue", project_init=init_cwd is not None
        ) as recorded:
            try:
                if mode == "queue":
                    reply = await self.client.request(
                        "thread/queue/add", params, on_write=check_write
                    )
                    entry = reply.get("queuedSubmission") if isinstance(reply, dict) else None
                    if (
                        not isinstance(entry, dict)
                        or entry.get("clientUserMessageId") != action
                        or not isinstance(entry.get("id"), str)
                        or _native_digest(entry.get("input"), text) != composed_digest(text)
                    ):
                        raise ProtocolDefect("Codex did not identify the queued submission")
                    recorded.queue_id = entry["id"]
                    native = None
                else:
                    reply = await self.client.request(
                        "turn/start",
                        {
                            **params,
                            "rootTurnId": marker,
                            **({"effort": self.effort} if self.effort else {}),
                        },
                        # turn/start may steer an automatic root even after an idle sample.
                        on_write=check_write,
                    )
                    native = reply.get("turn") if isinstance(reply, dict) else None
                    if (
                        not isinstance(native, dict)
                        or not isinstance(native.get("id"), str)
                        or not isinstance(native.get("rootTurnId"), str)
                    ):
                        raise ProtocolDefect("Codex did not identify the receiving turn")
            except CodexAppServerResponseError as error:
                if (
                    isinstance(error.data, dict)
                    and error.data.get("codexErrorInfo") == "contextWindowExceeded"
                ):
                    return Outcome("failed", "capacity_refused")
                if error.code in (-32600, -32602):
                    return Outcome("failed", "provider_refused")
                raise ProtocolDefect("Codex did not establish the submitted turn") from None
            binding = await self._binding(action, recorded, native["id"] if native else "")
            if binding is None:
                if recorded.recall == "recalled":
                    return Outcome("interrupted", "queue_recalled")
                return Outcome("unknown", "input_receipt_missing")
            turn_id, item = binding
            if native is not None:
                if turn_id != native["id"]:
                    raise ProtocolDefect("Codex returned conflicting native turn and item bindings")
                if native["rootTurnId"] != marker:
                    admitted(turn_id, item, steered=True)
                else:
                    admitted(turn_id, item)
            else:
                admitted(turn_id, item)
            if recorded.observed is not None:
                return await asyncio.shield(recorded.observed[0].done)
            return await self.result_for_turn(turn_id)

    @contextmanager
    def _expect(
        self, action: str, text: Input, *, queued: bool = False, project_init: bool = False
    ):
        if action in self._waiting:
            raise ValueError("action already dispatched")
        if (
            not self.connected
            or self.client.draining
            or (not project_init and controls.blocks_input(self))
        ):
            raise UnsupportedCapability("Codex is unavailable for new input")
        pending = self._waiting[action] = _Admission(text, queued)
        try:
            yield pending
        finally:
            self._waiting.pop(action)

    async def _binding(self, action: str, pending: _Admission, root: str) -> tuple[str, str] | None:
        while True:
            if pending.observed is not None:
                turn, item = pending.observed
                return turn.id, item
            if pending.recall == "recalled":
                return None
            if not self.connected:
                raise ProtocolDefect("Codex stopped before recording the accepted input")
            await pending.changed.wait()
            pending.changed.clear()
            if pending.observed is not None or pending.recall == "recalled":
                continue
            if not pending.needs_receipt_check:
                continue
            if root and root not in pending.ended_turns:
                pending.ended_turns.clear()
                continue
            # An interrupt or prompt hook can finish a turn before its input is recorded.
            # A queue-change notice alone identifies neither an input nor a turn.
            if not root:
                typed = pending.text if isinstance(pending.text, ComposedInput) else None
                if await self.queued_item(action, composed_digest(pending.text), typed):
                    continue
                info = await self.client.request(
                    "thread/read", {"threadId": self.thread.id, "includeTurns": False}
                )
                current = info.get("thread") if isinstance(info, dict) else None
                status = current.get("status") if isinstance(current, dict) else None
                if not isinstance(status, dict) or not isinstance(status.get("type"), str):
                    raise ProtocolDefect("Codex did not identify the current queue state")
                if status["type"] == "active":
                    continue
            bound = await self.delivery_position(action, pending.text, root=root)
            if pending.observed is None:
                return bound

    async def steer(self, text: Input, action: str) -> tuple[str, str] | None:
        expected = self.root_id
        if not expected:
            return None

        def check_write() -> None:
            self.require_permits("steer")
            if self.root_id != expected:
                raise UnsupportedCapability("Codex cannot steer the selected turn")
            self._check_direct_input(text, action, steering=True)

        with self._expect(action, text) as recorded:
            try:
                result = await self.client.request(
                    "turn/steer",
                    {
                        "threadId": self.thread.id,
                        "expectedTurnId": expected,
                        "clientUserMessageId": action,
                        "input": _native_input(text),
                    },
                    on_write=check_write,
                )
            except CodexAppServerResponseError as error:
                if error.code in (-32600, -32602):
                    return None
                raise ProtocolDefect("Codex did not confirm steering") from None
            if not isinstance(result, dict) or result.get("turnId") != expected:
                raise ProtocolDefect("Codex did not identify the steered turn")
            binding = await self._binding(action, recorded, expected)
            if binding is None:
                raise AgentRuntimeError(
                    "Codex ended the turn before retaining the acknowledged steer",
                    code="input_receipt_missing",
                )
            if binding[0] != expected:
                raise ProtocolDefect("Codex recorded the steer on a different turn")
            return binding

    async def interrupt(self, expected: str | None = None) -> None:
        turn = self.root_id
        if expected and expected != turn:
            raise ValueError("turn ended")
        if turn:
            try:
                await self.client.request(
                    "turn/interrupt",
                    {"threadId": self.thread.id, "turnId": turn},
                    on_write=lambda: self.require_permits("work.stop"),
                )
            except CodexAppServerResponseError as error:
                if expected and error.code == -32602:
                    raise ValueError("turn ended") from None
                raise

    def _input_binding(self, item: dict[str, Any], mode: str | None = None) -> str:
        # Legacy history replaces live item UUIDs with positional labels.
        # The native echo persists in both views and identifies this input.
        mode = mode or self._history_mode(self.thread_id)
        if mode == "legacy":
            return "client:" + item["clientId"]
        if mode == "paginated":
            return item["id"]
        raise ProtocolDefect("Codex did not identify the input's history format")

    async def _history_items(
        self, thread: str, root: str, *, chronological: bool = False, mode: str | None = None
    ) -> AsyncIterator[tuple[str, dict[str, Any], int | None]]:
        mode = mode or self._history_mode(thread)
        if mode is None:
            raise ProtocolDefect("Codex did not identify this thread's history format")
        full = mode == "legacy"
        if full and root:
            found = await self._turn_info(thread, root, full=True)
            if found is not None:
                for item in found["items"] if chronological else reversed(found["items"]):
                    yield root, item, None
            return
        params: dict[str, Any] = {"threadId": thread, "sortDirection": "desc"}
        if full:
            params.update(itemsView="full", limit=1)
        else:
            if root:
                params["turnId"] = root
            if chronological:
                params.update(sortDirection="asc", limit=8)
            else:
                params.update(limit=16, deferOutput={"commandExecution": True, "mcpToolCall": True})
        cursor = None
        while True:
            try:
                page = await self.client.request(
                    "thread/turns/list" if full else "thread/items/list",
                    {**params, "cursor": cursor},
                )
            except CodexAppServerResponseError as error:
                if error.is_unmaterialized_history(thread):
                    return
                raise
            if not isinstance(page, dict) or not isinstance(page.get("data"), list):
                raise ProtocolDefect("Codex returned invalid item history")
            for entry in page["data"]:
                if full:
                    turn = entry["id"]
                    if root and turn != root:
                        continue
                    if entry.get("itemsView") != "full" or not isinstance(entry.get("items"), list):
                        raise ProtocolDefect("Codex returned an incomplete full-history turn")
                    started = entry.get("startedAt")
                    stamp = started * 1000 if type(started) is int else None
                    try:
                        turn_uuid = UUID(turn)
                    except ValueError:
                        pass
                    else:
                        if turn_uuid.version == 7:
                            stamp = turn_uuid.int >> 80
                    for item in entry["items"] if chronological else reversed(entry["items"]):
                        yield turn, item, stamp
                    if root:
                        return
                else:
                    turn = entry["turnId"]
                    if root and turn != root:
                        raise ProtocolDefect("Codex returned an item from a different turn")
                    stamp = entry.get("startedAtMs") or entry.get("completedAtMs")
                    yield turn, entry["item"], stamp if type(stamp) is int else None
            cursor = page.get("nextCursor")
            if not cursor:
                return

    async def prior_inputs(
        self, _home: Path, account: str, threads: dict[str, InputBindings], _project: str | None
    ) -> tuple[list[TimedInput], bool]:
        from ._retained_conversations import codex_rows

        catalog = await codex_rows(self.client, account, "", "", "", included_threads=set(threads))
        matches: list[TimedInput] = []
        partial = catalog["truncated"]
        for row in catalog["conversations"]:
            thread = row["conversation"]["thread"]
            actions = threads[thread].copy()
            mode = self._history_mode(thread)
            if mode is None:
                info = await self.client.request(
                    "thread/read", {"threadId": thread, "includeTurns": False}
                )
                native = info.get("thread") if isinstance(info, dict) else None
                if not isinstance(native, dict) or native.get("id") != thread:
                    raise ProtocolDefect("Codex returned a different conversation")
                mode = native.get("historyMode")
                if mode not in ("legacy", "paginated"):
                    partial = True
                    continue
            count = 0
            async for turn, item, stamp in self._history_items(thread, "", mode=mode):
                if (
                    item.get("type") == "userMessage"
                    and isinstance(action := item.get("clientId"), str)
                    and (binding := actions.get(action)) is not None
                ):
                    if binding.root == turn and binding.item == self._input_binding(item, mode):
                        actions.pop(action)
                        if text := native_input_text(item.get("content")):
                            if stamp is None or (mode == "legacy" and binding.steered):
                                partial |= binding.observed_at_ms is None
                                stamp = binding.observed_at_ms or stamp
                            matches.append((stamp or 0, text))
                        if not actions:
                            break
                count += 1
                if count >= 192:
                    partial = True
                    break
        return sorted(matches, key=lambda item: item[0], reverse=True), partial

    async def delivery_position(
        self, action: str, text: Input | None = None, root: str = ""
    ) -> tuple[str, str] | None:
        async for turn, item, _stamp in self._history_items(self.thread.id, root):
            if item.get("type") != "userMessage" or item.get("clientId") != action:
                continue
            if text is not None and _native_digest(item.get("content"), text) != composed_digest(
                text
            ):
                raise ProtocolDefect("Codex did not retain the requested input binding")
            return turn, self._input_binding(item)
        return None

    async def accepted_item(self, action: str, root: str) -> str:
        match = await self.delivery_position(action, root=root) if root else None
        return match[1] if match else ""

    async def queued_item(
        self, action: str, payload_sha256: str, expected: ComposedInput | None = None
    ) -> str | None:
        found = None
        cursor = None
        while True:
            # Each inline image submission can fill one native reply frame.
            page = await self.client.request(
                "thread/queue/list", {"threadId": self.thread.id, "cursor": cursor, "limit": 1}
            )
            if not isinstance(page, dict) or not isinstance(page.get("data"), list):
                raise ProtocolDefect("Codex returned an invalid queue page")
            for entry in page["data"]:
                if entry.get("clientUserMessageId") != action:
                    continue
                if _native_digest(entry.get("input"), expected) != payload_sha256 or not isinstance(
                    entry.get("id"), str
                ):
                    raise ProtocolDefect("Codex returned a different queued submission")
                if found is not None:
                    raise ProtocolDefect("Codex returned ambiguous queue custody for one input")
                found = entry["id"]
            next_cursor = page.get("nextCursor")
            if next_cursor is None:
                return found
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor == cursor:
                raise ProtocolDefect("Codex returned an invalid queue cursor")
            cursor = next_cursor

    async def recall_queued(
        self, action: str, payload_sha256: str, expected: ComposedInput | None = None
    ) -> str | None:
        self.require_permits("queue.recall")
        pending = self._waiting.get(action)
        dispatched = False
        deleted = None

        def check_write() -> None:
            nonlocal dispatched
            self.require_permits("queue.recall")
            dispatched = True

        try:
            native = await self.queued_item(action, payload_sha256, expected)
            if native is None:
                return None
            if pending and (
                composed_digest(pending.text) != payload_sha256
                or (pending.queue_id is not None and pending.queue_id != native)
            ):
                raise ProtocolDefect("Codex returned different custody for the pending input")
            reply = await self.client.request(
                "thread/queue/delete",
                {"threadId": self.thread.id, "queuedSubmissionId": native},
                on_write=check_write,
            )
            if not isinstance(reply, dict) or type(reply.get("deleted")) is not bool:
                raise ProtocolDefect("Codex did not confirm queue removal")
            deleted = reply["deleted"]
            if deleted and pending and pending.observed:
                raise ProtocolDefect("Codex both consumed and removed this queued input")
            return native if deleted else None
        except UnsupportedCapability:
            raise
        except Exception as error:
            if dispatched:
                raise
            raise RecallNotSent() from error
        finally:
            if dispatched and deleted is not False and pending and not pending.observed:
                pending.recall = "recalled" if deleted else "unknown"
                pending.changed.set()

    async def _turn_info(
        self, thread: str, root: str, *, full: bool = False
    ) -> dict[str, Any] | None:
        async def read(cursor: str | None, limit: int, view: str) -> dict[str, Any]:
            page = await self.client.request(
                "thread/turns/list",
                {
                    "threadId": thread,
                    "itemsView": view,
                    "sortDirection": "desc",
                    "limit": limit,
                    "cursor": cursor,
                },
            )
            if not isinstance(page, dict) or not isinstance(page.get("data"), list):
                raise ProtocolDefect("Codex returned an invalid turn page")
            return page

        cursor = None
        try:
            while True:
                page = await read(cursor, 100, "notLoaded")
                for index, turn in enumerate(page["data"]):
                    if turn["id"] != root:
                        continue
                    if not full:
                        return turn
                    # Older histories have no single-turn read. Ask for the native
                    # cursor immediately before this turn, then load only its items.
                    if index:
                        cursor = (await read(cursor, index, "notLoaded")).get("nextCursor")
                        if not cursor:
                            return None
                    selected = (await read(cursor, 1, "full"))["data"]
                    if not selected or selected[0]["id"] != root:
                        return None
                    turn = selected[0]
                    if turn.get("itemsView") != "full" or not isinstance(turn.get("items"), list):
                        raise ProtocolDefect("Codex returned an incomplete full-history turn")
                    return turn
                cursor = page.get("nextCursor")
                if not cursor:
                    return None
        except CodexAppServerResponseError as error:
            if error.is_unmaterialized_history(thread):
                return None
            raise

    async def delivery_status(self, action: str, root: str) -> str | None:
        turn = await self._turn_info(self.thread.id, root)
        marker = turn.get("rootTurnId") if turn else None
        if not isinstance(marker, str) or not marker:
            return None
        return "accepted" if marker == action else "steered"

    async def result_for_turn(self, root: str) -> Outcome:
        if root in self._active:
            return await asyncio.shield(self._active[root].done)
        turn = await self._turn_info(self.thread.id, root)
        if turn is None:
            return Outcome("unknown", "provider_history_missing")
        if turn.get("status") == "inProgress":
            if root not in self._active:
                raise ProtocolDefect("Codex has no observed live turn for this result")
            return await asyncio.shield(self._active[root].done)
        async for _turn, item, _stamp in self._history_items(self.thread.id, root):
            if item.get("type") == "agentMessage" and item.get("phase") == "final_answer":
                return _outcome(turn, item["text"])
        return _outcome(turn, "")

    async def _receive(self) -> None:
        try:
            while True:
                message = await self.client.next_message()
                params = message.params
                if isinstance(message, CodexServerRequest):
                    if message.request_id in self._requests:
                        continue
                    if message.kind == "permission":
                        turn = self._active.get(str(params.get("turnId")))
                        item = turn.items.get(str(params.get("itemId"))) if turn else None
                        task = asyncio.create_task(
                            self._answer(message, item.get("changes") if item else None)
                        )
                    elif message.kind == "tool" and message.method == "item/tool/call":
                        task = asyncio.create_task(task_references.answer(self, message))
                    else:
                        continue
                    self._requests[message.request_id] = task
                    task.add_done_callback(
                        lambda result, id_=message.request_id: self._request_done(id_, result)
                    )
                    continue
                self._observe_settings(message)
                self._event(message.method, params)
                if message.method == "item/completed" and isinstance(
                    item := params.get("item"), dict
                ):
                    source = params.get("threadId")
                    if (
                        (
                            source == self.thread.id
                            or isinstance(source, str)
                            and source in self.client.children
                        )
                        and item.get("type") == "subAgentActivity"
                        and isinstance(child := item.get("agentThreadId"), str)
                    ):
                        try:
                            await self._child_activity(child, item["kind"])
                        except CodexAppServerResponseError:
                            # A failed child-history read must not discard the root's input receipts.
                            self.view.note_gap("native_window_unavailable")
                            self.terminal.changed()
        except (
            AgentRuntimeError,
            AgentRuntimeDefect,
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ) as error:
            if not self.client.draining:
                self.view.note_gap("provider_connection_lost")
                self._show_output(f"codex connection stopped · {type(error).__name__}")
        finally:
            for pending in self._waiting.values():
                pending.changed.set()
            for turn in self._active.values():
                if not turn.done.done():
                    turn.done.set_result(Outcome("unknown", "provider_lost"))

    def _request_done(self, request_id: CodexRequestId, task: asyncio.Task[None]) -> None:
        if self._requests.get(request_id) is task:
            self._requests.pop(request_id)
        if not task.cancelled() and task.exception() is not None:
            self._show_output("codex decision failed · connection closed")
            self._reader.cancel()

    def _show_output(self, text: str, work_id: str = "") -> None:
        text = visible_text(text)
        self.terminal.show(text)
        self.view.observe_output("codex", self.thread_id, work_id, text)

    def _observe_hook(self, thread: str, params: dict[str, Any], *, completed: bool) -> None:
        run = params["run"]
        if (
            completed
            and run["eventName"] == "userPromptSubmit"
            and run["status"] in ("stopped", "blocked")
            and (turn := self._active.get(params.get("turnId") or ""))
            and turn.thread == thread
        ):
            turn.input_vetoed = True
        handler = (thread, run["id"])
        entries = []
        for entry in run["entries"]:
            if entry["kind"] in ("warning", "stop", "feedback", "error"):
                entries.append(visible_text(entry["text"]))
            elif entry["kind"] != "context":
                self.view.note_gap("provider_projection_unverified")
        if run["status"] == "completed" and not entries:
            self._hooks.pop(handler, None)
        else:
            # Native run.id identifies a configured handler, even across repeated
            # invocations in one turn. This row describes its latest observed state.
            label = visible_text(run.get("statusMessage") or run["eventName"])
            self._hooks[handler] = {
                "id": f"hook/{thread}/{run['id']}",
                "parent_id": thread,
                "kind": "hook",
                "state": run["status"],
                "label": label,
                **({"progress": "\n".join(entries)} if entries else {}),
            }
            if completed:
                scope = params.get("turnId") if thread == self.thread_id else thread
                self._show_output(
                    "\n".join([f"hook {run['status']} · {label}", *entries]), scope or thread
                )
        self.terminal.changed()

    def _event(self, method: str, params: dict[str, Any], *, archival: bool = False) -> None:
        controls.observe(self, method, params)
        if method == "account/rateLimits/updated":
            quota = params.get("rateLimits")
            if (
                isinstance(quota, dict)
                and quota.get("limitId") == "codex"
                and quota.get("rateLimitReachedType") == "rate_limit_reached"
            ):
                reset = codex_quota_reset(quota)
                self.quota_reset = int(reset.timestamp()) if reset is not None else None
                if (
                    self.attention
                    and self.attention["reason"] == "quota_exhausted"
                    and self.quota_reset is not None
                    and self.quota_reset > time.time()
                ):
                    self.attention["resets_at"] = self.quota_reset
            return
        if method == "serverRequest/resolved":
            ident = params["requestId"]
            if task := self._requests.get(ident):
                task.cancel()
            self.terminal.answer_closed(display_json(ident))
            return
        if method == "thread/started":
            info = params["thread"]
            if info["id"] == self.thread.id or info["id"] in self.client.children:
                self._threads[info["id"]] = info
            return
        thread = params.get("threadId")
        if thread is None and method in ("warning", "deprecationNotice", "configWarning"):
            thread = self.thread_id
        if not isinstance(thread, str) or (
            thread != self.thread.id and thread not in self.client.children
        ):
            return
        if method in ("warning", "guardianWarning", "deprecationNotice", "configWarning"):
            from ._codex_diagnostics import warning_text

            # Native reports successful automatic reviews through their own lifecycle.
            if method != "guardianWarning" or not params["message"].startswith(
                "Automatic approval review approved ("
            ):
                if message := warning_text(method, params):
                    root = thread == self.thread_id
                    if root:
                        self.warnings.append((method, message))
                    self.terminal.show(message)
                    self.view.observe_output(
                        "codex", self.thread_id, thread, message, warning=method if root else ""
                    )
                    self.terminal.changed()
            return
        if method in ("modelProvider/authRecoveryStarted", "modelProvider/authRecoveryCompleted"):
            self._show_output(
                params["message"], params["turnId"] if thread == self.thread_id else thread
            )
            self.terminal.changed()
            return
        if method in ("hook/started", "hook/completed"):
            self._observe_hook(thread, params, completed=method == "hook/completed")
            return
        if method == "thread/status/changed" and thread == self.thread_id:
            for pending in self._waiting.values():
                if pending.needs_receipt_check and params["status"]["type"] != "active":
                    pending.changed.set()
            return
        if method in ("thread/goal/updated", "thread/goal/cleared") and thread == self.thread.id:
            self._goal = params.get("goal")
            self._goals_available = True
            self._show_output(
                f"goal {self._goal['status']} · {self._goal['objective']}"
                if self._goal
                else "goal cleared",
                thread,
            )
            self.terminal.changed()
            return
        native = params.get("turn")
        if method in ("turn/started", "turn/completed"):
            if not isinstance(native, dict) or not isinstance(native.get("id"), str):
                raise ProtocolDefect("Codex omitted a turn identity")
            turn_id = native["id"]
        else:
            turn_id = params.get("turnId")
            if not isinstance(turn_id, str):
                return
        item = params.get("item")
        if (
            method == "item/started"
            and isinstance(item, dict)
            and item.get("type") == "enteredReviewMode"
        ):
            # Inline review announces the outer identity through its first item.
            turn = self._active.get(turn_id)
            if turn is None:
                turn = self._active[turn_id] = _Turn(
                    turn_id, thread, None if archival else self.qualification_settings()
                )
            if turn.thread != thread:
                raise ProtocolDefect("Codex reused a review turn across threads")
            turn.review = True
            if thread == self.thread_id and self.root_id is None:
                self.root_id = turn_id

        if method == "turn/started":
            assert isinstance(native, dict)
            outer = native.get("rootTurnId")
            review = self._active.get(outer) if isinstance(outer, str) else None
            if (
                review is not None
                and review.review
                and review.thread == thread
                and outer != turn_id
            ):
                # Native reports the delegate only here. Its root id explicitly
                # points to the review that owns the items and terminal event.
                review.review_delegate = turn_id
                self.terminal.changed()
                return
            if turn_id in self._active:
                if self._active[turn_id].thread != thread:
                    raise ProtocolDefect("Codex reused an active turn across threads")
                return
            self._active[turn_id] = _Turn(
                turn_id, thread, None if archival else self.qualification_settings()
            )
            if thread == self.thread.id:
                self.root_id = turn_id
            self.terminal.changed()
            return
        turn = self._active.get(turn_id)
        if turn is None or turn.thread != thread:
            return
        scope = turn_id if thread == self.thread_id else thread
        if method == "autoApprovalReview/strictReviewRequired":
            self._show_output("additional safety checks may delay this tool call", scope)
            self.terminal.changed()
            return
        if method in ("item/autoApprovalReview/started", "item/autoApprovalReview/completed"):
            key = "review/" + params["reviewId"]
            state = params["review"]["status"]
            subject = _review_subject(params["action"])
            if subject is None:
                self.view.note_gap("provider_projection_unverified")
                subject = "tool action"
            if state == "inProgress":
                turn.progress[key] = "automatic approval review · " + subject
            else:
                turn.progress.pop(key, None)
                if state in ("denied", "timedOut"):
                    status = "denied" if state == "denied" else "timed out"
                    self._show_output(
                        f"automatic approval review {status} · {subject}",
                        scope,
                    )
                elif state not in ("approved", "aborted"):
                    self.view.note_gap("provider_projection_unverified")
            self.terminal.changed()
            return
        if method == "item/commandExecution/terminalInteraction":
            subject = f"background terminal {params['processId']}"
            if params["stdin"]:
                self._show_output(f"{subject}\n{params['stdin']}", scope)
                turn.progress.pop("terminal", None)
            else:
                turn.progress["terminal"] = "waiting for " + subject
            self.terminal.changed()
            return
        if method == "turn/completed" and isinstance(native, dict):
            incomplete = turn.items.get(turn.final_item, {}).get("text", "")
            outcome = _outcome(native, turn.answer or incomplete, streaming=not turn.answer)
            if not turn.done.done():
                turn.done.set_result(outcome)
            self._active.pop(turn_id)
            self._last_turn[thread] = {
                "id": turn_id,
                "parent_id": thread,
                "kind": "turn",
                "state": native["status"],
                **({"progress": "\n\n".join(turn.progress.values())} if turn.progress else {}),
            }
            if self.root_id == turn_id:
                self.root_id = None
            if thread == self.thread.id and not archival:
                if outcome.state == "failed" and not turn.input_vetoed:
                    if outcome.reason == "credential_rejected":
                        self.attention = {"kind": "sign_in", "reason": "credential_rejected"}
                    elif outcome.reason == "quota_exhausted":
                        self.attention = {"kind": "usage_limit", "reason": "quota_exhausted"}
                        if self.quota_reset is not None and self.quota_reset > time.time():
                            self.attention["resets_at"] = self.quota_reset
                    elif outcome.reason == "rate_limited":
                        self.attention = {"kind": "usage_limit", "reason": "rate_limited"}
                    else:
                        self.attention = {"kind": "work_failure", "reason": "provider_failed"}
                elif outcome.state == "answered":
                    self.attention = None
                    self.quota_reset = None
            if thread == self.thread_id:
                for pending in self._waiting.values():
                    if not pending.queued or (
                        turn.input_vetoed and pending.previous_turn != turn_id
                    ):
                        pending.ended_turns.add(turn_id)
                    if pending.needs_receipt_check:
                        pending.changed.set()
            if (
                not archival
                and outcome.reason
                and not (turn.input_vetoed and outcome.reason == "no_final_answer")
            ):
                error = native.get("error") or {}
                self._show_output(str(error.get("message") or outcome.reason), scope)
            self.terminal.changed()
            return
        if method in ("item/started", "item/completed") and isinstance(item, dict):
            item_id = item["id"]
            if method == "item/started":
                turn.items[item_id] = item
                if item.get("type") == "agentMessage" and item.get("phase") == "final_answer":
                    turn.final_item = item_id
                if item.get("type") == "commandExecution":
                    self._show_output(f"running · {item.get('command', '')}", scope)
            else:
                turn.items.pop(item_id, None)
                if thread == self.thread.id and item.get("type") == "userMessage":
                    pending = self._waiting.get(item.get("clientId") or "")
                    if pending:
                        binding = (turn, self._input_binding(item))
                        if _native_digest(item.get("content"), pending.text) != composed_digest(
                            pending.text
                        ) or (pending.observed is not None and pending.observed != binding):
                            raise ProtocolDefect("Codex reported inconsistent input ownership")
                        pending.observed = binding
                        pending.changed.set()
                    if not archival:
                        action = item.get("clientId")
                        turn.task_references = (
                            self.task_reference_input(action) if isinstance(action, str) else ()
                        )
                if item.get("type") == "agentMessage" and item.get("phase") == "final_answer":
                    turn.answer = item["text"]
            self._publish(turn, item, live=method == "item/started")
        elif method.startswith("item/"):
            current = turn.items.get(params.get("itemId") or "")
            if current is not None and _delta(method, params, current):
                self._publish(turn, current, live=True)
            elif method not in ("item/reasoning/textDelta", "item/reasoning/summaryPartAdded"):
                self.view.note_gap("provider_projection_unverified")
        elif method == "turn/diff/updated":
            turn.progress["diff"] = params["diff"]
            self._show_output(params["diff"], scope)
        elif method == "turn/plan/updated":
            lines = [f"{step['status']} · {step['step']}" for step in params["plan"]]
            if isinstance(explanation := params.get("explanation"), str) and explanation:
                lines.insert(0, explanation)
            text = "\n".join(lines)
            turn.progress["plan"] = text
            self._show_output(text, scope)
        elif method == "thread/tokenUsage/updated":
            usage = params["tokenUsage"]["last"]
            turn.progress["usage"] = (
                f"tokens · {usage['inputTokens']} in · {usage['outputTokens']} out"
            )
            self._show_output(turn.progress["usage"], scope)
        elif method == "error":
            self._show_output(str(params["error"]["message"]), scope)
        elif method.startswith("turn/") and method != "turn/moderationMetadata":
            self.view.note_gap("provider_projection_unverified")
        self.terminal.changed()

    def _publish(self, turn: _Turn, item: dict[str, Any], *, live: bool) -> None:
        row = _row(self.thread_id, turn.thread, turn.id, item, None, streaming=live)
        if row is not None:
            rendered = not live and item["type"] != "userMessage"
            if rendered:
                self.terminal.show(row["visibleText"])
            self.view.observe(
                row,
                retain=live
                and item["type"] in ("agentMessage", "reasoning", "plan")
                or _native_tail(item),
                conversation=self.thread_id,
                rendered=rendered,
            )
        if item["type"] not in _PUBLIC_ITEMS:
            self.view.note_gap("provider_projection_unverified")

    async def goal(
        self,
        verb: str,
        arguments: Mapping[str, Any],
        *,
        on_result_id: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        if verb not in ("get", "set", "clear"):
            raise InvalidAgentRequest("invalid goal operation")
        allowed = {"objective", "status", "tokenBudget"} if verb == "set" else set()
        if set(arguments) - allowed or verb == "set" and not arguments:
            raise InvalidAgentRequest("invalid goal arguments")
        if "objective" in arguments and (
            not isinstance(arguments["objective"], str) or not arguments["objective"].strip()
        ):
            raise InvalidAgentRequest("a goal needs an objective")
        if "status" in arguments and arguments["status"] not in GOAL_STATUSES:
            raise InvalidAgentRequest("invalid goal status")
        if (
            "tokenBudget" in arguments
            and arguments["tokenBudget"] is not None
            and (
                type(arguments["tokenBudget"]) is not int
                or not 0 < arguments["tokenBudget"] <= 2**63 - 1
            )
        ):
            raise InvalidAgentRequest("invalid goal budget")
        if verb == "set" and "objective" not in arguments and self._goal is None:
            raise InvalidAgentRequest("a new goal needs an objective")
        reply = await self.client.request(
            "thread/goal/" + verb,
            {
                "threadId": self.thread.id,
                **arguments,
                **({"origin": "automatic"} if verb != "get" else {}),
            },
            on_result_id=on_result_id,
            on_write=(lambda: self.require_permits("goal." + verb)) if verb != "get" else None,
        )
        if not isinstance(reply, dict):
            raise ProtocolDefect("Codex returned an invalid goal")
        if verb == "clear":
            if not isinstance(reply.get("cleared"), bool):
                raise ProtocolDefect("Codex did not acknowledge clearing the goal")
            self._goal = None
            if not reply["cleared"]:
                raise UnsupportedCapability("the Codex goal was already cleared")
        else:
            goal = reply["goal"]
            if goal is not None and (
                not isinstance(goal, dict) or goal.get("threadId") != self.thread.id
            ):
                raise ProtocolDefect("Codex returned a goal for a different thread")
            self._goal = goal
            if verb == "set" and (
                not isinstance(goal, dict)
                or any(
                    goal.get(key) != (value.strip() if key == "objective" else value)
                    for key, value in arguments.items()
                )
            ):
                raise ProtocolDefect("Codex acknowledged different goal settings")
        self._goals_available = True
        return reply

    def recap_focus(self, viewer: str, sequence: int, focus: str) -> str:
        return controls.recap_focus(self, viewer, sequence, focus)

    def work(self) -> list[dict[str, Any]]:
        rows = [
            {
                "id": self.thread.id,
                "kind": "conversation",
                "state": "working" if self.root_id else "idle",
            }
        ]
        for child, parent in self.client.children.items():
            info = self._threads.get(child, {})
            native = info.get("status", {})
            rows.append(
                {
                    "id": child,
                    "parent_id": parent,
                    "kind": "child",
                    "state": info.get("activity")
                    or (native.get("type", "unknown") if isinstance(native, dict) else "unknown"),
                    "label": info.get("agentNickname") or info.get("agentRole") or "subagent",
                }
            )
        rows.extend(self._last_turn.values())
        rows.extend(
            {
                "id": t.id,
                "parent_id": t.thread,
                "kind": "turn",
                "state": "working",
                **({"progress": "\n\n".join(t.progress.values())} if t.progress else {}),
            }
            for t in self._active.values()
        )
        if self._goal:
            rows.append(
                {
                    "id": "goal/" + self.thread.id,
                    "parent_id": self.thread.id,
                    "kind": "goal",
                    "state": self._goal["status"],
                    "label": self._goal["objective"]
                    + (
                        f" · {self._goal['tokensUsed']}/{self._goal['tokenBudget']} tokens"
                        if self._goal.get("tokenBudget") is not None
                        else f" · {self._goal.get('tokensUsed', 0)} tokens"
                    ),
                }
            )
        return [*rows, *self._hooks.values(), *controls.work(self)]

    def available_actions(self) -> list[dict[str, Any]]:
        if not self.connected or self.client.draining:
            return []
        actions: list[dict[str, Any]] = [
            {"operation": "work.stop", "target": turn.id} for turn in self._active.values()
        ]
        if self._native_controls is not None and not self.busy() and (cwd := self.review_workspace):
            actions.append(_project_init.offer(self.thread_id, cwd))
        if self.worktree_creation is not None and (
            offer := self.worktree_creation.acknowledgement(self.thread_id)
        ):
            actions.append(offer)
        if self._goals_available:
            actions.append(
                {
                    "operation": "goal.set",
                    "target": self.thread.id,
                    "forms": goal_form(bool(self._goal)),
                }
            )
            if self._goal:
                actions.append({"operation": "goal.clear", "target": "goal/" + self.thread.id})
        return [*actions, *controls.available(self)]

    async def act(
        self,
        operation: str,
        target_id: str,
        args: dict[str, Any],
        on_native_reply: Callable[[str], None] | None = None,
    ) -> str:
        if not any(
            entry["operation"] == operation and entry["target"] == target_id
            for entry in self.available_actions()
        ):
            raise UnsupportedCapability("Codex action is unavailable for this target")
        ids = []
        if operation == "work.stop":
            if args:
                raise InvalidAgentRequest("stopping a turn takes no arguments")
            turn = self._active[target_id]
            refusal = None
            try:
                await self.client.request(
                    "turn/interrupt",
                    {"threadId": turn.thread, "turnId": turn.review_delegate or target_id},
                    on_result_id=ids.append,
                    on_write=lambda: self.require_permits(operation),
                )
            except CodexAppServerResponseError as error:
                if on_native_reply and error.request_id is not None:
                    on_native_reply(f"codex-rpc/{error.request_id}")
                if error.code != -32600:
                    raise
                refusal = error
            else:
                if on_native_reply:
                    on_native_reply(f"codex-rpc/{ids[0]}")

            if turn.review or turn.done.done():
                async with asyncio.timeout(8):
                    state = (await asyncio.shield(turn.done)).state
            else:
                native = await self._turn_info(turn.thread, target_id)
                state = native.get("status") if native else None
                if state == "inProgress":
                    async with asyncio.timeout(8):
                        state = (await asyncio.shield(turn.done)).state
            if state in ("answered", "completed", "failed") or (refusal and state == "interrupted"):
                raise AgentRuntimeError(
                    "The selected turn ended before it could be stopped",
                    code="turn_ended_before_stop",
                )
            if refusal:
                raise refusal
            if state != "interrupted":
                raise ProtocolDefect("Codex did not confirm the interruption")
        elif operation == "worktree.acknowledge" and self.worktree_creation is not None:
            self.require_permits(operation)
            return self.worktree_creation.acknowledge(self.thread_id, target_id, args)
        elif operation in ("goal.set", "goal.clear"):
            await self.goal(operation.removeprefix("goal."), args, on_result_id=ids.append)
        else:
            return await controls.apply(self, operation, target_id, args, on_native_reply)
        return f"codex-rpc/{ids[0]}"

    async def _answer(self, request: CodexServerRequest, changes: object) -> None:
        params = request.params
        thread_id = str(params["threadId"])
        if thread_id != self.thread.id and thread_id not in self.client.children:
            try:
                await self._child_info(thread_id)
            except SessionMismatch:
                self.client.complete_callback(request.request_id)
                return
        work_id = str(params.get("turnId") or params["threadId"])
        request_id = display_json(request.request_id)
        family = _answer_family(request)
        scope = "root" if thread_id == self.thread.id else "child"
        if not params.get("turnId"):
            scope += "-thread"
        operation = f"request.answer.{family}.{scope}" if family else ""

        if turn_id := params.get("turnId"):
            turn = self._active.get(str(turn_id))
            source_profile = turn.source_profile if turn and turn.thread == thread_id else None
        else:
            source_profile = self.qualification_settings()
        selected_grant = ""

        def source_available() -> bool:
            return source_profile is not None and source_profile == self.qualification_settings()

        def authorize() -> None:
            self.require_permits(operation)
            if not source_available():
                raise UnsupportedCapability("Codex work settings changed before the decision")
            if selected_grant:
                self.require_permits(selected_grant)

        async def choice(title: str, decisions: dict[str, Any]) -> Any:
            nonlocal selected_grant
            grants = {
                label: f"{operation}.{effect}"
                for label, value in decisions.items()
                if (effect := policy_effect(value))
            }
            labels = [
                label for label in decisions if label not in grants or self.permits(grants[label])
            ]
            unavailable = [label for label in decisions if label not in labels]
            instructions = " · ".join(labels)
            if unavailable:
                instructions += "\nunverified on this profile · " + " · ".join(unavailable)
            selected, _ = await self.terminal.ask(
                "approval",
                title,
                instructions,
                labels.__contains__,
                operation=operation if labels else "",
                source_available=source_available,
                work_id=work_id,
                request_id=request_id,
                choices=labels,
            )
            selected_grant = grants.get(selected, "")
            return decisions[selected]

        match request.method:
            case "item/tool/requestUserInput":
                answers: dict[str, dict[str, list[str]]] = {}
                questions = params.get("questions")
                if not isinstance(questions, list):
                    raise ProtocolDefect("Codex sent an invalid question")
                for question in questions:
                    options = question.get("options") or []
                    labels = [item["label"] for item in options]
                    other = bool(labels) and question.get("isOther") is True
                    choices = [*labels, "None of the above"] if other else labels
                    free_text = not labels or other
                    text = question["question"]
                    if labels:
                        text += "\n" + "\n".join(
                            f"{option['label']} · {option['description']}" for option in options
                        )
                        if other:
                            text += "\nNone of the above · optional note"
                    instructions = "type an answer." if free_text else "choose an answer."
                    if params.get("isBlocking") is False:
                        instructions += " automatic timeout unverified. answer or skip manually."
                    answer, note = await self.terminal.ask(
                        "question",
                        text,
                        instructions,
                        lambda value, free_text=free_text, choices=choices: (
                            bool(value.strip()) and (free_text or value in choices)
                        ),
                        operation=operation,
                        source_available=source_available,
                        work_id=work_id,
                        request_id=request_id,
                        choices=choices,
                        allows_text=free_text,
                        allows_note=bool(options),
                        allows_skip=True,
                    )
                    if not answer and not note:
                        native_answers = []
                    elif answer in choices:
                        native_answers = [answer]
                        if note.strip():
                            native_answers.append(f"user_note: {note.strip()}")
                    else:
                        # Native free text is a note, with a synthetic selection for mixed questions.
                        native_answers = ["None of the above"] if labels else []
                        native_answers.append(f"user_note: {answer.strip()}")
                    answers[question["id"]] = {"answers": native_answers}
                response: dict[str, Any] = {"answers": answers}
            case "item/permissions/requestApproval":
                permissions = params.get("permissions")
                decision = await choice(
                    f"codex requested permissions\n{_show_operation(params)}",
                    {
                        "allow this turn": "turn",
                        "allow this turn with strict automatic review": "strict",
                        "allow this session": "session",
                        "deny": None,
                    },
                )
                response = {
                    "permissions": permissions if decision else {},
                    "scope": "session" if decision == "session" else "turn",
                    **({"strictAutoReview": True} if decision == "strict" else {}),
                }
            case "mcpServer/elicitation/request":
                if not family:
                    await self.terminal.ask(
                        "approval",
                        str(
                            params.get("message") or params.get("title") or "provider verification"
                        ),
                        "this request needs its provider verification flow.",
                        lambda _: False,
                        operation="",
                        work_id=work_id,
                        request_id=request_id,
                    )
                    return
                message = _show_operation(params)
                if family == "mcp-form":
                    from jsonschema import Draft202012Validator

                    from provider_runtime.types import thaw_json_value

                    from ._structured_output import OutputSchemaMismatch, parse_structured_output

                    schema = params.get("requestedSchema")
                    if not isinstance(schema, dict):
                        raise ProtocolDefect("Codex returned an invalid form schema")
                    validator = Draft202012Validator(
                        {**schema, "additionalProperties": False},
                        format_checker=Draft202012Validator.FORMAT_CHECKER,
                    )

                    def form(value: str) -> bool:
                        if value == "cancel":
                            return True
                        try:
                            content = thaw_json_value(parse_structured_output(value))
                        except OutputSchemaMismatch:
                            return False
                        return isinstance(content, dict) and validator.is_valid(content)

                    answer, _ = await self.terminal.ask(
                        "question",
                        message,
                        "enter the requested fields as a json object, or cancel.",
                        form,
                        operation=operation,
                        source_available=source_available,
                        work_id=work_id,
                        request_id=request_id,
                        choices=["cancel"],
                        allows_text=True,
                    )
                    response = (
                        {"action": answer, "content": None}
                        if answer == "cancel"
                        else {
                            "action": "accept",
                            "content": thaw_json_value(parse_structured_output(answer)),
                        }
                    )
                else:
                    response = await choice(message, mcp_choices(family, params))
            case "item/fileChange/requestApproval":
                decisions = {
                    "allow once": "accept",
                    "allow these files this session": "acceptForSession",
                    "cancel turn": "cancel",
                }
                if changes is None:
                    result = await self.client.request(
                        "thread/items/read",
                        {
                            "threadId": params["threadId"],
                            "turnId": params["turnId"],
                            "itemIds": [params["itemId"]],
                        },
                    )
                    if isinstance(result, dict):
                        for entry in result["data"]:
                            item = entry["item"]
                            if (
                                entry["turnId"] == params["turnId"]
                                and item.get("id") == params["itemId"]
                                and item.get("type") == "fileChange"
                            ):
                                changes = item.get("changes")
                                break
                if changes is None:
                    decisions = {"cancel turn": "cancel"}
                    self.view.note_gap("provider_projection_unverified")
                decision = await choice(
                    f"codex requested file changes\n{_show_operation(params, changes=changes)}",
                    decisions,
                )
                response = {"decision": decision}
            case "item/commandExecution/requestApproval":
                decision = await choice(
                    f"codex requested command access\n{_show_operation(params)}",
                    command_choices(params),
                )
                response = {"decision": decision}
            case "execCommandApproval" | "applyPatchApproval":
                decision = await choice(
                    f"codex requested approval\n{_show_operation(params)}",
                    {
                        "allow once": "approved",
                        "allow this session": "approved_for_session",
                        "deny": "denied",
                        "cancel turn": "abort",
                    },
                )
                response = {"decision": decision}
            case _:
                raise ProtocolDefect("Codex sent an unsupported interactive operation")
        try:
            await self.client.respond(request.request_id, response, on_write=authorize)
        except UnsupportedCapability:
            # The write guard rejected this response before contacting the provider.
            # Keep its native request visible until Codex withdraws it.
            await self.terminal.ask(
                "question"
                if family in ("question", "question-default", "mcp-form")
                else "approval",
                "provider settings changed. the answer is recorded locally and has not been sent.",
                "waiting for the provider to close this request.",
                lambda _: False,
                operation="",
                work_id=work_id,
                request_id=request_id,
            )
            return
        self.terminal.answer_submitted(request_id)


def _answer_family(request: CodexServerRequest) -> str:
    params = request.params
    match request.method:
        case "item/tool/requestUserInput":
            family = "question-default" if params.get("isBlocking") is False else "question"
        case "item/commandExecution/requestApproval":
            kind = params.get("kind", "command")
            if kind == "writeStdin":
                family = "stdin"
            elif kind != "command":
                # The humanCommand checkpoint requires native proof of a human decision.
                return ""
            elif params.get("networkApprovalContext") is not None:
                family = "network"
            elif params.get("additionalPermissions") is not None:
                family = "command-permissions"
            else:
                family = "command"
        case "item/fileChange/requestApproval":
            family = "file"
        case "item/permissions/requestApproval":
            family = "permissions"
        case "mcpServer/elicitation/request":
            family = mcp_family(params)
        case _:
            return ""
    return family


def _show_operation(params: dict[str, object], **details: object) -> str:
    operation = {
        name: value
        for name, value in (params | details).items()
        if name
        not in ("threadId", "turnId", "itemId", "approvalId", "environmentId", "startedAtMs")
        and value is not None
    }
    return json.dumps(operation, indent=2, ensure_ascii=False)


def _review_subject(action: dict[str, Any]) -> str | None:
    match action["type"]:
        case "command":
            return action["command"]
        case "execve":
            return shlex.join(action["argv"] or [action["program"]])
        case "writeStdin":
            return f"write to terminal {action['processId']}"
        case "applyPatch":
            return "edit " + ", ".join(action["files"])
        case "networkAccess":
            return str(action["target"])
        case "mcpToolCall":
            return f"{action['server']}.{action['toolName']}"
        case "requestPermissions":
            return action.get("reason") or "request permissions"
        case _:
            return None


def _native_input(prompt: Input, *, inline_images: bool = False) -> list[dict[str, str]]:
    if isinstance(prompt, str):
        return [{"type": "text", "text": prompt}]
    parts = [{"type": "text", "text": prompt.text}] if prompt.text else []
    for attachment in prompt.attachments:
        if inline_images:
            # The native queue can transcode localImage when it takes custody.
            data = attachment.path.read_bytes()
            if sha256(data).hexdigest() != attachment.sha256:
                raise InvalidAgentRequest("staged attachment digest changed")
            encoded = base64.b64encode(data).decode("ascii")
            parts.append({"type": "image", "url": f"data:{attachment.media_type};base64,{encoded}"})
        else:
            parts.append({"type": "localImage", "path": str(attachment.path)})
    return parts


def _native_digest(content: object, expected: Input | None) -> str | None:
    # Direct input retains the sealed path. The native queue retains inline bytes.
    files = (
        {str(a.path): a for a in expected.attachments}
        if isinstance(expected, ComposedInput)
        else {}
    )

    def attachment(part: dict[str, Any]) -> tuple[str, str, str] | None:
        if part.get("type") == "localImage" and isinstance(path := part.get("path"), str):
            if a := files.get(path):
                return a.kind, a.media_type, a.sha256
        if files and part.get("type") == "image" and isinstance(url := part.get("url"), str):
            prefix, separator, data = url.partition(",")
            if separator and prefix.startswith("data:") and prefix.endswith(";base64"):
                mime = prefix.removeprefix("data:").removesuffix(";base64")
                if mime in IMAGE_TYPES:
                    return base64_part_digest("image", mime, data)
        return None

    return native_digest(content, attachment)


def _outcome(turn: Mapping[str, Any], answer: str, *, streaming: bool = False) -> Outcome:
    answer = visible_text(assistant_markdown(answer, streaming=streaming))
    status = turn.get("status")
    if status == "completed":
        return Outcome("answered", answer=answer)
    if status == "interrupted":
        return Outcome("interrupted", answer=answer)
    if status == "failed":
        error = turn.get("error") or {}
        info = error.get("codexErrorInfo")
        reason = (
            {
                "contextWindowExceeded": "capacity_refused",
                "usageLimitExceeded": "quota_exhausted",
                "rateLimitExceeded": "rate_limited",
                "unauthorized": "credential_rejected",
            }.get(info, "provider_failed")
            if isinstance(info, str)
            else "provider_failed"
        )
        return Outcome("failed", reason, answer)
    raise ProtocolDefect("Codex completed a turn with an unrecognized disposition")


def _delta(method: str, params: Mapping[str, Any], item: dict[str, Any]) -> bool:
    if method == "item/fileChange/patchUpdated":
        item["changes"] = params["changes"]
    elif method in (
        "item/agentMessage/delta",
        "item/plan/delta",
        "item/commandExecution/outputDelta",
    ):
        key = "aggregatedOutput" if item["type"] == "commandExecution" else "text"
        item[key] = (item.get(key) or "") + params["delta"]
    elif method == "item/reasoning/summaryTextDelta":
        summary = item.setdefault("summary", [])
        index = params["summaryIndex"]
        if 0 <= index <= len(summary):
            if index == len(summary):
                summary.append("")
            summary[index] += params["delta"]
    elif method == "item/mcpToolCall/progress":
        item["_progress"] = params["message"]
    elif method == "item/fileChange/outputDelta":
        item["_output"] = item.get("_output", "") + params["delta"]
    else:
        return False
    return True


_PUBLIC_ITEMS = {
    "userMessage",
    "hookPrompt",
    "agentMessage",
    "functionCallOutput",
    "plan",
    "reasoning",
    "commandExecution",
    "fileChange",
    "mcpToolCall",
    "dynamicToolCall",
    "collabAgentToolCall",
    "subAgentActivity",
    "webSearch",
    "imageView",
    "sleep",
    "imageGeneration",
    "enteredReviewMode",
    "exitedReviewMode",
    "contextCompaction",
}


def _native_tail(item: Mapping[str, Any]) -> bool:
    # These native outputs may lose details at permanent history's preview boundary.
    return item["type"] in (
        "commandExecution",
        "fileChange",
        "mcpToolCall",
        "dynamicToolCall",
    ) and bool(
        item.get("aggregatedOutput")
        or item.get("changes")
        or item.get("result")
        or item.get("contentItems")
        or item.get("_progress")
        or item.get("_output")
    )


def _row(
    conversation: str,
    thread: str,
    turn: str,
    item: dict[str, Any],
    cutoff: str | None,
    *,
    streaming: bool = False,
) -> dict[str, Any] | None:
    if not (text := _visible(item, streaming=streaming)):
        return None
    return {
        **block("codex", thread, turn, item["id"], item["type"], cutoff, text),
        "workId": turn if thread == conversation else thread,
    }


def _visible(item: dict[str, Any], *, streaming: bool = False) -> str:
    kind = item["type"]
    if kind == "userMessage":
        return tool_content(item["content"])
    if kind == "agentMessage":
        return assistant_markdown(item["text"], streaming=streaming)
    if kind == "plan":
        return item["text"]
    if kind == "reasoning":
        return "\n".join(item["summary"])
    if kind == "hookPrompt":
        return ""
    if kind == "functionCallOutput":
        return delegated_output(item)
    if kind == "collabAgentToolCall":
        lines = [item["tool"] + " · " + item["status"]]
        if item.get("prompt"):
            lines.append(item["prompt"])
        for child in item["receiverThreadIds"]:
            state = (item.get("agentsStates") or {}).get(child, {})
            lines.append(
                " · ".join(filter(None, (child, state.get("status"), state.get("message"))))
            )
        return "\n".join(lines)
    if kind == "subAgentActivity":
        return f"{item['agentPath']} · {item['kind']}"
    if kind in ("enteredReviewMode", "exitedReviewMode"):
        return f"review {'started' if kind == 'enteredReviewMode' else 'ended'} · {item['review']}"
    if kind == "contextCompaction":
        return "conversation compacted"
    if kind == "imageView":
        return f"image · {item['path']}"
    if kind == "imageGeneration":
        return "\n".join(
            str(part)
            for part in (
                f"image · {item['status']}",
                item.get("revisedPrompt"),
                item.get("savedPath"),
                display_json(item["failure"]) if item.get("failure") else "",
            )
            if part
        )
    if kind == "sleep":
        return f"wait · {item['durationMs']} ms"
    if kind == "commandExecution":
        command = item.get("command", "")
        output = item.get("aggregatedOutput") or ""
        if item.get("status") == "declined":
            status = (
                "Terminal interaction · Declined"
                if item.get("source") == "unifiedExecInteraction"
                else "Declined"
            )
            return "\n".join(filter(None, (f"$ {command}", status, output)))
        lines = [command, output]
        if item.get("exitCode") is not None:
            lines.append(f"exit {item['exitCode']}")
        return "\n".join(filter(None, lines))
    if kind == "fileChange":
        return codex_file_change(item, streaming=streaming)
    if kind == "mcpToolCall":
        lines = [f"{item['server']}.{item['tool']}", display_json(item["arguments"])]
        if result := item.get("result"):
            lines.append(tool_content(result.get("content")))
            if result.get("structuredContent") is not None:
                lines.append(display_json(result["structuredContent"]))
        if progress := item.get("_progress"):
            lines.append(progress)
        if error := item.get("error"):
            lines.append(f"error · {error['message']}")
        return "\n".join(line for line in lines if line)
    if kind == "dynamicToolCall":
        return "\n".join(
            line
            for line in (
                item["tool"],
                display_json(item["arguments"]),
                tool_content(item.get("contentItems")),
            )
            if line
        )
    if kind == "webSearch":
        lines = [f"web search · {item['query']}"]
        for result in item.get("results") or []:
            if isinstance(result, dict):
                lines.extend(str(result[k]) for k in ("title", "url") if result.get(k))
        return "\n".join(lines)
    return f"[unrecognized public item · {kind}]"


def _legacy_passage_items(turn: dict[str, Any]) -> list[tuple[dict[str, Any], str | None]]:
    items = turn.get("items")
    if turn.get("itemsView") != "full" or not isinstance(items, list):
        raise ProtocolDefect("Codex returned an incomplete full-history turn")
    # Only an explicit native turn start supplies these fields. Older implicit
    # turns get a replay position in place of a durable turn identity.
    explicit = bool(turn.get("rootTurnId")) or type(turn.get("startedAt")) is int
    cutoff = turn["id"] if explicit and turn["status"] == "completed" else None
    # A native item-N is a position. Sealing the complete ordered public
    # snapshot prevents a replacement at that position from inheriting a quote.
    snapshot = "legacy-turn:" + sha256(display_json(items).encode()).hexdigest() if cutoff else None
    return [
        (
            item,
            snapshot if item["id"].startswith("item-") and item["id"][5:].isdecimal() else cutoff,
        )
        for item in items
    ]


async def _page(
    client: CodexAppServerClient,
    conversation: str,
    thread: str,
    cursor: str,
    direction: str,
    history_mode: str,
) -> dict[str, Any]:
    turn_cursor, turn, cutoff, next_turn, item_cursor = (
        json.loads(cursor) if cursor else ("", "", "", "", "")
    )
    native_items: list[tuple[dict[str, Any], str | None]] | None = None
    after = ""
    if not turn:
        try:
            page = await client.request(
                "thread/turns/list",
                {
                    "threadId": thread,
                    "itemsView": "full" if history_mode == "legacy" else "notLoaded",
                    "sortDirection": direction,
                    "limit": 1,
                    "cursor": turn_cursor or None,
                },
            )
        except CodexAppServerResponseError as error:
            if not cursor and error.is_unmaterialized_history(thread):
                return {"blocks": [], "next_cursor": ""}
            raise
        if not isinstance(page, dict):
            raise ProtocolDefect("Codex returned an invalid turn page")
        if not page["data"]:
            return {"blocks": [], "next_cursor": ""}
        current = page["data"][0]
        turn = current["id"]
        cutoff = turn if current["status"] == "completed" else ""
        next_turn = page.get("nextCursor") or ""
        if history_mode == "legacy":
            native_items = _legacy_passage_items(current)
            if direction == "desc":
                native_items.reverse()
    if native_items is None:
        items = await client.request(
            "thread/items/list",
            {
                "threadId": thread,
                "turnId": turn,
                "sortDirection": direction,
                "limit": 1,
                "cursor": item_cursor or None,
            },
        )
        if not isinstance(items, dict):
            raise ProtocolDefect("Codex returned an invalid item page")
        native_items = []
        for entry in items["data"]:
            if entry["turnId"] != turn:
                raise ProtocolDefect("Codex returned an item from a different turn")
            native_items.append((entry["item"], cutoff))
        after = items.get("nextCursor") or ""
    rows = []
    for item, sealed in native_items:
        if row := _row(conversation, thread, turn, item, sealed, streaming=not cutoff):
            rows.append(row)
    if after:
        following = json.dumps(["", turn, cutoff, next_turn, after], separators=(",", ":"))
    elif next_turn:
        following = json.dumps([next_turn, "", "", "", ""], separators=(",", ":"))
    else:
        following = ""
    return {"blocks": rows, "next_cursor": following}
