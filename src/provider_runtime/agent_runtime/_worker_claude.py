"""The managed worker's Claude SDK conversation and native prompt acknowledgements."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import warnings
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import uuid4

from ._limits import _MAX_FINAL_TEXT_BYTES
from ._review_items import block as review_block
from ._review_items import fork_parts, launch_settings, text_parts, verify_window, visible_text
from ._worker_terminal import WorkerTerminal
from .claude_sdk import ClaudeSdkAdapter
from .errors import ProtocolDefect, SdkUnavailable, SessionMismatch
from .worker import LAUNCH_ENVIRONMENT, Outcome


@dataclass
class _Root:
    result: asyncio.Future[Outcome]
    deadline: asyncio.Timeout
    admitted: Callable[[str], None]
    steer_receipt: asyncio.Future[str | None] | None = None
    last_assistant: str | None = None
    id: str = field(default_factory=lambda: str(uuid4()))
    pending_steer: str | None = None
    steers: set[str] = field(default_factory=set)
    settled: Outcome | None = None
    partial: str = ""


class ClaudeWorker:
    def __init__(
        self, sdk: ModuleType, client: Any, terminal: WorkerTerminal, thread: str, cwd: Path
    ) -> None:
        self.thread_id = thread
        self.cwd = cwd
        self.settings: dict[str, Any] = {}
        self.steer_roots: dict[str, str] = {}
        self.cutoffs: dict[str, str] = {}
        self.sdk = sdk
        self.client = client
        self.terminal = terminal
        self.root: _Root | None = None
        self.unowned: set[str] = set()
        self.synthetic = False
        self.connected = True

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
    ) -> AsyncIterator[ClaudeWorker]:
        sdk = ClaudeSdkAdapter._load_sdk()

        # SDK permissions fire for asks. A profile's allowed rules or explicit
        # bypass still govern its normal tools.
        async def _permission(
            name: str,
            command: dict[str, Any],
            context: Any,
        ) -> Any:
            if name == "AskUserQuestion":
                return sdk.PermissionResultAllow(updated_input=await _ask(terminal, command))
            details = json.dumps(command, ensure_ascii=False, indent=2)
            heading = context.title or f"claude requested {name}"
            allowed = await terminal.approve(f"{heading}\n{details}")
            return (
                sdk.PermissionResultAllow(updated_input=command)
                if allowed
                else sdk.PermissionResultDeny(message="permission denied by the owner")
            )

        source = os.getenv("SKID_REVIEW_THREAD")
        thread = str(uuid4())
        if source:
            cutoff = os.environ["SKID_REVIEW_CUTOFF"]
            parts = fork_parts("claude", source, cutoff)
            offset = 0
            selected = 0
            reached = False
            cuts = {p["source"]["turn"]: p["source"]["cutoff"] for p in parts}
            while not reached:
                rows = await asyncio.to_thread(_history, source, cwd, offset, 32, cuts)
                if not rows:
                    raise SessionMismatch("The bound Claude cutoff is unavailable")
                for row, turn, closed, _ in rows:
                    if row.session_id != source:
                        raise ProtocolDefect("Claude returned a message from a different session")
                    for i, kind, text in _visible(row):
                        if (
                            selected < len(parts)
                            and parts[selected]["source"]["item"] == f"{row.uuid}/{i}"
                        ):
                            bound = parts[selected]["source"]
                            if (
                                kind != bound["itemKind"]
                                or turn != bound["turn"]
                                or closed != bound["cutoff"]
                            ):
                                raise SessionMismatch("The bound Claude item changed")
                            verify_window(parts[selected], visible_text(text))
                            selected += 1
                    if row.uuid == cutoff:
                        reached = True
                        break
                offset += len(rows)
            if selected != len(parts):
                raise SessionMismatch("The bound Claude items are unavailable")
            fork = await asyncio.to_thread(
                sdk.fork_session,
                source,
                directory=str(cwd),
                up_to_message_id=os.environ["SKID_REVIEW_CUTOFF"],
            )
            thread = fork.session_id
            if thread == source:
                raise ProtocolDefect("Claude returned the source session from a fork")
        options = sdk.ClaudeAgentOptions(
            session_id=None if source else thread,
            resume=thread if source else None,
            cli_path=executable,
            cwd=cwd,
            model=model,
            effort=effort,
            permission_mode=permission,
            system_prompt={"type": "preset", "preset": "claude_code"},
            setting_sources=["user", "project", "local"],
            # The SDK overlays (rather than replaces) its child environment.
            env=dict.fromkeys(LAUNCH_ENVIRONMENT, ""),
            can_use_tool=_permission,
            extra_args={"replay-user-messages": None},
            include_partial_messages=True,
            max_buffer_size=_MAX_FINAL_TEXT_BYTES + 64 * 1024,
        )
        # SDK-internal diagnostics can contain native output. The worker owns
        # the content-free failure message and the terminal owns visible output.
        sdk_logger = logging.getLogger(sdk.__name__)
        sdk_logger.addHandler(logging.NullHandler())
        sdk_logger.propagate = False
        client = sdk.ClaudeSDKClient(options)
        try:
            with warnings.catch_warnings():
                # The selected profile intentionally supplies the bypass if configured.
                warnings.simplefilter("ignore", sdk.CanUseToolShadowedWarning)
                await client.connect()
        except sdk.ClaudeSDKError:
            raise SdkUnavailable("Claude worker could not start its native session") from None
        try:
            worker = cls(sdk, client, terminal, thread, cwd)
            if source:
                await worker._read_settings(wait=5)
                if os.environ["SKID_REVIEW_SETTINGS"] != worker.settings["settings_digest"]:
                    raise SessionMismatch("The source profile, model, tools or permissions changed")
            async with asyncio.TaskGroup() as group:
                receiver = group.create_task(worker._receive())
                try:
                    yield worker
                finally:
                    receiver.cancel()
        finally:
            await client.disconnect()

    async def _read_settings(self, *, wait: float) -> None:
        # The SDK exposes initialization and tool inventory. Its private control is
        # the native source for applied model, effort and resolved permission rules.
        init = await self.client.get_server_info()
        effective = await self.client._query._send_control_request({"subtype": "get_settings"})
        details = effective["effective"]
        applied = effective["applied"]
        # Servers register asynchronously at startup. Configured names alone
        # cannot establish that a child has the same callable tools.
        restrictions = {
            key: details.get(key)
            for key in (
                "permissions",
                "sandbox",
                "enabledPlugins",
                "hooks",
                "allowedMcpServers",
                "deniedMcpServers",
            )
        }
        deadline = asyncio.get_running_loop().time() + wait
        while True:
            servers = (await self.client.get_mcp_status())["mcpServers"]
            pending = any(s["status"] == "pending" for s in servers)
            mcp = {
                s["name"]: [
                    s["status"],
                    s.get("config"),
                    sorted(s.get("tools", []), key=lambda tool: tool["name"]),
                ]
                for s in servers
            }
            self.settings = launch_settings(
                self.cwd,
                applied["model"],
                applied.get("effort"),
                [
                    init["claude_code_version"],
                    init["current_permission_mode"],
                    init["sandbox_enabled"],
                    restrictions,
                    mcp,
                ],
            )
            if not pending and (
                not wait or self.settings["settings_digest"] == os.environ["SKID_REVIEW_SETTINGS"]
            ):
                return
            if asyncio.get_running_loop().time() >= deadline:
                if pending:
                    self.settings["settings_digest"] = ""
                return
            await asyncio.sleep(0.2)

    async def _send(self, prompt: str, text: str) -> None:
        async def _input() -> AsyncIterator[dict[str, Any]]:
            yield {
                "type": "user",
                "uuid": prompt,
                "message": {"role": "user", "content": text},
                "parent_tool_use_id": None,
            }

        try:
            await self.client.query(_input())
        except self.sdk.ClaudeSDKError:
            raise SdkUnavailable("Claude worker lost its native session") from None

    @property
    def root_id(self) -> str | None:
        return self.root.id if self.root else None

    async def capture_settings(self) -> dict[str, Any]:
        await self._read_settings(wait=0)
        return self.settings

    async def page(self, cursor: str) -> dict[str, Any]:
        offset = int(cursor or "0")
        if offset < 0:
            raise ValueError("invalid page")
        rows = await asyncio.to_thread(
            _history, self.thread_id, self.cwd, offset, 17, self.cutoffs.copy()
        )
        blocks = []
        for row, turn, cutoff, steer in rows[:16]:
            if row.session_id != self.thread_id or row.parent_tool_use_id is not None:
                continue
            if not isinstance(row.uuid, str):
                raise ProtocolDefect("Claude returned a message without an id")
            if steer and self.steer_roots.get(steer) != turn:
                cutoff = None
            for i, kind, text in _visible(row):
                blocks.append(
                    review_block(
                        "claude",
                        self.thread_id,
                        turn,
                        f"{row.uuid}/{i}",
                        kind,
                        cutoff,
                        text,
                    )
                )
        return {
            "blocks": blocks,
            "next_cursor": str(offset + 16) if len(rows) > 16 else "",
            "clipped_before": bool(offset),
        }

    async def steer(self, text: str, action: str) -> str | None:
        root = self.root
        if root is None or root.pending_steer is not None or root.settled is not None:
            return None
        root.pending_steer = action
        receipt: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        root.steer_receipt = receipt
        await self._send(action, text)
        # A running tool can defer the corroborating echo beyond any HTTP
        # wait. Keep the original receipt attached to this native root.
        await asyncio.wait((receipt, root.result), return_when=asyncio.FIRST_COMPLETED)
        if receipt.done():
            return receipt.result()
        raise ProtocolDefect("Claude ended the root without recording the steer")

    async def interrupt(self, expected: str | None = None) -> None:
        if expected and self.root_id != expected:
            raise ValueError("turn ended")
        if self.root is not None or self.busy():
            try:
                await self.client.interrupt()
            except self.sdk.ClaudeSDKError:
                raise SdkUnavailable("Claude worker lost its native session") from None

    def busy(self) -> bool:
        return bool(self.unowned) or self.synthetic

    async def run(self, text: str, admitted: Callable[[str], None]) -> Outcome:
        if self.busy():
            return Outcome("failed", "busy")
        try:
            async with asyncio.timeout(None) as deadline:
                root = _Root(asyncio.get_running_loop().create_future(), deadline, admitted)
                self.root = root
                await self._send(root.id, text)
                return await root.result
        except TimeoutError:
            # A steer may have entered the provider's queue. Do not open this
            # conversation for new work until that queue has a proven disposition.
            raise ProtocolDefect("Claude did not confirm the steering boundary") from None
        finally:
            self.root = None

    async def _receive(self) -> None:
        try:
            await self._read_stream()
        except Exception:
            self.terminal.show("provider connection lost")
        finally:
            self.connected = False
            root = self.root
            if root is not None and not root.result.done():
                root.result.set_exception(SdkUnavailable("Claude ended the result stream"))

    async def _read_stream(self) -> None:
        # The pinned Python SDK's typed decoder discards command lifecycle,
        # result origin and prompt echoes. One reader owns that raw SDK stream.
        query = self.client._query
        assert query is not None
        async for message in query.receive_messages():
            root = self.root
            kind = message.get("type")
            command = message.get("command_uuid")
            state = message.get("state") if kind == "command_lifecycle" else None
            if isinstance(command, str) and (
                root is None
                or command != root.id
                and command != root.pending_steer
                and command not in root.steers
            ):
                if state == "started":
                    self.unowned.add(command)
                elif state in ("completed", "cancelled", "discarded", "refused"):
                    self.unowned.discard(command)
            origin = message.get("origin")
            if isinstance(origin, dict) and origin.get("kind") != "human":
                if kind in ("stream_event", "assistant", "user", "result"):
                    self.synthetic = kind != "result"
                continue
            if root is None or root.result.done():
                continue
            outcome = self._for_root(root, message, state, command)
            if outcome is not None:
                root.result.set_result(outcome)

    def _for_root(
        self,
        root: _Root,
        message: dict[str, Any],
        state: object,
        command: object,
    ) -> Outcome | None:
        kind = message.get("type")
        echo = message.get("user_message_uuids")
        if not isinstance(echo, list):
            echo = [message.get("user_message_uuid")]
        echoes = {identity for identity in echo if isinstance(identity, str)}
        native_id = message.get("uuid")
        if (
            (root.id in echoes or root.steers.intersection(echoes))
            and kind in ("assistant", "user", "result")
            and message.get("parent_tool_use_id") is None
        ):
            if message.get("session_id") != self.thread_id:
                raise ProtocolDefect("Claude changed sessions during an input")
            root.admitted(root.id)
        # Some top-level assistant/tool blocks omit user_message_uuids. The
        # correlated result closes the turn; history independently proves this
        # candidate closing UUID descends from the same user on the main chain.
        if (
            kind == "assistant"
            and message.get("session_id") == self.thread_id
            and message.get("parent_tool_use_id") is None
            and isinstance(native_id, str)
        ):
            root.last_assistant = native_id
        if (
            kind in ("assistant", "result")
            and root.pending_steer is not None
            and root.pending_steer in echoes
            and root.id in echoes
            and message.get("session_id") == self.thread_id
        ):
            if root.steer_receipt is not None and not root.steer_receipt.done():
                root.steer_receipt.set_result(root.id)
            self.steer_roots[root.pending_steer] = root.id
            root.steers.add(root.pending_steer)
            root.pending_steer = None
            root.settled = None
            root.partial = ""
            root.deadline.reschedule(None)
        if (
            root.pending_steer is not None
            and command == root.pending_steer
            and state in ("cancelled", "discarded", "refused")
        ):
            root.pending_steer = None
            if root.steer_receipt is not None and not root.steer_receipt.done():
                root.steer_receipt.set_result(None)
            self.terminal.show("steer discarded · claude did not start it")
            return root.settled
        if root.id not in echoes and not root.steers.intersection(echoes):
            return None
        if kind == "assistant":
            self._progress(root, message)
        if kind != "result":
            return None
        reason = message.get("terminal_reason")
        if reason in ("aborted_streaming", "aborted_tools"):
            if root.pending_steer is not None:
                self.terminal.show("steer unconfirmed · claude interrupted the turn")
            return Outcome("interrupted", answer=root.partial)
        if message.get("is_error") is True or message.get("subtype") != "success":
            failure = (
                "rate_limited" if message.get("api_error_status") == 429 else "provider_failed"
            )
            return Outcome("failed", failure, root.partial)
        answer = message.get("result")
        outcome = Outcome("answered", answer=answer if isinstance(answer, str) else "")
        if root.pending_steer is None:
            if root.last_assistant is not None:
                self.cutoffs[root.id] = root.last_assistant
            return outcome
        root.settled = outcome
        root.deadline.reschedule(asyncio.get_running_loop().time() + 30)
        return None

    def _progress(self, root: _Root, message: dict[str, Any]) -> None:
        if message.get("parent_tool_use_id") is not None:
            return
        content = message.get("message", {}).get("content", [])
        texts = [block["text"] for block in content if block.get("type") == "text"]
        if texts:
            root.partial = "\n".join(texts)
        for block in content:
            if block.get("type") == "tool_use":
                self.terminal.show(f"using · {block.get('name', 'tool')}")
        if texts and message.get("message", {}).get("stop_reason") == "tool_use":
            self.terminal.show(root.partial)


async def _ask(
    terminal: WorkerTerminal,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    answers: dict[str, str] = {}
    for question in parameters["questions"]:
        prompt = question["question"]
        options = "\n".join(
            f"{option['label']} · {option['description']}" for option in question["options"]
        )
        multiple = question.get("multiSelect") is True

        answer = await terminal.ask(
            "question",
            f"{prompt}\n{options}",
            "type choices separated by commas, or your own answer."
            if multiple
            else "type a choice or your own answer.",
            lambda value: bool(value.strip()),
        )
        answers[prompt] = answer
    return {**parameters, "answers": answers}


def _history(
    thread: str, cwd: Path, offset: int, limit: int, cutoffs: dict[str, str]
) -> list[tuple[Any, str, str | None, str | None]]:
    # The pinned SDK's public reader drops mid-turn user prompts. Reuse its
    # canonical main-chain selection and expose only the original queued text.
    native = import_module("claude_agent_sdk._internal.sessions")
    content = native._read_session_file(thread, str(cwd))
    entries = native._parse_transcript_entries(content) if content else []
    prompts: dict[str, str] = {}
    for entry in entries:
        if entry["type"] != "attachment" or entry.get("sessionId") != thread:
            continue
        attachment = entry.get("attachment")
        if (
            not isinstance(attachment, dict)
            or attachment.get("type") != "queued_command"
            or attachment.get("commandMode") != "prompt"
            or attachment.get("rowSource") != "local"
            or attachment.get("hostsOwnTurn") is not True
        ):
            continue
        prompt, source = attachment.get("prompt"), attachment.get("source_uuid")
        if not isinstance(prompt, str) or not isinstance(source, str):
            continue
        entry["type"] = "user"
        entry["message"] = {"role": "user", "content": prompt}
        prompts[entry["uuid"]] = source
    turn = ""
    proved: dict[str, str] = {}
    selected = []
    for n, row in enumerate(native._entries_to_session_messages(entries, None, 0)):
        steer = prompts.get(row.uuid)
        content = row.message.get("content")
        if (
            row.type == "user"
            and not steer
            and (
                isinstance(content, str)
                or isinstance(content, list)
                and any(
                    isinstance(part, dict) and part.get("type") != "tool_result" for part in content
                )
            )
        ):
            turn = row.uuid
        if row.type == "assistant" and cutoffs.get(turn) == row.uuid:
            proved[turn] = row.uuid
        if offset <= n < offset + limit:
            selected.append((row, turn or row.uuid, steer))
    return [(row, root, proved.get(root), steer) for row, root, steer in selected]


def _visible(row: Any):
    content = row.message.get("content")
    parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
    for i, part in enumerate(parts):
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "text":
            text = part.get("text")
            kind = row.type
        elif kind == "tool_result":
            text = text_parts(part.get("content"))
        elif kind == "tool_use":
            text = part.get("name")
        else:
            continue
        if isinstance(text, str) and text:
            yield i, kind, text
