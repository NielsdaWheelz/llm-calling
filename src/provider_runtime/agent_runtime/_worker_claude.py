"""The managed worker's Claude SDK conversation and native prompt acknowledgements."""

from __future__ import annotations

import asyncio
import json
import logging
import warnings
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from types import ModuleType
from typing import Any
from uuid import uuid4

from ._limits import _MAX_FINAL_TEXT_BYTES
from ._review_items import block as review_block
from ._worker_terminal import WorkerTerminal
from .claude_sdk import ClaudeSdkAdapter
from .errors import ProtocolDefect, SdkUnavailable
from .worker import LAUNCH_ENVIRONMENT, Outcome

_STEER_CUSTODY_SECONDS = 90.0


@dataclass
class _Root:
    result: asyncio.Future[Outcome]
    admitted: Callable[[str, str], None]
    id: str
    partial: str = ""
    stream_id: str = ""
    stream_text: str = ""
    steered: set[str] = field(default_factory=set)


@dataclass
class _Steer:
    action: str
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    ended: bool = False
    result: dict[str, Any] | None = None


class ClaudeWorker:
    can_steer = True

    def __init__(
        self, sdk: ModuleType, client: Any, terminal: WorkerTerminal, thread: str, cwd: Path
    ) -> None:
        self.history = ClaudeSdkAdapter.session_history(thread, cwd)
        self.thread_id = thread
        self.cwd = cwd
        self.model = ""
        self.sdk = sdk
        self.client = client
        self.terminal = terminal
        self.root: _Root | None = None
        self.steering: _Steer | None = None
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
        resume: str = "",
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

        thread = resume or str(uuid4())
        options = sdk.ClaudeAgentOptions(
            session_id=None if resume else thread,
            resume=resume if resume else None,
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
            await worker.capture_settings()
            async with asyncio.TaskGroup() as group:
                receiver = group.create_task(worker._receive())
                try:
                    yield worker
                finally:
                    receiver.cancel()
        finally:
            await client.disconnect()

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
        effective = await self.client._query._send_control_request({"subtype": "get_settings"})
        self.model = effective["applied"]["model"]
        return {"model": self.model, "model_aliases": await self._model_choices()}

    async def _model_choices(self) -> dict[str, str]:
        info = await self.client.get_server_info()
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

    async def page(self, cursor: str, direction: str = "asc") -> dict[str, Any]:
        cancelled = Event()
        try:
            return await asyncio.to_thread(self.history.page, cursor, direction, cancelled.is_set)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    def live_block(self) -> dict[str, Any] | None:
        root = self.root
        if root is None or not root.stream_id or not root.stream_text:
            return None
        return review_block(
            "claude", self.thread_id, root.id, root.stream_id, "assistant", None, root.stream_text
        )

    async def steer(self, text: str, action: str) -> tuple[str, str] | None:
        original = self.root
        if (
            original is None
            or original.result.done()
            or self.steering is not None
            or self.busy()
            or not self.connected
        ):
            return None
        steering = self.steering = _Steer(action)
        try:
            async with asyncio.timeout(_STEER_CUSTODY_SECONDS):
                await self._send(action, text)
                while self.connected:
                    await steering.changed.wait()
                    steering.changed.clear()
                    # Replayed input can precede its canonical journal append.
                    for _ in range(4):
                        position = await self.delivery_position(action)
                        if position:
                            if position[0] == original.id:
                                original.steered.add(action)
                                self.unowned.discard(action)
                                if steering.result is not None and not original.result.done():
                                    outcome = self._for_root(original, steering.result)
                                    if outcome is not None:
                                        original.result.set_result(outcome)
                            elif not steering.ended:
                                self.unowned.add(action)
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
        return bool(self.unowned) or self.synthetic

    async def delivery_position(self, action: str) -> tuple[str, str] | None:
        return await asyncio.to_thread(self.history.delivery_position, action)

    async def accepted_item(self, action: str, root: str) -> str:
        position = await self.delivery_position(action)
        return position[1] if position and position[0] == root else ""

    async def run(
        self, text: str, admitted: Callable[[str, str], None], action: str | None = None
    ) -> Outcome:
        if self.busy():
            return Outcome("failed", "busy")
        try:
            root = _Root(
                asyncio.get_running_loop().create_future(), admitted, action or str(uuid4())
            )
            self.root = root
            await self._send(root.id, text)
            outcome = await root.result
            if action and (item := await self.accepted_item(action, root.id)):
                admitted(root.id, item)
            return outcome
        finally:
            self.root = None

    async def _receive(self) -> None:
        try:
            await self._read_stream()
        except Exception:
            self.terminal.show("provider connection lost")
        finally:
            self.connected = False
            if self.steering:
                self.steering.changed.set()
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
            own = root and (
                command == root.id or isinstance(command, str) and command in root.steered
            )
            if isinstance(command, str) and not own:
                if state == "started":
                    self.unowned.add(command)
                elif state in ("completed", "cancelled", "discarded", "refused"):
                    self.unowned.discard(command)
            origin = message.get("origin")
            if isinstance(origin, dict) and origin.get("kind") != "human":
                if kind in ("stream_event", "assistant", "user", "result"):
                    self.synthetic = kind != "result"
                continue
            local = (
                message.get("session_id") == self.thread_id
                and message.get("parent_tool_use_id") is None
            )
            echoes = message.get("user_message_uuids") or [message.get("user_message_uuid")]
            if local and kind == "result" and isinstance(echoes, list):
                self.unowned.difference_update(
                    identity for identity in echoes if isinstance(identity, str)
                )
            if (steering := self.steering) and local:
                if (
                    command == steering.action
                    or kind == "user"
                    and message.get("uuid") == steering.action
                    or isinstance(echoes, list)
                    and steering.action in echoes
                ):
                    steering.ended = (
                        steering.ended
                        or state in ("completed", "cancelled", "discarded", "refused")
                        or kind == "result"
                    )
                    if kind == "result":
                        steering.result = message
                    steering.changed.set()
            if root is None or root.result.done():
                continue
            if (
                message.get("session_id") == self.thread_id
                and message.get("parent_tool_use_id") is None
            ):
                event = message.get("event")
                if kind == "stream_event" and isinstance(event, dict):
                    if event.get("type") == "message_start":
                        root.stream_id = str(message.get("uuid") or "")
                        root.stream_text = ""
                    if event.get("type") == "content_block_delta":
                        delta = event.get("delta")
                        if isinstance(delta, dict) and delta.get("type") == "text_delta":
                            text = delta.get("text")
                            if (
                                isinstance(text, str)
                                and len(root.stream_text) + len(text) <= 32 << 10
                            ):
                                root.stream_text += text
                elif kind == "assistant":
                    root.stream_text = ""
            outcome = self._for_root(root, message)
            if outcome is not None:
                root.result.set_result(outcome)

    def _for_root(self, root: _Root, message: dict[str, Any]) -> Outcome | None:
        kind = message.get("type")
        echo = message.get("user_message_uuids")
        if not isinstance(echo, list):
            echo = [message.get("user_message_uuid")]
        native_id = message.get("uuid")
        local = (
            message.get("session_id") == self.thread_id
            and message.get("parent_tool_use_id") is None
        )
        if kind == "user" and native_id == root.id and local:
            root.admitted(root.id, "")
        correlated = root.id in echo or any(item in echo for item in root.steered)
        if correlated and kind in ("assistant", "user", "result"):
            if message.get("session_id") != self.thread_id:
                raise ProtocolDefect("Claude changed sessions during an input")
            if local:
                root.admitted(root.id, "")
        if not correlated:
            return None
        if kind == "assistant":
            self._progress(root, message)
        if kind != "result":
            return None
        reason = message.get("terminal_reason")
        if reason in ("aborted_streaming", "aborted_tools"):
            return Outcome("interrupted", answer=root.partial)
        if reason == "prompt_too_long":
            return Outcome("failed", "capacity_refused", root.partial)
        if message.get("is_error") is True or message.get("subtype") != "success":
            failure = (
                "rate_limited" if message.get("api_error_status") == 429 else "provider_failed"
            )
            return Outcome("failed", failure, root.partial)
        answer = message.get("result")
        return Outcome("answered", answer=answer if isinstance(answer, str) else "")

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
