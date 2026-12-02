"""The managed worker's single-writer Codex conversation."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from ._limits import _MAX_FINAL_TEXT_BYTES
from ._review_items import block, display_json, tool_content
from ._worker_terminal import WorkerTerminal
from .codex_app_server import (
    CodexAppServerClient,
    CodexAppServerConfig,
    CodexAppServerResponseError,
    CodexNotification,
    CodexRequestId,
    CodexServerRequest,
    CodexStdioEndpoint,
    CodexThread,
    CodexTurn,
)
from .errors import ProtocolDefect
from .worker import LAUNCH_ENVIRONMENT, Outcome


class CodexWorker:
    can_steer = True

    def __init__(
        self,
        client: CodexAppServerClient,
        thread: CodexThread,
        terminal: WorkerTerminal,
        effort: str | None,
    ) -> None:
        self.client = client
        self.thread = thread
        self.terminal = terminal
        self.effort = effort
        self.effective = dict(thread.settings)
        metadata = self.effective["thread"]
        if isinstance(metadata, dict):
            self.effective["environments"] = metadata.get("environments")
        self.rerouted = False
        self.starting: asyncio.Future[CodexTurn | None] | None = None
        self.root_id: str | None = None
        self.partial: dict[str, list[str]] = {}
        self.unowned: str | None = None
        self.steer_item: tuple[str, str, asyncio.Future[str]] | None = None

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
    ) -> AsyncIterator[CodexWorker]:
        async with CodexAppServerClient(
            CodexAppServerConfig(
                endpoint=CodexStdioEndpoint(
                    executable,
                    {
                        key: value
                        for key, value in os.environ.items()
                        if key not in LAUNCH_ENVIRONMENT
                    },
                ),
                request_policy="ask_owned",
                experimental_api=True,
                stock_observations=True,
                client_name="skid",
                client_title="skid",
            )
        ) as client:
            config: dict[str, object] = {
                # These can start a root turn without an input from the worker.
                "features.goals": False,
                "features.wake_on_agent_messages": False,
                "features.in_app_local_automation": False,
            }
            if effort:
                config["model_reasoning_effort"] = effort
            if reply := os.getenv("SKID_REPLY_TO"):
                config["shell_environment_policy.set.SKID_REPLY_TO"] = reply
            settings: dict[str, object] = dict(
                cwd=str(cwd), model=model, approvalPolicy=approval, sandbox=sandbox, config=config
            )
            if resume:
                thread = await client.thread_resume(resume, **settings)
            else:
                thread = await client.thread_start(**settings)
            yield cls(client, thread, terminal, effort)

    @property
    def thread_id(self) -> str:
        return self.thread.id

    async def page(self, cursor: str, direction: str = "asc") -> dict[str, Any]:
        return await _page(self.client, self.thread.id, cursor, direction)

    def live_block(self) -> dict[str, Any] | None:
        if not self.root_id or not self.partial:
            return None
        item = next(reversed(self.partial))
        text = "".join(self.partial[item])
        if not text:
            return None
        if len(text) > 8192:
            text = text[:8192] + "\n[streaming output continues]"
        return block("codex", self.thread.id, self.root_id, item, "agentMessage", None, text)

    async def capture_settings(self) -> dict[str, Any]:
        self.busy()
        return {"model": self.model}

    async def models(self) -> list[str]:
        from .model_catalog import read_codex_model_catalog

        catalog = await read_codex_model_catalog(self.client)
        return [model.dispatch_model for model in catalog.models]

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
                "disabledPluginIds",
                "environments",
            ):
                self.effective[key] = values.get(key)
            self.effective["reasoningEffort"] = values.get("effort")
            self.effective["sandbox"] = values["sandboxPolicy"]

    async def run(
        self, text: str, admitted: Callable[[str, str], None], action: str | None = None
    ) -> Outcome:
        starting: asyncio.Future[CodexTurn | None] = asyncio.get_running_loop().create_future()
        if self.busy():
            return Outcome("failed", "busy")
        self.starting = starting
        try:
            marker = action or str(uuid4())
            try:
                response = await self.client.request(
                    "turn/start",
                    {
                        "threadId": self.thread.id,
                        "rootTurnId": marker,
                        **({"clientUserMessageId": action} if action else {}),
                        "input": [{"type": "text", "text": text}],
                        **({"effort": self.effort} if self.effort else {}),
                    },
                )
                native = response.get("turn") if isinstance(response, dict) else None
                if (
                    not isinstance(native, dict)
                    or not isinstance(native.get("id"), str)
                    or native.get("rootTurnId") != marker
                ):
                    raise ProtocolDefect("Codex did not identify a newly submitted root turn")
                turn = CodexTurn(self.client, self.thread.id, native["id"])
            except CodexAppServerResponseError as error:
                if (
                    isinstance(error.data, dict)
                    and error.data.get("codexErrorInfo") == "contextWindowExceeded"
                ):
                    return Outcome("failed", "capacity_refused")
                if error.code == -32602:
                    return Outcome("failed", "provider_refused")
                raise ProtocolDefect("Codex did not establish the submitted turn") from None
            self.root_id = turn.id
            started_items = native.get("items")
            item = _user_item(started_items, action) if isinstance(started_items, list) else ""
            admitted(turn.id, item)
            starting.set_result(turn)
            return await self._receive(turn, action, admitted)
        finally:
            if not starting.done():
                starting.set_result(None)
            if self.steer_item:
                recorded = self.steer_item[2]
                if not recorded.done():
                    recorded.set_result("")
            self.starting = None
            self.root_id = None

    @property
    def connected(self) -> bool:
        return self.client.usable

    def busy(self) -> bool:
        if self.connected and self.starting is None:
            for pending in self.client.take_pending_messages():
                if isinstance(pending, CodexNotification):
                    self._observe_settings(pending)
                    self._observe_unowned(pending)
        return self.unowned is not None

    def _observe_unowned(self, message: CodexNotification) -> None:
        if message.method not in ("turn/started", "turn/completed"):
            return
        native = message.params.get("turn")
        if not isinstance(native, dict) or not isinstance(native.get("id"), str):
            return
        if message.method == "turn/started":
            self.unowned = native["id"]
        elif self.unowned == native["id"]:
            self.unowned = None

    async def steer(self, text: str, action: str) -> tuple[str, str] | None:
        turn = await asyncio.shield(self.starting) if self.starting is not None else None
        if turn is None or self.root_id != turn.id:
            return None
        recorded: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self.steer_item = (turn.id, action, recorded)
        try:
            try:
                result = await self.client.request(
                    "turn/steer",
                    {
                        "threadId": self.thread.id,
                        "expectedTurnId": turn.id,
                        "clientUserMessageId": action,
                        "input": [{"type": "text", "text": text}],
                    },
                )
            except CodexAppServerResponseError as error:
                if error.code == -32602:
                    return None
                raise ProtocolDefect("Codex did not confirm steering") from None
            if not isinstance(result, dict) or result.get("turnId") != turn.id:
                raise ProtocolDefect("Codex did not identify the steered turn")
            # The exclusive event reader observes the completed user item on its actual turn.
            item = await recorded
            if not item:
                raise ProtocolDefect("Codex ended the root without recording the steer")
            return turn.id, item
        finally:
            self.steer_item = None

    async def interrupt(self, expected: str | None = None) -> None:
        turn = await asyncio.shield(self.starting) if self.starting is not None else None
        if turn is None and self.unowned is not None:
            turn = CodexTurn(self.client, self.thread.id, self.unowned)
        if expected and (turn is None or turn.id != expected):
            raise ValueError("turn ended")
        if turn is not None:
            try:
                await turn.interrupt()
            except CodexAppServerResponseError as error:
                if expected and error.code == -32602:
                    raise ValueError("turn ended") from None
                if expected:
                    raise ProtocolDefect("Codex did not acknowledge the interrupt") from None
                return

    async def accepted_item(self, action: str, root: str) -> str:
        if not root:
            return ""
        cursor = None
        while True:
            response = await self.client.request(
                "thread/items/list",
                {
                    "threadId": self.thread.id,
                    "turnId": root,
                    "sortDirection": "asc",
                    "limit": 16,
                    "cursor": cursor,
                },
            )
            if not isinstance(response, dict) or not isinstance(response.get("data"), list):
                raise ProtocolDefect("Codex returned invalid items for the accepted input")
            if found := _user_item(
                [entry["item"] for entry in response["data"] if entry.get("turnId") == root],
                action,
            ):
                return found
            cursor = response.get("nextCursor")
            if not cursor:
                return ""

    async def _receive(
        self, turn: CodexTurn, action: str | None, admitted: Callable[[str, str], None]
    ) -> Outcome:
        answer = ""
        changes: dict[str, object] = {}
        requests: dict[CodexRequestId, asyncio.Task[None]] = {}
        partial = self.partial
        partial_bytes = 0
        final_partial = ""
        async with asyncio.TaskGroup() as approvals:
            try:
                while True:
                    message = await self.client.next_message()
                    params = message.params
                    if params.get("threadId") != self.thread.id:
                        continue
                    if isinstance(message, CodexServerRequest):
                        if message.kind == "permission" and params.get("turnId") in (None, turn.id):
                            requests[message.request_id] = approvals.create_task(
                                self._answer(message, changes.get(str(params.get("itemId"))))
                            )
                        continue
                    if not isinstance(message, CodexNotification):
                        continue
                    self._observe_settings(message)
                    if message.method == "serverRequest/resolved":
                        request = requests.pop(cast(CodexRequestId, params.get("requestId")))
                        if request is not None:
                            request.cancel()
                        continue
                    if message.method == "turn/started":
                        native = params.get("turn")
                        if isinstance(native, dict) and native.get("id") != turn.id:
                            self._observe_unowned(message)
                        continue
                    if message.method == "turn/completed":
                        native = params.get("turn")
                        if not isinstance(native, dict) or native.get("id") != turn.id:
                            self._observe_unowned(message)
                            continue
                        status = native.get("status")
                        if status == "completed":
                            return Outcome("answered", answer=answer)
                        incomplete = answer or "".join(partial.get(final_partial, ()))
                        if status == "interrupted":
                            return Outcome("interrupted", answer=incomplete)
                        if status == "failed":
                            error = native.get("error")
                            info = error.get("codexErrorInfo") if isinstance(error, dict) else None
                            reason = (
                                {
                                    "contextWindowExceeded": "capacity_refused",
                                    "usageLimitExceeded": "quota_exhausted",
                                }.get(info, "provider_failed")
                                if isinstance(info, str)
                                else "provider_failed"
                            )
                            return Outcome("failed", reason, incomplete)
                        raise ProtocolDefect(
                            "Codex completed a turn with an unrecognized disposition"
                        )
                    if params.get("turnId") != turn.id:
                        continue
                    item = params.get("item")
                    if message.method == "item/agentMessage/delta":
                        item_id = params.get("itemId")
                        delta = params.get("delta")
                        if (
                            isinstance(item_id, str)
                            and item_id in partial
                            and isinstance(delta, str)
                        ):
                            partial_bytes += len(delta.encode("utf-8"))
                            if partial_bytes <= _MAX_FINAL_TEXT_BYTES:
                                partial[item_id].append(delta)
                        continue
                    if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                        continue
                    item_id = item["id"]
                    kind = item.get("type")
                    if message.method == "item/completed" and kind == "userMessage":
                        if action and item.get("clientId") == action:
                            admitted(turn.id, item_id)
                        if self.steer_item:
                            root, steer_action, recorded = self.steer_item
                            if (
                                turn.id == root
                                and item.get("clientId") == steer_action
                                and not recorded.done()
                            ):
                                recorded.set_result(item_id)
                    if message.method == "item/started":
                        if kind == "fileChange":
                            changes[item_id] = item.get("changes")
                        if kind == "agentMessage":
                            partial[item_id] = []
                            if item.get("phase") == "final_answer":
                                final_partial = item_id
                        if kind == "commandExecution" and isinstance(item.get("command"), str):
                            self.terminal.show(f"running · {item['command']}")
                    elif message.method == "item/completed":
                        changes.pop(item_id, None)
                        partial.pop(item_id, None)
                        if kind == "agentMessage" and isinstance(item.get("text"), str):
                            if item.get("phase") == "final_answer":
                                answer = item["text"]
                            elif item.get("phase") == "commentary":
                                self.terminal.show(item["text"])
            finally:
                partial.clear()
                for request in requests.values():
                    request.cancel()

    async def _answer(self, request: CodexServerRequest, changes: object) -> None:
        params = request.params
        match request.method:
            case "item/tool/requestUserInput":
                answers: dict[str, dict[str, list[str]]] = {}
                questions = params.get("questions")
                if not isinstance(questions, list):
                    raise ProtocolDefect("Codex sent an invalid question")
                for question in questions:
                    options = question.get("options") or []
                    labels = [item["label"] for item in options]
                    free_text = not labels or question.get("isOther") is True
                    text = question["question"]
                    if labels:
                        text += "\n" + "\n".join(
                            f"{option['label']} · {option['description']}" for option in options
                        )
                    answer = await self.terminal.ask(
                        "question",
                        text,
                        "type an answer." if free_text else "type a listed choice.",
                        lambda value, free_text=free_text, labels=labels: (
                            bool(value.strip()) and (free_text or value in labels)
                        ),
                    )
                    answers[question["id"]] = {"answers": [answer]}
                response: dict[str, Any] = {"answers": answers}
            case "item/permissions/requestApproval":
                permissions = params.get("permissions")
                allowed = await self.terminal.approve(
                    f"codex requested permissions\n{_show_operation(params, permissions=permissions)}"
                )
                response = {"permissions": permissions if allowed else {}, "scope": "turn"}
            case "mcpServer/elicitation/request":
                message = _show_operation(params)
                if params.get("mode") == "url":
                    approve = await self.terminal.approve(f"mcp request\n{message}")
                    response = {"action": "accept" if approve else "decline", "content": None}
                else:

                    def _form(value: str) -> bool:
                        if value == "deny":
                            return True
                        try:
                            return isinstance(json.loads(value), dict)
                        except ValueError:
                            return False

                    answer = await self.terminal.ask(
                        "question", message, "type a json object or deny.", _form
                    )
                    response = (
                        {"action": "decline", "content": None}
                        if answer == "deny"
                        else {"action": "accept", "content": json.loads(answer)}
                    )
            case "item/fileChange/requestApproval":
                if changes is None:
                    self.terminal.show("file change denied · codex did not show the changes")
                    allowed = False
                else:
                    allowed = await self.terminal.approve(
                        f"codex requested file changes\n{_show_operation(params, changes=changes)}"
                    )
                response = {"decision": "accept" if allowed else "decline"}
            case "item/commandExecution/requestApproval":
                allowed = await self.terminal.approve(
                    f"codex requested command access\n{_show_operation(params)}"
                )
                response = {"decision": "accept" if allowed else "decline"}
            case "execCommandApproval" | "applyPatchApproval":
                allowed = await self.terminal.approve(
                    f"codex requested approval\n{_show_operation(params)}"
                )
                response = {"decision": "approved" if allowed else "denied"}
            case _:
                raise ProtocolDefect("Codex sent an unsupported interactive operation")
        await self.client.respond(request.request_id, response)


def _show_operation(params: dict[str, object], **details: object) -> str:
    operation = {
        name: value
        for name, value in (params | details).items()
        if name
        not in ("threadId", "turnId", "itemId", "approvalId", "environmentId", "startedAtMs")
        and value is not None
    }
    return json.dumps(operation, indent=2, ensure_ascii=False)


def _user_item(items: list[Any], action: str | None) -> str:
    if not action:
        return ""
    found = [
        item["id"]
        for item in items
        if isinstance(item, dict)
        and item.get("type") == "userMessage"
        and item.get("clientId") == action
        and isinstance(item.get("id"), str)
    ]
    if len(found) > 1:
        raise ProtocolDefect("Codex attributed two user items to one input")
    return found[0] if found else ""


def _visible(item: dict[str, Any]) -> str:
    kind = item["type"]
    if kind == "userMessage":
        return tool_content(item["content"])
    if kind == "agentMessage":
        return item["text"]
    if kind == "commandExecution":
        lines = [item.get("command", ""), item.get("aggregatedOutput") or ""]
        if item.get("exitCode") is not None:
            lines.append(f"exit {item['exitCode']}")
        return "\n".join(line for line in lines if line)
    if kind == "fileChange":
        return "\n".join(f"{change['path']}\n{change['diff']}" for change in item["changes"])
    if kind == "mcpToolCall":
        lines = [f"{item['server']}.{item['tool']}", display_json(item["arguments"])]
        if result := item.get("result"):
            lines.append(tool_content(result.get("content")))
            if result.get("structuredContent") is not None:
                lines.append(display_json(result["structuredContent"]))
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
        return f"web search · {item['query']}"
    return ""


async def _page(
    client: CodexAppServerClient, thread: str, cursor: str, direction: str = "asc"
) -> dict[str, Any]:
    turn_cursor, turn, cutoff, next_turn, item_cursor = (
        json.loads(cursor) if cursor else ("", "", "", "", "")
    )
    if not turn:
        try:
            page = await client.request(
                "thread/turns/list",
                {
                    "threadId": thread,
                    "itemsView": "notLoaded",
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
    rows = []
    for entry in items["data"]:
        item = entry["item"]
        if entry["turnId"] != turn:
            raise ProtocolDefect("Codex returned an item from a different turn")
        text = _visible(item)
        if text:
            rows.append(block("codex", thread, turn, item["id"], item["type"], cutoff, text))
    if after := items.get("nextCursor"):
        following = json.dumps(["", turn, cutoff, next_turn, after], separators=(",", ":"))
    elif next_turn:
        following = json.dumps([next_turn, "", "", "", ""], separators=(",", ":"))
    else:
        following = ""
    return {"blocks": rows, "next_cursor": following}
