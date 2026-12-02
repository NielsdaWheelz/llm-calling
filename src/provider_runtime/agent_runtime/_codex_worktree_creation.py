"""Create a task attachment without moving or giving the conversation access to its checkout."""

from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from ._action_forms import field, form
from ._codex_model_mount import ModelTool
from ._codex_worktree import (
    WorktreeNotDispatched,
    checkout_guard,
    manager_request,
    manager_settings,
)
from ._codex_worktree_tools import _attachments
from ._worker_review import replace_file
from .codex_app_server import CodexAppServerClient, CodexAppServerResponseError
from .errors import AgentRuntimeDefect, AgentRuntimeError


@dataclass
class _Operation:
    id: str
    task: asyncio.Task[dict]


class WorktreeCreation:
    def __init__(
        self, client: CodexAppServerClient, home: Path, gate: Path, permits: Callable[[], bool]
    ):
        self.client = client
        self.home = home
        self.gate = gate
        self.permits = permits
        self.pending: _Operation | None = None
        self.closing = False

    @property
    def busy(self) -> bool:
        return self.pending is not None and not self.pending.task.done()

    async def close(self) -> None:
        self.closing = True
        if self.pending is not None:
            await asyncio.gather(self.pending.task, return_exceptions=True)

    def tools(self) -> list[ModelTool]:
        from mcp.types import Tool, ToolAnnotations

        return [
            ModelTool(
                Tool(
                    name="create_worktree",
                    description=(
                        "Create a local Git checkout for this task. Inspect existing worktrees "
                        "first. The default is the remote default branch. Give ref for existing "
                        "branch work. Leave the task in its current directory. Poll the returned "
                        "operationId before using the path. Local edits are not copied."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "ref": {"type": "string", "maxLength": 128},
                            "allowAsync": {"type": "boolean", "const": True},
                        },
                        "required": ["allowAsync"],
                        "additionalProperties": False,
                    },
                ),
                self.handle,
            ),
            ModelTool(
                Tool(
                    name="get_worktree_creation_status",
                    description="Read the checkout result for this task without starting another.",
                    inputSchema={
                        "type": "object",
                        "properties": {"operationId": {"type": "string", "maxLength": 128}},
                        "required": ["operationId"],
                        "additionalProperties": False,
                    },
                    annotations=ToolAnnotations(readOnlyHint=True),
                ),
                self.handle,
            ),
        ]

    def _directory(self, thread: str) -> Path:
        if str(UUID(thread)) != thread:
            raise ValueError("invalid native thread")
        return self.home / ".provider-runtime" / "worktree-creation" / thread

    @staticmethod
    def _read(path: Path) -> dict | None:
        try:
            return json.loads(path.read_bytes())
        except FileNotFoundError:
            return None

    @staticmethod
    def _save(directory: Path, receipt: dict) -> None:
        replace_file(directory / receipt["operationId"], json.dumps(receipt).encode())

    def _current(self, directory: Path) -> dict | None:
        marker = self._read(directory / "current")
        if marker is None:
            return None
        ident = marker["operationId"]
        if str(UUID(ident)) != ident or (receipt := self._read(directory / ident)) is None:
            raise ValueError("missing checkout reservation")
        return receipt

    def acknowledgement(self, thread: str) -> dict | None:
        if self.busy:
            return None
        try:
            prior = self._current(self._directory(thread))
        except (ValueError, KeyError, OSError):
            return None
        if not prior or prior["type"] != "unknown" or prior.get("acknowledged"):
            return None
        return {
            "operation": "worktree.acknowledge",
            "target": prior["operationId"],
            "label": "Review uncertain checkout",
            "forms": [
                form(
                    field(
                        "confirmed",
                        "I inspected the worktrees. A separate request may create another checkout.",
                        "boolean",
                        required=True,
                        mustBeTrue=True,
                    ),
                    label=f"{prior['sourceCwd']} · {prior['base']} · {prior['head'][:12]}",
                )
            ],
        }

    def acknowledge(self, thread: str, ident: str, args: dict) -> str:
        offer = self.acknowledgement(thread)
        if not offer or offer["target"] != ident or args != {"confirmed": True}:
            raise ValueError("checkout acknowledgement changed")
        directory = self._directory(thread)
        prior = self._current(directory)
        if prior is None or prior["operationId"] != ident:
            raise ValueError("checkout reservation changed")
        self._save(directory, {**prior, "acknowledged": True})
        return "worktree-inspection/" + ident

    async def handle(
        self,
        name: str,
        arguments: dict,
        thread: str,
        turn: str,
        call: str | None,
        connection: CodexAppServerClient,
    ) -> str:
        if self.closing or connection is not self.client:
            raise ValueError("worktree conversation changed")
        directory = self._directory(thread)
        if name == "get_worktree_creation_status":
            ident = arguments["operationId"]
            if (
                arguments.keys() != {"operationId"}
                or not isinstance(ident, str)
                or str(UUID(ident)) != ident
            ):
                raise ValueError("invalid operation")
            result = self._read(directory / ident)
            if not result:
                raise ValueError("unknown worktree operation")
            if alias := result.get("joined"):
                result = self._read(directory / alias)
                if result is None:
                    raise ValueError("missing worktree operation")
            result = self._progress(result)
            if result["type"] == "unknown":
                result = await self._recovery(result, thread)
        else:
            revision = arguments.get("ref")
            if (
                name != "create_worktree"
                or arguments.keys() - {"ref", "allowAsync"}
                or arguments.get("allowAsync") is not True
                or not call
                or len(call) > 256
                or "ref" in arguments
                and (
                    not isinstance(revision, str)
                    or not revision.strip()
                    or len(revision.encode()) > 128
                )
                or not self.permits()
            ):
                raise ValueError("invalid worktree request")
            ident = str(uuid5(NAMESPACE_URL, json.dumps(["skid-worktree", thread, turn, call])))
            result = await self._start(directory, ident, thread, revision)
        encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        if len(encoded.encode()) <= 999:
            return encoded
        compact = {
            name: result[name]
            for name in (
                "type",
                "operationId",
                "pendingOperationId",
                "pendingRef",
                "pendingHead",
                "reason",
                "requestedRef",
                "base",
                "head",
                "acknowledged",
            )
            if name in result
        }
        compact["message"] = (
            "The paths exceed the display limit. Inspect this project's worktree browser."
        )
        return json.dumps(compact, ensure_ascii=False, separators=(",", ":"))

    def _progress(self, receipt: dict) -> dict:
        if self.pending is not None and self.pending.id == receipt["operationId"] and self.busy:
            return {**receipt, "type": "pending"}
        return receipt

    async def _recovery(self, receipt: dict, thread: str) -> dict:
        # These are possible matches in the real native pool. Matching content
        # or ownership does not identify the effect of a lost allocation.
        result = {
            **receipt,
            "message": (
                "The original effect is still unknown. Inspection was acknowledged. A separate request may create another checkout."
                if receipt.get("acknowledged")
                else "The original effect is unknown. Inspect the checkout list before confirming a separate request."
            ),
        }
        try:
            settings = await manager_settings(self.client, self.home)
            page = await manager_request(
                settings, "browse", {"source": receipt["sourceCwd"], "after": ""}
            )
            choices = [
                row["root"]
                for row in page["worktrees"]
                if row["head"] == receipt["head"]
                and (row.get("ownerThread") == thread or row.get("state") == "unowned")
            ]
            result.update(
                possibleRoots=choices[:3], morePossible=bool(page.get("next")) or len(choices) > 3
            )
        except (
            OSError,
            ValueError,
            KeyError,
            subprocess.SubprocessError,
            AgentRuntimeError,
            CodexAppServerResponseError,
        ):
            result["inventoryUnavailable"] = True
        return result

    async def _start(self, directory: Path, ident: str, thread: str, revision: str | None) -> dict:
        previous = self._read(directory / ident)
        if previous is not None:
            if previous["requestedRef"] != revision:
                raise ValueError("this native call already selected another revision")
            if joined := previous.get("joined"):
                previous = self._read(directory / joined)
                if previous is None:
                    raise ValueError("missing joined worktree operation")
            return self._progress(previous)
        response = await self.client.request(
            "thread/read", {"threadId": thread, "includeTurns": False}
        )
        native = response.get("thread") if isinstance(response, dict) else None
        if (
            not isinstance(native, dict)
            or native.get("id") != thread
            or native.get("ephemeral") is not False
            or native.get("threadSource") == "tui_side_chat"
        ):
            raise ValueError("a saved main conversation is required")
        environments = native.get("environments")
        if (
            not isinstance(environments, list)
            or not environments
            or any(
                not isinstance(row, dict) or row.get("environmentId") != "local"
                for row in environments
            )
        ):
            raise ValueError("a local execution environment is required")
        source = environments[0].get("cwd")
        if not isinstance(source, str) or not Path(source).is_absolute():
            raise ValueError("a local working directory is required")
        cwd = Path(source).resolve(strict=True)
        await _attachments(self.client, thread, None)
        settings = await manager_settings(self.client, self.home)
        prepared = await manager_request(
            settings, "model_prepare", {"source": str(cwd), "revision": revision}
        )
        if self.closing or not self.permits():
            raise ValueError("changed worktree qualification")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        receipt = {
            "operationId": ident,
            "sourceCwd": str(cwd),
            "requestedRef": revision,
            "base": prepared.get("base", revision),
            "head": prepared.get("head", ""),
        }
        # A competing copy of this call can finish preflight on the same loop.
        if duplicate := self._read(directory / ident):
            original = (
                self._read(directory / duplicate["joined"]) if "joined" in duplicate else duplicate
            )
            if original is None or duplicate["requestedRef"] != revision:
                raise ValueError("worktree selection changed")
            return self._progress(original)
        if prepared.get("state") == "refused":
            receipt.update(type="refused", reason=prepared["reason"])
            self._save(directory, receipt)
            return receipt
        if prepared.get("state") != "ready" or not receipt["head"] or not receipt["base"]:
            raise ValueError("unconfirmed native worktree revision")
        current = self._current(directory)
        if current and current["type"] == "unknown" and not current.get("acknowledged"):
            progress = self._progress(current)
            if progress["type"] == "pending" and all(
                receipt[k] == current[k] for k in ("sourceCwd", "requestedRef", "base", "head")
            ):
                self._save(directory, {**receipt, "joined": current["operationId"]})
                return progress
            receipt.update(
                type="blocked",
                pendingOperationId=current["operationId"],
                pendingRef=current["base"],
                pendingHead=current["head"],
                message="Inspect the outstanding checkout. This request did not create another.",
            )
            self._save(directory, receipt)
            return receipt
        receipt["type"] = "unknown"
        self._save(directory, receipt)
        replace_file(directory / "current", json.dumps({"operationId": ident}).encode())
        task = asyncio.create_task(self._create(directory, receipt, settings, thread))
        self.pending = _Operation(ident, task)
        return {**receipt, "type": "pending"}

    async def _create(self, directory: Path, receipt: dict, settings: dict, thread: str) -> dict:
        result = receipt
        dispatched = False

        def write_allowed() -> None:
            nonlocal dispatched
            if self.closing or not self.permits():
                raise WorktreeNotDispatched
            dispatched = True

        try:
            with checkout_guard(self.gate) as lease:
                created = await manager_request(
                    settings,
                    "model_create",
                    {"source": receipt["sourceCwd"], "thread": thread, "head": receipt["head"]},
                    on_dispatch=write_allowed,
                    lease=lease,
                )
            if created.get("state") == "refused":
                result = {**receipt, "type": "refused", "reason": created["reason"]}
            else:
                checkout = created["checkout"]
                if (
                    checkout["sourceCwd"] != receipt["sourceCwd"]
                    or checkout["headSha"] != receipt["head"]
                ):
                    raise ValueError("native checkout source or commit changed")
                payload = {
                    "root": checkout["root"],
                    "workspaceRoot": checkout["cwd"],
                    "sourceCwd": receipt["sourceCwd"],
                }
                result = {**receipt, "worktree": payload}
                self._save(directory, result)
                if created["registered"] is True:
                    registered = await self.client.request(
                        "thread/attachment/add",
                        {
                            "threadId": thread,
                            "attachmentType": "worktree",
                            "identityKey": payload["root"],
                            "payload": payload,
                        },
                        on_write=self._require_permission,
                    )
                    if not isinstance(registered, dict) or not isinstance(
                        item := registered.get("attachment"), dict
                    ):
                        raise ValueError("invalid native worktree attachment receipt")
                    if (
                        registered.get("outcome") in ("created", "existing")
                        and item["attachmentType"] == "worktree"
                        and item["identityKey"] == payload["root"]
                        and item["payload"] == payload
                    ):
                        result = {
                            **result,
                            "type": "created",
                            "message": "Keep the task cwd. Use workspaceRoot explicitly and request filesystem permissions when needed.",
                        }
                else:
                    result = {
                        **result,
                        "type": "registrationFailed",
                        "message": "The checkout exists. Inspect the returned path before creating another.",
                    }
        except asyncio.CancelledError:
            if not dispatched:
                self._save(directory, {**receipt, "type": "refused", "reason": "not_dispatched"})
            raise
        except (
            AgentRuntimeError,
            AgentRuntimeDefect,
            CodexAppServerResponseError,
            ValueError,
            KeyError,
            OSError,
            subprocess.SubprocessError,
            TimeoutError,
        ):
            # The manager may already have created the checkout. In particular,
            # a transient attachment error cannot erase its confirmed location.
            if not dispatched:
                result = {**receipt, "type": "refused", "reason": "not_dispatched"}
        self._save(directory, result)
        return result

    def _require_permission(self) -> None:
        if not self.permits():
            raise ValueError("worktree permission changed")
