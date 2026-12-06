"""One interactive Antigravity CLI prompt over ACP v1 stdio.

The consumer owns admission, durable evidence, its MCP bridge and OS containment.
This transport returns native observations with no claim about a bill or durable turn.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from ._process import ManagedProcess, ProcessLimits

_MAX_FRAME_BYTES = 1024 * 1024
_RPC_SECONDS = 15
_PROCESS_LIMITS = ProcessLimits(max_stderr_bytes=64 * 1024, termination_grace_seconds=0.5)
_STOP_REASONS = frozenset({"end_turn", "max_tokens", "max_turn_requests", "refusal", "cancelled"})
_OPTION_KINDS = frozenset({"allow_once", "allow_always", "reject_once", "reject_always"})


class AcpError(Exception):
    """The qualified session failed to start, negotiate or obey ACP."""


class AcpDisconnected(AcpError):
    """The stream failed. Only app-owned evidence can reconcile an issued prompt."""


class AcpRpcError(AcpError):
    """A correlated JSON-RPC error. Keep the code and omit provider-supplied details."""

    def __init__(self, method: str, code: int) -> None:
        super().__init__(f"Antigravity ACP rejected {method} ({code})")
        self.code = code


@dataclass(frozen=True, slots=True)
class AcpLaunch:
    binary: Path
    sha256: str
    profile: Path
    launcher: tuple[str, ...] = ()
    expected_tier: str | None = None
    settings: Path | None = None


@dataclass(frozen=True, slots=True)
class AcpSelection:
    model: str
    effort: str


@dataclass(frozen=True, slots=True)
class AcpPermissionOption:
    id: str
    label: str
    kind: str


@dataclass(frozen=True, slots=True)
class AcpPermission:
    session_id: str
    request_id: str | int
    tool_call: dict[str, object]
    options: tuple[AcpPermissionOption, ...]

    @property
    def pending_mcp_tool(self) -> str | None:
        """The stock-qualified MCP name of a pending native tool occurrence."""
        match self.tool_call:
            case {
                "sessionUpdate": "tool_call",
                "status": "pending",
                "kind": "other",
                "toolCallId": str(call_id),
                "name": str(name),
            } if call_id and name.startswith("mcp_"):
                return name
        return None


type _Update = Callable[[str, dict[str, object]], Awaitable[None]]
type _Choose = Callable[[AcpPermission], Awaitable[str | None]]
type _Wire = dict[str, object]


def _object(value: object) -> _Wire:
    if not isinstance(value, dict):
        raise AcpError("Antigravity ACP returned an invalid object")
    return cast(_Wire, value)


def _string(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise AcpError("Antigravity ACP returned an invalid string")
    return value


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise AcpError("Antigravity ACP returned an invalid list")
    return cast(list[object], value)


def _antigravity_meta(value: _Wire) -> _Wire:
    return _object(_object(value.get("_meta", {})).get("antigravity", {}))


def _validate_policy(launch: AcpLaunch) -> None:
    settings = launch.settings or launch.profile / ".gemini/antigravity-cli/settings.json"
    if not launch.profile.is_absolute() or not settings.is_absolute():
        raise AcpError("Antigravity profile and settings must be absolute paths")
    try:
        raw = settings.read_text()
        policy = _object(json.loads(raw))
    except (OSError, ValueError) as error:
        raise AcpError("Antigravity personal profile settings are unavailable") from error
    if (
        policy.get("useG1Credits") is not False
        or policy.get("enableTerminalSandbox") is not True
        or policy.get("toolPermission") not in ("request-review", "strict")
        or policy.get("modelProvider", "") != ""
        or policy.get("gcp") is not None
        or policy.get("sandboxProxy") is not None
        or policy.get("permissions") is not None
        or policy.get("agentMode") != ""
        or policy.get("allowNonWorkspaceAccess", False) is not False
        or policy.get("customModelsConfig") is not None
    ):
        raise AcpError("Antigravity personal profile settings are unqualified")


@asynccontextmanager
async def _launch(launch: AcpLaunch, cwd: Path) -> AsyncIterator[ManagedProcess]:
    if not launch.binary.is_absolute() or (
        launch.launcher and not Path(launch.launcher[0]).is_absolute()
    ):
        raise AcpError("Antigravity launch paths must be absolute")
    try:
        with launch.binary.open("rb") as binary:
            actual_digest = hashlib.file_digest(binary, "sha256").hexdigest()
        if actual_digest != launch.sha256:
            raise AcpError("Antigravity CLI does not match its pinned digest")
        process = await ManagedProcess.spawn(
            (*launch.launcher, str(launch.binary), "acp", "--stdio", "--sandbox"),
            cwd=cwd,
            environment={"HOME": str(launch.profile), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
            limits=_PROCESS_LIMITS,
            stdout_line_limit=_MAX_FRAME_BYTES,
        )
    except OSError as error:
        raise AcpError("Antigravity CLI is unavailable") from error
    try:
        yield process
    finally:
        await process.close()


class AcpSession:
    """One configured stock process. Deliver updates in wire order before the terminal."""

    def __init__(self, process: ManagedProcess) -> None:
        self._process = process
        self._session_id = ""
        self._capabilities: _Wire = {}
        self._selection: AcpSelection | None = None
        self._next_id = 0
        self._send_lock = asyncio.Lock()
        self._permissions: dict[str | int, asyncio.Task[None]] = {}
        self._permission_tasks: set[asyncio.Task[None]] = set()
        self._permission_error: Exception | None = None
        self._child_sessions: set[str] = set()
        self._used = False
        self._prompting = False
        self._cancelled = False
        self._cancel_complete = asyncio.Event()

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def capabilities(self) -> _Wire:
        return self._capabilities.copy()

    async def _write(self, *frames: _Wire, on_written: Callable[[], None] | None = None) -> None:
        try:
            packet = b"".join(
                json.dumps({"jsonrpc": "2.0", **fields}, allow_nan=False).encode() + b"\n"
                for fields in frames
            )
            await self._process.send(packet, on_written=on_written)
        except (OSError, RuntimeError) as error:
            raise AcpDisconnected("Antigravity ACP write failed") from error

    async def _send(self, **fields: object) -> None:
        async with self._send_lock:
            await self._write(fields)

    async def _receive(self) -> _Wire:
        try:
            line = await self._process.stdout.readline()
        except OSError as error:
            raise AcpDisconnected("Antigravity ACP read failed") from error
        except ValueError as error:
            raise AcpError("Antigravity ACP frame exceeds its limit") from error
        if not line or not line.endswith(b"\n"):
            if self._permission_error is not None:
                raise self._permission_error
            raise AcpDisconnected("Antigravity ACP stream closed")
        try:
            frame = _object(json.loads(line))
        except ValueError as error:
            raise AcpError("Antigravity ACP emitted malformed JSON") from error
        if frame.get("jsonrpc") != "2.0":
            raise AcpError("Antigravity ACP emitted an invalid JSON-RPC version")
        return frame

    async def _request(
        self,
        method: str,
        params: _Wire,
        on_update: _Update | None = None,
        on_permission: _Choose | None = None,
        on_written: Callable[[], None] | None = None,
    ) -> _Wire:
        self._next_id += 1
        request_id = self._next_id
        async with self._send_lock:
            await self._write(
                {"id": request_id, "method": method, "params": params}, on_written=on_written
            )
        while True:
            frame = await self._receive()
            if "method" in frame:
                await self._incoming(frame, on_update, on_permission)
                continue
            if type(frame.get("id")) is not int or frame["id"] != request_id:
                raise AcpError("Antigravity ACP returned an uncorrelated response")
            if ("result" in frame) == ("error" in frame):
                raise AcpError("Antigravity ACP returned an invalid response")
            if "error" in frame:
                code = _object(frame["error"]).get("code")
                if not isinstance(code, int) or isinstance(code, bool):
                    raise AcpError("Antigravity ACP returned an invalid error code")
                raise AcpRpcError(method, code)
            return _object(frame["result"])

    async def _incoming(
        self, frame: _Wire, on_update: _Update | None, on_permission: _Choose | None
    ) -> None:
        method = _string(frame["method"])
        if method == "session/update" and "id" not in frame:
            if on_update is not None:
                params = _object(frame.get("params"))
                source = _string(params.get("sessionId"))
                update = _object(params.get("update"))
                if (
                    update.get("sessionUpdate") == "config_option_update"
                    and source == self._session_id
                    and self._selection is not None
                ):
                    _verify_selection(update, self._selection)
                if update.get("sessionUpdate") == "subagent_update" and (
                    source == self._session_id or source in self._child_sessions
                ):
                    self._child_sessions.add(_string(update.get("sessionId")))
                await on_update(source, update)
            return
        if "id" not in frame:
            return
        request_id = frame["id"]
        if not isinstance(request_id, str | int) or isinstance(request_id, bool):
            raise AcpError("Antigravity ACP returned an invalid incoming request id")
        if method != "session/request_permission":
            await self._send(
                id=request_id, error={"code": -32601, "message": "Method not supported"}
            )
            return
        if request_id in self._permissions:
            raise AcpError("Antigravity ACP repeated an outstanding permission id")
        params = _object(frame.get("params"))
        source = _string(params.get("sessionId"))
        if (
            on_permission is None
            or self._cancelled
            or (source != self._session_id and source not in self._child_sessions)
        ):
            await self._send(**self._permission_reply(request_id, None))
            return
        options = tuple(
            AcpPermissionOption(
                _string(option.get("optionId")),
                _string(option.get("name")),
                _string(option.get("kind")),
            )
            for value in _list(params.get("options"))
            for option in (_object(value),)
        )
        if (
            not options
            or len({option.id for option in options}) != len(options)
            or any(option.kind not in _OPTION_KINDS for option in options)
        ):
            raise AcpError("Antigravity ACP returned invalid permission options")
        permission = AcpPermission(source, request_id, _object(params.get("toolCall")), options)
        task = asyncio.create_task(self._choose_permission(permission, on_permission))
        self._permissions[request_id] = task
        self._permission_tasks.add(task)
        task.add_done_callback(self._permission_tasks.discard)

    async def _choose_permission(self, request: AcpPermission, choose: _Choose) -> None:
        try:
            option = await choose(request)
            if option is not None and all(offered.id != option for offered in request.options):
                raise AcpError("permission decision was not offered by Antigravity")
            async with self._send_lock:
                if not self._cancelled:
                    await self._write(
                        self._permission_reply(request.request_id, option),
                        on_written=lambda: self._permission_written(request.request_id),
                    )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._permission_error = error
            await self._process.close()

    def _permission_written(self, request_id: str | int) -> None:
        self._permissions.pop(request_id)

    @staticmethod
    def _permission_reply(request_id: str | int, option: str | None) -> _Wire:
        outcome = (
            {"outcome": "cancelled"}
            if option is None
            else {"outcome": "selected", "optionId": option}
        )
        return {"id": request_id, "result": {"outcome": outcome}}

    async def prompt(
        self,
        content: Sequence[_Wire],
        *,
        on_update: _Update,
        on_permission: _Choose,
        on_prompt_written: Callable[[], None] | None = None,
    ) -> str:
        if self._used or not self._session_id:
            raise AcpError("Antigravity ACP process must be configured and used for one prompt")
        self._used = self._prompting = True
        try:
            result = await self._request(
                "session/prompt",
                {"sessionId": self.session_id, "prompt": list(content)},
                on_update,
                on_permission,
                on_prompt_written,
            )
            if self._cancelled:
                await self._cancel_complete.wait()
            reason = _string(result.get("stopReason"))
            if self._permission_error is not None:
                raise self._permission_error
            if reason not in _STOP_REASONS or self._permissions:
                raise AcpError("Antigravity ACP returned an invalid turn terminal")
            return reason
        finally:
            self._prompting = False
            tasks = tuple(self._permission_tasks)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._permissions.clear()

    async def cancel(self) -> None:
        if not self._prompting or self._cancelled:
            return
        self._cancelled = True
        pending = self._permissions.copy()
        self._permissions.clear()
        for task in pending.values():
            task.cancel()
        try:
            async with self._send_lock:
                await self._write(
                    {"method": "session/cancel", "params": {"sessionId": self.session_id}},
                    *(self._permission_reply(request_id, None) for request_id in pending),
                )
        finally:
            self._cancel_complete.set()
            await asyncio.gather(*pending.values(), return_exceptions=True)


async def _initialize(peer: AcpSession, name: str, version: str) -> _Wire:
    async with asyncio.timeout(_RPC_SECONDS):
        result = await peer._request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": {"name": name, "version": version},
            },
        )
    if type(result.get("protocolVersion")) is not int or result["protocolVersion"] != 1:
        raise AcpError("Antigravity CLI did not negotiate ACP v1")
    peer._capabilities = _object(result.get("agentCapabilities"))
    return result


async def probe(binary: Path, *, sha256: str) -> _Wire:
    """Run only initialize in a fresh home and workspace, with no ambient credentials."""
    with TemporaryDirectory(prefix="antigravity-acp-probe-") as scratch:
        directory = Path(scratch)
        async with _launch(AcpLaunch(binary, sha256, directory), directory) as process:
            return await _initialize(AcpSession(process), "provider-runtime-qualification", "0.1.0")


def _option(state: _Wire, category: str) -> _Wire:
    for raw in _list(state.get("configOptions", [])):
        option = _object(raw)
        if option.get("category") == category and option.get("type") == "select":
            return option
    raise AcpError(f"Antigravity does not expose a qualified {category} option")


def _verify_selection(state: _Wire, selection: AcpSelection) -> None:
    if (
        _option(state, "model").get("currentValue") != selection.model
        or _option(state, "thought_level").get("currentValue") != selection.effort
    ):
        raise AcpError("Antigravity did not preserve the qualified model and effort")


def _choices(raw: object) -> set[str]:
    values: set[str] = set()
    for item in _list(raw):
        option = _object(item)
        if "value" in option:
            values.add(_string(option["value"]))
        else:
            values.update(_choices(option.get("options")))
    return values


@asynccontextmanager
async def open_or_resume(
    launch: AcpLaunch,
    *,
    session_id: str | None,
    cwd: Path,
    selection: AcpSelection,
    mcp_servers: Sequence[_Wire],
    instructions: str,
    client_name: str,
    client_version: str,
) -> AsyncIterator[AcpSession]:
    """Open a qualified session in a fresh process. Keep its native history on resume.

    The operator owns the launch boundary, cached personal login and controlled workspace.
    A launcher preserves stdio and reaps contained descendants when the stream closes.
    An explicit settings path must expose the same read-only policy the CLI consumes.
    """
    _validate_policy(launch)
    if not client_name or not client_version:
        raise AcpError("Antigravity ACP client identity is required")
    async with _launch(launch, cwd) as process:
        peer = AcpSession(process)
        async with asyncio.timeout(_RPC_SECONDS):
            initialized = await _initialize(peer, client_name, client_version)
            methods = [
                _object(method).get("id") for method in _list(initialized.get("authMethods"))
            ]
            if "oauth-personal" not in methods:
                raise AcpError("Antigravity CLI did not advertise personal sign-in")
            append = _object(_antigravity_meta(peer.capabilities).get("systemPrompt", {}))
            if append.get("append") is not True:
                raise AcpError("Antigravity CLI did not advertise additive instructions")
            if session_id is not None:
                capabilities = _object(peer.capabilities.get("sessionCapabilities", {}))
                if not isinstance(capabilities.get("resume"), dict):
                    raise AcpError("Antigravity CLI did not advertise native session resume")
            params: _Wire = {
                "cwd": str(cwd),
                "mcpServers": list(mcp_servers),
                "_meta": {"antigravity": {"systemPrompt": {"append": instructions}}},
            }
            if session_id is None:
                state = await peer._request("session/new", params)
                peer._session_id = _string(state.get("sessionId"))
            else:
                state = await peer._request("session/resume", {"sessionId": session_id, **params})
                if state.get("sessionId", session_id) != session_id:
                    raise AcpError("Antigravity CLI resumed the wrong native session")
                peer._session_id = session_id
            if launch.expected_tier is not None:
                tier = _object(_antigravity_meta(state).get("tier"))
                if _string(tier.get("id")) != launch.expected_tier:
                    raise AcpError("Antigravity CLI did not report the enrolled tier")
            for category, expected in (
                ("model", selection.model),
                ("thought_level", selection.effort),
            ):
                option = _option(state, category)
                if expected not in _choices(option.get("options")):
                    raise AcpError(f"Antigravity did not advertise the requested {category}")
                state = await peer._request(
                    "session/set_config_option",
                    {
                        "sessionId": peer.session_id,
                        "configId": _string(option.get("id")),
                        "value": expected,
                    },
                )
                if _option(state, category).get("currentValue") != expected:
                    raise AcpError(f"Antigravity did not confirm the requested {category}")
            _verify_selection(state, selection)
        peer._selection = selection
        yield peer


__all__ = [
    "AcpDisconnected",
    "AcpError",
    "AcpLaunch",
    "AcpPermission",
    "AcpPermissionOption",
    "AcpRpcError",
    "AcpSelection",
    "AcpSession",
    "open_or_resume",
    "probe",
]
