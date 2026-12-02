"""Correlated Codex JSON-RPC on one app-server connection."""

from __future__ import annotations

import asyncio
import json
import logging
import signal
import tempfile
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

if TYPE_CHECKING:
    from websockets.asyncio.client import ClientConnection

from provider_runtime.errors import sanitize_provider_text

from ._limits import (
    _MAX_EVENT_COUNT,
    _MAX_MESSAGE_BYTES,
    _MAX_MESSAGE_ITEMS,
    _MAX_TURN_OUTPUT_BYTES,
    _OPERATION_TIMEOUT_SECONDS,
    OutputLimitExceeded,
    bounded_payload_size,
)
from .codex_endpoint import CodexEndpoint, CodexUnixEndpoint, CodexWebSocketEndpoint
from .errors import AgentRuntimeError, InvalidAgentRequest, ProtocolDefect, SdkUnavailable

STOCK_FRAME_BYTES = 16 * 1024 * 1024


def stock_notification_limit(method: object, params: object) -> int:
    """Widen only stock patch frames, their echoes, and typed deliveries."""
    if not isinstance(params, Mapping):
        return _MAX_MESSAGE_BYTES
    item = params.get("item")
    if isinstance(item, Mapping) and (
        method in ("item/started", "item/completed")
        and item.get("type") in ("fileChange", "commandExecution")
        or method == "item/completed"
        and item.get("type") == "collabAgentToolCall"
        and item.get("tool") == "wait"
        or method == "rawResponseItem/completed"
        and (
            item.get("type") == "agent_message"
            or item.get("type") in ("custom_tool_call", "function_call")
            and item.get("name") == "apply_patch"
        )
    ):
        return STOCK_FRAME_BYTES
    return _MAX_MESSAGE_BYTES


type CodexRequestId = str | int
type CodexServerRequestKind = Literal["permission", "tool"]

CODEX_THREAD_SOURCES = (
    "cli",
    "vscode",
    "exec",
    "appServer",
    "subAgent",
    "subAgentReview",
    "subAgentCompact",
    "subAgentThreadSpawn",
    "subAgentOther",
    "unknown",
)
_SERVER_REQUEST_DENIALS: dict[str, tuple[CodexServerRequestKind, dict[str, object]]] = {
    "item/commandExecution/requestApproval": ("permission", {"decision": "decline"}),
    "item/fileChange/requestApproval": ("permission", {"decision": "decline"}),
    "item/permissions/requestApproval": (
        "permission",
        {"permissions": {}, "scope": "turn"},
    ),
    "execCommandApproval": ("permission", {"decision": "denied"}),
    "applyPatchApproval": ("permission", {"decision": "denied"}),
    "item/tool/call": ("tool", {"contentItems": [], "success": False}),
    "item/tool/requestUserInput": ("permission", {"answers": {}}),
    "mcpServer/elicitation/request": (
        "permission",
        {"action": "decline", "content": None},
    ),
}
# These documented callbacks cannot be satisfied without transferring credential,
# attestation, or host-clock authority into the provider process.  They have no denial
# result variant, so the only honest response is a JSON-RPC error followed by fail-stop.
_FORBIDDEN_SERVER_REQUESTS: dict[str, str] = {
    "account/chatgptAuthTokens/refresh": "credential callbacks are unsupported",
    "attestation/generate": "attestation callbacks are unsupported",
}
# ``currentTime/read`` is experimental in the certified schema and is disabled by the
# initialize capability.  If it nevertheless appears, retain its first-class tool shape
# before the connection fails; fabricating a timestamp would grant unrequested authority.
_FORBIDDEN_AUTHORITY_REQUESTS: dict[str, tuple[CodexServerRequestKind, str]] = {
    "currentTime/read": ("tool", "host time callbacks are unsupported"),
}


@dataclass(frozen=True, slots=True)
class NativeRequestFit:
    actual_chars: int
    wire_bytes: int
    max_chars: ClassVar[int] = 1_048_576
    max_bytes: ClassVar[int] = _MAX_MESSAGE_BYTES

    @property
    def overflow(self) -> tuple[int, int, str] | None:
        if self.actual_chars > self.max_chars:
            return self.actual_chars, self.max_chars, "characters"
        if self.wire_bytes > self.max_bytes:
            return self.wire_bytes, self.max_bytes, "wire bytes"
        return None

    @property
    def fits(self) -> bool:
        return self.overflow is None

    def require_fit(self) -> None:
        if self.overflow is not None:
            actual, limit, unit = self.overflow
            raise InvalidAgentRequest(f"native request uses {actual}/{limit} {unit}")


def codex_wire_request_fit(submitted: Mapping[str, object]) -> NativeRequestFit:
    """Measure canonical planning bytes with the largest legal RPC id."""
    encoded = CodexAppServerClient._encode({"id": _MAX_REQUEST_ID, **submitted})
    return _request_fit(submitted, len(encoded))


def _request_fit(submitted: Mapping[str, object], wire_bytes: int) -> NativeRequestFit:
    params = CodexAppServerClient._mapping(submitted["params"], "turn params")
    items = cast(list[dict[str, Any]], params.get("input", []))
    chars = sum(len(item["text"]) for item in items if item["type"] == "text")
    output = params.get("toolOutput")
    if isinstance(output, Mapping):
        body = output.get("output")
        if isinstance(body, str):
            chars += len(body)
        elif isinstance(body, list):
            chars += sum(len(item["text"]) for item in body if item["type"] == "input_text")
    return NativeRequestFit(chars, wire_bytes)


@dataclass(frozen=True, slots=True)
class CodexStdioEndpoint:
    executable: Path
    environment: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class ManagedCodexEndpoint(CodexUnixEndpoint):
    process: asyncio.subprocess.Process
    draining: asyncio.Event = field(default_factory=asyncio.Event, compare=False)

    async def drain(self) -> bool:
        if not self.draining.is_set():
            if self.process.returncode is not None:
                return False
            self.draining.set()
            try:
                self.process.send_signal(signal.SIGHUP)
            except ProcessLookupError:
                return False
        return await asyncio.shield(self.process.wait()) == 0


@asynccontextmanager
async def managed_codex_endpoint(
    executable: Path, environment: Mapping[str, str], *, owner_fd: int | None = None
) -> AsyncGenerator[ManagedCodexEndpoint, None]:
    # macOS limits Unix socket paths to 104 bytes. The directory is private.
    with tempfile.TemporaryDirectory(prefix="skid-codex-", dir="/tmp") as directory:
        path = Path(directory) / "rpc"
        process = await asyncio.create_subprocess_exec(
            executable,
            "app-server",
            "--listen",
            f"unix://{path}",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            env=environment,
            pass_fds=(owner_fd,) if owner_fd is not None else (),
        )
        endpoint = ManagedCodexEndpoint(path, process)
        try:
            async with asyncio.timeout(_OPERATION_TIMEOUT_SECONDS):
                while not path.is_socket():
                    if process.returncode is not None:
                        raise CodexConnectionUnavailable()
                    await asyncio.sleep(0.025)
            yield endpoint
        finally:
            await endpoint.drain()


class _StdioConnection:
    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process = process
        assert process.stdin is not None and process.stdout is not None
        self.stdin = process.stdin
        self.stdout = process.stdout

    async def send(self, frame: str) -> None:
        self.stdin.write(frame.encode("utf-8") + b"\n")
        await self.stdin.drain()

    async def __aiter__(self) -> AsyncGenerator[str, None]:
        while line := await self.stdout.readline():
            yield line.removesuffix(b"\n").decode("utf-8")

    async def close(self) -> None:
        self.stdin.close()
        try:
            async with asyncio.timeout(2):
                await self.process.wait()
        except TimeoutError:
            try:
                self.process.kill()
            except ProcessLookupError:
                pass
            await self.process.wait()


@dataclass(frozen=True, slots=True)
class CodexAppServerConfig:
    endpoint: CodexEndpoint | CodexStdioEndpoint
    request_policy: Literal["deny_owned", "ask_owned", "observe_only"] = "deny_owned"
    client_name: str = "provider_runtime"
    client_title: str = "provider-runtime"
    client_version: str = "0.1.0"
    experimental_api: bool = False
    callbacks: bool = False
    stock_observations: bool = False
    managed_session: bool = False

    @property
    def frame_bytes(self) -> int:
        return STOCK_FRAME_BYTES if self.stock_observations else _MAX_MESSAGE_BYTES

    def __post_init__(self) -> None:
        if not isinstance(
            self.endpoint, CodexUnixEndpoint | CodexWebSocketEndpoint | CodexStdioEndpoint
        ):
            raise ValueError("Codex app-server requires an explicit endpoint")
        if self.request_policy not in ("deny_owned", "ask_owned", "observe_only"):
            raise ValueError("Codex app-server request policy is invalid")
        if self.managed_session and not (
            isinstance(self.endpoint, ManagedCodexEndpoint)
            and self.stock_observations
            and self.request_policy == "ask_owned"
        ):
            raise ValueError("managed sessions require a private interactive app-server")
        if type(self.experimental_api) is not bool:
            raise ValueError("Codex experimental API selection must be boolean")
        if type(self.stock_observations) is not bool or (
            self.stock_observations and self.request_policy == "observe_only"
        ):
            raise ValueError("stock observations require an owned connection")
        if type(self.callbacks) is not bool or (
            self.callbacks and self.request_policy == "observe_only"
        ):
            raise ValueError("owned callbacks require an owned connection")
        if self.callbacks and not self.experimental_api:
            raise ValueError("owned callbacks require the experimental protocol")
        if any(
            type(value) is not str or not value or "\0" in value or "\n" in value
            for value in (
                self.client_name,
                self.client_title,
                self.client_version,
            )
        ):
            raise ValueError("Codex app-server configuration contains an invalid string")


@dataclass(frozen=True, slots=True)
class CodexNotification:
    method: str
    params: dict[str, object]


@dataclass(frozen=True, slots=True)
class CodexServerRequest:
    request_id: CodexRequestId
    method: str
    params: dict[str, object]
    kind: CodexServerRequestKind


@dataclass(frozen=True, slots=True)
class _TransportFailure:
    error: ProtocolDefect | CodexConnectionUnavailable


type CodexServerMessage = CodexNotification | CodexServerRequest


class CodexAppServerResponseError(Exception):
    """One valid, correlated JSON-RPC error response with sanitized detail."""

    def __init__(
        self,
        method: str,
        code: int,
        detail: str,
        data: object = None,
        *,
        request_id: int | None = None,
    ) -> None:
        super().__init__(f"Codex app-server {method} request failed ({code}): {detail}")
        self.request_id = request_id
        self.method = method
        self.code = code
        self.detail = detail
        self.data = data

    def is_unmaterialized_history(self, thread: object) -> bool:
        return (
            self.method == "thread/turns/list"
            and self.code == -32600
            and self.detail
            == f"thread {thread} is not materialized yet; "
            "thread/turns/list is unavailable before first user message"
        )


class CodexConnectionUnavailable(AgentRuntimeError):
    def __init__(self) -> None:
        super().__init__("Codex connection is unavailable", code="codex_unavailable")


class CodexRawQueueLimit(ProtocolDefect):
    """The transport rejected a frame from the pending raw prefix."""


class CodexOutputLimit(ProtocolDefect):
    """Native output exceeded a measured ingress boundary."""


def _buffer_observation(
    stage: str,
    outcome: str,
    unit: str,
    held: int | None,
    incoming: int | None,
    limit: int,
    *,
    attempt_id: str | None = None,
    wait_ms: float = 0.0,
    decoder_waiting: bool | None = None,
) -> str:
    attempt = (
        ascii(sanitize_provider_text(attempt_id, limit=96)) if attempt_id is not None else "unknown"
    )
    report = (
        f"Codex buffer attempt={attempt} stage={stage} outcome={outcome} unit={unit} "
        f"held={held if held is not None else 'unknown'} "
        f"incoming={incoming if incoming is not None else 'unknown'} "
        f"limit={limit} wait_ms={wait_ms:.3f}"
    )
    if decoder_waiting is not None:
        report += f" decoder_waiting={decoder_waiting}"
    logging.getLogger(__name__).log(
        logging.INFO if outcome == "drained" else logging.WARNING, report
    )
    return report


_MAX_REQUEST_ID = 2**63 - 1


class CodexAppServerClient:
    """One direct connection; disconnecting never terminates its external server."""

    def __init__(self, config: CodexAppServerConfig) -> None:
        self.config = config
        self.metadata: dict[str, object] = {}
        self.buffer_attempt_id: str | None = None
        self.buffer_decoder_waiting = False
        self.on_raw_queue_loss: Callable[[CodexRawQueueLimit], None] | None = None
        self._connection: ClientConnection | _StdioConnection | None = None
        self._thread_id: str | None = None
        self.children: dict[str, str] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._pending: dict[
            int,
            tuple[
                str, asyncio.Future[object], Callable[[CodexAppServerResponseError], None] | None
            ],
        ] = {}
        self._messages: asyncio.Queue[tuple[CodexServerMessage | _TransportFailure, int]] = (
            asyncio.Queue()
        )
        self._queued_bytes = 0
        self._next_request_id = 1
        self._server_request_ids: set[tuple[type[object], object]] = set()
        self._owned_requests: dict[tuple[type[object], object], CodexServerRequest] = {}
        self._failure: ProtocolDefect | CodexConnectionUnavailable | None = None
        self._closing = False
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    @property
    def pending_callbacks(self) -> tuple[CodexServerRequest, ...]:
        return tuple(self._owned_requests.values())

    async def __aenter__(self) -> CodexAppServerClient:
        try:
            from websockets.asyncio.client import connect, unix_connect
            from websockets.exceptions import InvalidHandshake, InvalidStatus
        except ModuleNotFoundError:
            raise SdkUnavailable("shared Codex requires the websockets dependency") from None

        class DirectConnect(connect):
            # A configured listener is an identity boundary, not a redirect origin.
            def process_redirect(self, exc: Exception) -> Exception:
                return exc

        if self._connection is not None or self._closed:
            raise ProtocolDefect("Codex app-server client was started more than once")
        try:
            endpoint = self.config.endpoint
            options: dict[str, Any] = {
                "open_timeout": _OPERATION_TIMEOUT_SECONDS,
                "close_timeout": 2,
                "max_size": self.config.frame_bytes,
                "max_queue": 4 if self.config.stock_observations else 16,
                "compression": None,
                "proxy": None,
            }
            if isinstance(endpoint, CodexStdioEndpoint):
                self._connection = _StdioConnection(
                    await asyncio.create_subprocess_exec(
                        endpoint.executable,
                        "app-server",
                        "--listen",
                        "stdio://",
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.DEVNULL,
                        limit=self.config.frame_bytes + 1,
                        env=endpoint.environment,
                    )
                )
            elif isinstance(endpoint, CodexUnixEndpoint):
                self._connection = await unix_connect(
                    str(endpoint.path.resolve(strict=True)), uri="ws://localhost", **options
                )
            else:
                self._connection = await DirectConnect(
                    endpoint.url,
                    additional_headers={
                        "Authorization": f"Bearer {endpoint.bearer_token.get_secret_value()}"
                    },
                    **options,
                )
        except (OSError, TimeoutError, InvalidStatus):
            raise CodexConnectionUnavailable() from None
        except InvalidHandshake:
            raise ProtocolDefect("Codex endpoint did not provide the WebSocket protocol") from None
        if self._closed:
            await self._connection.close()
            raise CodexConnectionUnavailable()
        self._reader_task = asyncio.create_task(self._reader_loop())
        capabilities: dict[str, object] = {"experimentalApi": self.config.experimental_api}
        if self.config.stock_observations and not self.config.managed_session:
            capabilities["optOutNotificationMethods"] = [
                "turn/diff/updated",
                "item/fileChange/patchUpdated",
            ]
        try:
            initialized = await self.request(
                "initialize",
                {
                    "capabilities": capabilities,
                    "clientInfo": {
                        "name": self.config.client_name,
                        "title": self.config.client_title,
                        "version": self.config.client_version,
                    },
                },
            )
            self.metadata = self._mapping(initialized, "initialize response")
            if not isinstance(self.metadata.get("userAgent"), str):
                raise ProtocolDefect("Codex initialize userAgent was not a string")
            await self.notify("initialized", None)
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        await self.close()

    async def request(
        self,
        method: str,
        params: Mapping[str, object] | None,
        *,
        on_write: Callable[[], None] | None = None,
        timeout_seconds: float = _OPERATION_TIMEOUT_SECONDS,
        on_error: Callable[[CodexAppServerResponseError], None] | None = None,
        on_result_id: Callable[[int], None] | None = None,
    ) -> object:
        self._require_method(method)
        self._require_live()
        if len(self._pending) >= 128:
            raise ProtocolDefect("Codex app-server pending request count exceeded its bound")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[object] = loop.create_future()
        request_id = self._next_request_id
        if request_id > _MAX_REQUEST_ID:
            raise ProtocolDefect("Codex app-server request id exceeded its native bound")
        self._next_request_id += 1
        self._pending[request_id] = (method, future, on_error)
        try:
            async with asyncio.timeout(timeout_seconds):
                await self._write(
                    {
                        "id": request_id,
                        "method": method,
                        **({} if params is None else {"params": params}),
                    },
                    on_write=on_write,
                )
        except TimeoutError:
            self._pending.pop(request_id, None)
            future.cancel()
            raise CodexConnectionUnavailable() from None
        except BaseException:
            self._pending.pop(request_id, None)
            if not future.done():
                future.cancel()
            raise
        try:
            async with asyncio.timeout(timeout_seconds):
                result = await asyncio.shield(future)
                if on_result_id:
                    on_result_id(request_id)
                return result
        except TimeoutError:
            future.add_done_callback(self._consume_future)
            raise CodexConnectionUnavailable() from None
        except asyncio.CancelledError:
            future.add_done_callback(self._consume_future)
            raise

    async def notify(self, method: str, params: Mapping[str, object] | None) -> None:
        self._require_method(method)
        self._require_live()
        await self._write({"method": method, **({} if params is None else {"params": params})})

    async def next_message(self) -> CodexServerMessage:
        if self._failure is not None and self._messages.empty():
            raise self._failure
        message, size = await self._messages.get()
        self._queued_bytes -= size
        if isinstance(message, _TransportFailure):
            raise message.error
        return message

    def take_pending_messages(self) -> tuple[CodexServerMessage, ...]:
        values: list[CodexServerMessage] = []
        while not self._messages.empty():
            message, size = self._messages.get_nowait()
            self._queued_bytes -= size
            if isinstance(message, _TransportFailure):
                raise message.error
            values.append(message)
        if self._failure is not None:
            raise self._failure
        return tuple(values)

    async def close(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_connection())
        try:
            await asyncio.shield(self._close_task)
        except asyncio.CancelledError:
            await asyncio.shield(self._close_task)
            raise

    async def drain_managed(self) -> bool:
        endpoint = self.config.endpoint
        if not isinstance(endpoint, ManagedCodexEndpoint):
            return False
        # On socket transports a single SIGHUP closes native turn admission and
        # waits for permits and running turns. Preserve the connection for approvals.
        return await endpoint.drain()

    @property
    def draining(self) -> bool:
        endpoint = self.config.endpoint
        return isinstance(endpoint, ManagedCodexEndpoint) and endpoint.draining.is_set()

    async def _close_connection(self) -> None:
        self._closed = True
        self._closing = True
        # Finish accepting already-received frames before publishing the end
        # marker. A refusal reply can precede contradictory terminal evidence.
        try:
            if self._connection is not None:
                await self._connection.close()
            if self._reader_task is not None:
                await asyncio.gather(self._reader_task, return_exceptions=True)
        finally:
            self._fail(CodexConnectionUnavailable())

    async def account(self) -> object:
        return await self.request("account/read", {"refreshToken": False})

    async def thread_list(self, **kwargs: object) -> object:
        kwargs["sourceKinds"] = list(CODEX_THREAD_SOURCES)
        return await self.request("thread/list", self._camel_params(kwargs))

    async def thread_start(self, **kwargs: object) -> CodexThread:
        response = self._mapping(
            await self.request("thread/start", self._thread_params(kwargs)),
            "thread/start response",
        )
        thread = self._mapping(response.get("thread"), "thread/start thread")
        if kwargs.get("ephemeral") is True and thread.get("ephemeral") is not True:
            raise ProtocolDefect("Codex did not accept required nonpersistent session semantics")
        if (
            kwargs.get("thread_source") is not None
            and thread.get("threadSource") != kwargs["thread_source"]
        ):
            raise ProtocolDefect("Codex did not accept required internal session marking")
        return self._select_thread(self._response_thread_id(response, "thread/start"), response)

    async def thread_resume(self, thread_id: str, **kwargs: object) -> CodexThread:
        self._thread_id = thread_id
        response = self._mapping(
            await self.request(
                "thread/resume", {"threadId": thread_id, **self._thread_params(kwargs)}
            ),
            "thread/resume response",
        )
        return self._select_thread(self._response_thread_id(response, "thread/resume"), response)

    async def thread_fork(self, thread_id: str, **kwargs: object) -> CodexThread:
        response = self._mapping(
            await self.request(
                "thread/fork", {"threadId": thread_id, **self._thread_params(kwargs)}
            ),
            "thread/fork response",
        )
        return self._select_thread(self._response_thread_id(response, "thread/fork"), response)

    def _select_thread(self, thread_id: str, settings: Mapping[str, object]) -> CodexThread:
        self._thread_id = thread_id
        if self._failure is not None:
            raise self._failure
        provisional: dict[CodexRequestId, str] = {}
        for _ in range(self._messages.qsize()):
            message, size = self._messages.get_nowait()
            if isinstance(message, _TransportFailure):
                raise message.error
            if isinstance(message, CodexNotification):
                self._observe_child(message.method, message.params)
            keep = self._belongs_to_thread(message.params)
            scope = message.params.get("threadId")
            if not keep and self.config.managed_session and isinstance(scope, str):
                # The native resume reply can follow a child decision. Preserve
                # only the same provisional request and cancellation as the live route.
                if isinstance(message, CodexServerRequest) and message.kind == "permission":
                    provisional[message.request_id] = scope
                    keep = True
                elif (
                    isinstance(message, CodexNotification)
                    and message.method == "serverRequest/resolved"
                ):
                    resolved = message.params.get("requestId")
                    keep = isinstance(resolved, (str, int)) and provisional.get(resolved) == scope
            if keep:
                self._messages.put_nowait((message, size))
            else:
                self._queued_bytes -= size
        return CodexThread(self, thread_id, settings)

    def _belongs_to_thread(self, params: Mapping[str, object]) -> bool:
        thread_id = params.get("threadId")
        thread = params.get("thread")
        if thread_id is None and isinstance(thread, Mapping):
            thread_id = thread.get("id")
        return (
            self._thread_id is None
            or thread_id in (None, self._thread_id)
            or isinstance(thread_id, str)
            and thread_id in self.children
        )

    @staticmethod
    def child_parent(thread: Mapping[str, object]) -> str | None:
        source = thread.get("source")
        agent = source.get("subAgent") if isinstance(source, dict) else None
        spawn = agent.get("thread_spawn") if isinstance(agent, dict) else None
        parent = spawn.get("parent_thread_id") if isinstance(spawn, dict) else None
        if isinstance(parent, str) and thread.get("parentThreadId") in (None, parent):
            return parent
        return None

    def _observe_child(self, method: str, params: Mapping[str, object]) -> None:
        if not self.config.managed_session or self._thread_id is None:
            return
        if method == "thread/started":
            thread = params.get("thread")
            if not isinstance(thread, dict):
                return
            parent = self.child_parent(thread)
            child = thread.get("id")
            if isinstance(child, str) and isinstance(parent, str):
                if parent == self._thread_id or parent in self.children:
                    self.children[child] = parent

    async def _reader_loop(self) -> None:
        from websockets.exceptions import ConnectionClosed, PayloadTooBig

        connection = self._connection
        if connection is None:
            return
        try:
            async for frame in connection:
                if not isinstance(frame, str):
                    raise ProtocolDefect("Codex app-server emitted a non-text WebSocket frame")
                await self._route_line(frame.encode("utf-8"))
            if not self._closing:
                self._fail(CodexConnectionUnavailable())
        except asyncio.CancelledError:
            if not self._closing:
                self._fail(ProtocolDefect("Codex app-server reader was cancelled"))
            raise
        except ProtocolDefect as error:
            self._fail(error)
            await connection.close()
        except ConnectionClosed as error:
            if not self._closing:
                if (
                    not isinstance(connection, _StdioConnection)
                    and error.sent is not None
                    and error.sent.code == 1009
                    and error.rcvd_then_sent is not True
                ):
                    size = connection.protocol.parser_exc
                    self._fail(
                        CodexOutputLimit(
                            _buffer_observation(
                                "wire_frame",
                                "limit",
                                "bytes",
                                (size.current_size or 0)
                                if isinstance(size, PayloadTooBig)
                                else None,
                                size.size if isinstance(size, PayloadTooBig) else None,
                                self.config.frame_bytes,
                                attempt_id=self.buffer_attempt_id,
                            )
                        )
                    )
                else:
                    self._fail(CodexConnectionUnavailable())
        except (OSError, UnicodeError, ValueError, RecursionError):
            self._fail(ProtocolDefect("Codex app-server emitted malformed protocol data"))

    async def _route_line(self, line: bytes) -> None:
        try:
            message = json.loads(
                line.decode("utf-8"),
                object_pairs_hook=self._unique_object,
                parse_constant=self._reject_json_constant,
            )
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            raise ProtocolDefect("Codex app-server emitted malformed JSON") from None
        limit = _MAX_MESSAGE_BYTES
        item_limit = _MAX_MESSAGE_ITEMS
        if (
            isinstance(message, dict)
            and set(message) == {"id", "result"}
            and type(message["id"]) is int
        ):
            pending = self._pending.get(message["id"])
            if pending and pending[0] == "mcpServerStatus/list":
                # A single native server can report more than 100k schema nodes.
                # The wire and depth bounds still apply to that one inventory.
                item_limit = limit
            elif (
                pending
                and self.config.stock_observations
                and (
                    pending[0] == "thread/items/list"
                    or self.config.managed_session
                    and pending[0] == "thread/items/read"
                )
            ):
                limit = self.config.frame_bytes
        if self.config.stock_observations and isinstance(message, dict) and "id" not in message:
            method, params = message.get("method"), message.get("params")
            limit = stock_notification_limit(method, params)
            if self.config.request_policy == "ask_owned" and method == "item/completed":
                item = params.get("item") if isinstance(params, dict) else None
                if isinstance(item, dict) and item.get("type") == "agentMessage":
                    limit = STOCK_FRAME_BYTES
            if self.config.managed_session and method in (
                "turn/diff/updated",
                "item/fileChange/patchUpdated",
            ):
                limit = STOCK_FRAME_BYTES
        try:
            if len(line) > limit:
                raise OutputLimitExceeded(limit, unit="bytes", incoming=len(line))
            bounded_payload_size(message, limit, max_items=item_limit)
        except OutputLimitExceeded as error:
            raise CodexOutputLimit(
                _buffer_observation(
                    "wire_shape",
                    "limit",
                    error.unit,
                    0,
                    error.incoming,
                    error.limit,
                    attempt_id=self.buffer_attempt_id,
                )
            ) from None
        if not isinstance(message, dict):
            raise ProtocolDefect("Codex app-server message was not an object")
        if "method" in message:
            if "result" in message or "error" in message:
                raise ProtocolDefect("Codex app-server method message mixed response fields")
            await self._route_method(message, size=len(line))
            return
        self._route_response(message)

    async def _route_method(self, message: dict[str, object], *, size: int) -> None:
        allowed = {"method", "params", "id" if "id" in message else "emittedAtMs"}
        # justify-defect: admit exactly the pinned server envelope. Its optional
        # i64 emission timestamp is transport metadata, never owned event state.
        if set(message) - allowed:
            raise ProtocolDefect("Codex app-server method message had unknown fields")
        emitted_at_ms = message.get("emittedAtMs")
        if emitted_at_ms is not None and (
            type(emitted_at_ms) is not int or not -(1 << 63) <= emitted_at_ms < 1 << 63
        ):
            raise ProtocolDefect("Codex app-server notification timestamp was malformed")
        method = message.get("method")
        self._require_method(method)
        method = cast(str, method)
        params = self._mapping(message.get("params"), f"{method} params")
        if self.config.request_policy == "observe_only":
            # Worker requests are intentionally left pending for a native TUI. Never
            # turn a subscription race into a competing approval response.
            return
        self._observe_child(method, params)
        pending_child = False
        if not self._belongs_to_thread(params):
            # Native can request a child decision before the parent's activity
            # reaches our consumer. The managed worker verifies lineage before
            # displaying or answering it. Other clients retain their scope.
            if not self.config.managed_session or not isinstance(params.get("threadId"), str):
                return
            if "id" in message and _SERVER_REQUEST_DENIALS.get(method, (None,))[0] == "permission":
                pending_child = True
            elif method == "serverRequest/resolved":
                resolved = params.get("requestId")
                self._require_request_id(resolved)
                original = self._owned_requests.get((type(resolved), resolved))
                if original is None or original.params.get("threadId") != params["threadId"]:
                    return
            else:
                return
        if "id" not in message:
            if method == "serverRequest/resolved":
                resolved = params.get("requestId")
                self._require_request_id(resolved)
                identity = (type(resolved), resolved)
                if self.config.managed_session:
                    original = self._owned_requests.get(identity)
                    if original is None or original.params["threadId"] != params.get("threadId"):
                        return
                self._owned_requests.pop(identity, None)
                self._server_request_ids.discard(identity)
            self._enqueue(CodexNotification(method=method, params=params), size=size)
            return
        thread = params.get("threadId")
        if (
            self._thread_id is None
            or not isinstance(thread, str)
            or (thread != self._thread_id and thread not in self.children and not pending_child)
        ):
            raise ProtocolDefect("Codex server request omitted its managed thread identity")
        request_id = message["id"]
        self._require_request_id(request_id)
        identity = (type(request_id), request_id)
        if method == "item/tool/call" and self.config.callbacks:
            request = CodexServerRequest(cast(CodexRequestId, request_id), method, params, "tool")
            previous = self._owned_requests.get(identity)
            if previous is not None and previous != request:
                raise ProtocolDefect("Codex dynamic request changed bytes under one identity")
            if previous is None and len(self._owned_requests) >= _MAX_MESSAGE_ITEMS:
                raise ProtocolDefect("Codex pending callback requests exceeded their finite bound")
            self._owned_requests[identity] = request
            self._server_request_ids.add(identity)
            self._enqueue(request, size=size)
            return
        if identity in self._server_request_ids:
            raise ProtocolDefect("Codex app-server repeated a server request identity")
        self._server_request_ids.add(identity)
        if len(self._server_request_ids) > _MAX_MESSAGE_ITEMS:
            raise ProtocolDefect("Codex app-server server-request count exceeded its bound")
        denial = _SERVER_REQUEST_DENIALS.get(method)
        if denial is not None:
            kind, result = denial
            request = CodexServerRequest(cast(CodexRequestId, request_id), method, params, kind)
            if kind == "permission" and self.config.request_policy == "ask_owned":
                self._owned_requests[identity] = request
            else:
                await self._write({"id": request_id, "result": result})
            self._enqueue(request, size=size)
            return
        forbidden_authority = _FORBIDDEN_AUTHORITY_REQUESTS.get(method)
        if forbidden_authority is not None:
            kind, denial_message = forbidden_authority
            await self._write(
                {
                    "id": request_id,
                    "error": {"code": -32601, "message": denial_message},
                }
            )
            self._enqueue(
                CodexServerRequest(
                    request_id=cast(CodexRequestId, request_id),
                    method=method,
                    params=params,
                    kind=kind,
                ),
                size=size,
            )
            raise ProtocolDefect(f"Codex app-server requested forbidden authority {method}")
        forbidden = _FORBIDDEN_SERVER_REQUESTS.get(method)
        if forbidden is not None:
            await self._write({"id": request_id, "error": {"code": -32601, "message": forbidden}})
            raise ProtocolDefect(f"Codex app-server requested forbidden callback {method}")
        await self._write(
            {
                "id": request_id,
                "error": {"code": -32601, "message": "unsupported server request"},
            }
        )
        raise ProtocolDefect(f"Codex app-server sent unknown server request {method}")

    def _route_response(self, message: dict[str, object]) -> None:
        if set(message) not in ({"id", "result"}, {"id", "error"}):
            raise ProtocolDefect("Codex app-server response shape was malformed")
        request_id = message.get("id")
        if type(request_id) is not int:
            raise ProtocolDefect("Codex app-server response identity was malformed")
        pending = self._pending.get(request_id)
        if pending is None:
            raise ProtocolDefect("Codex app-server response identity was not pending")
        method, future, on_error = pending
        if future.done():
            raise ProtocolDefect("Codex app-server response identity completed more than once")
        if "error" in message:
            error = self._mapping(message["error"], f"{method} error response")
            if set(error) - {"code", "message", "data"}:
                raise ProtocolDefect("Codex app-server error response had unknown fields")
            code = error.get("code")
            text = error.get("message")
            if type(code) is not int or not isinstance(text, str) or not text:
                raise ProtocolDefect("Codex app-server error response was malformed")
            detail = sanitize_provider_text(text, limit=512)
            failure = CodexAppServerResponseError(
                method, code, detail, error.get("data"), request_id=request_id
            )
            if on_error is not None:
                on_error(failure)
            future.set_exception(failure)
            self._pending.pop(request_id)
            return
        if method in ("thread/start", "thread/resume", "thread/fork"):
            result = self._mapping(message["result"], "thread response")
            thread_id = self._response_thread_id(result, method)
            # A managed fork creates a durable sibling. Its receipt must not
            # change which conversation owns subsequent events and requests.
            if not self.config.managed_session or self._thread_id is None:
                self._thread_id = thread_id
        future.set_result(message["result"])
        self._pending.pop(request_id)

    async def respond(
        self,
        request_id: CodexRequestId,
        result: Mapping[str, object],
        *,
        on_write: Callable[[], None] | None = None,
    ) -> None:
        identity = (type(request_id), request_id)
        if not self.config.managed_session and identity not in self._owned_requests:
            raise ProtocolDefect("Codex callback reply does not identify a pending owned request")

        def begin_reply() -> None:
            if self.config.managed_session and identity not in self._owned_requests:
                # A matching native resolution beat the write lock.
                raise asyncio.CancelledError
            if on_write is not None:
                on_write()
            if self.config.managed_session:
                # Resolution during a write cannot prove the response never started.
                del self._owned_requests[identity]

        await self._write({"id": request_id, "result": result}, on_write=begin_reply)
        self.complete_callback(request_id)

    def complete_callback(self, request_id: CodexRequestId) -> None:
        """Retire a written reply or a natively completed owned callback; send nothing."""
        identity = (type(request_id), request_id)
        self._owned_requests.pop(identity, None)
        self._server_request_ids.discard(identity)

    @property
    def usable(self) -> bool:
        return self._connection is not None and not self._closed and self._failure is None

    @staticmethod
    def _encode(message: Mapping[str, object]) -> bytes:
        try:
            return json.dumps(
                dict(message), separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
        except (TypeError, ValueError, RecursionError):
            raise ProtocolDefect("Codex app-server outbound message was not JSON") from None

    async def _write(
        self, message: Mapping[str, object], *, on_write: Callable[[], None] | None = None
    ) -> None:
        from websockets.exceptions import ConnectionClosed

        connection = self._connection
        if connection is None:
            raise ProtocolDefect("Codex app-server connection is not live")
        encoded = self._encode(message)
        if message.get("method") in ("turn/start", "turn/steer"):
            _request_fit(message, len(encoded)).require_fit()
        elif len(encoded) > _MAX_MESSAGE_BYTES:
            raise ProtocolDefect("Codex app-server outbound message exceeded its byte bound")
        async with self._write_lock:
            self._require_live()
            if on_write is not None:
                on_write()
            try:
                await connection.send(encoded.decode("utf-8"))
            except (OSError, ConnectionClosed):
                error = CodexConnectionUnavailable()
                self._fail(error)
                raise error from None

    def _enqueue(self, message: CodexServerMessage, *, size: int) -> None:
        count = self._messages.qsize()
        if count >= _MAX_EVENT_COUNT:
            held, incoming, limit, unit = count, 1, _MAX_EVENT_COUNT, "messages"
        elif self._queued_bytes + size > _MAX_TURN_OUTPUT_BYTES:
            held, incoming, limit, unit = self._queued_bytes, size, _MAX_TURN_OUTPUT_BYTES, "bytes"
        else:
            self._queued_bytes += size
            self._messages.put_nowait((message, size))
            return
        detail = _buffer_observation(
            "raw_fifo",
            "limit",
            unit,
            held,
            incoming,
            limit,
            attempt_id=self.buffer_attempt_id,
            decoder_waiting=self.buffer_decoder_waiting
            if self.buffer_attempt_id is not None
            else None,
        )
        raise CodexRawQueueLimit(
            f"Codex app-server pending message queue exceeded its bound: {detail}"
        )

    def _fail(self, error: ProtocolDefect | CodexConnectionUnavailable) -> None:
        if self._failure is not None:
            return
        self._failure = error
        if isinstance(error, CodexRawQueueLimit) and self.on_raw_queue_loss is not None:
            self.on_raw_queue_loss(error)
        for _method, future, _on_error in self._pending.values():
            if not future.done():
                future.set_exception(error)
                future.add_done_callback(self._consume_future)
        self._pending.clear()
        self._messages.put_nowait((_TransportFailure(error), 0))

    def _require_live(self) -> None:
        if self._failure is not None:
            raise self._failure
        if self._connection is None or self._closed:
            raise ProtocolDefect("Codex app-server connection is not live")

    @staticmethod
    def _require_method(method: object) -> None:
        if not isinstance(method, str) or not method or len(method) > 256:
            raise ProtocolDefect("Codex app-server method was malformed")

    @staticmethod
    def _require_request_id(request_id: object) -> None:
        if type(request_id) not in (str, int) or request_id == "":
            raise ProtocolDefect("Codex app-server request identity was malformed")

    @staticmethod
    def _mapping(value: object, context: str) -> dict[str, object]:
        if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
            raise ProtocolDefect(f"Codex app-server {context} was not an object")
        return dict(value)

    @staticmethod
    def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = value
        return result

    @staticmethod
    def _reject_json_constant(_value: str) -> object:
        raise ValueError("non-finite JSON number")

    @staticmethod
    def _consume_future(future: asyncio.Future[object]) -> None:
        if not future.cancelled():
            future.exception()

    @staticmethod
    def _camel_params(values: Mapping[str, object]) -> dict[str, object]:
        names = {
            "include_turns": "includeTurns",
            "next_cursor": "nextCursor",
        }
        return {
            names.get(key, key): CodexAppServerClient._json_value(value)
            for key, value in values.items()
            if value is not None
        }

    @classmethod
    def _thread_params(cls, values: Mapping[str, object]) -> dict[str, object]:
        params = cls._camel_params(values)
        approval_mode = params.pop("approval_mode", None)
        if approval_mode is not None:
            normalized = getattr(approval_mode, "value", approval_mode)
            if normalized == "deny_all":
                params["approvalPolicy"] = "never"
            elif normalized == "auto_review":
                params["approvalPolicy"] = "on-request"
                params["approvalsReviewer"] = "auto_review"
            else:
                raise ProtocolDefect("Codex app-server approval mode was unsupported")
        sandbox = params.pop("sandbox", None)
        if sandbox is not None:
            params["sandbox"] = getattr(sandbox, "value", sandbox)
        names = {
            "base_instructions": "baseInstructions",
            "developer_instructions": "developerInstructions",
            "thread_source": "threadSource",
            "output_schema": "outputSchema",
        }
        return {names.get(key, key): value for key, value in params.items()}

    @classmethod
    def _json_value(cls, value: object) -> object:
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, Mapping):
            return {key: cls._json_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._json_value(item) for item in value]
        model_dump = getattr(value, "model_dump", None)
        if callable(model_dump):
            return model_dump(mode="json", by_alias=True, exclude_none=True)
        if is_dataclass(value) and not isinstance(value, type):
            return cls._json_value(asdict(cast(Any, value)))
        return value

    @classmethod
    def _response_thread_id(cls, response: Mapping[str, object], method: str) -> str:
        thread = cls._mapping(response.get("thread"), f"{method} thread")
        thread_id = thread.get("id")
        if not isinstance(thread_id, str) or not thread_id:
            raise ProtocolDefect(f"Codex app-server {method} response had no thread id")
        return thread_id


class CodexThread:
    def __init__(
        self, client: CodexAppServerClient, thread_id: str, settings: Mapping[str, object]
    ) -> None:
        self._client = client
        self.id = thread_id
        self.settings = settings

    async def turn(self, inputs: list[object], **kwargs: object) -> CodexTurn:
        params = {
            "threadId": self.id,
            "input": [self._client._json_value(item) for item in inputs],
            **self._client._thread_params(kwargs),
        }
        response = self._client._mapping(
            await self._client.request("turn/start", params), "turn/start response"
        )
        turn = self._client._mapping(response.get("turn"), "turn/start turn")
        turn_id = turn.get("id")
        if not isinstance(turn_id, str) or not turn_id:
            raise ProtocolDefect("Codex app-server turn/start response had no turn id")
        return CodexTurn(self._client, self.id, turn_id)

    async def read(self, *, include_turns: bool = False) -> object:
        return await self._client.request(
            "thread/read", {"threadId": self.id, "includeTurns": include_turns}
        )


class CodexTurn:
    def __init__(self, client: CodexAppServerClient, thread_id: str, turn_id: str) -> None:
        self._client = client
        self._thread_id = thread_id
        self.id = turn_id

    async def stream(self) -> AsyncGenerator[CodexServerMessage, None]:
        while True:
            message = await self._client.next_message()
            yield message
            if isinstance(message, CodexNotification) and message.method == "turn/completed":
                return

    async def interrupt(self) -> object:
        return await self._client.request(
            "turn/interrupt", {"threadId": self._thread_id, "turnId": self.id}
        )


__all__ = [
    "CodexAppServerClient",
    "CodexAppServerConfig",
    "CodexAppServerResponseError",
    "CodexNotification",
    "CodexServerMessage",
    "CodexServerRequest",
]
