"""Reconcile one fresh agy assignment with the pinned native store. Read-only.

The archive codec pins the stock 1.5.25 binary and supplies exact visible text and
occurrence ids from the transcript. The conversation database supplies what the
transcript lacks: the native execution of each step and the execution's terminal
step. Its field numbers are observed on that binary (stage0 native proof), not a
published compatibility contract, so anything else is unsupported or unproven.

A result is completed only for a single native execution started by the claimed
brief at step 0, closed natively, and bound to the caller's recorded Stop hook.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import Field, ValidationError, field_validator

from . import _antigravity_archive as codec
from ._antigravity_archive import field as _field
from ._antigravity_archive import fields as _fields
from .archive import ArchiveError, ArchiveEvent, ArchiveHome, ArchiveRead
from .errors import InvalidAgentRequest
from .native_control_cli import _Closed, _reject_constant, _unique_object

type AssignmentState = Literal["pending", "completed", "unknown"]
type AssignmentReason = Literal[
    # pending: nothing contradicts the claim yet
    "no_root_yet",
    "running",
    "awaiting_close",
    "close_not_flushed",
    # unknown: the store cannot prove a single-execution answer to this root
    "root_mismatch",
    "other_execution",
    "continuation_unqualified",
    "termination_unqualified",
    "close_mismatch",
    "cancelled",
    "step_unqualified",
    "final_mismatch",
]

_USER_INPUT = 14
_PLANNER_RESPONSE = 15
_GENERIC = 132  # the result step of any native tool call
# Tools whose call and result were observed on the pin. A planner names its one call at
# step_payload.20.7.2; the next generic step is its result. Other tools, several calls in
# one response, system messages (101) and background tasks remain unqualified.
_QUALIFIED_TOOLS = frozenset(("run_command", "read_file"))
# A pre-tool hook denial is host policy, not a human answer. A human refusal was never
# observed, so it cannot match and stays unqualified.
_HOOK_DENIAL = b"tool call denied by pre-tool hook"
_CLOSED = 4  # every sampled normal close
_CANCELLED = 2  # the sampled ctrl-c close
_FINAL_CHUNK_BYTES = 32768
_FIRST_INPUT_STOCK = "93b6fadddee610cb6f2f2831e561b4f0b5b4c3994776113f53dcb7b963c338a0"


@dataclass(frozen=True, slots=True)
class AgyClose:
    """The original execution’s Stop and, when observed, its first successor input."""

    fully_idle: bool
    termination_reason: str
    last_user_input_sha256: str
    next_input_step: int | None = None
    next_input_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class AgyStep:
    step_index: int
    occurrence_id: str
    content: bytes


@dataclass(frozen=True, slots=True)
class AgyAssignment:
    state: AssignmentState
    reason: AssignmentReason | None
    execution_id: str | None
    root: AgyStep | None
    steering: tuple[int, ...]
    final: AgyStep | None


@dataclass(frozen=True, slots=True)
class _Step:
    index: int
    kind: int
    execution: str
    content: bytes | None  # exact user input or visible answer, otherwise None
    # planner: its one tool name, "" for no call, None otherwise.
    # generic: "done" or "hook_denied" when observed, otherwise None.
    detail: str | None


def _execution(value: int | bytes | None) -> str:
    try:
        assert isinstance(value, bytes)
        text = value.decode("ascii")
        if str(UUID(text)) == text:
            return text
    except (AssertionError, UnicodeError, ValueError):
        pass
    raise ArchiveError("unsupported")


def _snapshot(
    path: Path, conversation_id: str
) -> tuple[tuple[_Step, ...], tuple[tuple[int, int, str], ...], bytes]:
    """Read steps and executions in one sqlite snapshot; never host or model metadata."""
    digest = hashlib.sha256()
    steps: list[_Step] = []
    executions: list[tuple[int, int, str]] = []
    try:
        if path.resolve(strict=True) != path:
            raise ArchiveError("source_conflict")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            if db.execute("PRAGMA user_version").fetchall() != [(1,)]:
                raise ArchiveError("unsupported")
            if db.execute("SELECT cascade_id FROM trajectory_meta").fetchall() != [
                (conversation_id,)
            ]:
                raise ArchiveError("source_conflict")
            rows = db.execute(
                "SELECT idx, step_type, step_format, status, metadata, step_payload,"
                " error_details, task_details FROM steps ORDER BY idx"
            )
            for index, kind, form, status, metadata, payload, error, task in rows:
                if index != len(steps) or type(kind) is not int or type(form) is not int:
                    raise ArchiveError("source_conflict")
                if (
                    type(status) is not int
                    or not isinstance(metadata, bytes)
                    or not all(isinstance(v, bytes | None) for v in (payload, error, task))
                ):
                    raise ArchiveError("unsupported")
                if len(steps) >= codec.MAX_ARCHIVE_EVENTS:
                    raise ArchiveError("event_too_large")
                content = None
                if kind == _USER_INPUT:
                    # Both native copies must hold the same exact input bytes.
                    content = _field(payload, 19, 2)
                    if form != 0 or not isinstance(content, bytes):
                        raise ArchiveError("unsupported")
                    if content != _field(payload, 19, 3, 1):
                        raise ArchiveError("unsupported")
                detail = None
                if kind == _PLANNER_RESPONSE and form == 0:
                    answer = _field(payload, 20, 1)
                    if isinstance(answer, bytes) and answer == _field(payload, 20, 8):
                        content = answer
                    response = _field(payload, 20)
                    calls = _fields(response).get(7, []) if isinstance(response, bytes) else []
                    name = _field(calls[0], 2) if len(calls) == 1 else None
                    if not calls:
                        detail = ""
                    elif isinstance(name, bytes) and name.isascii():
                        detail = name.decode("ascii")
                elif kind == _GENERIC and form == 0 and not task:
                    reason = _field(error, 2) if error else None
                    if status == 3 and not error:
                        detail = "done"
                    elif (
                        status == 7
                        and isinstance(reason, bytes)
                        and reason == _field(error, 3)
                        and reason.startswith(_HOOK_DENIAL)
                    ):
                        detail = "hook_denied"
                steps.append(_Step(index, kind, _execution(_field(metadata, 12)), content, detail))
                digest.update(json.dumps([index, kind, form, status]).encode())
                for blob in (metadata, payload, error, task):
                    digest.update(hashlib.sha256(blob or b"").digest())
            for index, data in db.execute("SELECT idx, data FROM executor_metadata ORDER BY idx"):
                state, terminal = _field(data, 1), _field(data, 3)
                if index != len(executions) or type(state) is not int or type(terminal) is not int:
                    raise ArchiveError("unsupported")
                executions.append((state, terminal, _execution(_field(data, 9))))
                digest.update(json.dumps([index, *executions[-1]]).encode())
    except sqlite3.OperationalError as error:
        if error.sqlite_errorcode == sqlite3.SQLITE_ERROR:
            raise ArchiveError("unsupported") from None
        raise ArchiveError("unavailable") from None
    except (OSError, sqlite3.DatabaseError):
        raise ArchiveError("unavailable") from None
    return tuple(steps), tuple(executions), digest.digest()


def _events(home: ArchiveHome, conversation_id: str) -> tuple[list[ArchiveEvent], bool]:
    """Read every archive occurrence, and whether the transcript was idle and complete."""
    events: list[ArchiveEvent] = []
    after = None
    while True:
        page = codec.read(home, conversation_id, after=after, checkpoint=None, capture=False)
        assert isinstance(page, ArchiveRead)
        events.extend(page.events)
        if page.next is None:
            return events, page.caught_up
        after = page.next


def _says(event: ArchiveEvent, role: str, content: bytes) -> bool:
    return event.role == role and event.kind == "text" and event.text.encode() == content


def _observed_tools(steps: tuple[_Step, ...], terminal: int) -> bool:
    """Between root and final, only steering input or one qualified call and its result."""
    index = 1
    while index < terminal:
        step = steps[index]
        if step.kind == _USER_INPUT:
            index += 1
        elif (
            step.kind == _PLANNER_RESPONSE
            and step.detail in _QUALIFIED_TOOLS
            and index + 1 < terminal
            and steps[index + 1].kind == _GENERIC
            and steps[index + 1].detail in ("done", "hook_denied")
        ):
            index += 2
        else:
            return False
    return True


def _judge(
    home: ArchiveHome,
    conversation_id: str,
    source: codec.Source,
    steps: tuple[_Step, ...],
    executions: tuple[tuple[int, int, str], ...],
    brief_sha256: str,
    close: AgyClose | None,
) -> AgyAssignment:
    if not steps:
        return AgyAssignment("pending", "no_root_yet", None, None, (), None)
    first = steps[0]
    if (
        not source.top_level
        or first.kind != _USER_INPUT
        or hashlib.sha256(first.content or b"").hexdigest() != brief_sha256
    ):
        return AgyAssignment("unknown", "root_mismatch", None, None, (), None)
    events, caught_up = _events(home, conversation_id)
    if not events:
        return AgyAssignment("pending", "no_root_yet", None, None, (), None)
    assert first.content is not None
    # Both native copies already equal the brief. The transcript must also say it, as
    # owner speech or, for a named primary, as text of an unattributed speaker.
    if not _says(events[0], "unknown" if source.named else "owner", first.content):
        return AgyAssignment("unknown", "root_mismatch", None, None, (), None)
    execution = first.execution
    root = AgyStep(0, events[0].native_event_id, first.content)

    def outcome(state: AssignmentState, reason: AssignmentReason) -> AgyAssignment:
        return AgyAssignment(state, reason, execution, root, (), None)

    # Accept only the root's own execution. Queued input, a later human turn and a
    # background completion each start another execution and are never this answer.
    original_flushed = caught_up and len(events) == len(steps)
    if any(step.execution != execution for step in steps) or len(executions) > 1:
        # The host recorded this separate user invocation after the original Stop.
        # Its native index and bytes must independently delimit the original root.
        if not executions or close is None or close.next_input_step is None:
            return outcome("unknown", "other_execution")
        cut = close.next_input_step
        if not 0 < cut < len(steps):
            return outcome("unknown", "other_execution")
        successor = steps[cut]
        if not (
            executions[0] == (_CLOSED, cut - 1, execution)
            and all(step.execution == execution for step in steps[:cut])
            and all(step.execution != execution for step in steps[cut:])
            and len(executions) >= 2
            and all(item[2] != execution for item in executions[1:])
            and executions[1][2] == successor.execution
            and successor.kind == _USER_INPUT
            and successor.content is not None
            and hashlib.sha256(successor.content).hexdigest() == close.next_input_sha256
        ):
            return outcome("unknown", "other_execution")
        if len(events) < cut:
            return outcome("pending", "close_not_flushed")
        # The host and database delimit this closed execution. The original
        # transcript must reach its final; later input can remain private or open.
        original_flushed = True
        events, steps = events[:cut], steps[:cut]
    if not executions:
        return outcome("pending", "running")
    if executions[0][2] != execution:
        return outcome("unknown", "other_execution")
    state, terminal, _ = executions[0]
    if state == _CANCELLED:
        return outcome("unknown", "cancelled")
    if state != _CLOSED or terminal != len(steps) - 1:
        return outcome("pending", "running" if close is None else "close_not_flushed")
    if close is None:
        return outcome("pending", "awaiting_close")
    if not close.fully_idle:
        return outcome("unknown", "continuation_unqualified")
    if close.termination_reason != "NO_TOOL_CALL":
        return outcome("unknown", "termination_unqualified")
    inputs = [step for step in steps if step.kind == _USER_INPUT]
    if hashlib.sha256(inputs[-1].content or b"").hexdigest() != close.last_user_input_sha256:
        return outcome("unknown", "close_mismatch")
    if not original_flushed:
        return outcome("pending", "close_not_flushed")
    if not _observed_tools(steps, terminal):
        return outcome("unknown", "step_unqualified")
    last = steps[terminal]
    if (
        last.kind != _PLANNER_RESPONSE
        or last.detail != ""
        or last.content is None
        or not _says(events[terminal], "assistant", last.content)
    ):
        return outcome("unknown", "final_mismatch")
    final = AgyStep(terminal, events[terminal].native_event_id, last.content)
    steering = tuple(step.index for step in inputs[1:])
    return AgyAssignment("completed", None, execution, root, steering, final)


def reconcile(
    home: ArchiveHome, conversation_id: str, brief_sha256: str, close: AgyClose | None
) -> AgyAssignment:
    if home.provider != "antigravity":
        raise InvalidAgentRequest("agy assignment reconciliation requires an antigravity home")
    root = codec.store(home)
    path = root / "conversations" / f"{codec.uuid(conversation_id)}.db"
    source = codec.source_for(root, conversation_id)
    steps, executions, digest = _snapshot(path, conversation_id)
    result = _judge(home, conversation_id, source, steps, executions, brief_sha256, close)
    if _snapshot(path, conversation_id)[2] != digest:
        raise ArchiveError("unavailable")
    return result


class _NextInput(_Closed):
    stepIndex: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class _CloseInput(_Closed):
    nextInput: _NextInput | None = None
    fullyIdle: bool
    terminationReason: str = Field(min_length=1, max_length=256)
    lastUserInputSha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class _NativeInput(_Closed):
    home: str = Field(min_length=1, max_length=4096)
    conversationId: str
    briefSha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("conversationId")
    @classmethod
    def canonical_uuid(cls, value: str) -> str:
        if str(UUID(value)) != value:
            raise ValueError("invalid native identity")
        return value

    @field_validator("home")
    @classmethod
    def absolute(cls, value: str) -> str:
        if not value.startswith("/") or "\0" in value:
            raise ValueError("home must be absolute")
        return value


class _Request(_NativeInput):
    close: _CloseInput | None = None
    finalOffset: int = Field(default=0, ge=0)


class _FirstInput(_NativeInput):
    kind: Literal["first-input"]


def _first_input(request: _FirstInput) -> dict:
    """Observe the persisted root independently of later model execution or tools."""
    try:
        root = codec.store(ArchiveHome("antigravity", Path(request.home)), _FIRST_INPUT_STOCK)
        with codec.conversation(root, request.conversationId) as db:
            first = db.execute(
                "SELECT idx, step_type, step_format, step_payload FROM steps ORDER BY idx LIMIT 1"
            ).fetchone()
        if first is None:
            return _error("unavailable")
        index, kind, form, payload = first
        content = _field(payload, 19, 2)
        if (index, kind, form) != (0, _USER_INPUT, 0) or not isinstance(content, bytes):
            return _error("unsupported")
        if (
            content != _field(payload, 19, 3, 1)
            or hashlib.sha256(content).hexdigest() != request.briefSha256
        ):
            return _error("source_conflict")
    except ArchiveError as error:
        return _error(
            error.code if error.code in ("unsupported", "source_conflict") else "unavailable"
        )
    return {
        "ok": True,
        "result": {
            "conversationId": request.conversationId,
            "sha256": request.briefSha256,
            "stepIndex": 0,
        },
    }


def _error(code: str) -> dict:
    return {"ok": False, "error": {"code": code}}


def _step(step: AgyStep) -> dict:
    return {
        "stepIndex": step.step_index,
        "occurrenceId": step.occurrence_id,
        "bytes": len(step.content),
        "sha256": hashlib.sha256(step.content).hexdigest(),
    }


def _respond(request: _Request) -> dict:
    close = request.close
    try:
        result = reconcile(
            ArchiveHome("antigravity", Path(request.home)),
            request.conversationId,
            request.briefSha256,
            None
            if close is None
            else AgyClose(
                close.fullyIdle,
                close.terminationReason,
                close.lastUserInputSha256,
                close.nextInput.stepIndex if close.nextInput is not None else None,
                close.nextInput.sha256 if close.nextInput is not None else None,
            ),
        )
    except InvalidAgentRequest:
        return _error("rejected")
    except ArchiveError as error:
        codes = {
            "unsupported": "unsupported",
            "event_too_large": "unsupported",
            "source_conflict": "source_conflict",
        }
        return _error(codes.get(error.code, "unavailable"))
    body: dict = {"state": result.state, "conversationId": request.conversationId}
    if result.reason is not None:
        body["reason"] = result.reason
    if result.root is not None:
        body["root"] = {**_step(result.root), "executionId": result.execution_id}
    body["steering"] = list(result.steering)
    if result.final is not None:
        content, offset = result.final.content, request.finalOffset
        if offset > len(content):
            return _error("rejected")
        end = min(offset + _FINAL_CHUNK_BYTES, len(content))
        body["final"] = {
            **_step(result.final),
            "offset": offset,
            "chunkBase64": base64.b64encode(content[offset:end]).decode("ascii"),
            "nextOffset": end if end < len(content) else None,
        }
    return {"ok": True, "result": body}


def main() -> None:
    if sys.argv[1:] == ["--first-input-pin"]:
        print(_FIRST_INPUT_STOCK)
        return
    try:
        encoded = sys.stdin.buffer.read(65537)
        if len(encoded) > 65536:
            raise ValueError("input exceeds bounds")
        data = json.loads(
            encoded, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
        new_input = isinstance(data, dict) and "kind" in data
        request = _FirstInput.model_validate(data) if new_input else _Request.model_validate(data)
    except (ValueError, ValidationError, UnicodeError, RecursionError):
        response = _error("rejected")
    else:
        response = _first_input(request) if isinstance(request, _FirstInput) else _respond(request)
    output = json.dumps(response, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    if len(output) > 65536:
        response = _error("unsupported")
        output = json.dumps(response).encode() + b"\n"
    sys.stdout.buffer.write(output)
    sys.exit(0 if response["ok"] else 1)


if __name__ == "__main__":
    main()
