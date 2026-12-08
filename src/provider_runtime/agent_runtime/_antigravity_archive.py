"""Read the qualified stock agy store. Only explicit requests and visible replies carry text."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import cast
from uuid import UUID

from ._archive_codec import (
    ARCHIVE_PAGE_EVENTS,
    MAX_ARCHIVE_EVENTS,
    ArchiveEntry,
    event,
    occurrence,
    record,
    select,
    string,
    timestamp,
    utterance,
)
from .archive import (
    ArchiveBoundaryUncertain,
    ArchiveCapabilities,
    ArchiveCapture,
    ArchiveConversation,
    ArchiveError,
    ArchiveErrorCode,
    ArchiveEvent,
    ArchiveHead,
    ArchiveHome,
    ArchiveInventory,
    ArchiveMissing,
    ArchiveRead,
    ArchiveRole,
)

_STOCK_SHA256 = "da2e790b0ee453a3ad5f2325afacc88d9fc1ff3136e377113ab2edaf15c3edb5"
# Native step types and the subagent idle notice, as observed on 1.5.25.
_PLANNER_RESPONSE = 15
_SYSTEM_MESSAGE = 101
_GENERIC = 132
_IDLE_NOTICE = 3
# `executor_metadata.data.1` of a closed execution: a normal close and a cancellation.
_CLOSES = (4, 2)
_IDLE_PREFIX = "Subagent {} has gone idle. This was the subagent's most recent response: "
# The transcript row of a system message, filled with its timestamp and typed body.
_SYSTEM_FRAME = (
    "The following is a <SYSTEM_MESSAGE> not actually sent by the user. It is provided by the"
    " system as important information to pay attention to.\n\n<SYSTEM_MESSAGE>\n[Message]"
    " timestamp={} sender=system priority=MESSAGE_PRIORITY_HIGH content={}\n</SYSTEM_MESSAGE>"
)
_COMMON = {"source", "type", "status", "step_index", "created_at", "content"}
_PLANNER = _COMMON | {
    "model",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "thinking",
    "tool_calls",
}


def version(st: os.stat_result) -> tuple[int, ...]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=1)
def check_binary(path: Path, expected: tuple[int, ...], digest: str = _STOCK_SHA256) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ArchiveError("unsupported")
        if version(os.fstat(stream.fileno())) != expected:
            raise ArchiveError("unavailable")


def store(home: ArchiveHome, digest: str = _STOCK_SHA256) -> Path:
    # The stock installation is separate from the enrolled home and any launch wrapper.
    binary = Path.home() / ".local/bin/agy"
    try:
        check_binary(binary, version(binary.stat()), digest)
        return home.state_root.resolve(strict=True) / "antigravity-cli"
    except OSError:
        raise ArchiveError("unavailable") from None


def uuid(value: object) -> str:
    if type(value) is str:
        try:
            if str(UUID(value)) == value:
                return value
        except ValueError:
            pass
    raise ArchiveError("unsupported")


@dataclass(frozen=True)
class Source:
    item: ArchiveConversation
    idle: bool
    # Unparented, undelegated and from the default source. Only a top-level
    # conversation has a qualified owner.
    top_level: bool
    # Parented, delegated and from the default source: a candidate private worker.
    child: bool
    # A top-level conversation running a named primary agent. Only its launch brief
    # is retained, as text of an unattributed speaker: a human or a caller's machine
    # may have written it. A later input may come from someone else and is withheld.
    named: bool


def sources(root: Path, identifier: str | None = None) -> dict[str, Source]:
    """Read a single sqlite snapshot. Never select summaries, search bodies or raw blobs.

    The index owns enumeration, parentage and activity. Its `step_count` is derived, and
    stock has rewritten it below the native steps, so the count comes from `native_count`.
    """
    path = root / "conversation_summaries.db"
    where = " WHERE s.conversation_id = :id" if identifier is not None else ""
    header_filter = " AND conversation_id = :id" if identifier is not None else ""
    sql = f"""
        SELECT s.conversation_id, s.parent_conversation_id, p.parent_id,
               s.last_modified_time, s.status, s.not_fully_idle,
               s.nesting_depth, s.source = '', s.agent_name = '', h.archived, h.headers
        FROM conversation_summaries s
        LEFT JOIN conversation_parents p ON p.conversation_id = s.conversation_id
        LEFT JOIN (
            SELECT conversation_id, min(archived) archived, count(*) headers
            FROM conversations_fts WHERE chunk_index = -1 {header_filter}
            GROUP BY conversation_id
        ) h ON h.conversation_id = s.conversation_id
        {where} ORDER BY s.conversation_id
    """
    result = {}
    try:
        if path.resolve(strict=True) != path:
            raise ArchiveError("source_conflict")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            if db.execute("SELECT version FROM search_schema_version LIMIT 2").fetchall() != [(3,)]:
                raise ArchiveError("unsupported")
            for row in db.execute(sql, {"id": identifier}):
                (
                    key,
                    declared,
                    mapped,
                    modified,
                    status,
                    busy,
                    depth,
                    plain,
                    unnamed,
                    archived,
                    headers,
                ) = row
                key = uuid(key)
                parents = {uuid(v) for v in (declared, mapped) if v not in (None, "")}
                if len(parents) > 1 or key in parents or key in result or headers not in (None, 1):
                    raise ArchiveError("source_conflict")
                parent = next(iter(parents), None)
                updated = timestamp(modified)
                if (
                    updated is None
                    or type(depth) is not int
                    or depth < 0
                    or busy not in (0, 1)
                    or archived not in (None, 0, 1)
                ):
                    raise ArchiveError("unsupported")
                item = ArchiveConversation(
                    key,
                    None,
                    updated,
                    None if archived is None else bool(archived),
                    False,
                    relation="child" if parent else None,
                    parent_native_id=parent,
                )
                top_level = not parent and depth == 0 and plain == 1
                result[key] = Source(
                    item,
                    status == "CASCADE_RUN_STATUS_IDLE" and not busy,
                    top_level,
                    bool(parent) and depth > 0 and plain == 1,
                    unnamed != 1,
                )
                if len(result) > MAX_ARCHIVE_EVENTS:
                    raise ArchiveError("event_too_large")
            if identifier is None or identifier not in result:
                # The parent map and search header can outlive or precede a summary.
                # Such an identity has insufficient metadata for a complete inventory.
                for table, restriction in (
                    ("conversation_parents", "1"),
                    ("conversations_fts", "w.chunk_index = -1"),
                ):
                    scope = " AND w.conversation_id = :id" if identifier is not None else ""
                    orphan = db.execute(
                        f"""
                        SELECT 1 FROM {table} w WHERE {restriction} {scope} AND NOT EXISTS (
                            SELECT 1 FROM conversation_summaries s
                            WHERE s.conversation_id = w.conversation_id
                        ) LIMIT 1
                    """,
                        {"id": identifier},
                    ).fetchone()
                    if orphan:
                        raise ArchiveBoundaryUncertain()
    except sqlite3.OperationalError as error:
        if error.sqlite_errorcode == sqlite3.SQLITE_ERROR:
            raise ArchiveError("unsupported") from None
        raise ArchiveError("unavailable") from None
    except (OSError, sqlite3.DatabaseError):
        raise ArchiveError("unavailable") from None
    return result


def capabilities(home: ArchiveHome) -> ArchiveCapabilities:
    # An indexed row is optional. The exact binary and metadata schema are required.
    sources(store(home), "")
    return ArchiveCapabilities("1.5.25", True, True, False, False, True)


def fields(data: object) -> dict[int, list[int | bytes]]:
    """Decode one protobuf message level. Groups and malformed input are unsupported."""
    if not isinstance(data, bytes):
        raise ArchiveError("unsupported")
    result: dict[int, list[int | bytes]] = {}
    offset = 0

    def varint() -> int:
        nonlocal offset
        value = 0
        for shift in range(0, 64, 7):
            if offset >= len(data):
                break
            byte = data[offset]
            offset += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise ArchiveError("unsupported")

    while offset < len(data):
        tag = varint()
        number, wire = tag >> 3, tag & 7
        if wire == 0:
            value: int | bytes = varint()
        elif wire in (1, 2, 5):
            size = {1: 8, 5: 4}.get(wire) or varint()
            value, offset = data[offset : offset + size], offset + size
            if offset > len(data):
                raise ArchiveError("unsupported")
        else:
            raise ArchiveError("unsupported")
        if number == 0:
            raise ArchiveError("unsupported")
        result.setdefault(number, []).append(value)
    return result


def field(data: object, *path: int) -> int | bytes | None:
    """Follow a path of singular fields; absence or repetition yields None."""
    value: object = data
    for number in path:
        values = fields(value).get(number, [])
        if len(values) != 1:
            return None
        value = values[0]
    return cast(int | bytes, value)


@contextmanager
def conversation(root: Path, identifier: str) -> Iterator[sqlite3.Connection]:
    """One read snapshot of a conversation database, the native store of its steps."""
    path = root / "conversations" / f"{identifier}.db"
    try:
        if path.resolve(strict=True) != path:
            raise ArchiveError("source_conflict")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            if db.execute("PRAGMA user_version").fetchone() != (1,) or db.execute(
                "SELECT cascade_id FROM trajectory_meta"
            ).fetchall() != [(identifier,)]:
                raise ArchiveError("unsupported")
            yield db
    except sqlite3.OperationalError as error:
        if error.sqlite_errorcode == sqlite3.SQLITE_ERROR:
            raise ArchiveError("unsupported") from None
        raise ArchiveError("unavailable") from None
    except (OSError, sqlite3.DatabaseError):
        raise ArchiveError("unavailable") from None


def native_steps(
    root: Path, identifier: str, only: int | None = None
) -> dict[int, tuple[int, bytes]]:
    """Step types and payloads of one conversation database, from one read snapshot.

    `only` reads a single step, so no other private payload is loaded.
    """
    with conversation(root, identifier) as db:
        steps = {}
        query = "SELECT idx, step_type, step_payload FROM steps"
        selected = (
            db.execute(query) if only is None else db.execute(query + " WHERE idx = ?", (only,))
        )
        for index, kind, payload in selected:
            if type(index) is not int or type(kind) is not int or type(payload) is not bytes:
                raise ArchiveError("unsupported")
            steps[index] = (kind, payload)
        return steps


def native_count(root: Path, identifier: str) -> tuple[int, bool]:
    """The native step count, and whether the last execution closed at the last step.

    Steps are indexed from zero without gaps. An execution is closed when its
    `executor_metadata` row (the highest) has a close state at `data.1`, names the last
    step at `data.3`, and names the last step's own execution (`metadata.12`) at `data.9`.
    Only that step's metadata and that executor row are decoded. A database with no step
    and no executor row has nothing open, so it is closed and empty.
    """
    with conversation(root, identifier) as db:
        count, first, last = db.execute("SELECT count(*), min(idx), max(idx) FROM steps").fetchone()
        executor = db.execute(
            "SELECT data FROM executor_metadata ORDER BY idx DESC LIMIT 1"
        ).fetchone()
        if count == 0:
            return 0, executor is None
        if (first, last) != (0, count - 1):
            raise ArchiveError("source_conflict")
        if executor is None:
            return count, False
        kind, status, metadata = db.execute(
            "SELECT step_type, status, metadata FROM steps WHERE idx = ?", (last,)
        ).fetchone()
        state = field(executor[0], 1)
        # Stock's TERMINAL_CUSTOM_HOOK before invocation ends on a DONE USER_INPUT.
        closed = state in _CLOSES or (state, kind, status) == (9, 14, 3)
        execution = field(executor[0], 9)
        return count, (
            closed
            and field(executor[0], 3) == last
            and isinstance(execution, bytes)
            and bool(execution)
            and field(metadata, 12) == execution
        )


def worker(root: Path, source: Source) -> bool:
    """A child whose first native step is its parent's typed agent message to it.

    On 1.5.25 `invoke_subagent` starts the child with that message; it carries the
    parent's invoking call. A human-started or forked conversation has no such origin.
    """
    if not source.child:
        return False
    child = source.item.native_id.encode()
    parent = (source.item.parent_native_id or "").encode()
    kind, payload = native_steps(root, source.item.native_id, only=0).get(0, (None, b""))
    if kind != _SYSTEM_MESSAGE:
        return False
    call = field(payload, 114, 4, 12, 1, 3, 1)
    return (
        field(payload, 114, 3) == b"agent_message"
        and field(payload, 114, 4, 2) == child
        and field(payload, 114, 4, 3) == parent
        and field(payload, 114, 4, 12, 1, 1) == parent
        and isinstance(call, bytes)
        and bool(call)
    )


def launched(steps: dict[int, tuple[int, bytes]], before: int, child: bytes) -> bool:
    """Whether an earlier `invoke_subagent` call's typed result created `child`."""
    for index in range(1, before):
        kind, payload = steps.get(index, (None, b""))
        planner, request = steps.get(index - 1, (None, b""))
        if kind != _GENERIC or planner != _PLANNER_RESPONSE:
            continue
        call = field(payload, 5, 4, 1)
        response = field(request, 20)
        calls = fields(response).get(7, []) if isinstance(response, bytes) else []
        if (
            isinstance(call, bytes)
            and bool(call)
            and call.isascii()
            and len(calls) == 1
            and field(calls[0], 1) == call
            and field(calls[0], 2) == b"invoke_subagent"
            and field(payload, 140, 2, 3, 9, 5, 1) == child
            and field(payload, 140, 2, 6, 2, 2, 1) == child
        ):
            return True
    return False


def report(
    steps: dict[int, tuple[int, bytes]], index: int, owner: str, row: dict[str, object]
) -> tuple[str, str] | None:
    """The report and child id of a typed idle notice from a child this conversation launched.

    Stock writes the child's most recent response after a fixed prefix that names the
    typed child id. Any other sender, recipient, kind or wording is not a report. The
    transcript row must frame the same body, so the record is fixed by the transcript;
    the database only proves who sent it.
    """
    kind, payload = steps[index]
    message = field(payload, 114, 4) if kind == _SYSTEM_MESSAGE else None
    if not isinstance(message, bytes):
        return None
    child, body = field(message, 12, 4), field(message, 4)
    if (
        field(message, 3) != b"system"
        or field(message, 2) != owner.encode()
        or field(message, 12, 5) != _IDLE_NOTICE
        or field(message, 12, 6) != owner.encode()
        or not isinstance(child, bytes)
        or not isinstance(body, bytes)
    ):
        return None
    try:
        sender = uuid(child.decode())
        notice = body.decode()
    except (ArchiveError, UnicodeDecodeError):
        return None
    prefix = _IDLE_PREFIX.format(sender)
    text = notice.removeprefix(prefix)
    if (
        not notice.startswith(prefix)
        or not text.strip()
        or row.get("content") != _SYSTEM_FRAME.format(row.get("created_at"), notice)
        or not launched(steps, index, child)
    ):
        return None
    return text, sender


def request_body(content: str) -> str | None:
    opening, closing_tag = "<USER_REQUEST>", "</USER_REQUEST>"
    if (
        not content.startswith(opening + "\n")
        or content.count(opening) != 1
        or content.count(closing_tag) != 1
    ):
        return None
    body, sep, tail = content[len(opening) + 1 :].partition("\n" + closing_tag)
    reserved = {
        "<ADDITIONAL_METADATA>",
        "</ADDITIONAL_METADATA>",
        "<USER_SETTINGS_CHANGE>",
        "</USER_SETTINGS_CHANGE>",
    }
    if not sep or any(line in reserved for line in body.splitlines()):
        return None
    for tag in ("ADDITIONAL_METADATA", "USER_SETTINGS_CHANGE"):
        start, end = f"\n<{tag}>\n", f"\n</{tag}>"
        if tail.startswith(start):
            _, sep, tail = tail[len(start) :].partition(end)
            if not sep:
                return None
    return None if tail else body


def project(row: dict[str, object], index: int, speaker: ArchiveRole | None) -> ArchiveEvent:
    source, kind = row.get("source"), row.get("type")
    if type(source) is not str or len(source) > 256:
        source = None
    if type(kind) is not str or len(kind) > 256:
        kind = None
    content = row.get("content")
    body = None
    role: ArchiveRole = "unknown"
    # A failed, cancelled or background step stays non-DONE after later steps exist.
    # Only a finished step carries a body.
    if isinstance(content, str) and row.get("status") == "DONE":
        explicit = (source, kind) == ("USER_EXPLICIT", "USER_INPUT")
        if speaker is not None and explicit and row.keys() <= _COMMON:
            body = request_body(content)
            role = speaker
        elif (source, kind) == ("MODEL", "PLANNER_RESPONSE") and row.keys() <= _PLANNER:
            body = content
            role = "assistant"
    return event(
        f"step:{index}",
        turn_id=None,
        parent_id=None,
        role="unknown" if body is None else role,
        kind="gap" if body is None else "text",
        body="" if body is None else body,
        attributes={"reason": "unsupported"} if body is None else {},
        occurred_at=timestamp(row.get("created_at")),
        original=[source, kind, body],
    )


@dataclass
class Scan:
    page: ArchiveRead | ArchiveCapture | None
    head: str | None
    created: datetime | None
    complete: bool
    file_version: tuple[int, ...] | None
    digest: bytes


def transcript(root: Path, identifier: str) -> Path:
    return root / "brain" / identifier / ".system_generated/logs/transcript_full.jsonl"


def empty_before_log(root: Path, identifier: str) -> bool:
    """Stock creates the brain and an empty database before writing its first input."""
    brain = root / "brain" / identifier
    return (
        brain.is_dir()
        and brain.resolve() == brain
        and not os.path.lexists(brain / ".system_generated")
        and native_count(root, identifier) == (0, True)
    )


def scan(
    root: Path,
    source: Source,
    *,
    capture: bool,
    after: str | None = None,
    checkpoint: str | None = None,
    with_page: bool = True,
) -> Scan:
    if capture and not source.top_level:
        raise ArchiveError("unsupported")
    path = transcript(root, source.item.native_id)
    boundary = checkpoint if checkpoint is not None else after
    found = boundary is None
    entries: list[ArchiveEntry] = []
    proof = hashlib.sha256()
    count = rows = 0
    head = created = None
    complete = source.idle
    held: dict[str, object] | None = None
    steps: dict[int, tuple[int, bytes]] | None = None
    stored = native_count(root, source.item.native_id)
    try:
        if path.resolve(strict=True) != path:
            raise ArchiveError("source_conflict")
        with path.open("rb") as stream:
            before = version(os.fstat(stream.fileno()))
            while stream.tell() < before[2]:
                row = record(stream)
                if row is None:
                    complete = False
                    break
                index = row.get("step_index")
                if type(index) is not int or index != rows:
                    raise ArchiveError("source_conflict")
                if rows >= MAX_ARCHIVE_EVENTS:
                    raise ArchiveError("event_too_large")
                rows += 1
                # A failed, cancelled or background step stays non-DONE after later
                # steps exist, so it is history once a later row follows it. At the
                # tail it may still be written, so it stays outside the cut.
                ready = [] if held is None else [held]
                held = None
                if string(row.get("status"), limit=256) == "DONE":
                    ready.append(row)
                else:
                    held = row
                for row in ready:
                    # A named primary's launch brief keeps its exact text, but nothing
                    # native proves whether a human or a caller's machine wrote it.
                    speaker: ArchiveRole | None = None
                    if source.top_level and not source.named:
                        speaker = "owner"
                    elif source.top_level and count == 0:
                        speaker = "unknown"
                    native = project(row, count, speaker)
                    # The native index is positional. Bind its prefix so a rewritten
                    # activation step cannot silently match an older exclusive cut.
                    proof.update(bytes.fromhex(native.native_digest))
                    head = f"{native.native_event_id}:{proof.hexdigest()}"
                    native = replace(native, native_event_id=head)
                    if count == 0:
                        created = native.occurred_at
                    found |= head == boundary
                    if with_page and found and len(entries) < ARCHIVE_PAGE_EVENTS + 2:
                        entry: ArchiveEntry = native
                        if capture and (row.get("source"), row.get("type"), row.get("status")) == (
                            "SYSTEM",
                            "SYSTEM_MESSAGE",
                            "DONE",
                        ):
                            # Only the typed database says who sent a system message.
                            if steps is None:
                                steps = native_steps(root, source.item.native_id)
                            if count not in steps:
                                raise ArchiveBoundaryUncertain()
                            try:
                                delivered = report(steps, count, source.item.native_id, row)
                            except ArchiveError:
                                delivered = None
                            entry = occurrence(native)
                            if delivered is not None:
                                text, sender = delivered
                                speech = utterance(
                                    native,
                                    conversation=source.item.native_id,
                                    role="peer",
                                    kind="report",
                                    body=text,
                                    source_key=0,
                                    ordinal=0,
                                    sender_id=sender,
                                )
                                evidence = ["agy.idle_notice", sender]
                                entry = occurrence(native, (speech,), evidence)
                        elif capture:
                            entry = occurrence(native)
                        entries.append(entry)
                    count += 1
            complete &= held is None
            # A held tail is outside the cut, as it may precede its database step. The
            # count and close must hold across the whole transcript read.
            if (
                version(path.stat()) != before
                or rows - (held is not None) > stored[0]
                or native_count(root, source.item.native_id) != stored
            ):
                raise ArchiveBoundaryUncertain()
    except FileNotFoundError:
        if (
            rows
            or not source.idle
            or stored != (0, True)
            or not empty_before_log(root, source.item.native_id)
        ):
            raise ArchiveError("unavailable") from None
        before = None
    except OSError:
        raise ArchiveError("unavailable") from None
    # Complete only when the database's last execution closed at the transcript's end.
    complete &= stored == (count, True)
    page = select(
        entries,
        after=after,
        checkpoint=checkpoint,
        caught_up=complete,
        observed_at=datetime.now(UTC),
        capture=capture,
    )
    return Scan(page, head, created, complete, before, proof.digest())


def source_for(root: Path, native_id: str) -> Source:
    source = sources(root, uuid(native_id)).get(native_id)
    if source is None:
        raise ArchiveMissing()
    return source


def inventory(home: ArchiveHome, *, with_heads: bool, capture: bool) -> ArchiveInventory:
    root = store(home)
    before = sources(root)
    items = []
    versions = {}
    for source in before.values():
        item = source.item
        proof: ArchiveErrorCode | None = None
        if capture and source.child:
            try:
                item = replace(item, worker=worker(root, source))
            except ArchiveError as error:
                proof = cast(ArchiveErrorCode, error.code)
        if with_heads and proof is not None:
            item = replace(item, head_error=proof)
        elif with_heads and not item.worker:
            try:
                result = scan(root, source, capture=capture, with_page=False)
                if not result.complete:
                    raise ArchiveError("unavailable")
                item = replace(item, head_event_id=result.head, created_at=result.created)
                versions[item.native_id] = result.file_version
            except ArchiveError as error:
                item = replace(item, head_error=cast(ArchiveErrorCode, error.code))
        items.append(item)
    complete = True
    if with_heads:
        after = sources(root)
        complete = before.keys() == after.keys()
        for i, item in enumerate(items):
            previous, current = before[item.native_id], after.get(item.native_id)
            changed = False
            if item.native_id in versions:
                try:
                    observed = versions[item.native_id]
                    if observed is None:
                        changed = not empty_before_log(root, item.native_id)
                    else:
                        changed = version(transcript(root, item.native_id).stat()) != observed
                except (OSError, ArchiveError):
                    changed = True
            if changed or previous != current:
                items[i] = replace(item, head_event_id=None, head_error="unavailable")
                if (
                    current is None
                    or (previous.top_level, previous.named) != (current.top_level, current.named)
                    or (previous.item.parent_native_id != current.item.parent_native_id)
                ):
                    complete = False
    return ArchiveInventory(tuple(items), None, complete, datetime.now(UTC))


def head(home: ArchiveHome, native_id: str, *, capture: bool) -> ArchiveHead:
    root = store(home)
    source = source_for(root, native_id)
    result = scan(root, source, capture=capture, with_page=False)
    if not result.complete or source_for(root, native_id) != source:
        raise ArchiveError("unavailable")
    return ArchiveHead(result.head, datetime.now(UTC))


def read(
    home: ArchiveHome, native_id: str, *, after: str | None, checkpoint: str | None, capture: bool
) -> ArchiveRead | ArchiveCapture:
    root = store(home)
    source = source_for(root, native_id)
    result = scan(root, source, capture=capture, after=after, checkpoint=checkpoint)
    if source_for(root, native_id) != source:
        raise ArchiveBoundaryUncertain()
    if result.page is not None:
        return result.page
    second = scan(root, source, capture=capture, after=after, checkpoint=checkpoint)
    if (
        second.page is not None
        or second.file_version != result.file_version
        or second.digest != result.digest
        or source_for(root, native_id) != source
    ):
        raise ArchiveBoundaryUncertain()
    raise ArchiveError("history_changed" if checkpoint is not None else "activation_boundary_lost")
