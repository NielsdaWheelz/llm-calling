"""Read the qualified stock agy store. Only explicit requests and visible replies carry text."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from contextlib import closing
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
def check_binary(path: Path, expected: tuple[int, ...]) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _STOCK_SHA256:
            raise ArchiveError("unsupported")
        if version(os.fstat(stream.fileno())) != expected:
            raise ArchiveError("unavailable")


def store(home: ArchiveHome) -> Path:
    # The stock installation is separate from the enrolled home and any launch wrapper.
    binary = Path.home() / ".local/bin/agy"
    try:
        check_binary(binary, version(binary.stat()))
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
    count: int
    idle: bool
    # Unparented, undelegated and from the default source. Only a top-level
    # conversation has a qualified owner.
    top_level: bool
    # A top-level conversation running a named primary agent. Only its launch brief
    # is retained, as text of an unattributed speaker: a human or a caller's machine
    # may have written it. A later input may come from someone else and is withheld.
    named: bool


def sources(root: Path, identifier: str | None = None) -> dict[str, Source]:
    """Read a single sqlite snapshot. Never select summaries, search bodies or raw blobs."""
    path = root / "conversation_summaries.db"
    where = " WHERE s.conversation_id = :id" if identifier is not None else ""
    header_filter = " AND conversation_id = :id" if identifier is not None else ""
    sql = f"""
        SELECT s.conversation_id, s.parent_conversation_id, p.parent_id,
               s.step_count, s.last_modified_time, s.status, s.not_fully_idle,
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
                    count,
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
                    or type(count) is not int
                    or count < 0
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
                    count,
                    status == "CASCADE_RUN_STATUS_IDLE" and not busy,
                    top_level,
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
    return ArchiveCapabilities("1.5.25", True, True, False, False, False)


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
    file_version: tuple[int, ...]
    digest: bytes


def transcript(root: Path, identifier: str) -> Path:
    return root / "brain" / identifier / ".system_generated/logs/transcript_full.jsonl"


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
                    count += 1
                    found |= head == boundary
                    if with_page and found and len(entries) < ARCHIVE_PAGE_EVENTS + 2:
                        entries.append(occurrence(native) if capture else native)
            complete &= held is None
            # A held tail is outside the cut, as it may precede its summary count.
            if version(path.stat()) != before or rows - (held is not None) > source.count:
                raise ArchiveBoundaryUncertain()
    except OSError:
        raise ArchiveError("unavailable") from None
    complete &= count == source.count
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
        if with_heads:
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
                    changed = (
                        version(transcript(root, item.native_id).stat()) != versions[item.native_id]
                    )
                except OSError:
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
