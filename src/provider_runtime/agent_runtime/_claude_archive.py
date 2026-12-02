"""Claude's persisted JSONL originals, including child transcripts and branches."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, cast

from ._archive_codec import (
    MAX_ARCHIVE_EVENTS,
    ArchiveEntry,
    bounded,
    canonical,
    confirm_missing,
    event,
    event_pairs,
    memory_attributes,
    object_value,
    occurrence,
    select,
    string,
    text,
    timestamp,
)
from ._claude_deliveries import ClaudeDeliveries
from ._claude_guidance import retained_guidance
from ._limits import _MAX_MESSAGE_BYTES
from .archive import (
    MEMORY_TOOL_NAMES,
    ArchiveBoundaryUncertain,
    ArchiveCapture,
    ArchiveConversation,
    ArchiveError,
    ArchiveErrorCode,
    ArchiveEvent,
    ArchiveHead,
    ArchiveHome,
    ArchiveInventory,
    ArchiveMissing,
    ArchiveOccurrence,
    ArchiveRead,
)

MAX_ARCHIVE_RECORD_BYTES = 16 * 1024 * 1024
MAX_TOOL_RESULT_PROJECTION_BYTES = 8 * 1024 * 1024

# These records describe native UI/provider bookkeeping. They are not conversation
# evidence or replacement history. Unknown persisted records with UUIDs become gaps.
_BOOKKEEPING = frozenset(
    (
        "file-history-snapshot",
        "queue-operation",
        "custom-title",
        "agent-name",
        "agent-color",
        "slug",
        "tag",
        "last-prompt",
        "pr-link",
        "progress",
        "atis-latch",
        "cost-state",
        "mode",
        "api-request-shape",
        "api-request-blob",
        "api-request",
        "tools-used",
        "permission-mode",
        "session-owner",
        "ai-title",
        "file-history-delta",
        "artifact-comment-monitor",
        "artifact-autoreact-ledger",
        "frame-link",
        "relocated",
        "worktree-state",
        "bridge-session",
    )
)


@dataclass(frozen=True, slots=True)
class Transcript:
    path: Path
    parent: str | None
    workflow: bool
    agent_id: str | None


def record(stream: BinaryIO) -> dict[str, object] | None:
    line = stream.readline(MAX_ARCHIVE_RECORD_BYTES + 1)
    if len(line) > MAX_ARCHIVE_RECORD_BYTES:
        raise ArchiveError("event_too_large")
    if not line.endswith(b"\n"):
        return None
    try:
        native = object_value(json.loads(line))
    except (ValueError, UnicodeError):
        raise ArchiveError("unsupported") from None
    bounded(native, max_bytes=MAX_ARCHIVE_RECORD_BYTES)
    return native


def bookkeeping(
    native: dict[str, object], kind: str, *, session: str, agent_id: str | None
) -> bool:
    if kind in _BOOKKEEPING:
        return True
    if kind not in ("data-flow-records", "data-flow-incomplete", "derived-from"):
        return False
    version = native.get("v")
    if type(version) is not int or version != 1 or native.get("sessionId") != session:
        return False
    fields = {"type", "v", "sessionId"}
    if kind == "derived-from":
        return (
            agent_id is None
            and native.keys() == fields | {"sessions"}
            and native["sessions"]
            == [{"type": "claude_code_session", "id": session, "via": "compact"}]
        )
    if agent_id is not None:
        if native.get("agentId") != agent_id:
            return False
        fields.add("agentId")
    array_key = "codes" if kind == "data-flow-incomplete" else "records"
    fields.add(array_key)
    if array_key == "records" and "snapshot" in native:
        if type(native["snapshot"]) is not bool:
            return False
        fields.add("snapshot")
    return native.keys() == fields and isinstance(native[array_key], list)


def files(home: ArchiveHome) -> dict[str, Transcript]:
    projects = home.state_root / "projects"
    if not home.state_root.is_dir():
        raise ArchiveError("unavailable")
    result: dict[str, Transcript] = {}
    try:
        for path in projects.rglob("*.jsonl"):
            parts = path.relative_to(projects).parts
            workflow_run = (
                parts[4] if len(parts) == 6 and parts[2:4] == ("subagents", "workflows") else None
            )
            workflow = workflow_run is not None
            if workflow and path.name == "journal.jsonl":
                continue
            parent = None
            agent_id = None
            identifier = path.stem
            if len(parts) == 2:
                pass
            elif (len(parts) == 4 and parts[2] == "subagents" or workflow) and (
                path.stem.startswith("agent-")
            ):
                identifier = path.stem.removeprefix("agent-")
                agent_id = identifier
                parent = parts[1]
                if workflow:
                    with path.open("rb") as stream:
                        header = record(stream)
                    if header is None:
                        raise ArchiveError("unavailable")
                    if header.get("type") != "user" or header.get("isSidechain") is not True:
                        raise ArchiveError("unsupported")
                    if string(header.get("agentId"), limit=256) != identifier:
                        raise ArchiveError("source_conflict")
                    # Native resume can move this directory into another session.
                    # The retained message, not its current folder, owns parentage.
                    parent = string(header.get("sessionId"), limit=256)
                    identifier = f"workflow/{workflow_run}/{agent_id}"
            else:
                raise ArchiveError("unsupported")
            string(identifier, limit=256)
            if identifier in result:
                raise ArchiveError("source_conflict")
            result[identifier] = Transcript(path, parent, workflow, agent_id)
            if len(result) > MAX_ARCHIVE_EVENTS:
                raise ArchiveError("event_too_large")
    except OSError:
        raise ArchiveError("unavailable") from None
    return result


def marked(home: ArchiveHome, identifier: str, transcript: Transcript) -> bool:
    root_id = transcript.parent or identifier
    return (home.state_root / ".provider-runtime" / "archive-internal" / root_id).is_file()


def file_version(path: Path) -> tuple[int, int]:
    try:
        metadata = path.stat()
    except OSError:
        raise ArchiveError("unavailable") from None
    return metadata.st_size, metadata.st_mtime_ns


def worker(transcript: Transcript) -> bool:
    if transcript.workflow:
        return True  # files() already proved the native first-message marker.
    session = transcript.parent
    if session is None or transcript.agent_id is None:
        return False
    try:
        with transcript.path.open("rb") as stream:
            while (header := record(stream)) is not None:
                kind = string(header.get("type"), limit=256)
                if not bookkeeping(header, kind, session=session, agent_id=transcript.agent_id):
                    break
    except (OSError, ArchiveError):
        # A directory does not prove worker lineage. Unreadable transcripts
        # still have a normal inventory identity and the usual head error.
        return False
    if header is None:
        return False
    if header.get("type") == "fork-context-ref":
        reference = fork_reference(header)
        matches = (
            reference["agentId"] == transcript.agent_id and reference["parentSessionId"] == session
        )
    elif header.get("type") in ("user", "assistant") and header.get("isSidechain") is True:
        matches = (
            string(header.get("agentId"), limit=256) == transcript.agent_id
            and string(header.get("sessionId"), limit=256) == session
        )
    else:
        return False
    if not matches:
        raise ArchiveError("source_conflict")
    return True


def worker_inventory(transcript: Transcript) -> tuple[bool, ArchiveErrorCode | None]:
    try:
        return worker(transcript), None
    except ArchiveError as error:
        return False, cast(ArchiveErrorCode, error.code)


def inventory(home: ArchiveHome, *, with_heads: bool, capture: bool) -> ArchiveInventory:
    before = files(home)
    items: list[ArchiveConversation] = []
    stats: dict[str, tuple[int, int]] = {}
    worker_proofs: dict[str, tuple[bool, ArchiveErrorCode | None]] = {}
    complete = True
    try:
        for identifier, transcript in sorted(before.items()):
            path = transcript.path
            metadata = path.stat()
            stats[identifier] = (metadata.st_size, metadata.st_mtime_ns)
            internal = marked(home, identifier, transcript)
            parent = transcript.parent
            created = datetime.fromtimestamp(metadata.st_ctime, UTC)
            updated = datetime.fromtimestamp(metadata.st_mtime, UTC)
            proof = worker_inventory(transcript) if capture and not internal else (False, None)
            worker_proofs[identifier] = proof
            item = ArchiveConversation(
                identifier,
                created,
                updated,
                False,
                internal,
                relation="child" if parent else None,
                parent_native_id=parent,
                worker=proof[0],
                head_error=proof[1],
            )
            if with_heads and not (internal or item.worker or item.head_error is not None):
                try:
                    head_id, cwd, native_created = stable_head(home, identifier, transcript)
                    item = replace(
                        item,
                        working_directory=cwd,
                        created_at=native_created or created,
                        head_event_id=head_id,
                    )
                except ArchiveError as error:
                    item = replace(item, head_error=cast(ArchiveErrorCode, error.code))
            items.append(item)
        after = files(home)
        if with_heads:
            complete = before == after
            for index, item in enumerate(items):
                transcript = after.get(item.native_id)
                if transcript is None:
                    continue
                if marked(home, item.native_id, transcript) != item.internal:
                    complete = False
                if (
                    capture
                    and not item.internal
                    and worker_inventory(transcript) != worker_proofs[item.native_id]
                ):
                    complete = False
                metadata = transcript.path.stat()
                if (
                    not (item.internal or item.worker)
                    and (metadata.st_size, metadata.st_mtime_ns) != stats[item.native_id]
                ):
                    items[index] = replace(item, head_event_id=None, head_error="unavailable")
    except OSError:
        raise ArchiveError("unavailable") from None
    return ArchiveInventory(tuple(items), None, complete if with_heads else True, datetime.now(UTC))


def stable_head(
    home: ArchiveHome, native_id: str, transcript: Transcript
) -> tuple[str | None, str | None, datetime | None]:
    if marked(home, native_id, transcript):
        raise ArchiveError("unsupported")
    before = file_version(transcript.path)
    events, caught_up, cwd, created = history(home, native_id, transcript)
    if (
        not caught_up
        or file_version(transcript.path) != before
        or marked(home, native_id, transcript)
    ):
        raise ArchiveError("unavailable")
    return events[-1].native_event_id if events else None, cwd, created


def head(home: ArchiveHome, native_id: str, *, capture: bool) -> ArchiveHead:
    transcript = files(home).get(native_id)
    if transcript is None:
        raise ArchiveMissing()
    if capture and worker(transcript):
        raise ArchiveError("unsupported")
    identifier, _, _ = stable_head(home, native_id, transcript)
    return ArchiveHead(identifier, datetime.now(UTC))


def read(
    home: ArchiveHome, native_id: str, *, after: str | None, checkpoint: str | None, capture: bool
) -> ArchiveRead | ArchiveCapture:
    observed_at = datetime.now(UTC)
    transcript = files(home).get(native_id)
    if transcript is None:
        raise ArchiveMissing()
    if marked(home, native_id, transcript) or capture and worker(transcript):
        raise ArchiveError("unsupported")
    before = file_version(transcript.path)
    events, caught_up, _, _ = history(home, native_id, transcript, capture=capture)
    page = select(
        events,
        after=after,
        checkpoint=checkpoint,
        caught_up=caught_up,
        observed_at=observed_at,
        capture=capture,
    )
    if page is not None:
        return page
    first = event_pairs(events)
    del events

    def require_same_transcript() -> None:
        current = files(home).get(native_id)
        if current is None:
            raise ArchiveMissing()
        if (
            current != transcript
            or marked(home, native_id, current)
            or capture
            and worker(current)
            or file_version(current.path) != before
        ):
            raise ArchiveBoundaryUncertain()

    require_same_transcript()
    events, caught_up, _, _ = history(home, native_id, transcript, capture=capture)
    require_same_transcript()
    confirm_missing(first, events, caught_up=caught_up)
    raise ArchiveError("history_changed" if checkpoint is not None else "activation_boundary_lost")


def history(
    home: ArchiveHome,
    identifier: str,
    transcript: Transcript,
    *,
    capture: bool = False,
) -> tuple[list[ArchiveEntry], bool, str | None, datetime | None]:
    result: list[ArchiveEntry] = []
    seen: dict[str, tuple[str, str | None]] = {}
    tool_names: dict[str, str] = {}
    child_ids: dict[str, str] = {}
    previous: str | None = None
    cwd: str | None = None
    created: datetime | None = None
    caught_up = True
    path = transcript.path
    expected_session = transcript.parent or identifier
    deliveries = ClaudeDeliveries(identifier) if capture else None
    try:
        with path.open("rb") as stream:
            prefix = path.stat().st_size
            while stream.tell() < prefix:
                native = record(stream)
                if native is None:
                    caught_up = False
                    break
                kind = string(native.get("type"), limit=256)
                if bookkeeping(
                    native, kind, session=expected_session, agent_id=transcript.agent_id
                ):
                    continue
                if transcript.workflow and kind in ("user", "assistant"):
                    if native.get("isSidechain") is not True:
                        raise ArchiveError("unsupported")
                    if string(native.get("agentId"), limit=256) != transcript.agent_id:
                        raise ArchiveError("source_conflict")
                raw_id = native.get("uuid")
                if kind == "fork-context-ref":
                    reference = fork_reference(native)
                    if (
                        transcript.parent is None
                        or reference["agentId"] != transcript.agent_id
                        or reference["parentSessionId"] != expected_session
                    ):
                        raise ArchiveError("source_conflict")
                    if raw_id is None:
                        raw_id = (
                            "context:"
                            + hashlib.sha256(canonical(reference).encode("utf-8")).hexdigest()
                        )
                if raw_id is None:
                    if kind in ("summary", "system-prompt", "system_prompt"):
                        # Stable source identity for complete replacement/context records
                        # that have no native UUID; ignored diagnostics never enter it.
                        raw_id = (
                            "context:"
                            + hashlib.sha256(
                                canonical(
                                    {
                                        "type": kind,
                                        "content": native.get("content"),
                                        "summary": native.get("summary"),
                                        "leafUuid": native.get("leafUuid"),
                                    }
                                ).encode("utf-8")
                            ).hexdigest()
                        )
                    else:
                        raise ArchiveError("unsupported")
                raw_id = string(raw_id, limit=230)
                parent = string(native.get("parentUuid"), optional=True, limit=256)
                native_session = string(native.get("sessionId"), optional=True, limit=256)
                if native_session is not None and native_session != expected_session:
                    raise ArchiveError("source_conflict")
                if transcript.workflow and kind in ("user", "assistant") and native_session is None:
                    raise ArchiveError("unsupported")
                current_cwd = string(native.get("cwd"), optional=True)
                if cwd is None and current_cwd is not None:
                    cwd = current_cwd
                occurred_at = timestamp(native.get("timestamp"))
                if created is None and occurred_at is not None:
                    created = occurred_at
                values = row_events(
                    native,
                    raw_id=raw_id,
                    parent=parent,
                    occurred_at=occurred_at,
                    home=home,
                    peer=transcript.parent is not None,
                    tool_names=tool_names,
                    child_ids=child_ids,
                )
                if previous is not None and parent is not None and parent != previous and values:
                    revision = event(
                        "branch:" + raw_id,
                        turn_id=None,
                        parent_id=parent,
                        role="unknown",
                        kind="revision",
                        body="",
                        attributes={"reason": "branch"},
                        occurred_at=occurred_at,
                        original={"reason": "branch", "parent": parent, "previous": previous},
                    )
                    result.append(occurrence(revision) if capture else revision)
                if native.get("uuid") is not None:
                    previous = raw_id
                projected = deliveries.project(native, values, tool_names) if deliveries else values
                for value in projected:
                    proof = (
                        value.native_digest,
                        value.capture_digest if isinstance(value, ArchiveOccurrence) else None,
                    )
                    old = seen.get(value.native_event_id)
                    if old is None:
                        seen[value.native_event_id] = proof
                        result.append(value)
                    elif old != proof:
                        raise ArchiveError("source_conflict")
                if len(result) > MAX_ARCHIVE_EVENTS:
                    raise ArchiveError("event_too_large")
    except OSError:
        raise ArchiveError("unavailable") from None
    return result, caught_up, cwd, created


def fork_reference(native: dict[str, object]) -> dict[str, object]:
    length = native.get("contextLength")
    if type(length) is not int or length < 0:
        raise ArchiveError("unsupported")
    return {
        "type": "fork-context-ref",
        "agentId": string(native.get("agentId"), limit=256),
        "parentSessionId": string(native.get("parentSessionId"), limit=256),
        "parentLastUuid": string(native.get("parentLastUuid"), limit=256),
        "contextLength": length,
    }


def row_events(
    native: dict[str, object],
    *,
    raw_id: str,
    parent: str | None,
    occurred_at: datetime | None,
    home: ArchiveHome,
    peer: bool,
    tool_names: dict[str, str],
    child_ids: dict[str, str],
) -> list[ArchiveEvent]:
    kind = native["type"]
    values: list[ArchiveEvent] = []

    def append(
        suffix: str, role, event_kind, body: str, attributes: dict[str, object], original: object
    ):
        values.append(
            event(
                raw_id + suffix,
                turn_id=None,
                parent_id=parent,
                role=role,
                kind=event_kind,
                body=body,
                attributes=attributes,
                occurred_at=occurred_at,
                original=original,
                projection_max_bytes=(
                    MAX_TOOL_RESULT_PROJECTION_BYTES
                    if event_kind == "tool_result"
                    else _MAX_MESSAGE_BYTES
                ),
            )
        )

    if kind == "fork-context-ref":
        reference = fork_reference(native)
        append(
            "",
            "unknown",
            "context",
            "",
            {
                "context_kind": "other",
                "native_name": kind,
                "native_source_reference": canonical(reference),
                "body_retention": "reference_only",
            },
            reference,
        )
        return values
    if kind == "attachment":
        attachment = object_value(native.get("attachment"))
        attachment_kind = string(attachment.get("type"), limit=256)
        if guidance := retained_guidance(attachment):
            append(
                "",
                "host",
                "context",
                guidance,
                {
                    "context_kind": "other",
                    "native_name": attachment_kind,
                    "tool_use_id": attachment["toolUseID"],
                },
                attachment,
            )
            return values
        context_fields = {
            "environment": ("environment", ("snapshot",)),
            "prompt_snapshot": ("instructions", ("systemPrompt",)),
            "session_context": ("environment", ("context",)),
            "model": ("other", ("identity", "text")),
            "date": ("environment", ("date",)),
            "total_tokens_reminder": ("other", ("text",)),
        }
        if attachment_kind in context_fields:
            context_kind, fields = context_fields[attachment_kind]
            if any(field not in attachment for field in fields):
                raise ArchiveError("unsupported")
            if attachment_kind == "prompt_snapshot" and "contextRendering" in attachment:
                fields += ("contextRendering",)
            append(
                "",
                "unknown",
                "context",
                "",
                {
                    "context_kind": context_kind,
                    "native_name": attachment_kind,
                    "body_retention": "reference_only",
                },
                {"type": attachment_kind, **{field: attachment[field] for field in fields}},
            )
        else:
            append(
                "",
                "unknown",
                "gap",
                "",
                {"reason": "unsupported"},
                attachment,
            )
        return values
    if kind not in ("user", "assistant"):
        if kind in ("system", "summary", "system-prompt", "system_prompt"):
            subtype = string(native.get("subtype"), optional=True, limit=256)
            context_kind = (
                "compaction"
                if subtype == "compact_boundary" or kind == "summary"
                else "instructions"
                if kind in ("system-prompt", "system_prompt")
                else "other"
            )
            append(
                "",
                "unknown",
                "context",
                "",
                {
                    "context_kind": context_kind,
                    "native_name": subtype,
                    "body_retention": "reference_only",
                },
                {
                    "type": kind,
                    "subtype": subtype,
                    "content": native.get("content"),
                    "summary": native.get("summary"),
                    "compactMetadata": native.get("compactMetadata"),
                },
            )
        else:
            append("", "unknown", "gap", "", {"reason": "unsupported"}, native)
        return values
    message = object_value(native.get("message"))
    if message.get("role") != kind:
        raise ArchiveError("unsupported")
    content = message.get("content")
    if isinstance(content, str):
        blocks = [{"type": "text", "text": content}]
    elif isinstance(content, list):
        blocks = [object_value(block) for block in content]
    else:
        raise ArchiveError("unsupported")
    is_meta = native.get("isMeta", False)
    is_summary = native.get("isCompactSummary", False)
    if type(is_meta) is not bool or type(is_summary) is not bool:
        raise ArchiveError("unsupported")
    for index, block in enumerate(blocks):
        block_kind = string(block.get("type"), limit=256)
        if block_kind in ("thinking", "redacted_thinking"):
            continue
        suffix = "" if len(blocks) == 1 else f":{index}"
        if block_kind == "text":
            body = text(block.get("text"))
            if is_meta or is_summary:
                append(
                    suffix,
                    "unknown",
                    "context",
                    "",
                    {
                        "context_kind": "compaction" if is_summary else "other",
                        "native_name": None,
                        "body_retention": "reference_only",
                    },
                    {"type": kind, "isMeta": is_meta, "isCompactSummary": is_summary, "text": body},
                )
            else:
                append(
                    suffix,
                    "assistant" if kind == "assistant" else "peer" if peer else "owner",
                    "text",
                    body,
                    {},
                    {"type": kind, "text": body},
                )
        elif block_kind == "tool_use":
            call_id = string(block.get("id"), limit=256)
            name = string(block.get("name"), limit=256)
            if kind != "assistant" or "input" not in block:
                raise ArchiveError("unsupported")
            arguments = block["input"]
            tool_names[call_id] = name
            projection = {"type": block_kind, "id": call_id, "name": name, "input": arguments}
            memory_name = name.removeprefix(f"mcp__{home.memory_server}__")
            if (
                name == f"mcp__{home.memory_server}__{memory_name}"
                and memory_name in MEMORY_TOOL_NAMES
            ):
                append(
                    suffix,
                    "assistant",
                    "memory_reference",
                    "",
                    memory_attributes(memory_name, arguments, None),
                    projection,
                )
            else:
                append(
                    suffix,
                    "assistant",
                    "tool_call",
                    canonical(arguments),
                    {"native_call_id": call_id, "tool_name": name},
                    projection,
                )
        elif block_kind == "tool_result":
            call_id = string(block.get("tool_use_id"), limit=256)
            name = tool_names.get(call_id)
            if kind != "user" or name is None:
                raise ArchiveError("unsupported")
            error = block.get("is_error", False)
            if type(error) is not bool:
                raise ArchiveError("unsupported")
            output = block.get("content")
            receipt = native.get("toolUseResult")
            projection = {
                "type": block_kind,
                "tool_use_id": call_id,
                "name": name,
                "content": output,
                "is_error": error,
            }
            memory_name = name.removeprefix(f"mcp__{home.memory_server}__")
            if (
                name == f"mcp__{home.memory_server}__{memory_name}"
                and memory_name in MEMORY_TOOL_NAMES
            ):
                result = (
                    {"content": [{"type": "text", "text": output}]}
                    if isinstance(output, str)
                    else {"content": output}
                )
                append(
                    suffix,
                    "tool",
                    "memory_reference",
                    "",
                    memory_attributes(memory_name, None, result),
                    projection,
                )
            else:
                attributes = {
                    "native_call_id": call_id,
                    "outcome": "error" if error else "ok",
                    "omitted_characters": 0,
                }
                if name in ("Task", "Agent"):
                    if isinstance(receipt, dict) and receipt.get("agentId") is not None:
                        child_ids[call_id] = string(receipt["agentId"], limit=256)
                        projection["child_native_id"] = child_ids[call_id]
                    if call_id in child_ids:
                        attributes["child_native_id"] = child_ids[call_id]
                if isinstance(output, str):
                    body = output
                elif isinstance(output, list):
                    body = "\n".join(
                        text(object_value(value).get("text"))
                        for value in output
                        if object_value(value).get("type") == "text"
                    )
                elif output is None:
                    body = ""
                else:
                    raise ArchiveError("unsupported")
                append(suffix, "tool", "tool_result", body, attributes, projection)
        elif block_kind in ("image", "document"):
            source = object_value(block.get("source"))
            source_kind = source.get("type")
            reference = f"native:{raw_id}:{index}"
            if source_kind == "url":
                reference = string(source.get("url"))
            elif source_kind not in ("base64", "text", "content"):
                raise ArchiveError("unsupported")
            media = string(source.get("media_type"), optional=True, limit=256) or (
                "image/*" if block_kind == "image" else "application/octet-stream"
            )
            body = text(source.get("data")) if source_kind == "text" else ""
            availability = "full" if source_kind == "text" else "none"
            projection = {
                "type": block_kind,
                "source_type": source_kind,
                "reference": reference,
                "media_type": media,
                "text": body,
                "data": source.get("data"),
            }
            if source_kind == "content":
                if block_kind != "document":
                    raise ArchiveError("unsupported")
                body, availability, source_content = document_content(source.get("content"))
                # The exposed body is derived from this complete source. Bind it
                # once so duplicated text does not consume the native byte bound.
                del projection["text"], projection["data"]
                projection["content"] = source_content
            append(
                suffix,
                "owner" if kind == "user" and not peer else "peer" if peer else "assistant",
                "attachment",
                body,
                {"reference": reference, "media_type": media, "text_availability": availability},
                projection,
            )
        else:
            append(suffix, "unknown", "gap", "", {"reason": "unsupported"}, block)
    return values


def document_content(value: object) -> tuple[str, str, object]:
    """Expose native document text and bind every supported source block."""
    if type(value) is str:
        return value, "full", value
    if not isinstance(value, list):
        raise ArchiveError("unsupported")
    texts: list[str] = []
    blocks: list[dict[str, object]] = []
    has_images = False
    for raw in value:
        block = object_value(raw)
        kind = block.get("type")
        if kind == "text":
            body = text(block.get("text"))
            texts.append(body)
            blocks.append({"type": "text", "text": body})
        elif kind == "image":
            source = object_value(block.get("source"))
            source_kind = source.get("type")
            if source_kind == "base64":
                image_source = {
                    "type": "base64",
                    "media_type": string(source.get("media_type"), limit=256),
                    "data": text(source.get("data")),
                }
            elif source_kind == "url":
                image_source = {"type": "url", "url": string(source.get("url"))}
            else:
                raise ArchiveError("unsupported")
            blocks.append({"type": "image", "source": image_source})
            has_images = True
        else:
            raise ArchiveError("unsupported")
    availability = "partial" if has_images and texts else "none" if has_images else "full"
    return "\n".join(texts), availability, blocks
