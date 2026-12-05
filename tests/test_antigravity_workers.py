"""Private agy workers and their attributed deliveries, over a store shaped like stock 1.5.25."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from provider_runtime.agent_runtime import _antigravity_archive as agy
from provider_runtime.agent_runtime.archive import (
    ArchiveBoundaryUncertain,
    ArchiveCapture,
    ArchiveError,
    ArchiveHome,
    ArchiveRead,
)

PARENT = "bc525ee2-0000-4000-8000-000000000001"
CHILD = "003cee3c-0000-4000-8000-000000000002"
CALL = "call_9708330990930683711"
MESSAGE = "da37c9bf-eba6-49df-859d-751ab2e38707"
REPORT = "herons=7 egrets=3 tag=eb22f502"
PREFIX = "Subagent {} has gone idle. This was the subagent's most recent response: "
AT = "2026-12-05T11:55:35Z"
# Stock's transcript frame of a system message, as observed on 1.5.25.
FRAME = (
    "The following is a <SYSTEM_MESSAGE> not actually sent by the user. It is provided by the"
    " system as important information to pay attention to.\n\n<SYSTEM_MESSAGE>\n[Message]"
    " timestamp={} sender=system priority=MESSAGE_PRIORITY_HIGH content={}\n</SYSTEM_MESSAGE>"
)


def varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte, value = value & 127, value >> 7
        out.append(byte | (128 if value else 0))
        if not value:
            return bytes(out)


def pb(*fields: tuple[int, int | bytes | str]) -> bytes:
    out = b""
    for number, value in fields:
        if isinstance(value, int):
            out += varint(number << 3) + varint(value)
        else:
            data = value.encode() if isinstance(value, str) else value
            out += varint(number << 3 | 2) + varint(len(data)) + data
    return out


def user(text: str) -> tuple[dict, int, bytes]:
    row = {"source": "USER_EXPLICIT", "type": "USER_INPUT"}
    row["content"] = f"<USER_REQUEST>\n{text}\n</USER_REQUEST>"
    return row, 14, pb((1, 14), (19, pb((2, text), (3, pb((1, text))))))


def planner(text: str, call: tuple[str | bytes, str] | None = None) -> tuple[dict, int, bytes]:
    row = {"source": "MODEL", "type": "PLANNER_RESPONSE", "content": text, "model": "m"}
    calls = [(7, pb((1, call[0]), (2, call[1])))] if call else []
    return row, 15, pb((1, 15), (20, pb((1, text), *calls, (8, text))))


def launch(child: str, call: str | bytes = CALL) -> tuple[dict, int, bytes]:
    result = pb(
        (2, pb((3, pb((9, pb((5, pb((1, child))))))), (6, pb((2, pb((2, pb((1, child)))))))))
    )
    payload = pb((1, 132), (5, pb((4, pb((1, call))))), (140, result))
    return {"source": "MODEL", "type": "GENERIC", "content": "created"}, 132, payload


def notice(
    owner: str,
    child: str | bytes,
    body: str,
    *,
    framed: str | None = None,
    message_id: str = MESSAGE,
) -> tuple[dict, int, bytes]:
    message = pb(
        (1, message_id),
        (2, owner),
        (3, "system"),
        (4, body),
        (12, pb((4, child), (5, 3), (6, owner), (9, 1))),
    )
    content = FRAME.format(AT, body if framed is None else framed)
    row = {"source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": content, "created_at": AT}
    return row, 101, pb((1, 101), (114, pb((4, message))))


def instruction(owner: str, child: str, call: str = CALL) -> tuple[dict, int, bytes]:
    origin = pb((1, owner), (2, 2), (3, pb((1, call))))
    message = pb((1, MESSAGE), (2, child), (3, owner), (4, "tally"), (12, pb((1, origin), (5, 2))))
    row = {"source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": "<SYSTEM_MESSAGE>"}
    return row, 101, pb((1, 101), (114, pb((3, "agent_message"), (4, message))))


def conversation(root: Path, cid: str, steps: list[tuple[dict, int, bytes]]) -> None:
    logs = root / "brain" / cid / ".system_generated/logs"
    logs.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"created_at": "2026-12-05T11:55:27Z", **row, "step_index": i, "status": "DONE"})
        for i, (row, _, _) in enumerate(steps)
    ]
    (logs / "transcript_full.jsonl").write_text("".join(line + "\n" for line in lines))
    (root / "conversations").mkdir(exist_ok=True)
    path = root / "conversations" / f"{cid}.db"
    path.unlink(missing_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.executescript(
            """
            PRAGMA user_version = 1;
            CREATE TABLE trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text,
                trajectory_type integer, source integer);
            CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer, status integer,
                metadata blob, step_payload blob, step_format integer, error_details blob,
                task_details blob);
            """
        )
        db.execute("INSERT INTO trajectory_meta VALUES ('t', ?, 4, 17)", (cid,))
        for i, (_, kind, payload) in enumerate(steps):
            db.execute(
                "INSERT INTO steps VALUES (?, ?, 3, ?, ?, 0, NULL, NULL)",
                (i, kind, pb((12, "e")), payload),
            )
            # Step 0 of a worker is the only one its origin needs; a later step is never read.
            if cid == CHILD and i > 0:
                db.execute("UPDATE steps SET step_payload = NULL WHERE idx = ?", (i,))
        db.commit()


def summary(root: Path, cid: str, count: int, **values: object) -> None:
    with closing(sqlite3.connect(root / "conversation_summaries.db")) as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                conversation_id text PRIMARY KEY, step_count integer, last_modified_time text,
                status text, source text DEFAULT '', agent_name text DEFAULT '',
                parent_conversation_id text DEFAULT '', nesting_depth integer DEFAULT 0,
                not_fully_idle numeric DEFAULT 0);
            CREATE TABLE IF NOT EXISTS conversation_parents (conversation_id text, parent_id text);
            CREATE TABLE IF NOT EXISTS conversations_fts (
                conversation_id text, chunk_index integer, archived integer);
            CREATE TABLE IF NOT EXISTS search_schema_version (version integer);
            DELETE FROM search_schema_version; INSERT INTO search_schema_version VALUES (3);
            """
        )
        columns = {
            "conversation_id": cid,
            "step_count": count,
            "last_modified_time": "2026-12-05 11:55:40+00:00",
            "status": "CASCADE_RUN_STATUS_IDLE",
            **values,
        }
        db.execute(
            f"INSERT OR REPLACE INTO conversation_summaries ({', '.join(columns)})"
            f" VALUES ({', '.join('?' * len(columns))})",
            tuple(columns.values()),
        )
        db.commit()


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ArchiveHome:
    # The real store pins the installed stock binary; the synthetic store stands in for it.
    monkeypatch.setattr(agy, "store", lambda _: tmp_path / "antigravity-cli")
    (tmp_path / "antigravity-cli").mkdir()
    return ArchiveHome("antigravity", tmp_path)


def root(home: ArchiveHome) -> Path:
    return home.state_root / "antigravity-cli"


def family(
    home: ArchiveHome,
    *,
    body: str | None = None,
    launched: str = CHILD,
    first: tuple[dict, int, bytes] | None = None,
    call: str | bytes = CALL,
    sender: str | bytes = CHILD,
    framed: str | None = None,
    message_id: str = MESSAGE,
) -> None:
    text = PREFIX.format(CHILD) + REPORT if body is None else body
    parent = [
        user("Synthetic packets. Have field-analyst tally them."),
        planner("", (call, "invoke_subagent")),
        launch(launched, call),
        planner("waiting"),
        notice(PARENT, sender, text, framed=framed, message_id=message_id),
        planner(REPORT + " (via field-analyst)"),
    ]
    child = [first or instruction(PARENT, CHILD), planner(REPORT)]
    conversation(root(home), PARENT, parent)
    conversation(root(home), CHILD, child)
    summary(root(home), PARENT, len(parent), agent_name="field-lead")
    summary(
        root(home),
        CHILD,
        len(child),
        agent_name="field-analyst",
        parent_conversation_id=PARENT,
        nesting_depth=1,
    )


def capture(home: ArchiveHome, cid: str) -> ArchiveCapture:
    page = agy.read(home, cid, after=None, checkpoint=None, capture=True)
    assert isinstance(page, ArchiveCapture)
    return page


def test_proven_child_is_an_excluded_worker(home: ArchiveHome) -> None:
    family(home)
    items = {
        c.native_id: c for c in agy.inventory(home, with_heads=True, capture=True).conversations
    }
    child = items[CHILD]
    assert (child.worker, child.head_event_id, child.head_error) == (True, None, None)
    assert (child.relation, child.parent_native_id) == ("child", PARENT)
    assert items[PARENT].worker is False and items[PARENT].head_event_id is not None
    with pytest.raises(ArchiveError) as error:
        agy.read(home, CHILD, after=None, checkpoint=None, capture=True)
    assert error.value.code == "unsupported"


def test_parent_retains_only_the_attributed_report(home: ArchiveHome) -> None:
    family(home)
    occurrences = capture(home, PARENT).occurrences
    carrier = occurrences[4]
    assert len(carrier.records) == 1
    report = carrier.records[0]
    assert (report.role, report.kind, report.text) == ("peer", "text", REPORT)
    delivery = report.attributes["delivery"]
    assert isinstance(delivery, dict)
    assert delivery["kind"] == "report"
    # Only transcript-bound values enter the record; the database only proves them.
    assert delivery["sender_id"] == CHILD
    assert "call_id" not in delivery and "delivery_id" not in delivery
    assert delivery["carrier_event_id"] == carrier.native_event_id
    # The raw read keeps the native step content-free.
    page = agy.read(home, PARENT, after=None, checkpoint=None, capture=False)
    assert isinstance(page, ArchiveRead)
    assert (page.events[4].role, page.events[4].kind) == ("unknown", "gap")


@pytest.mark.parametrize(
    "case",
    [
        {"launched": "a1b2c3d4-0000-4000-8000-000000000009"},
        {"body": "Subagent someone else has gone idle. This was its response: " + REPORT},
        {"body": PREFIX.format(CHILD)},
        {"framed": PREFIX.format(CHILD) + "herons=8 egrets=3 tag=eb22f502"},
        {"call": "call_\u00e9"},
        {"call": b"call_\xff"},
        {"sender": b"\xff" * 36},
    ],
)
def test_unproven_notice_stays_a_gap(home: ArchiveHome, case: dict[str, Any]) -> None:
    family(home, **case)
    carrier = capture(home, PARENT).occurrences[4]
    assert [(r.role, r.kind) for r in carrier.records] == [("unknown", "gap")]


def test_parented_conversation_without_parent_instruction_is_no_worker(
    home: ArchiveHome,
) -> None:
    family(home, first=user("typed by someone"))
    items = {
        c.native_id: c for c in agy.inventory(home, with_heads=True, capture=True).conversations
    }
    assert (items[CHILD].worker, items[CHILD].head_error) == (False, "unsupported")


def test_notice_ahead_of_the_database_is_retried(home: ArchiveHome) -> None:
    family(home)
    with closing(sqlite3.connect(root(home) / "conversations" / f"{PARENT}.db")) as db:
        db.execute("DELETE FROM steps WHERE idx >= 4")
        db.commit()
    with pytest.raises(ArchiveBoundaryUncertain):
        agy.read(home, PARENT, after=None, checkpoint=None, capture=True)


def test_report_depends_on_the_transcript_alone(home: ArchiveHome) -> None:
    family(home)
    first = capture(home, PARENT).occurrences[4]
    family(home, call="call_1", message_id="00000000-0000-4000-8000-000000000003")
    second = capture(home, PARENT).occurrences[4]
    assert (second.native_event_id, second.capture_digest) == (
        first.native_event_id,
        first.capture_digest,
    )
