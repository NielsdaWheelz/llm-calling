"""Temporary: the agy archive's step count and closure come from the conversation database.

Live cases copy the authorized specimen records from the real home unmodified (transcript
bytes, conversation database by sqlite backup, the codec's summary columns as they are now).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from provider_runtime.agent_runtime import _antigravity_archive as agy
from provider_runtime.agent_runtime.archive import (
    ArchiveBoundaryUncertain,
    ArchiveCapture,
    ArchiveError,
    ArchiveHome,
    ArchiveRead,
)

REAL = Path.home() / ".gemini/antigravity-cli"
PARENT = "bc525ee2-ce3d-4caf-9177-4c8483186ba9"
CHILD = "003cee3c-5706-463f-aca9-29f64ac9586e"
ORDINARY = "5a137f49-c804-4b96-b114-389e9eafe05f"
# Reviewed capture ids of the parent (capture-review-green, transcript e516f857…).
PARENT_IDS = [
    "step:0:c856a9d1af49040a78d8572dc7488c55ebb298c7d9545cc1c493a9a6685fb70e",
    "step:1:c02bb502b4b9242417d913879a3937fdea0e12a2da8ce6f19bb402d0d6afb895",
    "step:2:6eba0732ece71edff4b9d286bcc84258e0e6d7165f745f768e3190669f79ed73",
    "step:3:c4a23e4980246839cc22b471f7c14c0067fe7bd0399ccc3576b969055fdfb83a",
    "step:4:38bf7811c625fedca3ad44b6d68581f65d86252cc99d7d5617de737ef283f481",
    "step:5:7f3ec909ad7a8d26456806b261aa57be9a9af2891e8b1d7349ff27df902611bb",
]
COLUMNS = (
    "conversation_id, parent_conversation_id, step_count, last_modified_time, status,"
    " not_fully_idle, nesting_depth, source, agent_name"
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ArchiveHome:
    # The real store pins the installed stock binary; the sample stands in for it.
    store = tmp_path / "antigravity-cli"
    monkeypatch.setattr(agy, "store", lambda _: store)
    store.mkdir()
    with closing(sqlite3.connect(store / "conversation_summaries.db")) as db:
        db.executescript(
            """
            CREATE TABLE conversation_summaries (
                conversation_id text PRIMARY KEY, parent_conversation_id text, step_count integer,
                last_modified_time text, status text, not_fully_idle numeric,
                nesting_depth integer, source text, agent_name text);
            CREATE TABLE conversation_parents (conversation_id text, parent_id text);
            CREATE TABLE conversations_fts (conversation_id text, chunk_index integer,
                archived integer);
            CREATE TABLE search_schema_version (version integer);
            INSERT INTO search_schema_version VALUES (3);
            """
        )
    return ArchiveHome("antigravity", tmp_path)


def root(home: ArchiveHome) -> Path:
    return home.state_root / "antigravity-cli"


def copy_live(home: ArchiveHome, cid: str) -> tuple:
    if not (REAL / "conversations" / f"{cid}.db").exists():
        pytest.skip("authorized specimen not on this host")
    with closing(
        sqlite3.connect(f"file:{REAL / 'conversation_summaries.db'}?mode=ro", uri=True)
    ) as db:
        row = db.execute(
            f"SELECT {COLUMNS} FROM conversation_summaries WHERE conversation_id = ?", (cid,)
        ).fetchone()
    with closing(sqlite3.connect(root(home) / "conversation_summaries.db")) as db:
        db.execute(
            f"INSERT INTO conversation_summaries ({COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?)", row
        )
        db.commit()
    logs = root(home) / "brain" / cid / ".system_generated/logs"
    logs.mkdir(parents=True)
    shutil.copyfile(
        REAL / "brain" / cid / ".system_generated/logs/transcript_full.jsonl",
        logs / "transcript_full.jsonl",
    )
    (root(home) / "conversations").mkdir(exist_ok=True)
    source = REAL / "conversations" / f"{cid}.db"
    with (
        closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as live,
        closing(sqlite3.connect(root(home) / "conversations" / f"{cid}.db")) as copy,
    ):
        live.backup(copy)
    return row


def test_regressed_live_parent_has_its_reviewed_head_and_capture(home: ArchiveHome) -> None:
    parent, child = copy_live(home, PARENT), copy_live(home, CHILD)
    # The observed regression: the summary counts are below the six and four native steps.
    assert (parent[2], child[2]) == (3, 0)
    inventory = agy.inventory(home, with_heads=True, capture=True)
    items = {item.native_id: item for item in inventory.conversations}
    assert inventory.complete
    assert items[PARENT].head_event_id == PARENT_IDS[-1] and items[PARENT].head_error is None
    assert items[CHILD].worker and items[CHILD].head_event_id is None
    page = agy.read(home, PARENT, after=None, checkpoint=None, capture=True)
    assert isinstance(page, ArchiveCapture) and page.caught_up and page.next is None
    assert [o.native_event_id for o in page.occurrences] == PARENT_IDS
    records = [r for o in page.occurrences for r in o.records]
    assert len({r.native_event_id for r in records}) == len(records)
    peers = [r for r in records if r.role == "peer"]
    assert len(peers) == 1 and peers[0].native_event_id.startswith("delivery:")
    assert peers[0].native_event_id == (
        "delivery:cc1159716eb463a04627762bc7afcf38c7be7a88aeaa09d1d4c43411e4d26105"
    )
    assert all(r.role != "owner" for r in records)
    with pytest.raises(ArchiveError):
        agy.read(home, CHILD, after=None, checkpoint=None, capture=True)


def test_ordinary_live_source_keeps_its_head(home: ArchiveHome) -> None:
    copy_live(home, ORDINARY)
    assert agy.head(home, ORDINARY, capture=True).head_event_id.startswith("step:5:962fc66d")


# synthetic strictness ------------------------------------------------------------------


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


CID = "5a137f49-0000-4000-8000-000000000003"
RUN = "9a7cbd9f-2dac-4914-ba65-768fcd497bf9"


def synthetic(
    home: ArchiveHome,
    *,
    rows: int = 2,
    steps: int = 2,
    close: tuple[int, int] | None = (4, 1),
    execution: str = RUN,
    summary: int = 2,
) -> None:
    with closing(sqlite3.connect(root(home) / "conversation_summaries.db")) as db:
        db.execute(
            f"INSERT OR REPLACE INTO conversation_summaries ({COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                CID,
                "",
                summary,
                "2026-12-05 09:44:17+00:00",
                "CASCADE_RUN_STATUS_IDLE",
                0,
                0,
                "",
                "",
            ),
        )
        db.commit()
    logs = root(home) / "brain" / CID / ".system_generated/logs"
    logs.mkdir(parents=True, exist_ok=True)
    lines = [
        {
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "content": "<USER_REQUEST>\nhello\n</USER_REQUEST>",
        },
        {"source": "MODEL", "type": "PLANNER_RESPONSE", "content": "hi"},
    ] * 4
    text = "".join(
        json.dumps({"created_at": "2026-12-05T09:44:00Z", **row, "step_index": i, "status": "DONE"})
        + "\n"
        for i, row in enumerate(lines[:rows])
    )
    (logs / "transcript_full.jsonl").write_text(text)
    (root(home) / "conversations").mkdir(exist_ok=True)
    path = root(home) / "conversations" / f"{CID}.db"
    path.unlink(missing_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.executescript(
            """
            PRAGMA user_version = 1;
            CREATE TABLE trajectory_meta (trajectory_id text PRIMARY KEY, cascade_id text,
                trajectory_type integer, source integer);
            CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer, status integer,
                metadata blob, step_payload blob);
            CREATE TABLE executor_metadata (idx integer PRIMARY KEY, data blob);
            """
        )
        db.execute("INSERT INTO trajectory_meta VALUES ('t', ?, 4, 17)", (CID,))
        for i in range(steps):
            db.execute("INSERT INTO steps VALUES (?, 15, 3, ?, x'')", (i, pb((12, RUN))))
        if close is not None:
            data = pb((1, close[0]), (3, close[1]), (9, execution))
            db.execute("INSERT INTO executor_metadata VALUES (0, ?)", (data,))
        db.commit()


def head_of(home: ArchiveHome) -> tuple[str | None, str | None]:
    items = agy.inventory(home, with_heads=True, capture=False).conversations
    return items[0].head_event_id, items[0].head_error


def test_closed_execution_at_last_step_supplies_head_whatever_the_summary_count(
    home: ArchiveHome,
) -> None:
    for summary in (0, 2, 7):
        synthetic(home, summary=summary)
        assert head_of(home)[0] is not None
    synthetic(home, close=(2, 1))  # a cancelled close is also a close
    assert head_of(home)[0] is not None


@pytest.mark.parametrize(
    "shape",
    [
        {"close": None},  # running: no executor row yet
        {"close": (1, 1)},  # an unclosed execution state
        {"close": (4, 0)},  # closed before the last step
        {"execution": "00000000-0000-4000-8000-000000000000"},  # another execution's close
        {"rows": 1},  # transcript behind the database
    ],
)
def test_unproven_close_or_lagging_transcript_has_no_head(home: ArchiveHome, shape: dict) -> None:
    synthetic(home, **shape)
    assert head_of(home) == (None, "unavailable")
    page = agy.read(home, CID, after=None, checkpoint=None, capture=False)
    assert isinstance(page, ArchiveRead) and not page.caught_up


def test_transcript_ahead_of_the_database_is_uncertain(home: ArchiveHome) -> None:
    synthetic(home, rows=3, steps=2, summary=3)
    assert head_of(home) == (None, "unavailable")
    with pytest.raises(ArchiveBoundaryUncertain):
        agy.read(home, CID, after=None, checkpoint=None, capture=False)


def test_database_changing_during_the_scan_is_uncertain(
    home: ArchiveHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    synthetic(home)
    real = agy.native_count
    calls = iter(range(100))

    def moving(root: Path, identifier: str):
        count, closed = real(root, identifier)
        return (count + next(calls), closed)

    monkeypatch.setattr(agy, "native_count", moving)
    with pytest.raises(ArchiveBoundaryUncertain):
        agy.read(home, CID, after=None, checkpoint=None, capture=False)


def test_missing_conversation_database_is_unavailable(home: ArchiveHome) -> None:
    synthetic(home)
    (root(home) / "conversations" / f"{CID}.db").unlink()
    assert head_of(home) == (None, "unavailable")


def test_idle_empty_conversation_is_complete_without_a_head(home: ArchiveHome) -> None:
    # Both records present: a validated database with no step and no executor row, and an
    # empty, complete transcript, under an idle summary.
    synthetic(home, rows=0, steps=0, close=None, summary=0)
    inventory = agy.inventory(home, with_heads=True, capture=True)
    assert inventory.complete
    assert head_of(home) == (None, None)
    assert agy.head(home, CID, capture=True).head_event_id is None
    page = agy.read(home, CID, after=None, checkpoint=None, capture=True)
    assert isinstance(page, ArchiveCapture) and page.caught_up and page.occurrences == ()


@pytest.mark.parametrize("damage", ["open_executor", "no_transcript", "truncated", "no_database"])
def test_unproven_empty_conversation_stays_pending(home: ArchiveHome, damage: str) -> None:
    synthetic(home, rows=0, steps=0, close=(1, 0) if damage == "open_executor" else None, summary=0)
    logs = root(home) / "brain" / CID / ".system_generated/logs/transcript_full.jsonl"
    if damage == "no_transcript":
        logs.unlink()
    if damage == "truncated":
        logs.write_text('{"step_index": 0, "status": "DO')
    if damage == "no_database":
        (root(home) / "conversations" / f"{CID}.db").unlink()
    assert head_of(home) == (None, "unavailable")
