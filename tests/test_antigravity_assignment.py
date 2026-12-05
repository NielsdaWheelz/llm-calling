"""Agy assignment reconciliation over a synthetic store shaped like stock agy 1.5.25."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from provider_runtime.agent_runtime import _antigravity_archive
from provider_runtime.agent_runtime.antigravity_assignment import AgyClose, reconcile
from provider_runtime.agent_runtime.archive import (
    ArchiveCapture,
    ArchiveError,
    ArchiveHome,
    ArchiveRead,
)

CID = "11111111-2222-4333-8444-555555555555"
ROOT = "9a7cbd9f-2dac-4914-ba65-768fcd497bf9"
OTHER = "213697ef-0000-4000-8000-000000000001"
BRIEF = "Count the reeds.\n  Report one total."
ANSWER = "```text\ncafé  \n\n雪\n```"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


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


def user(text: str, execution: str = ROOT, *, copy: str | None = None) -> dict:
    return {"kind": "user", "text": text, "execution": execution, "copy": copy}


def planner(
    text: str, execution: str = ROOT, *, copy: str | None = None, calls: tuple[str, ...] = ()
) -> dict:
    return {"kind": "planner", "text": text, "execution": execution, "copy": copy, "calls": calls}


HOOK_DENIAL = "tool call denied by pre-tool hook: outside the frozen corpus"
NATIVE_STATUS = {"DONE": 3, "ERROR": 7, "CANCELED": 6, "RUNNING": 3}


def tool(
    execution: str = ROOT, status: str = "DONE", *, error: str | None = None, task: bool = False
) -> dict:
    return {"kind": "tool", "execution": execution, "status": status, "error": error, "task": task}


def write_store(base: Path, steps: list[dict], executions: list[tuple[int, int, str]]) -> Path:
    root = base / "antigravity-cli"
    (root / "conversations").mkdir(parents=True, exist_ok=True)
    logs = root / "brain" / CID / ".system_generated/logs"
    logs.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, step in enumerate(steps):
        row: dict[str, object] = {
            "step_index": index,
            "status": step.get("status", "DONE"),
            "created_at": "2026-12-05T09:43:47Z",
        }
        if step["kind"] == "user":
            row |= {"source": "USER_EXPLICIT", "type": "USER_INPUT"}
            row["content"] = f"<USER_REQUEST>\n{step['text']}\n</USER_REQUEST>"
        elif step["kind"] == "planner":
            row |= {"source": "MODEL", "type": "PLANNER_RESPONSE", "content": step["text"]}
            row |= {"thinking": "withheld", "model": "m"}
        elif step["kind"] == "system":
            row |= {"source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": "task finished"}
        else:
            row |= {"source": "MODEL", "type": "GENERIC", "content": "tool output"}
        rows.append(json.dumps(row) + "\n")
    (logs / "transcript_full.jsonl").write_text("".join(rows))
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
        db.execute(
            "INSERT OR REPLACE INTO conversation_summaries"
            " (conversation_id, step_count, last_modified_time, status) VALUES (?, ?, ?, ?)",
            (CID, len(steps), "2026-12-05 09:44:17+00:00", "CASCADE_RUN_STATUS_IDLE"),
        )
        db.commit()
    path = root / "conversations" / f"{CID}.db"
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
            CREATE TABLE executor_metadata (idx integer PRIMARY KEY, data blob);
            """
        )
        db.execute("INSERT INTO trajectory_meta VALUES ('t', ?, 4, 17)", (CID,))
        for index, step in enumerate(steps):
            if step["kind"] == "user":
                kind = 14
                copy = step["copy"] if step["copy"] is not None else step["text"]
                payload = pb((1, kind), (19, pb((2, step["text"]), (3, pb((1, copy))))))
            elif step["kind"] == "planner":
                kind = 15
                copy = step["copy"] if step["copy"] is not None else step["text"]
                calls = [
                    (7, pb((1, f"call_{i}"), (2, name))) for i, name in enumerate(step["calls"])
                ]
                payload = pb((1, kind), (20, pb((1, step["text"]), *calls, (8, copy))))
            elif step["kind"] == "system":
                kind, payload = 101, pb((1, 101))
            else:
                kind, payload = 132, pb((1, 132))
            status, error, task = 3, None, None
            if step["kind"] == "tool":
                status = NATIVE_STATUS[step["status"]]
                if step["error"] is not None:
                    error = pb((2, step["error"]), (3, step["error"]))
                if step["task"]:
                    task = pb((1, f"{CID}/task-{index}"))
            db.execute(
                "INSERT INTO steps VALUES (?, ?, ?, ?, ?, 0, ?, ?)",
                (index, kind, status, pb((12, step["execution"])), payload, error, task),
            )
        for index, (state, terminal, execution) in enumerate(executions):
            db.execute(
                "INSERT INTO executor_metadata VALUES (?, ?)",
                (index, pb((1, state), (2, 1), (3, terminal), (9, execution), (10, b"host"))),
            )
        db.commit()
    return root


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ArchiveHome:
    # The real store pins the installed stock binary; the synthetic store stands in for it.
    monkeypatch.setattr(_antigravity_archive, "store", lambda _: tmp_path / "antigravity-cli")
    return ArchiveHome("antigravity", tmp_path)


def close(last: str = BRIEF, *, idle: bool = True, reason: str = "NO_TOOL_CALL") -> AgyClose:
    return AgyClose(idle, reason, sha(last))


ASSIGNMENT = [user(BRIEF), planner("reading", calls=("read_file",)), tool(), planner(ANSWER)]


def test_completed_returns_exact_root_and_final(home: ArchiveHome) -> None:
    write_store(home.state_root, ASSIGNMENT, [(4, 3, ROOT)])
    result = reconcile(home, CID, sha(BRIEF), close())
    assert (result.state, result.reason, result.execution_id) == ("completed", None, ROOT)
    assert result.root is not None and result.final is not None
    assert (result.root.step_index, result.root.content) == (0, BRIEF.encode())
    assert (result.final.step_index, result.final.content) == (3, ANSWER.encode())
    assert result.root.occurrence_id.startswith("step:0:")
    assert result.final.occurrence_id.startswith("step:3:")
    assert result.steering == ()


def test_failed_tool_step_does_not_stall_history(home: ArchiveHome) -> None:
    try_read = planner("try", calls=("read_file",))
    steps = [user(BRIEF), try_read, tool(status="ERROR", error=HOOK_DENIAL), planner(ANSWER)]
    write_store(home.state_root, steps, [(4, 3, ROOT)])
    result = reconcile(home, CID, sha(BRIEF), close())
    assert result.state == "completed"
    page = _antigravity_archive.read(home, CID, after=None, checkpoint=None, capture=False)
    assert isinstance(page, ArchiveRead)
    assert [(e.role, e.kind) for e in page.events][2] == ("unknown", "gap")
    assert page.caught_up


def test_unfinished_tail_is_not_history(home: ArchiveHome) -> None:
    write_store(home.state_root, [user(BRIEF), planner("x"), tool(status="RUNNING")], [])
    page = _antigravity_archive.read(home, CID, after=None, checkpoint=None, capture=False)
    assert isinstance(page, ArchiveRead)
    assert len(page.events) == 2 and not page.caught_up
    with pytest.raises(ArchiveError):
        _antigravity_archive.head(home, CID, capture=False)


@pytest.mark.parametrize(
    ("steps", "executions", "observed", "expected"),
    [
        ([], [], close(), ("pending", "no_root_yet")),
        (ASSIGNMENT[:2], [], None, ("pending", "running")),
        (ASSIGNMENT, [(4, 3, ROOT)], None, ("pending", "awaiting_close")),
        (ASSIGNMENT, [(3, 3, ROOT)], close(), ("pending", "close_not_flushed")),
        (ASSIGNMENT, [(4, 4, ROOT)], close(), ("pending", "close_not_flushed")),
        ([user("other"), planner("x")], [(4, 1, ROOT)], close(), ("unknown", "root_mismatch")),
        (
            [user("other"), planner("x"), user(BRIEF, OTHER), planner("y", OTHER)],
            [(4, 1, ROOT), (4, 3, OTHER)],
            close(),
            ("unknown", "root_mismatch"),
        ),
        (
            [*ASSIGNMENT, user("follow-up", OTHER), planner("y", OTHER)],
            [(4, 3, ROOT), (4, 5, OTHER)],
            close("follow-up"),
            ("unknown", "other_execution"),
        ),
        (
            [*ASSIGNMENT, user("queued", OTHER)],
            [(4, 3, ROOT)],
            close(),
            ("unknown", "other_execution"),
        ),
        (ASSIGNMENT, [(4, 3, ROOT)], close(idle=False), ("unknown", "continuation_unqualified")),
        (ASSIGNMENT, [(4, 3, ROOT)], close(reason="ERROR"), ("unknown", "termination_unqualified")),
        (ASSIGNMENT, [(4, 3, ROOT)], close("human"), ("unknown", "close_mismatch")),
        (ASSIGNMENT, [(2, 3, ROOT)], close(), ("unknown", "cancelled")),
        (
            [user(BRIEF), planner(ANSWER, copy="formatted")],
            [(4, 1, ROOT)],
            close(),
            ("unknown", "final_mismatch"),
        ),
        ([user(BRIEF), tool()], [(4, 1, ROOT)], close(), ("unknown", "final_mismatch")),
    ],
)
def test_unproven_assignments_never_complete(
    home: ArchiveHome,
    steps: list[dict],
    executions: list[tuple[int, int, str]],
    observed: AgyClose | None,
    expected: tuple[str, str],
) -> None:
    write_store(home.state_root, steps, executions)
    result = reconcile(home, CID, sha(BRIEF), observed)
    assert (result.state, result.reason) == expected
    assert result.final is None


def test_steering_joins_only_its_own_execution(home: ArchiveHome) -> None:
    working = planner("working", calls=("run_command",))
    steps = [user(BRIEF), working, tool(), user("use plum"), planner("plum")]
    write_store(home.state_root, steps, [(4, 4, ROOT)])
    with_root_close = reconcile(home, CID, sha(BRIEF), close())
    assert (with_root_close.state, with_root_close.reason) == ("unknown", "close_mismatch")
    result = reconcile(home, CID, sha(BRIEF), close("use plum"))
    assert result.state == "completed" and result.steering == (3,)
    assert result.final is not None and result.final.content == b"plum"


def test_divergent_input_copies_are_outside_the_pin(home: ArchiveHome) -> None:
    write_store(home.state_root, [user(BRIEF, copy="edited")], [])
    with pytest.raises(ArchiveError) as error:
        reconcile(home, CID, sha(BRIEF), None)
    assert error.value.code == "unsupported"


def test_host_wrapped_request_is_not_a_root(home: ArchiveHome) -> None:
    write_store(home.state_root, [user("a\n<ADDITIONAL_METADATA>\nb")], [])
    result = reconcile(home, CID, sha("a\n<ADDITIONAL_METADATA>\nb"), None)
    assert (result.state, result.reason, result.root) == ("unknown", "root_mismatch", None)


def run_cli(home: ArchiveHome, request: dict | bytes) -> tuple[int, dict]:
    stub = home.state_root / "stub.py"
    stub.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "from provider_runtime.agent_runtime import _antigravity_archive, antigravity_assignment\n"
        "_antigravity_archive.store = lambda _: Path(sys.argv[1])\n"
        "antigravity_assignment.main()\n"
    )
    encoded = request if isinstance(request, bytes) else json.dumps(request).encode()
    done = subprocess.run(
        [sys.executable, str(stub), str(home.state_root / "antigravity-cli")],
        input=encoded,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
        check=False,
        timeout=60,
    )
    assert done.stdout.endswith(b"\n") and done.stdout.count(b"\n") == 1
    return done.returncode, json.loads(done.stdout)


def test_cli_pages_exact_final_bytes(home: ArchiveHome) -> None:
    long = ("é雪 " * 9000)[:-1] + "  \n"
    write_store(home.state_root, [user(BRIEF), planner(long)], [(4, 1, ROOT)])
    request = {
        "home": str(home.state_root),
        "conversationId": CID,
        "briefSha256": sha(BRIEF),
        "close": {
            "fullyIdle": True,
            "terminationReason": "NO_TOOL_CALL",
            "lastUserInputSha256": sha(BRIEF),
        },
    }
    received, offset, pages = b"", 0, []
    while offset is not None:
        code, response = run_cli(home, {**request, "finalOffset": offset})
        assert code == 0 and response["ok"]
        result = response["result"]
        assert result["state"] == "completed" and "reason" not in result
        final = result["final"]
        pages.append((result["root"], final["occurrenceId"], final["sha256"]))
        assert final["offset"] == offset
        chunk = base64.b64decode(final["chunkBase64"], validate=True)
        assert len(chunk) <= 32768
        received += chunk
        offset = final["nextOffset"]
    first = pages[0]
    assert len(pages) > 1 and all(page == first for page in pages)
    assert received == long.encode() and hashlib.sha256(received).hexdigest() == first[2]
    assert first[0] == {
        "stepIndex": 0,
        "occurrenceId": first[0]["occurrenceId"],
        "executionId": ROOT,
        "bytes": len(BRIEF.encode()),
        "sha256": sha(BRIEF),
    }


def test_cli_reports_pending_without_content(home: ArchiveHome) -> None:
    write_store(home.state_root, [user(BRIEF)], [])
    code, response = run_cli(
        home, {"home": str(home.state_root), "conversationId": CID, "briefSha256": sha(BRIEF)}
    )
    assert code == 0
    result = response["result"]
    assert (result["state"], result["reason"]) == ("pending", "running")
    assert set(result) == {"state", "reason", "conversationId", "root", "steering"}


@pytest.mark.parametrize(
    "request_value",
    [
        b'{"home":"/x","home":"/y"}',
        {"home": "relative", "conversationId": CID, "briefSha256": "0" * 64},
        {"home": "/x", "conversationId": ROOT.upper(), "briefSha256": "0" * 64},
        {"home": "/x", "conversationId": CID, "briefSha256": "0" * 64, "close": None},
        {"home": "/x", "conversationId": CID, "briefSha256": "0" * 64, "brief": "text"},
    ],
)
def test_cli_rejects_malformed_requests(home: ArchiveHome, request_value: dict | bytes) -> None:
    code, response = run_cli(home, request_value)
    assert (code, response) == (1, {"ok": False, "error": {"code": "rejected"}})


def test_cli_offset_past_final_is_rejected(home: ArchiveHome) -> None:
    write_store(home.state_root, [user(BRIEF), planner("ok")], [(4, 1, ROOT)])
    close_fields = {
        "fullyIdle": True,
        "terminationReason": "NO_TOOL_CALL",
        "lastUserInputSha256": sha(BRIEF),
    }
    request = {
        "home": str(home.state_root),
        "conversationId": CID,
        "briefSha256": sha(BRIEF),
        "close": close_fields,
        "finalOffset": 3,
    }
    assert run_cli(home, request) == (1, {"ok": False, "error": {"code": "rejected"}})


def system(execution: str = ROOT) -> dict:
    return {"kind": "system", "execution": execution}


def summary(home: ArchiveHome, **values: object) -> None:
    path = home.state_root / "antigravity-cli" / "conversation_summaries.db"
    with closing(sqlite3.connect(path)) as db:
        for column, value in values.items():
            db.execute(f"UPDATE conversation_summaries SET {column} = ?", (value,))
        db.commit()


def test_transcript_ahead_of_database_is_not_final(home: ArchiveHome) -> None:
    # The database still shows the interim reply as terminal; the transcript has more.
    write_store(home.state_root, [*ASSIGNMENT, system(OTHER), planner("real", OTHER)], [])
    transcript = home.state_root / "antigravity-cli" / "brain" / CID / ".system_generated/logs"
    full = (transcript / "transcript_full.jsonl").read_text()
    write_store(home.state_root, ASSIGNMENT, [(4, 3, ROOT)])
    (transcript / "transcript_full.jsonl").write_text(full)
    summary(home, step_count=6)
    result = reconcile(home, CID, sha(BRIEF), close())
    assert (result.state, result.reason, result.final) == ("pending", "close_not_flushed", None)


def test_busy_summary_is_not_a_close(home: ArchiveHome) -> None:
    write_store(home.state_root, ASSIGNMENT, [(4, 3, ROOT)])
    summary(home, not_fully_idle=1)
    assert reconcile(home, CID, sha(BRIEF), close()).reason == "close_not_flushed"


def test_system_message_inside_the_execution_is_unqualified(home: ArchiveHome) -> None:
    run = planner("x", calls=("run_command",))
    steps = [user(BRIEF), run, tool(status="RUNNING", task=True), system(), planner(ANSWER)]
    write_store(home.state_root, steps, [(4, 4, ROOT)])
    result = reconcile(home, CID, sha(BRIEF), close())
    assert (result.state, result.reason, result.final) == ("unknown", "step_unqualified", None)


def test_unfinished_tail_ahead_of_summary_keeps_a_readable_prefix(home: ArchiveHome) -> None:
    write_store(home.state_root, [user(BRIEF), planner("x"), tool(status="RUNNING")], [])
    summary(home, step_count=2)
    page = _antigravity_archive.read(home, CID, after=None, checkpoint=None, capture=False)
    assert isinstance(page, ArchiveRead) and len(page.events) == 2


def test_non_blob_payload_is_unsupported(home: ArchiveHome) -> None:
    write_store(home.state_root, ASSIGNMENT, [(4, 3, ROOT)])
    path = home.state_root / "antigravity-cli" / "conversations" / f"{CID}.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE steps SET step_payload = 'text' WHERE idx = 2")
        db.commit()
    with pytest.raises(ArchiveError) as error:
        reconcile(home, CID, sha(BRIEF), close())
    assert error.value.code == "unsupported"


def test_cli_output_stays_within_its_envelope(home: ArchiveHome) -> None:
    steps = [user(BRIEF)] + [user(f"s{i}") for i in range(5000)] + [planner("x" * 40000)]
    write_store(home.state_root, steps, [(4, len(steps) - 1, ROOT)])
    close_fields = {
        "fullyIdle": True,
        "terminationReason": "NO_TOOL_CALL",
        "lastUserInputSha256": sha("s4999"),
    }
    request = {
        "home": str(home.state_root),
        "conversationId": CID,
        "briefSha256": sha(BRIEF),
        "close": close_fields,
    }
    assert run_cli(home, request) == (1, {"ok": False, "error": {"code": "unsupported"}})


def test_named_primary_root_is_proved_by_both_native_copies(home: ArchiveHome) -> None:
    write_store(home.state_root, ASSIGNMENT, [(4, 3, ROOT)])
    summary(home, agent_name="skid-file-research")
    result = reconcile(home, CID, sha(BRIEF), close())
    assert result.state == "completed" and result.root is not None and result.final is not None
    assert (result.root.content, result.final.content) == (BRIEF.encode(), ANSWER.encode())
    page = _antigravity_archive.read(home, CID, after=None, checkpoint=None, capture=False)
    assert isinstance(page, ArchiveRead)
    assert (page.events[0].role, page.events[0].text) == ("unknown", BRIEF)
    assert result.root.occurrence_id == page.events[0].native_event_id


@pytest.mark.parametrize(
    "metadata",
    [
        {"agent_name": "skid-file-research", "nesting_depth": 1},
        {"agent_name": "skid-file-research", "source": "subagent"},
        {"agent_name": "skid-file-research", "parent_conversation_id": OTHER},
    ],
)
def test_nested_or_parented_named_agent_is_not_a_root(
    home: ArchiveHome, metadata: dict[str, object]
) -> None:
    write_store(home.state_root, ASSIGNMENT, [(4, 3, ROOT)])
    summary(home, **metadata)
    result = reconcile(home, CID, sha(BRIEF), close())
    assert (result.state, result.reason, result.final) == ("unknown", "root_mismatch", None)


def test_both_qualified_tools_and_hook_denials_complete(home: ArchiveHome) -> None:
    steps = [
        user(BRIEF),
        planner("a", calls=("read_file",)),
        tool(),
        planner("b", calls=("run_command",)),
        tool(status="ERROR", error="tool call denied by pre-tool hook: "),
        planner("c", calls=("read_file",)),
        tool(status="ERROR", error=HOOK_DENIAL),
        planner(ANSWER),
    ]
    write_store(home.state_root, steps, [(4, 7, ROOT)])
    result = reconcile(home, CID, sha(BRIEF), close())
    assert result.state == "completed" and result.final is not None
    assert result.final.content == ANSWER.encode()


@pytest.mark.parametrize(
    "middle",
    [
        [planner("w", calls=("write_file",)), tool()],
        [planner("m", calls=("manage_task",)), tool()],
        [planner("two", calls=("read_file", "read_file")), tool(), tool()],
        [planner("thinking aloud")],
        [planner("r", calls=("read_file",))],
        [planner("r", calls=("read_file",)), tool(status="ERROR", error="user declined")],
        [planner("r", calls=("read_file",)), tool(status="ERROR")],
        [planner("r", calls=("read_file",)), tool(status="CANCELED")],
        [planner("r", calls=("run_command",)), tool(status="RUNNING", task=True)],
        [planner("r", calls=("read_file",)), user("interleaved"), tool()],
        [tool()],
    ],
)
def test_unobserved_tool_outcomes_are_unqualified(home: ArchiveHome, middle: list[dict]) -> None:
    steps = [user(BRIEF), *middle, planner(ANSWER)]
    write_store(home.state_root, steps, [(4, len(steps) - 1, ROOT)])
    inputs = [step["text"] for step in steps if step["kind"] == "user"]
    result = reconcile(home, CID, sha(BRIEF), close(inputs[-1]))
    assert (result.state, result.reason, result.final) == ("unknown", "step_unqualified", None)


def test_final_with_a_tool_call_is_not_an_answer(home: ArchiveHome) -> None:
    steps = [user(BRIEF), planner(ANSWER, calls=("read_file",))]
    write_store(home.state_root, steps, [(4, 1, ROOT)])
    assert reconcile(home, CID, sha(BRIEF), close()).reason == "final_mismatch"


def speech(page: ArchiveRead | ArchiveCapture | None) -> list[tuple[str, str, str]]:
    if isinstance(page, ArchiveCapture):
        return [(r.role, r.kind, r.text) for o in page.occurrences for r in o.records]
    assert isinstance(page, ArchiveRead)
    return [(e.role, e.kind, e.text) for e in page.events]


@pytest.mark.parametrize("capture", [False, True])
def test_named_primary_brief_is_exact_text_of_unattributed_speaker(
    home: ArchiveHome, capture: bool
) -> None:
    # A named primary proves neither a human nor a machine author of its brief.
    write_store(home.state_root, ASSIGNMENT, [(4, 3, ROOT)])
    summary(home, agent_name="skid-file-research")
    page = _antigravity_archive.read(home, CID, after=None, checkpoint=None, capture=capture)
    assert speech(page) == [
        ("unknown", "text", BRIEF),
        ("assistant", "text", "reading"),
        ("unknown", "gap", ""),
        ("assistant", "text", ANSWER),
    ]


@pytest.mark.parametrize("capture", [False, True])
def test_ordinary_brief_stays_owner_speech(home: ArchiveHome, capture: bool) -> None:
    write_store(home.state_root, ASSIGNMENT, [(4, 3, ROOT)])
    page = _antigravity_archive.read(home, CID, after=None, checkpoint=None, capture=capture)
    assert speech(page)[0] == ("owner", "text", BRIEF)


@pytest.mark.parametrize("capture", [False, True])
def test_named_primary_later_input_stays_withheld(home: ArchiveHome, capture: bool) -> None:
    # Only the launch brief of a named primary is qualified. A later input may come
    # from someone other than the brief's author.
    steps = [user(BRIEF), planner("x"), user("again"), planner(ANSWER)]
    write_store(home.state_root, steps, [(4, 3, ROOT)])
    summary(home, agent_name="skid-file-research")
    page = _antigravity_archive.read(home, CID, after=None, checkpoint=None, capture=capture)
    named = [(role, kind) for role, kind, _ in speech(page)]
    assert named == [
        ("unknown", "text"),
        ("assistant", "text"),
        ("unknown", "gap"),
        ("assistant", "text"),
    ]
    summary(home, agent_name="")
    page = _antigravity_archive.read(home, CID, after=None, checkpoint=None, capture=capture)
    ordinary = [(role, kind) for role, kind, _ in speech(page)]
    assert ordinary == [
        ("owner", "text"),
        ("assistant", "text"),
        ("owner", "text"),
        ("assistant", "text"),
    ]


@pytest.mark.parametrize(
    "metadata",
    [
        {"agent_name": "skid-file-research", "nesting_depth": 1},
        {"agent_name": "skid-file-research", "source": "subagent"},
        {"agent_name": "skid-file-research", "parent_conversation_id": OTHER},
    ],
)
def test_delegated_named_agent_is_withheld(home: ArchiveHome, metadata: dict[str, object]) -> None:
    write_store(home.state_root, ASSIGNMENT, [(4, 3, ROOT)])
    summary(home, **metadata)
    with pytest.raises(ArchiveError) as error:
        _antigravity_archive.read(home, CID, after=None, checkpoint=None, capture=True)
    assert error.value.code == "unsupported"
    page = _antigravity_archive.read(home, CID, after=None, checkpoint=None, capture=False)
    assert speech(page)[0] == ("unknown", "gap", "")
