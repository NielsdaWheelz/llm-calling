"""Temporary socket journey for exact managed source positions and lookup time."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path

import pytest

from provider_runtime.agent_runtime._review_items import block
from provider_runtime.agent_runtime._worker_review import ReviewInputs
from provider_runtime.agent_runtime.worker import Worker


class Source:
    connected = True
    can_steer = True
    thread_id = "fixture-thread"
    root_id = "fixture-active-root"
    model = "fixture-model"

    def __init__(self) -> None:
        phrase = "same cafe\u0301 with 👩‍💻 wide glyphs"
        self.items = [
            block(
                "codex",
                self.thread_id,
                f"turn-{n}",
                f"item-{n}",
                "agentMessage",
                f"turn-{n}",
                phrase,
            )
            for n in range(12)
        ]
        self.calls = 0
        self.delay = 0.0

    def busy(self) -> bool:
        return True

    def live_block(self) -> dict | None:
        return block(
            "codex", self.thread_id, self.root_id, "active", "agentMessage", None, "\x1b[unfinished"
        )

    async def page(self, cursor: str, direction: str = "asc") -> dict:
        self.calls += 1
        await asyncio.sleep(self.delay)
        index = int(cursor) if cursor else len(self.items) - 1
        return {"blocks": [self.items[index]], "next_cursor": str(index - 1) if index > 0 else ""}


@pytest.mark.asyncio
async def test_range_validation_and_cold_seek_at_socket(tmp_path: Path) -> None:
    source = Source()
    worker = Worker(tmp_path)
    worker.editor = ReviewInputs(
        tmp_path / "source-editor.json", source.thread_id, worker.closed.set
    )
    worker.terminal.attach(worker.editor)
    worker.provider = source
    socket = tmp_path / "source.sock"
    # Unix socket path length on macOS is 103 bytes. pytest's generated root
    # can be much longer than a real worker path.
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir="/tmp") as detached:
        socket = Path(detached) / socket.name
        server = await asyncio.start_unix_server(worker.request, path=socket)

        async def call(**request: object) -> dict:
            reader, writer = await asyncio.open_unix_connection(socket)
            try:
                body = {
                    "op": "review_page",
                    "thread": source.thread_id,
                    "account": "fixture-account",
                    **request,
                }
                writer.write(json.dumps(body).encode() + b"\n")
                await writer.drain()
                return json.loads(await reader.readline())
            finally:
                writer.close()
                await writer.wait_closed()

        async def seek(parts: list[dict], *, seal: bool = False) -> dict:
            request = {"parts": parts, **({"seal": True} if seal else {})}
            result = await call(seek=request)
            for _ in range(20):
                if result["seek_state"] != "finding":
                    return result
                request["continuation"] = result["continuation"]
                result = await call(seek=request)
            pytest.fail("lookup did not finish in bounded pages")

        def anchor(item: dict, start: int, end: int, *, seal: bool = False) -> dict:
            raw = item["visibleText"].encode()
            detail = (
                {"text": raw[start:end].decode()}
                if seal
                else {"prefixDigest": hashlib.sha256(raw[:end]).hexdigest()}
            )
            return {
                "source": {**item["source"], "account": "fixture-account"},
                "startByte": start,
                "endByte": end,
                **detail,
            }

        async with server:
            latest = await call(latest=True)
            assert latest["state"] == "page" and latest["activity"] == "working"
            assert [b["source"]["item"] for b in latest["blocks"]][-2:] == ["item-11", "active"]
            assert latest["blocks"][-1]["visibleText"].startswith("\\x1b")
            assert not latest["blocks"][-1]["sealed"]
            again = await call(latest=True, since=latest["revision"])
            assert again["unchanged"] and not again["blocks"]
            assert again["older_cursor"] == latest["older_cursor"]
            older = await call(cursor=again["older_cursor"])
            assert [b["id"] for b in older["blocks"]] == ["item-0", "item-1", "item-2", "item-3"]

            item = source.items[1]
            raw = item["visibleText"].encode()
            initial = raw.index(b"cafe")
            cutoff = initial + len("cafe\u0301".encode())
            bad_grapheme = await seek([anchor(item, initial, cutoff - 2, seal=True)], seal=True)
            assert bad_grapheme["seek_state"] == "unavailable"
            sealed = await seek([anchor(item, initial, cutoff, seal=True)], seal=True)
            assert sealed["citation"]["text"] == "cafe\u0301"
            (exact,) = sealed["citation"]["parts"]
            worker.view.items.clear()
            source.delay = 0.8
            prior = source.calls
            start = time.monotonic()
            progress = await call(seek={"parts": [exact]})
            assert progress["seek_state"] == "finding" and time.monotonic() - start < 1
            assert source.calls == prior + 1
            source.delay = 0
            result = await call(seek={"parts": [exact], "continuation": progress["continuation"]})
            assert result["seek_state"] == "finding" and source.calls == prior + 1
            while result["seek_state"] == "finding":
                result = await call(seek={"parts": [exact], "continuation": result["continuation"]})
            assert result["seek_state"] == "found" and [b["id"] for b in result["blocks"]] == [
                "item-1"
            ]
            # A moves forward from its jump. B still uses its own cursor
            # from before the jump and gets exactly its original window.
            a_next = await call(cursor=result["newer_cursor"])
            assert a_next["blocks"][0]["id"] == "item-2"
            b_older = await call(cursor=latest["older_cursor"])
            assert [b["id"] for b in b_older["blocks"]] == ["item-0", "item-1", "item-2", "item-3"]
            b_newer = await call(cursor=b_older["newer_cursor"])
            assert b_newer["blocks"][-1]["id"] == "item-11"
            assert (await seek([{**exact, "prefixDigest": "0" * 64}]))[
                "seek_state"
            ] == "unavailable"
            interposed = await seek(
                [anchor(item, initial, len(raw)), anchor(source.items[3], 0, initial)]
            )
            assert interposed["seek_state"] == "unavailable"
            contiguous = await seek(
                [anchor(item, initial, len(raw)), anchor(source.items[2], 0, initial)]
            )
            assert contiguous["seek_state"] == "found"


@pytest.mark.asyncio
async def test_claude_reply_endpoint_survives_later_reply_in_same_root(tmp_path: Path) -> None:
    from provider_runtime.agent_runtime._claude_history import ClaudeHistory
    from provider_runtime.agent_runtime._review_view import ReviewView

    journal = tmp_path / "claude.jsonl"
    thread = "native-claude-thread"

    def row(identity, kind, content, *, stop=None):
        return (
            json.dumps(
                {
                    "sessionId": thread,
                    "uuid": identity,
                    "type": kind,
                    "message": {"content": content, "stop_reason": stop},
                }
            )
            + "\n"
        )

    def attachments(identity, source):
        return (
            json.dumps(
                {
                    "sessionId": thread,
                    "uuid": identity,
                    "type": "attachment",
                    "attachment": {
                        "type": "queued_command",
                        "commandMode": "prompt",
                        "rowSource": "local",
                        "hostsOwnTurn": True,
                        "prompt": "continue",
                        "source_uuid": source,
                    },
                }
            )
            + "\n"
        )

    history = ClaudeHistory(thread, tmp_path, lambda _, __: journal, lambda rows: rows)
    journal.write_text(
        row("USER", "user", "start")
        + row(
            "TOOL",
            "assistant",
            [{"type": "tool_use", "name": "shell", "input": {"cmd": "pwd"}}],
            stop="tool_use",
        )
    )
    before = history.page("")["blocks"]
    assert len(before) == 2 and all(not b["sealed"] for b in before)
    with journal.open("a") as file:
        file.write(row("REPLY1", "assistant", "same reply", stop="end_turn"))
    first = history.page("")["blocks"]
    assert all(b["sealed"] and b["source"]["cutoff"] == "REPLY1" for b in first)
    with journal.open("a") as file:
        file.write(attachments("A", "steer-a"))
        file.write(row("REPLY2", "assistant", "same reply", stop="stop_sequence"))
    after = ClaudeHistory(thread, tmp_path, lambda _, __: journal, lambda rows: rows).page("")[
        "blocks"
    ]
    assert after[:3] == first
    assert after[-1]["source"]["turn"] == first[-1]["source"]["turn"] == "USER"
    assert [block["source"]["cutoff"] for block in after] == ["REPLY1"] * 3 + ["REPLY2"] * 2

    async def read(cursor, direction):
        return history.page(cursor, direction)

    source = first[-1]["source"]
    raw = first[-1]["visibleText"].encode()
    view = ReviewView()
    jump = await view.seek(
        read,
        {
            "parts": [
                {
                    "source": {**source, "account": "test"},
                    "startByte": 0,
                    "endByte": len(raw),
                    "prefixDigest": hashlib.sha256(raw).hexdigest(),
                }
            ]
        },
        "test",
        thread,
    )
    assert [item["id"] for item in jump["blocks"]] == ["REPLY1/0"]
    newer = await view.page(read, jump["newer_cursor"], "test")
    assert [item["id"] for item in newer["blocks"]] == ["A/0", "REPLY2/0"]


@pytest.mark.asyncio
async def test_long_forward_window_continues_at_original_grapheme() -> None:
    from provider_runtime.agent_runtime._review_view import ReviewView

    text = "x👩‍💻cafe\u0301\n" * 60_000
    item = block("codex", "thread", "turn", "wide", "agentMessage", "turn", text)

    async def read(cursor, direction):
        assert not cursor and direction == "desc"
        return {"blocks": [item], "next_cursor": ""}

    start = len("x👩‍💻".encode())
    end = start + len("cafe\u0301".encode())
    raw = text.encode()
    view = ReviewView()
    jump = await view.seek(
        read,
        {
            "parts": [
                {
                    "source": {**item["source"], "account": "test"},
                    "startByte": start,
                    "endByte": end,
                    "prefixDigest": hashlib.sha256(raw[:end]).hexdigest(),
                }
            ]
        },
        "test",
        "thread",
    )
    seen = bytearray(jump["blocks"][0]["visibleText"].encode())
    assert jump["blocks"][0]["startByte"] == 0
    cursor = jump["newer_cursor"]
    while cursor:
        window = await view.page(read, cursor, "test")
        assert not window["omitted_before"]
        for part in window["blocks"]:
            assert part["startByte"] == len(seen)
            seen.extend(part["visibleText"].encode())
        cursor = window["newer_cursor"]
    assert seen == raw


def test_public_nested_tool_result_keeps_order_and_omits_hidden_fields() -> None:
    from provider_runtime.agent_runtime._review_items import tool_content

    projected = tool_content(
        [
            {"type": "text", "text": "visible result"},
            {"type": "tool_reference", "tool_name": "tools.first", "internal": "hidden"},
            {"type": "tool_reference", "tool_name": "tools.second"},
            {"type": "image", "data": "hidden-binary"},
            {"type": "resource", "resource": {"text": "visible resource", "blob": "hidden-binary"}},
            {"type": "thinking", "thinking": "hidden reasoning"},
        ]
    )
    assert projected.splitlines() == [
        "visible result",
        "[tool: tools.first]",
        "[tool: tools.second]",
        "[image]",
        "visible resource",
    ]


@pytest.mark.asyncio
async def test_history_window_marks_where_the_original_item_ends() -> None:
    from provider_runtime.agent_runtime._review_items import bounded_page

    endpoint = block("codex", "thread", "turn", "reply", "agentMessage", "turn", "x" * 1_080_000)
    gap = block(
        "codex", "thread", "turn", "tool", "commandExecution", "turn", "a" + "\u0301" * 540_000
    )
    later = block("codex", "thread", "turn", "later", "agentMessage", "turn", "later reply")

    async def read(cursor: str) -> dict:
        assert cursor == ""
        return {"blocks": [endpoint, gap, later], "next_cursor": ""}

    first = await bounded_page(read, "")
    assert first["blocks"][0].get("moreInItem") is True
    assert not first["omitted_before"]
    ending = await bounded_page(read, first["next_cursor"])
    assert ending["blocks"][0]["source"] == endpoint["source"]
    assert not ending["blocks"][0].get("moreInItem", False)
    assert not ending["omitted_before"]
    assert ending["blocks"][0]["startByte"] + len(
        ending["blocks"][0]["visibleText"].encode()
    ) == len(endpoint["visibleText"].encode())
    after = await bounded_page(read, ending["next_cursor"])
    assert after["omitted_before"]
    assert [(b["source"]["item"], b["startByte"]) for b in after["blocks"]] == [("later", 0)]
    assert not after["blocks"][0].get("moreInItem", False)
    for page in (first, ending, after):
        assert len(json.dumps(page, ensure_ascii=False).encode()) <= 1 << 20
