"""Read skid's conversation view from the authoritative T3 app-thread projection.

The text presentation follows T3's OrchestratorMcpService.turnItemText at
bc0f04da94f64b5e487c598761a43b4cf06b2ac9. See T3-MIT-LICENSE.txt.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import AsyncIterable, Awaitable, Callable
from typing import Any

from ._review_items import block, visible_text

Record = dict[str, Any]
_LIVE = {"idle", "pending", "running", "waiting"}
_WEBHOOK_TOKEN = re.compile(
    r"""(/(?:v1/hooks/[0-9a-f]{16}|api/hooks)/[^/\s"'\\]+/)[A-Za-z0-9_-]+"""
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def _lines(*parts: str | None) -> str:
    return "\n".join(part for part in parts if part is not None)


def _timeline_text(item: Record) -> str:
    """Use upstream's public timeline text for every known application item."""
    match item["type"]:
        case "user_message" | "assistant_message" | "reasoning":
            return item["text"]
        case "proposed_plan":
            return item["markdown"]
        case "notification":
            return _lines(item.get("summary"), item.get("detail"))
        case "todo_list":
            return _lines(
                item.get("explanation"),
                *(f"[{step['status']}] {step['text']}" for step in item["steps"]),
            )
        case "user_input_request":
            return _json(item["questions"])
        case "file_change":
            counts = None
            if "additions" in item or "deletions" in item:
                counts = f"+{item.get('additions', 0)} -{item.get('deletions', 0)}"
            return _lines(item["fileName"], counts, item.get("diffStr", item.get("newStr")))
        case "command_execution":
            exit_code = item.get("exitCode")
            return _lines(
                f"$ {item['input']}",
                item.get("output"),
                "Output available in item detail" if item.get("outputOmitted") else None,
                f"Exit {exit_code}" if exit_code is not None else None,
            )
        case "file_search" | "web_search":
            return _json(
                {key: item[key] for key in ("pattern", "patterns", "results") if key in item}
            )
        case "approval_request":
            return _lines(item.get("prompt", item["requestKind"]), item.get("reason"))
        case "checkpoint":
            return _json(item["files"])
        case "run_interrupt_request" | "run_interrupt_result" | "system_notice":
            return item["message"]
        case "error":
            return item["failure"]["message"]
        case "compaction":
            return item.get("summary", "")
        case "handoff":
            return item.get(
                "summary", f"{item['strategy']} handoff to {item['toProviderInstanceId']}"
            )
        case "fork":
            return f"Forked to thread {item['targetThreadId']}."
        case "thread_created":
            return f"Created thread {item['targetThreadId']} with {item['targetProviderInstanceId']} ({item['targetModel']})."
        case "secret_request":
            return f"Asked the user for {item['label']}: {item['secretStatus']}."
        case "feedback_request":
            preview = item["preview"]
            return f"Asked the user to approve a {preview['kind']} report about {preview['subject']} for the T3 team: {item['feedbackStatus']}."
        case "link_request":
            target = item.get("url", "an environment")
            if item["linkStatus"] == "linked":
                return f"Linked {item.get('linkedLabel', target)} ({item.get('linkedAccess', 'undefined')})."
            return f"Asked the user to link {target}: {item['linkStatus']}."
        case "subagent":
            if item["result"] is not None:
                return item["result"]
            return item.get("progress", item["prompt"])
        case "dynamic_tool":
            tool_input = item.get("input")
            match tool_input:
                case {"schedule": {"signature": {"secret": str()} as signature} as schedule}:
                    tool_input = {
                        **tool_input,
                        "schedule": {
                            **schedule,
                            "signature": {**signature, "secret": "[withheld]"},
                        },
                    }
            fields = {"toolName": item.get("toolName"), "input": tool_input}
            if "output" in item:
                fields["output"] = item["output"]
            return _json(fields)
        case _:
            return item.get("title") or ""


class ThreadProjection:
    def __init__(self, thread_id: str, provider: str = "t3") -> None:
        self.thread_id = thread_id
        self.provider = provider
        self.records: Record = {}
        self.sequence = -1

    def replace(self, projection: Record, sequence: int) -> None:
        if projection["thread"]["id"] != self.thread_id:
            raise ValueError("T3 returned another thread")
        if sequence < self.sequence:
            return
        self.records = projection
        self.sequence = sequence

    async def follow(
        self,
        stream: AsyncIterable[Record],
        read_projection: Callable[[], Awaitable[Record]],
        changed: Callable[[], None],
    ) -> None:
        """Coalesce bursts into one in-flight authoritative read. Event sequences are global."""
        wanted = self.sequence
        refresh: asyncio.Task[None] | None = None

        async def read_updates() -> None:
            while self.sequence < wanted:
                through = wanted
                projection = await read_projection()
                if through > self.sequence:
                    self.replace(projection, through)
                    changed()

        async with asyncio.TaskGroup() as group:
            async for frame in stream:
                kind = frame["kind"]
                if kind == "snapshot":
                    through = frame["snapshotSequence"]
                    if frame["projection"]["thread"]["id"] != self.thread_id:
                        raise ValueError("T3 delivered a snapshot for another thread")
                    if not self.records and not (
                        frame.get("hasMoreHistory") or frame.get("historyCursor")
                    ):
                        self.replace(frame["projection"], through)
                        wanted = through
                        changed()
                        continue
                    # The last RPC can already include events beyond its stream watermark.
                    # Read again rather than overwrite it with a buffered older snapshot.
                elif kind in ("event", "unknown-event"):
                    through = frame["sequence"]
                    if kind == "event" and frame["event"]["threadId"] != self.thread_id:
                        raise ValueError("T3 delivered an event for another thread")
                else:
                    continue
                if through > wanted:
                    wanted = through
                    if refresh is None or refresh.done():
                        refresh = group.create_task(read_updates())

    def _block(self, row: Record, item: Record) -> Record:
        source = row["sourceThreadId"]
        if item["id"] != row["sourceItemId"] or item["threadId"] != source:
            raise ValueError("T3 returned an item with a different source")
        text = visible_text(_WEBHOOK_TOKEN.sub(r"\g<1>[withheld]", _timeline_text(item)))
        # A thread-scoped item has a thread position. The detail selector carries
        # the original source thread for inherited rows.
        run = item.get("runId") or ""
        cutoff = (
            None
            if item["status"] in _LIVE or item.get("streaming")
            else hashlib.sha256(text.encode()).hexdigest()
        )
        result = block(
            self.provider,
            self.thread_id,
            run or self.thread_id,
            item["id"],
            item["type"],
            cutoff,
            text,
        )
        if run:
            result["workId"] = run
        if selection := self._detail_selection(row):
            result["detail"] = selection
        return result

    @staticmethod
    def _detail_selection(row: Record) -> dict[str, str] | None:
        if row.get("visibility") == "synthetic":
            return None
        item = row["item"]
        summarized_input = item.get("input")
        if not (
            item["type"] == "file_change"
            or item.get("outputOmitted") is True
            or item["type"] == "dynamic_tool"
            and isinstance(summarized_input, dict)
            and summarized_input.get("truncated") is True
            and isinstance(summarized_input.get("summary"), str)
        ):
            return None
        return {
            "sourceThreadId": row["sourceThreadId"],
            "sourceItemId": row["sourceItemId"],
            "revision": item["updatedAt"],
        }

    def blocks(self) -> list[Record]:
        return [self._block(row, row["item"]) for row in self.records.get("visibleTurnItems", ())]

    def work(self) -> list[Record]:
        return [
            {"id": run["id"], "kind": "turn", "state": run["status"]}
            for run in self.records.get("runs", ())
        ]

    def pending(self) -> list[Record]:
        roots = {
            run["id"]
            for run in self.records.get("runs", ())
            if run["status"] in {"preparing", "starting", "running", "waiting"}
        }
        nodes = {node["id"]: node["runId"] for node in self.records.get("nodes", ())}
        items = {
            item.get("requestId"): item
            for item in self.records.get("turnItems", ())
            if "requestId" in item
        }
        pending = []
        for request in self.records.get("runtimeRequests", ()):
            run = nodes.get(request["nodeId"])
            item = items.get(request["id"])
            if (
                request["status"] == "pending"
                and request["responseCapability"]["type"] == "live"
                and run in roots
                and item is not None
                and item.get("runId") == run
                and item.get("nodeId") == request["nodeId"]
                and item.get("providerTurnId") == request.get("providerTurnId")
            ):
                pending.append({**request, "runId": run})
        return pending

    def page(self, cursor: str = "", direction: str = "asc", *, work_id: str = "") -> Record:
        rows = self.blocks()
        if work_id:
            rows = [row for row in rows if row.get("workId") == work_id]
        if direction == "desc":
            rows.reverse()
        elif direction != "asc":
            raise ValueError("invalid T3 history direction")
        start = 0
        if cursor:
            start = next((i + 1 for i, row in enumerate(rows) if row["id"] == cursor), 0)
            if not start:
                raise ValueError("T3 history cursor is no longer in this view")
        page = rows[start : start + 32]
        return {
            "blocks": page,
            "next_cursor": page[-1]["id"] if start + len(page) < len(rows) else "",
        }

    async def detail(
        self, selection: dict[str, str], read_item: Callable[[str, str, str], Awaitable[Record]]
    ) -> Record:
        def selected() -> Record:
            row = next(
                (
                    row
                    for row in self.records["visibleTurnItems"]
                    if row["sourceThreadId"] == selection["sourceThreadId"]
                    and row["sourceItemId"] == selection["sourceItemId"]
                ),
                None,
            )
            if row is None or self._detail_selection(row) != selection:
                raise ValueError("T3 detail selection no longer matches the visible item")
            return row

        selected()
        data = await read_item(
            selection["sourceThreadId"], selection["sourceItemId"], selection["revision"]
        )
        current = selected()
        item = data.get("item")
        if (
            item is None
            or item["updatedAt"] != selection["revision"]
            or item["type"] != current["item"]["type"]
        ):
            raise ValueError("T3 item changed during the detail read")
        expanded = self._block(current, item)
        expanded["detail"] = selection
        return expanded
