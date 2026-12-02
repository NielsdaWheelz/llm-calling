"""An address index over a Claude session's canonical main chain."""

from __future__ import annotations

import json
import os
from bisect import bisect_left
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Any, BinaryIO

from ._review_items import block, display_json, tool_content
from .errors import SessionMismatch


class ClaudeHistory:
    """Keep native row addresses in memory and read visible bytes from their source."""

    def __init__(
        self,
        thread: str,
        cwd: Path,
        locate: Callable[[str, str], Path | None],
        chain: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    ) -> None:
        self.thread = thread
        self.cwd = cwd
        self.locate = locate
        self.chain = chain
        self.lock = Lock()
        self.rows: list[dict[str, Any]] = []
        self.visible: list[dict[str, Any]] = []
        self.positions: dict[str, int] = {}
        self.finished: dict[str, list[int]] = {}
        self.identity: tuple[int, int] | None = None
        self.end = 0
        self.mtime = 0

    def _refresh(self, stream: BinaryIO, cancelled: Callable[[], bool] | None = None) -> None:
        stat = os.fstat(stream.fileno())
        identity = stat.st_dev, stat.st_ino
        if (
            identity != self.identity
            or stat.st_size < self.end
            or (stat.st_size == self.end and stat.st_mtime_ns != self.mtime)
        ):
            self.rows.clear()
            self.visible.clear()
            self.positions.clear()
            self.finished.clear()
            self.end = 0
        self.identity, self.mtime = identity, stat.st_mtime_ns
        added = []
        end = self.end
        stream.seek(end)
        while end < stat.st_size:
            if cancelled and cancelled():
                return
            offset = end
            line = stream.readline(stat.st_size - offset)
            if not line.endswith(b"\n"):
                break  # The provider is still appending this record.
            end += len(line)
            row = json.loads(line)
            if not isinstance(row, dict):
                raise SessionMismatch("Claude returned an invalid native record")
            kind = row.get("type")
            if kind not in (
                "user",
                "assistant",
                "attachment",
                "system",
                "progress",
            ) or not isinstance(row.get("uuid"), str):
                continue
            steer = None
            attachment = row.get("attachment")
            if (
                kind == "attachment"
                and isinstance(attachment, dict)
                and attachment.get("type") == "queued_command"
                and attachment.get("commandMode") == "prompt"
                and attachment.get("rowSource") == "local"
                and attachment.get("hostsOwnTurn") is True
                and isinstance(attachment.get("prompt"), str)
                and isinstance(attachment.get("source_uuid"), str)
            ):
                kind, steer = "user", attachment["source_uuid"]
            content = (row.get("message") or {}).get("content")
            starts = (
                kind == "user"
                and not steer
                and (
                    isinstance(content, str)
                    or isinstance(content, list)
                    and any(
                        isinstance(part, dict) and part.get("type") != "tool_result"
                        for part in content
                    )
                )
            )
            added.append(
                {
                    "uuid": row["uuid"],
                    "parentUuid": row.get("parentUuid"),
                    "isMeta": bool(row.get("isMeta")),
                    "isSidechain": bool(row.get("isSidechain")),
                    "teamName": bool(row.get("teamName")),
                    "length": len(line),
                    "type": kind,
                    "offset": offset,
                    "starts": starts,
                    "finished": kind == "assistant"
                    and (row.get("message") or {}).get("stop_reason")
                    in ("end_turn", "stop_sequence"),
                    "steer": steer,
                    "local": row.get("sessionId") == self.thread,
                }
            )
        self.end = end
        if not added:
            return
        self.rows.extend(added)
        self.visible.clear()
        self.positions.clear()
        self.finished.clear()
        root = ""
        for addr in self.chain(self.rows):
            if addr["type"] not in ("user", "assistant") or (
                not addr["local"] or addr["isSidechain"] or addr["isMeta"] or addr["teamName"]
            ):
                continue
            if addr["starts"]:
                root = addr["uuid"]
            addr["turn"] = root or addr["uuid"]
            if addr["finished"]:
                self.finished.setdefault(addr["turn"], []).append(len(self.visible))
            self.positions[addr["uuid"]] = len(self.visible)
            self.visible.append(addr)

    def _blocks(
        self,
        stream: BinaryIO,
        addr: dict[str, Any],
    ) -> list[dict[str, Any]]:
        stream.seek(addr["offset"])
        row = json.loads(stream.readline())
        if row.get("uuid") != addr["uuid"] or row.get("sessionId") != self.thread:
            raise SessionMismatch("The native Claude item changed")
        content = row["attachment"]["prompt"] if addr["steer"] else row["message"].get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        root = addr["turn"]
        # A root can hold several replies. An item's enclosing reply is the
        # first finished native assistant row at or after it on the main chain.
        # Later replies therefore cannot change previously sealed context.
        endings = self.finished.get(root, [])
        finish = bisect_left(endings, self.positions[addr["uuid"]])
        end = self.visible[endings[finish]]["uuid"] if finish < len(endings) else ""
        found = []
        for i, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "text":
                text, kind = part.get("text"), addr["type"]
            elif kind == "tool_result":
                text = tool_content(part.get("content"))
                if part.get("is_error"):
                    text = f"error\n{text}"
            elif kind == "tool_use":
                text = f"{part['name']}\n{display_json(part.get('input'))}"
            elif kind in ("image", "document"):
                text = f"[{kind}]"
            else:
                continue
            if isinstance(text, str) and text:
                found.append(
                    block("claude", self.thread, root, f"{addr['uuid']}/{i}", kind, end, text)
                )
        return found

    def page(
        self,
        cursor: str,
        direction: str = "asc",
        cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            path = self.locate(self.thread, str(self.cwd))
            if path is None:
                if cursor:
                    raise SessionMismatch("The continued Claude thread disappeared")
                return {"blocks": [], "next_cursor": ""}
            with path.open("rb") as stream:
                self._refresh(stream, cancelled)
                if cancelled and cancelled():
                    return {"blocks": [], "next_cursor": ""}
                step = 1 if direction == "asc" else -1
                single = cursor.startswith("row:")
                key = cursor.removeprefix("row:")
                index = (
                    self.positions.get(key)
                    if cursor
                    else (0 if step == 1 else len(self.visible) - 1)
                )
                if index is None:
                    raise SessionMismatch("The continued Claude item disappeared")
                previous = (
                    self.visible[index + 1]["uuid"]
                    if step == -1 and 0 <= index + 1 < len(self.visible)
                    else ""
                )
                blocks = []
                read_bytes = 0
                for _ in range(1 if single else 16):
                    if cancelled and cancelled():
                        return {"blocks": [], "next_cursor": ""}
                    if not 0 <= index < len(self.visible):
                        break
                    addr = self.visible[index]
                    # A large native message travels alone through the byte windower.
                    if read_bytes and read_bytes + addr["length"] > 65536:
                        break
                    items = self._blocks(stream, addr)
                    blocks.extend(items if step == 1 else reversed(items))
                    read_bytes += addr["length"]
                    index += step
                following = self.visible[index]["uuid"] if 0 <= index < len(self.visible) else ""
                return {
                    "blocks": blocks,
                    "next_cursor": (f"row:{following}" if single else following)
                    if following
                    else "",
                    "previous_cursor": f"row:{previous}" if previous else "",
                }

    def accepted_item(self, action: str, root: str) -> str:
        if not root:
            return ""
        path = self.locate(self.thread, str(self.cwd))
        if path is None:
            return ""
        with self.lock, path.open("rb") as stream:
            self._refresh(stream)
            candidates = [
                addr
                for addr in self.visible
                if addr["type"] == "user"
                and addr["turn"] == root
                and (addr["uuid"] == action or addr.get("steer") == action)
            ]
            if len(candidates) != 1:
                return ""
            items = self._blocks(stream, candidates[0])
            user = [
                item["source"]["item"] for item in items if item["source"]["itemKind"] == "user"
            ]
            return user[0] if len(user) == 1 else ""
