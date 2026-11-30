"""An address index over a Claude session's canonical main chain."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Any, BinaryIO

from ._review_items import block, text_parts, verify_window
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
        self.identity: tuple[int, int] | None = None
        self.end = 0
        self.mtime = 0

    def _refresh(self, stream: BinaryIO) -> None:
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
            self.end = 0
        self.identity, self.mtime = identity, stat.st_mtime_ns
        added = []
        end = self.end
        stream.seek(end)
        while end < stat.st_size:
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
        root = ""
        for addr in self.chain(self.rows):
            if addr["type"] not in ("user", "assistant") or (
                not addr["local"] or addr["isSidechain"] or addr["isMeta"] or addr["teamName"]
            ):
                continue
            if addr["starts"]:
                root = addr["uuid"]
            addr["turn"] = root or addr["uuid"]
            self.positions[addr["uuid"]] = len(self.visible)
            self.visible.append(addr)

    def _blocks(
        self,
        stream: BinaryIO,
        addr: dict[str, Any],
        cuts: dict[str, str],
    ) -> list[dict[str, Any]]:
        stream.seek(addr["offset"])
        row = json.loads(stream.readline())
        if row.get("uuid") != addr["uuid"] or row.get("sessionId") != self.thread:
            raise SessionMismatch("The native Claude item changed")
        content = row["attachment"]["prompt"] if addr["steer"] else row["message"].get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        root = addr["turn"]
        end = cuts.get(root, "")
        index = self.positions.get(end)
        if (
            index is None
            or index < self.positions[addr["uuid"]]
            or self.visible[index]["turn"] != root
            or self.visible[index]["type"] != "assistant"
        ):
            end = ""
        found = []
        for i, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "text":
                text, kind = part.get("text"), addr["type"]
            elif kind == "tool_result":
                text = text_parts(part.get("content"))
            elif kind == "tool_use":
                text = part.get("name")
            else:
                continue
            if isinstance(text, str) and text:
                found.append(
                    block("claude", self.thread, root, f"{addr['uuid']}/{i}", kind, end, text)
                )
        return found

    def page(self, cursor: str, cuts: dict[str, str], steers: dict[str, str]) -> dict[str, Any]:
        with self.lock:
            path = self.locate(self.thread, str(self.cwd))
            if path is None:
                if cursor:
                    raise SessionMismatch("The continued Claude thread disappeared")
                return {"blocks": [], "next_cursor": ""}
            with path.open("rb") as stream:
                self._refresh(stream)
                index = self.positions.get(cursor) if cursor else 0
                if index is None:
                    raise SessionMismatch("The continued Claude item disappeared")
                blocks = []
                read_bytes = 0
                for addr in self.visible[index : index + 16]:
                    # A large native message travels alone through the byte windower.
                    if read_bytes and read_bytes + addr["length"] > 65536:
                        break
                    confirmed = not addr["steer"] or steers.get(addr["steer"]) == addr["turn"]
                    items = self._blocks(stream, addr, cuts if confirmed else {})
                    blocks.extend(items)
                    read_bytes += addr["length"]
                    index += 1
                following = self.visible[index]["uuid"] if index < len(self.visible) else ""
                return {"blocks": blocks, "next_cursor": following}

    def verify(self, parts: list[dict[str, Any]]) -> None:
        path = self.locate(self.thread, str(self.cwd))
        if path is None:
            raise SessionMismatch("The bound Claude source is unavailable")
        with self.lock, path.open("rb") as stream:
            self._refresh(stream)
            cuts = {p["source"]["turn"]: p["source"]["cutoff"] for p in parts}
            previous = (-1, -1)
            for part in parts:
                source = part["source"]
                row_id, _, item = source["item"].rpartition("/")
                position = self.positions.get(row_id)
                if position is None or not item.isdecimal() or (position, int(item)) <= previous:
                    raise SessionMismatch("The ordered Claude selection changed")
                previous = position, int(item)
                if position > self.positions.get(source["cutoff"], -1):
                    raise SessionMismatch("The item is outside the bounded Claude fork")
                for shown in self._blocks(stream, self.visible[position], cuts):
                    if shown["source"] == source:
                        verify_window(part, shown["visibleText"])
                        break
                else:
                    raise SessionMismatch("The bound Claude item changed")
