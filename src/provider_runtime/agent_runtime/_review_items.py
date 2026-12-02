"""Visible provider items for a bounded passage page."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Awaitable, Callable
from typing import Any

from .errors import SessionMismatch

PROJECTION = 1


def block(
    provider: str, thread: str, turn: str, item: str, kind: str, cutoff: str | None, text: str
) -> dict[str, Any]:
    return {
        "id": item,
        "sealed": bool(cutoff),
        "source": {
            "kind": "item",
            "provider": provider,
            "thread": thread,
            "turn": turn,
            "item": item,
            "itemKind": kind,
            "projection": PROJECTION,
            **({"cutoff": cutoff} if cutoff else {}),
        },
        "visibleText": visible_text(text),
    }


def visible_text(text: str) -> str:
    unstyled = re.sub(r"\x1b\[[0-9;:]*m", "", text)
    return "".join(
        c if c in "\n\t" or unicodedata.category(c) != "Cc" else repr(c)[1:-1] for c in unstyled
    )


def display_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def tool_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    shown = []
    for part in content:
        if not isinstance(part, dict):
            continue
        match part:
            case {"type": "text" | "inputText", "text": str(text)}:
                shown.append(text)
            case {"type": "image" | "image_url" | "inputImage"}:
                shown.append("[image]")
            case {"type": "document"}:
                shown.append("[document]")
            case {"type": "audio" | "inputAudio"}:
                shown.append("[audio]")
            case {"type": "resource", "resource": {"text": str(text)}}:
                shown.append(text)
            case {"type": "resource_link", "uri": str(uri)}:
                shown.append(uri)
            case {"type": "resource" | "resource_link"}:
                shown.append("[resource]")
            case {"type": "tool_use", "name": str(name), "input": arguments}:
                shown.append(f"{name}\n{display_json(arguments)}")
            case {"type": "tool_reference", "tool_name": str(name)}:
                shown.append(f"[tool: {name}]")
    return "\n".join(shown)


async def bounded_page(
    read: Callable[[str], Awaitable[dict[str, Any]]], cursor: str
) -> dict[str, Any]:
    from wcwidth import grapheme_boundary_before, iter_graphemes

    # The private hop can carry many visible items, or a window into one native
    # item. A mid-item continuation checks its original bytes before resuming.
    native, index, offset, prior = json.loads(cursor) if cursor else ("", 0, 0, "")
    blocks = []
    size = 0
    omitted = False
    following = ""
    for _ in range(16):
        page = await read(native)
        items = page["blocks"]
        if (prior and index >= len(items)) or index < 0:
            raise SessionMismatch("The continued provider item disappeared")
        while index < len(items):
            item = items[index]
            raw = item["visibleText"].encode()
            digest = hashlib.sha256(item["id"].encode() + b"\0" + raw).hexdigest()
            if prior and digest != prior:
                raise SessionMismatch("The continued provider item changed")
            prior = ""
            text = item["visibleText"]
            remaining = raw[offset:].decode()
            window = {**item, "startByte": offset, "visibleText": remaining}
            wire_size = len(json.dumps(window, ensure_ascii=False).encode()) + 2
            # Reserve the cursor and the worker-reported launch settings.
            budget = 1024 * 1024 - 8192 - size
            if wire_size > budget and blocks:
                following = json.dumps([native, index, offset, digest], separators=(",", ":"))
                break
            end = len(raw)
            if wire_size > budget:
                # The prefix cost on the wire is monotone even with JSON escapes.
                window["moreInItem"] = True
                overhead = len(
                    json.dumps({**window, "visibleText": ""}, ensure_ascii=False).encode()
                )
                lo, hi = 0, min(len(remaining), budget)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if (
                        overhead + len(json.dumps(remaining[:mid], ensure_ascii=False).encode())
                        <= budget
                    ):
                        lo = mid
                    else:
                        hi = mid - 1
                start = len(text) - len(remaining)
                boundary = grapheme_boundary_before(text, start + lo + 1)
                if boundary <= start:
                    # This indivisible display cell cannot fit a wire page. Keep
                    # its absence explicit and expose all later original bytes.
                    omitted = True
                    offset += len(next(iter_graphemes(remaining)).encode())
                    if offset == len(raw):
                        index += 1
                        offset = 0
                    continue
                window["visibleText"] = text[start:boundary]
                end = offset + len(window["visibleText"].encode())
                wire_size = len(json.dumps(window, ensure_ascii=False).encode()) + 2
            blocks.append(window)
            size += wire_size
            if end < len(raw):
                following = json.dumps([native, index, end, digest], separators=(",", ":"))
                break
            index += 1
            offset = 0
        if following:
            break
        native = page["next_cursor"]
        if not native:
            break
        index = 0
        if len(blocks) >= 8:
            following = json.dumps([native, 0, 0, ""], separators=(",", ":"))
            break
    else:
        following = json.dumps([native, 0, 0, ""], separators=(",", ":"))
    return {
        "blocks": blocks,
        "next_cursor": following,
        "clipped_before": bool(cursor) or omitted,
        "omitted_before": omitted,
    }
