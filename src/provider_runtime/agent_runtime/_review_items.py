"""Visible provider items for a bounded passage page."""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .errors import SessionMismatch


def block(
    provider: str, thread: str, turn: str, item: str, kind: str, cutoff: str | None, text: str
) -> dict[str, Any]:
    return {
        "id": item,
        "source": {
            "kind": "item",
            "provider": provider,
            "thread": thread,
            "turn": turn,
            "item": item,
            "itemKind": kind,
            **({"cutoff": cutoff} if cutoff else {}),
        },
        "visibleText": visible_text(text),
    }


def visible_text(text: str) -> str:
    unstyled = re.sub(r"\x1b\[[0-9;:]*m", "", text)
    return "".join(
        c if c in "\n\t" or unicodedata.category(c) != "Cc" else repr(c)[1:-1] for c in unstyled
    )


def text_parts(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        part["text"]
        for part in content
        if isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    )


def fork_parts(provider: str, thread: str, cutoff: str) -> list[dict[str, Any]]:
    with Path(os.environ["SKID_REVIEW_EVIDENCE"]).open("rb") as f:
        data = f.read(65537)
    if len(data) > 65536:
        raise SessionMismatch("Historical evidence exceeds the review request bound")
    parts = json.loads(data)["parts"]
    if (
        not parts
        or any(
            part["source"].get("kind") != "item"
            or part["source"].get("provider") != provider
            or part["source"].get("thread") != thread
            or not part["source"].get("cutoff")
            for part in parts
        )
        or parts[-1]["source"]["cutoff"] != cutoff
    ):
        raise SessionMismatch("Historical evidence has no single completed cutoff")
    return parts


def verify_window(part: dict[str, Any], text: str) -> None:
    start = part["windowStart"]
    window = part["windowText"].encode()
    if (
        not 0 <= start <= part["startByte"] < part["endByte"] <= start + len(window)
        or text.encode()[start : start + len(window)] != window
    ):
        raise SessionMismatch("The retained provider passage changed")


def launch_settings(
    cwd: Path, model: str | None, effort: str | None, authority: object
) -> dict[str, Any]:
    settings = {"cwd": str(cwd), "model": model, "effort": effort}
    digest = hashlib.sha256(
        json.dumps([settings, authority], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {**settings, "settings_digest": digest}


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
                overhead = wire_size - len(json.dumps(remaining, ensure_ascii=False).encode())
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
