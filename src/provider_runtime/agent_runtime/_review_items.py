"""Visible provider items for a bounded passage page."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .errors import ProtocolDefect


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
        "visibleText": text,
    }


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
        raise ProtocolDefect("Historical evidence exceeds the review request bound")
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
        raise ProtocolDefect("Historical evidence has no single completed cutoff")
    return parts


def verify_window(part: dict[str, Any], text: str) -> None:
    start = part["windowStart"]
    window = part["windowText"].encode()
    if (
        not 0 <= start <= part["startByte"] < part["endByte"] <= start + len(window)
        or text.encode()[start : start + len(window)] != window
    ):
        raise ProtocolDefect("The retained provider passage changed")
