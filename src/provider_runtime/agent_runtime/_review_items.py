"""Visible provider items for a bounded passage page."""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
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
    if expected := os.getenv("SKID_REVIEW_SETTINGS"):
        if digest != expected:
            raise SessionMismatch("The source profile, model, tools or permissions changed")
    return {**settings, "settings_digest": digest}
