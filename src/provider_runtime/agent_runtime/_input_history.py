"""Search native keyboard history and retained, admitted composer input."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from heapq import merge
from pathlib import Path
from typing import Any

from ._worker_review import editor_text

CAPABILITY = "review-input-history/1"
type InputBindings = dict[str, InputBinding]
type TimedInput = tuple[int, str]
_TEXT_BYTES = 32 * 1024
_SCAN_BYTES = 16 * 1024 * 1024
_ITEMS = 16
_RESULT_BYTES = 48 * 1024
_CLAUDE_PASTE = re.compile(r"\[Pasted text #(\d+)(?: \+\d+ lines)?\]")
_CODEX_BINDING = re.compile(
    r"\[[$@][^\]\n]+\]\s*\(\s*(?:(?:app|mcp|plugin|skill|thread)://|[^)\n]*SKILL\.md\s*\))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InputBinding:
    root: str
    item: str
    steered: bool
    observed_at_ms: int | None


def read_admissions(
    results: Path, account: str, session: str | None
) -> tuple[dict[str, InputBindings], bool]:
    """Read existing atomic input receipts. Native history supplies the text."""
    threads: dict[str, InputBindings] = {}
    partial = False
    for path in results.glob("managed-*.json"):
        if "." in path.stem:
            continue  # Native owner and retirement records share the directory.
        try:
            data = json.loads(path.read_bytes())
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            partial = True
            continue
        if (
            not isinstance(data, dict)
            or not isinstance(thread := data.get("thread"), str)
            or session is not None
            and thread != session
            or not isinstance(entries := data.get("entries"), dict)
        ):
            continue
        for action, entry in entries.items():
            if (
                isinstance(entry, dict)
                and entry.get("input_mode")
                and entry.get("state") in ("accepted", "steered")
                and entry.get("thread") == thread
                and entry.get("input_account", account) == account
                and isinstance(root := entry.get("actual_root"), str)
                and root
                and isinstance(item := entry.get("accepted_item"), str)
                and item
            ):
                stamp = entry.get("admitted_at_ms")
                threads.setdefault(thread, {})[action] = InputBinding(
                    root, item, entry["state"] == "steered", stamp if type(stamp) is int else None
                )
    return threads, partial


def read_history(
    path: Path,
    provider: str,
    query: str,
    scope: tuple[str, str] | None = None,
    recent: Iterable[TimedInput] = (),
    local_partial: bool = False,
) -> dict[str, Any]:
    """Search complete native records newest-first without indexing their contents."""
    try:
        with path.open("rb") as stream:
            end = stream.seek(0, 2)
            tail = max(0, end - _SCAN_BYTES)
            stream.seek(tail)
            data = stream.read(end - tail)  # Ignore bytes appended after this read began.
    except FileNotFoundError:
        data, tail = b"", 0
    lines = data.split(b"\n")
    # A partial last record is still being appended. A bounded tail may start mid-record.
    lines = lines[1:-1] if tail else lines[:-1]
    entries: list[dict[str, str]] = []
    seen: set[str] = set()
    needle = (query.strip() if provider == "Claude" else query).lower()
    more = bool(tail) or local_partial
    result_size = 0
    native = _candidates(path, provider, needle, scope, lines)
    managed = ((stamp, text, "") for stamp, text in recent if needle in text.lower())
    for _, text, unavailable in merge(native, managed, key=lambda row: row[0], reverse=True):
        if not text or not editor_text(text) or text in seen:
            continue
        if len(entries) == _ITEMS:
            more = True
            break
        seen.add(text)
        if len(text.encode()) > _TEXT_BYTES:
            unavailable = "Input exceeds the draft limit"
            text = text[:256] + "…"
        entry = {"text": text, **({"unavailable": unavailable} if unavailable else {})}
        size = len(json.dumps(entry, ensure_ascii=False).encode())
        if result_size + size > _RESULT_BYTES:
            if not entries:
                entries.append(
                    {"text": text[:256] + "…", "unavailable": "Input exceeds the draft limit"}
                )
            more = True
            break
        entries.append(entry)
        result_size += size
    return {"entries": entries, "more": more}


def _candidates(
    path: Path,
    provider: str,
    needle: str,
    scope: tuple[str, str] | None,
    lines: list[bytes],
) -> Iterable[tuple[int, str, str]]:
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(row, dict) or scope and row.get(scope[0]) != scope[1]:
            continue
        unavailable = ""
        if provider == "Codex":
            text = row.get("text")
            if (
                not isinstance(row.get("session_id"), str)
                or type(stamp := row.get("ts")) is not int
            ):
                continue
            stamp *= 1000
            if isinstance(text, str) and _CODEX_BINDING.search(text):
                unavailable = "Native binding requires the Codex composer"
        else:
            text = row.get("display")
            if (
                not isinstance(text, str)
                or not isinstance(row.get("sessionId"), str)
                or not isinstance(row.get("project"), str)
                or type(stamp := row.get("timestamp")) is not int
                or not isinstance(pastes := row.get("pastedContents"), dict)
            ):
                continue
            display = text

            def expand(match: re.Match[str], pastes: dict[str, Any] = pastes) -> str:
                nonlocal unavailable
                paste = pastes.get(match[1])
                if isinstance(paste, dict) and paste.get("type") == "text":
                    if isinstance(content := paste.get("content"), str):
                        return content
                    digest = paste.get("contentHash")
                    if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{16}", digest):
                        try:
                            with (path.parent / "paste-cache" / f"{digest}.txt").open(
                                "rb"
                            ) as cache:
                                payload = cache.read(_TEXT_BYTES + 1)
                            if len(payload) > _TEXT_BYTES:
                                unavailable = "Input exceeds the draft limit"
                                return match[0]
                            if hashlib.sha256(payload).hexdigest()[:16] == digest:
                                return payload.decode()
                        except (OSError, UnicodeError):
                            pass
                unavailable = "Native pasted text is unavailable"
                return match[0]

            text = _CLAUDE_PASTE.sub(expand, text)
            if needle not in display.lower() and needle not in text.lower():
                continue
        if isinstance(text, str) and (provider != "Codex" or needle in text.lower()):
            yield stamp, text, unavailable


def native_input_text(content: object, *, claude: bool = False) -> str:
    """Project a bound ordinary input into the native composer's historical text."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not content:
        return ""
    text, media = "", content
    first = content[0]
    if (
        isinstance(first, dict)
        and first.get("type") == "text"
        and isinstance(caption := first.get("text"), str)
    ):
        text, media = caption, content[1:]
    if not all(
        isinstance(part, dict) and part.get("type") in ("image", "localImage", "document")
        for part in media
    ):
        return ""
    if claude and (images := sum(part["type"] == "image" for part in media)):
        labels = " ".join(f"[Image #{i}]" for i in range(1, images + 1))
        return f"{labels} {text}" if text else labels
    return text
