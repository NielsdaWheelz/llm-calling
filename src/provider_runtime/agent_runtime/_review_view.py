"""Page and address the provider's visible conversation without retaining its text."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, TypeGuard
from uuid import uuid4

from wcwidth import grapheme_boundary_before, iter_graphemes

from ._review_items import PROJECTION
from .errors import SessionMismatch

ReadPage = Callable[[str, str], Coroutine[Any, Any, dict[str, Any]]]
VIEW_BUDGET = (1 << 20) - (128 << 10)


class WindowExpired(Exception):
    pass


class SeekBusy(Exception):
    pass


@dataclass(frozen=True)
class Cursor:
    native: str = ""
    index: int = 0
    offset: int = 0  # projected bytes already shown, counting back from the end
    digest: str = ""
    newer: str = ""


@dataclass(frozen=True)
class Forward:
    native: str
    index: int  # -1 starts at the oldest block in the native page
    offset: int  # projected byte offset, counting from the start
    older: str
    digest: str = ""
    expected_next: str | None = None


@dataclass
class Seek:
    request: dict[str, Any]
    cursor: str
    next_part: int
    verified: list[dict[str, Any]] = field(default_factory=list)
    blocks: list[dict[str, Any]] = field(default_factory=list)
    pending: asyncio.Task[dict[str, Any]] | None = None
    expiry: asyncio.TimerHandle | None = None
    right: tuple[str, int, int, int, str] | None = None
    last_start: int = 0
    running: bool = False


class ReviewView:
    def __init__(self) -> None:
        self.cursors: OrderedDict[str, Cursor | Forward] = OrderedDict()
        self.items: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self.previous: OrderedDict[str, tuple[str, str | None]] = OrderedDict()
        self.seeks: dict[str, Seek] = {}

    async def page(self, read: ReadPage, cursor: str, account: str) -> dict[str, Any]:
        location = self.cursors.get(cursor, Cursor())
        if cursor and cursor not in self.cursors:
            raise WindowExpired
        if isinstance(location, Forward):
            return await self._forward_page(read, cursor, location, account)
        native, index, offset = location.native, location.index, location.offset
        blocks = []
        budget = VIEW_BUDGET
        omitted = False
        pending: Cursor | None = None
        newer = location.newer
        # Fetch a few native pages per view so short turns group together. A seek
        # calls the provider one page at a time instead.
        for _ in range(8):
            page = await self._read(read, native)
            rows = page["blocks"]
            if location.digest and not index < len(rows):
                raise SessionMismatch("The continued provider item disappeared")
            while index < len(rows):
                item = _scope(rows[index], account)
                self._index(item, native)
                text = item["visibleText"]
                raw = text.encode()
                prior = _digest(item)
                if location.digest and prior != location.digest:
                    raise SessionMismatch("The continued provider item changed")
                if not newer and location.digest:
                    newer = self._forward_cursor(
                        native, index, len(raw) - offset, len(raw), prior, cursor
                    )
                location = Cursor(newer=location.newer)
                end = len(raw) - offset
                window = {**item, "startByte": 0, "visibleText": raw[:end].decode()}
                cost = _wire_size(window)
                if cost > budget:
                    if blocks:
                        pending = Cursor(native, index, offset, prior)
                        break
                    fitted, count = _fit_window(window, budget, forward=False)
                    offset += count
                    if fitted is None:
                        omitted = True
                        if offset == len(raw):
                            index += 1
                            offset = 0
                        else:
                            pending = Cursor(native, index, offset, prior)
                            break
                        continue
                    blocks.append(fitted)
                    pending = Cursor(native, index, offset, prior)
                    break
                blocks.append(window)
                budget -= cost
                index += 1
                offset = 0
            if pending:
                break
            native = page["next_cursor"]
            if not native:
                break
            index = 0
        else:
            pending = Cursor(native)
        if pending:
            # A cursor can be revisited until its bounded lease is evicted.
            cursor = cursor or self._cursor(Cursor())
            pending = Cursor(pending.native, pending.index, pending.offset, pending.digest, cursor)
        return {
            "blocks": list(reversed(blocks)),
            "older_cursor": self._cursor(pending) if pending else "",
            "newer_cursor": newer,
            "omitted_before": omitted,
        }

    async def _read(self, read: ReadPage, native: str) -> dict[str, Any]:
        page = await read(native, "desc")
        if previous := page.get("previous_cursor"):
            if native not in self.previous:
                _remember(self.previous, native, (previous, None), 2048)
        if following := page["next_cursor"]:
            if following == native:
                raise SessionMismatch("The provider repeated its page cursor")
            _remember(self.previous, following, (native, following), 2048)
        return page

    def _forward_cursor(
        self, native: str, index: int, offset: int, size: int, digest: str, older: str
    ) -> str:
        if index or offset < size:
            return self._cursor(Forward(native, index, offset, older, digest))
        if previous := self.previous.get(native):
            return self._cursor(Forward(previous[0], -1, 0, older, expected_next=previous[1]))
        return ""

    async def _forward_page(
        self, read: ReadPage, cursor: str, location: Forward, account: str
    ) -> dict[str, Any]:
        native, index, offset = location.native, location.index, location.offset
        digest, expected = location.digest, location.expected_next
        blocks = []
        budget = VIEW_BUDGET
        omitted = False
        pending = ""
        visited = set()
        for _ in range(8):
            if native in visited:
                raise WindowExpired
            visited.add(native)
            page = await self._read(read, native)
            if expected is not None and page["next_cursor"] != expected:
                raise WindowExpired
            rows = page["blocks"]
            if index == -1:
                index = len(rows) - 1
            if index >= len(rows):
                raise WindowExpired
            while index >= 0:
                item = _scope(rows[index], account)
                self._index(item, native)
                found = _digest(item)
                if digest and found != digest:
                    raise WindowExpired
                digest = ""
                raw = item["visibleText"].encode()
                if offset > len(raw):
                    raise WindowExpired
                if offset < len(raw):
                    window = {**item, "startByte": offset, "visibleText": raw[offset:].decode()}
                    cost = _wire_size(window)
                    if cost > budget:
                        if blocks:
                            pending = self._cursor(Forward(native, index, offset, cursor, found))
                            break
                        fitted, count = _fit_window(window, budget, forward=True)
                        if fitted is None:
                            omitted = True
                        else:
                            blocks.append(fitted)
                        offset += count
                        if offset < len(raw):
                            pending = self._cursor(Forward(native, index, offset, cursor, found))
                            break
                    else:
                        blocks.append(window)
                        budget -= cost
                index -= 1
                offset = 0
            if pending:
                break
            previous = self.previous.get(native)
            if previous is None:
                break
            native, expected = previous
            index = -1
        else:
            pending = self._cursor(Forward(native, -1, 0, cursor, expected_next=expected))
        return {
            "blocks": blocks,
            "older_cursor": location.older,
            "newer_cursor": pending,
            "omitted_before": omitted,
        }

    def _cursor(self, cursor: Cursor | Forward) -> str:
        # Repeated latest polling must not evict a viewer's reading cursors.
        token = hashlib.sha256(repr(cursor).encode()).hexdigest()
        _remember(self.cursors, token, cursor, 128)
        return token

    def _index(self, item: dict[str, Any], cursor: str) -> None:
        source = item["source"]
        key = source["thread"], source["turn"], source["item"]
        _remember(self.items, key, cursor, 2048)

    def cancel(self, token: str) -> None:
        if seek := self.seeks.pop(token, None):
            if seek.pending:
                seek.pending.cancel()
            if seek.expiry:
                seek.expiry.cancel()

    async def seek(
        self, read: ReadPage, request: dict[str, Any], account: str, thread: str
    ) -> dict[str, Any]:
        token = request.get("continuation", "")
        if request.get("cancel") is True:
            self.cancel(token)
            return {"seek_state": "cancelled", "blocks": []}
        request = {key: value for key, value in request.items() if key != "continuation"}
        parts = request.get("parts")
        seal = request.get("seal", False)
        if not isinstance(seal, bool) or not _valid_parts(parts, account, thread, seal):
            raise ValueError("Invalid passage range")
        if token:
            seek = self.seeks.get(token)
            if seek is None:
                raise WindowExpired
            if seek.request != request:
                raise SessionMismatch("The source lookup changed")
            if seek.running:
                raise SeekBusy
        else:
            source = parts[-1]["source"]
            key = thread, source["turn"], source["item"]
            native = self.items.get(key)
            if source["provider"] == "codex" and native and native not in self.previous:
                native = None
            if native is None:
                native = source["item"].rpartition("/")[0] if source["provider"] == "claude" else ""
            if len(self.seeks) == 8:
                raise SeekBusy
            token = str(uuid4())
            seek = Seek(request, native, len(parts) - 1)
            self.seeks[token] = seek
            seek.expiry = asyncio.get_running_loop().call_later(60, self.cancel, token)
        seek.running = True
        try:
            if not seek.pending:
                seek.pending = asyncio.create_task(self._read(read, seek.cursor))
            try:
                page = await asyncio.wait_for(asyncio.shield(seek.pending), 0.7)
            except TimeoutError:
                if seek.pending.done():
                    raise
                return {"seek_state": "finding", "continuation": token, "blocks": []}
            seek.pending = None
            rows = page["blocks"]
            for index, raw in enumerate(rows):
                item = _scope(raw, account)
                self._index(item, seek.cursor)
                match = parts[seek.next_part]
                if item["source"] != match["source"]:
                    if seek.verified:
                        raise OccurrenceGone
                    continue
                start, end = match["startByte"], match["endByte"]
                hi = end
                if seek.verified and (
                    seek.last_start != 0 or end != len(item["visibleText"].encode())
                ):
                    raise OccurrenceGone
                while item["source"] == match["source"]:
                    verified = _verify(item, match, seal)
                    seek.verified.append(verified)
                    seek.next_part -= 1
                    start = match["startByte"]
                    if seek.next_part < 0:
                        break
                    match = parts[seek.next_part]
                    if match["source"] == item["source"] and match["endByte"] != start:
                        raise OccurrenceGone
                seek.last_start = start
                center = _center(item, start, hi)
                if seek.right is None:
                    edge = center.get("startByte", 0) + len(center["visibleText"].encode())
                    seek.right = (
                        seek.cursor,
                        index,
                        edge,
                        len(item["visibleText"].encode()),
                        _digest(item),
                    )
                seek.blocks.append(center)
                if seek.next_part < 0:
                    self.cancel(token)
                    if seal:
                        verified = list(reversed(seek.verified))
                        return {
                            "seek_state": "found",
                            "blocks": [],
                            "citation": {
                                "id": str(uuid4()),
                                "text": _words(verified),
                                "parts": verified,
                            },
                        }
                    native, i, edge, raw_size, digest = seek.right
                    jump = self._cursor(Cursor(native, i, raw_size - edge, digest))
                    newer = self._forward_cursor(native, i, edge, raw_size, digest, jump)
                    remaining = center.get("startByte", 0)
                    older = ""
                    if remaining:
                        raw_text = item["visibleText"].encode()
                        older = self._cursor(
                            Cursor(
                                seek.cursor, index, len(raw_text) - remaining, _digest(item), jump
                            )
                        )
                    elif index + 1 < len(rows):
                        older = self._cursor(Cursor(seek.cursor, index + 1, newer=jump))
                    elif page["next_cursor"]:
                        older = self._cursor(Cursor(page["next_cursor"], newer=jump))
                    return {
                        "seek_state": "found",
                        "blocks": list(reversed(seek.blocks)),
                        "older_cursor": older,
                        "newer_cursor": newer,
                    }
            seek.cursor = page["next_cursor"]
            if seek.cursor:
                return {"seek_state": "finding", "continuation": token, "blocks": []}
            raise OccurrenceGone
        except (OccurrenceGone, SessionMismatch):
            self.cancel(token)
            return {"seek_state": "unavailable", "blocks": []}
        except BaseException:
            self.cancel(token)
            raise
        finally:
            seek.running = False


class OccurrenceGone(Exception):
    pass


def _remember[K, V](cache: OrderedDict[K, V], key: K, value: V, bound: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > bound:
        cache.popitem(last=False)


def _scope(block: dict[str, Any], account: str) -> dict[str, Any]:
    return {**block, "source": {**block["source"], "account": account}}


def _digest(item: dict[str, Any]) -> str:
    return hashlib.sha256(item["id"].encode() + b"\0" + item["visibleText"].encode()).hexdigest()


def _wire_size(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode()) + 2


def _fit_window(
    window: dict[str, Any], budget: int, *, forward: bool
) -> tuple[dict[str, Any] | None, int]:
    text = window["visibleText"]
    start = window["startByte"]

    def fit(count: int) -> dict[str, Any]:
        if forward:
            end = grapheme_boundary_before(text, count + 1)
            return {**window, "visibleText": text[:end]}
        left = len(text) - count
        if 0 < left < len(text):
            boundary = grapheme_boundary_before(text, left + 1)
            if boundary != left:
                left = boundary + len(next(iter_graphemes(text, start=boundary)))
        return {
            **window,
            "startByte": start + len(text[:left].encode()),
            "visibleText": text[left:],
        }

    low, high = 0, min(len(text), budget)
    while low < high:
        middle = (low + high + 1) // 2
        if _wire_size(fit(middle)) <= budget:
            low = middle
        else:
            high = middle - 1
    fitted = fit(low)
    if fitted["visibleText"]:
        return fitted, len(fitted["visibleText"].encode())
    # Keep stepping if a single grapheme cannot be represented within the wire bound.
    if forward:
        return None, len(next(iter_graphemes(text)).encode())
    return None, len(text[grapheme_boundary_before(text, len(text)) :].encode())


def _center(item: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    text = item["visibleText"]
    if len(text.encode()) <= 48 << 10:
        return item
    # A result may have megabytes of neighbors. Keep only real editable
    # positions around the selection. The item cursor supplies other windows.
    raw = text.encode()
    left = len(raw[: max(0, start - 1024)].decode(errors="ignore"))
    right = len(raw[: end + 1024].decode(errors="ignore"))
    left = grapheme_boundary_before(text, left + 1) if left else 0
    if right < len(text):
        right = max(len(raw[:end].decode()), grapheme_boundary_before(text, right + 1))
    return {**item, "startByte": len(text[:left].encode()), "visibleText": text[left:right]}


def _valid_parts(
    parts: Any, account: str, thread: str, seal: bool
) -> TypeGuard[list[dict[str, Any]]]:
    if not isinstance(parts, list) or not 0 < len(parts) <= 64:
        return False
    size = 0
    for part in parts:
        if not isinstance(part, dict) or not isinstance(source := part.get("source"), dict):
            return False
        start, end = part.get("startByte"), part.get("endByte")
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end
            or source.get("kind") != "item"
            or source.get("projection") != PROJECTION
            or source.get("account") != account
            or source.get("thread") != thread
            or any(
                not isinstance(source.get(key), str) or not source[key]
                for key in ("item", "turn", "provider", "itemKind", "cutoff")
            )
        ):
            return False
        size += end - start
        if seal:
            if (
                not isinstance(part.get("text"), str)
                or len(part["text"].encode()) != end - start
                or part.get("prefixDigest")
            ):
                return False
        elif (
            not isinstance(digest := part.get("prefixDigest"), str)
            or len(digest) != 64
            or set(digest) - set("0123456789abcdef")
        ):
            return False
    return size + len(parts) - 1 <= 32 << 10


def _verify(item: dict[str, Any], part: dict[str, Any], seal: bool) -> dict[str, Any]:
    text = item["visibleText"]
    raw = text.encode()
    start, end = part["startByte"], part["endByte"]
    if not item["sealed"] or end > len(raw):
        raise OccurrenceGone
    try:
        left, right = len(raw[:start].decode()), len(raw[:end].decode())
    except UnicodeError:
        raise OccurrenceGone from None
    if (left and grapheme_boundary_before(text, left + 1) != left) or (
        right != len(text) and grapheme_boundary_before(text, right + 1) != right
    ):
        raise OccurrenceGone
    digest = hashlib.sha256(raw[:end]).hexdigest()
    words = text[left:right]
    if (seal and part["text"] != words) or (not seal and part["prefixDigest"] != digest):
        raise OccurrenceGone
    return {**part, "prefixDigest": digest, "text": words}


def _words(parts: list[dict[str, Any]]) -> str:
    words, previous = [], None
    for part in parts:
        if previous is not None and previous != part["source"]:
            words.append("\n")
        words.append(part.pop("text"))
        previous = part["source"]
    return "".join(words)
