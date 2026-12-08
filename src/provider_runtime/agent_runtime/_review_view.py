"""Page and address provider history and the current pane's retained window."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import stat
import subprocess
from collections import Counter, OrderedDict
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeGuard
from uuid import UUID, uuid4

from wcwidth import grapheme_boundary_before, iter_graphemes

from ._review_items import (
    PANE_OUTPUT,
    in_conversation,
    item_position,
    item_projection_version,
    retained_position,
    visible_text,
)
from .errors import SessionMismatch

ReadPage = Callable[[str, str], Coroutine[Any, Any, dict[str, Any]]]
VIEW_BUDGET = (1 << 20) - (128 << 10)
WINDOW_BYTES = 8 << 20
CHILD_SCOPE_BYTES = 128 << 10
GAP_REASONS = frozenset(
    {
        "native_window_unavailable",
        "provider_connection_lost",
        "provider_projection_unverified",
        "retained_order_unverified",
        "retained_item_disagrees",
        "retention_limit",
        "retention_store_unavailable",
        "snapshot_changed_during_read",
    }
)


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


def _pane_lifetime() -> tuple[list[str | int], int] | None:
    """Verify the inherited pane against both the server and this process's tty."""
    environment = os.getenv("TMUX", "").rsplit(",", 2)
    pane = os.getenv("TMUX_PANE", "")
    if len(environment) != 3 or not re.fullmatch(r"%[0-9]+", pane):
        return None
    socket, expected_pid, session_number = environment
    if not Path(socket).is_absolute() or not session_number.isdecimal():
        return None
    try:
        owner = os.stat(socket)
        if owner.st_uid != os.getuid() or not stat.S_ISSOCK(owner.st_mode):
            return None
        result = subprocess.run(
            [
                "tmux",
                "-N",
                "-S",
                socket,
                "display-message",
                "-p",
                "-t",
                pane,
                "#{@skid_server_epoch}|#{pid}|#{start_time}|#{session_id}|#{pane_id}|"
                "#{pane_tty}|#{history_limit}|#{pane_height}",
            ],
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
            timeout=1,
            check=True,
        )
        epoch, pid, start, session, actual_pane, tty, depth, height = result.stdout.rstrip(
            "\n"
        ).split("|")
        if (
            not re.fullmatch(r"v1-[0-9a-f]{32}", epoch)
            or pid != expected_pid
            or not start.isdecimal()
            or session != "$" + session_number
            or actual_pane != pane
            or tty != os.ttyname(0)
        ):
            return None
        lines = int(depth) + int(height)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if lines < 1:
        return None
    return [os.getuid(), epoch, pid, start, session, pane], lines


@dataclass(frozen=True)
class Retained:
    row: dict[str, Any] | None
    size: int
    render_end: int


@dataclass(frozen=True)
class RecapCheckpoint:
    thread: str
    reserved: str = ""
    displayed: str = ""

    @classmethod
    def read(cls, value: object) -> RecapCheckpoint:
        if (
            not isinstance(value, list)
            or len(value) != 3
            or not all(
                isinstance(part, str) and (not part or str(UUID(part)) == part) for part in value
            )
            or not value[0]
        ):
            raise ValueError("invalid pane recap checkpoint")
        return cls(*value)


class PaneWindow:
    """Bounded host state. Durable history contributes positions, never text."""

    def __init__(
        self,
        results: Path,
        socket: str,
        lifetime: list[str | int],
        lines: int,
        resumed: bool,
        *,
        recap_scope: tuple[str, str] | None = None,
    ) -> None:
        key = hashlib.sha256("\0".join(map(str, lifetime)).encode()).hexdigest()
        path = results / f"view-{key}.json"
        self.path = path
        self.socket = socket
        self.launch_id = os.getenv("SKID_LAUNCH_ID", "")
        self.lifetime = lifetime
        self.lines = lines
        self.rendered_lines = 0
        self.cut_pending = False
        self.codex_recap: RecapCheckpoint | None = None
        self.child_scopes: OrderedDict[tuple[str, str], str] = OrderedDict()
        self.items: OrderedDict[tuple[str, ...], Retained] = OrderedDict()
        self.account = ""
        self.restored: set[tuple[str, ...]] = set()
        self.gaps: set[str] = set()
        try:
            with path.open("rb") as stream:
                owner = os.fstat(stream.fileno())
                if (
                    owner.st_uid != os.getuid()
                    or not stat.S_ISREG(owner.st_mode)
                    or owner.st_mode & 0o077
                    or owner.st_size > WINDOW_BYTES + 4096
                ):
                    raise OSError("retained view has an invalid owner or mode")
                data = json.loads(stream.read(WINDOW_BYTES + 4097))
            if data["lifetime"] != lifetime:
                self.gaps.add("native_window_unavailable")
                return
            account = data["account"]
            if not isinstance(account, str):
                raise ValueError("retained window has no account scope")
            recap = RecapCheckpoint.read(data["codex_recap"]) if "codex_recap" in data else None
            socket_changed = data.get("socket") != socket
            if socket_changed and (
                recap is None or not account or recap_scope != (account, recap.thread)
            ):
                self.gaps.add("native_window_unavailable")
                return
            self.account = account
            self.codex_recap = recap
            cut_pending = data.get("cut_pending", False)
            if type(cut_pending) is not bool:
                raise ValueError("retained window has an invalid cut marker")
            self.cut_pending = cut_pending
            scopes = data.get("child_scopes", [])
            if not isinstance(scopes, list) or _wire_size(scopes) > CHILD_SCOPE_BYTES:
                raise ValueError("retained child scopes exceed their limit")
            for scope in scopes:
                if not isinstance(scope, list) or len(scope) != 3:
                    raise ValueError("retained Claude child has no scoped position")
                thread, child, work = scope
                if (
                    not _valid_child_scope(thread, child, work)
                    or (thread, child) in self.child_scopes
                ):
                    raise ValueError("retained Claude child changed scope")
                self.child_scopes[thread, child] = work
            self.rendered_lines = data.get("rendered_lines", 0)
            if type(self.rendered_lines) is not int or self.rendered_lines < 0:
                raise ValueError("retained window has no terminal position")
            for position, row, *render_tail in data["items"]:
                key = tuple(position)
                render_end = render_tail[0] if render_tail else 0
                if (
                    len(key) not in (4, 5, 6)
                    or not all(isinstance(part, str) for part in key)
                    or len(key) == 4
                    and (row is None or not render_end)
                    or len(key) != 4
                    and not all(key)
                    or key in self.items
                    or len(render_tail) > 1
                    or type(render_end) is not int
                    or not 0 <= render_end <= self.rendered_lines
                ):
                    raise ValueError("retained item changed identity")
                if row is not None:
                    if not isinstance(row, dict) or retained_position(row) != key:
                        raise ValueError("retained item changed identity")
                    if len(key) >= 5 and item_position(row) is None:
                        # Keep the address for native reconciliation, never reuse old bytes.
                        row = None
                        self.gaps.add("provider_projection_unverified")
                self.items[key] = _retained(key, row, render_end)
            if socket_changed:
                # The window is pane-owned, but previous input and ordinary
                # projection are only loaded for the original socket.
                assert self.codex_recap is not None
                root = self.codex_recap.thread
                self.items = OrderedDict(
                    (key, entry)
                    for key, entry in self.items.items()
                    if key[:2] == ("codex", root)
                    and entry.row is not None
                    and "codex_recap" in entry.row
                )
                self.child_scopes.clear()
                self.gaps.add("native_window_unavailable")
            self.restored = {key for key, entry in self.items.items() if entry.row is not None}
            self.gaps.update(set(data["gaps"]) & GAP_REASONS)
            if path.with_suffix(".pending").exists():
                self.gaps.add("retention_store_unavailable")
        except FileNotFoundError:
            if resumed:
                self.gaps.add("native_window_unavailable")
            if path.with_suffix(".pending").exists():
                self.gaps.add("retention_store_unavailable")
        except (OSError, ValueError, KeyError, TypeError):
            self.items.clear()
            self.child_scopes.clear()
            self.restored.clear()
            self.account = ""
            self.codex_recap = None
            self.rendered_lines = 0
            self.gaps.add("retention_store_unavailable")

    def observe(
        self, position: tuple[str, ...], row: dict[str, Any], retain: bool, rendered: bool
    ) -> bool:
        prior = self.items.get(position)
        render_end = prior.render_end if prior is not None else 0
        if prior is not None and prior.row is not None:
            previous = prior.row
            same_text = previous["visibleText"] == row["visibleText"]
            if previous["sealed"] and not row["sealed"]:
                return True
            if (
                row["sealed"]
                and not retain
                and same_text
                and (not previous["sealed"] or previous["source"] == row["source"])
            ):
                # The adapter explicitly vouches for durable copies of these bytes.
                self.restored.discard(position)
            elif previous["sealed"] or not row["sealed"] and position in self.restored:
                if not same_text and "retained_item_disagrees" not in self.gaps:
                    self.gaps.add("retained_item_disagrees")
                    return self.save()
                return True
            elif not retain:
                return True
            if not same_text:
                render_end = 0
        if rendered and not render_end:
            self.rendered_lines += row["visibleText"].count("\n") + 1
            render_end = self.rendered_lines
        self.restored.discard(position)
        entry = _retained(position, row if retain else None, render_end)
        oversized = entry.size > WINDOW_BYTES
        if oversized:
            self.gaps.add("retention_limit")
            entry = _retained(position, None, render_end)
        if entry == prior and not oversized:
            return True
        if not oversized or len(position) != 4:
            self.items[position] = entry
        if rendered:
            # Only complete prints give a lower bound on later terminal lines.
            # Start and completion can interleave with other native items.
            depth = self.rendered_lines - self.lines
            for key, item in list(self.items.items()):
                if item.row is not None and 0 < item.render_end <= depth:
                    del self.items[key]
                    self.restored.discard(key)
        self._trim()
        return self.save()

    def _trim(self) -> None:
        size = sum(item.size for item in self.items.values()) + _wire_size(self.scope_rows())
        while size > WINDOW_BYTES:
            expired_position, expired = self.items.popitem(last=False)
            self.restored.discard(expired_position)
            size -= expired.size
            if expired.row is not None:
                self.gaps.add("retention_limit")

    def scope_rows(self) -> list[list[str]]:
        return [[thread, child, work] for (thread, child), work in self.child_scopes.items()]

    def remember_child_scope(self, thread: str, child: str, work: str) -> None:
        key = (thread, child)
        prior = self.child_scopes.get(key)
        if prior == work or prior == "":
            return
        if prior is not None:
            self.gaps.add("provider_projection_unverified")
            work = ""
        self.child_scopes[key] = work
        while _wire_size(self.scope_rows()) > CHILD_SCOPE_BYTES:
            self.child_scopes.popitem(last=False)
            self.gaps.add("retention_limit")
        self._trim()
        self.save()

    def confirm_archived(self, rows: list[dict[str, Any]]) -> None:
        changed = False
        for row in rows:
            if not row["sealed"] or not (position := item_position(row)):
                continue
            entry = self.items.get(position)
            if entry is None:
                continue
            prior = entry.row
            if (
                prior is not None
                and prior["visibleText"] == row["visibleText"]
                and prior.get("workId") == row.get("workId")
                and (not prior["sealed"] or prior["source"] == row["source"])
            ):
                self.items[position] = _retained(position, None, entry.render_end)
                self.restored.discard(position)
                changed = True
        if changed:
            self.save()

    def save(self) -> bool:
        # One fixed staging name per window bounds leftover bytes across a
        # worker kill. Host cleanup removes both names after the writer exits.
        binding = json.dumps(
            {
                "lifetime": self.lifetime,
                "socket": self.socket,
                "launch_id": self.launch_id,
                "account": self.account,
            },
            ensure_ascii=False,
        ).encode()
        data = json.dumps(
            {
                "rendered_lines": self.rendered_lines,
                "items": [[key, entry.row, entry.render_end] for key, entry in self.items.items()],
                "gaps": sorted(self.gaps - {"retention_store_unavailable"}),
                **({"cut_pending": True} if self.cut_pending else {}),
                **(
                    {"codex_recap": [recap.thread, recap.reserved, recap.displayed]}
                    if (recap := self.codex_recap) is not None
                    else {}
                ),
                **({"child_scopes": self.scope_rows()} if self.child_scopes else {}),
            },
            ensure_ascii=False,
        ).encode()
        pending = self.path.with_suffix(".pending")
        try:
            descriptor = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                # Cleanup can verify the binding even if the staged item write tears.
                stream.write(binding[:-1] + b",\n")
                stream.flush()
                stream.write(data[1:])
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pending, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError:
            self.gaps.add("retention_store_unavailable")
            return False
        return True


def _valid_child_scope(thread: str, child: str, work: str) -> bool:
    return (
        isinstance(thread, str)
        and 0 < len(thread.encode()) <= 64
        and "\0" not in thread
        and isinstance(child, str)
        and 0 < len(child.encode()) <= 128
        and "\0" not in child
        and isinstance(work, str)
        and len(work.encode()) <= 256
        and "\0" not in work
    )


def _retained(position: tuple[str, ...], row: dict[str, Any] | None, render_end: int) -> Retained:
    return Retained(row, _wire_size([position, row, render_end]) + 2, render_end)


def _child_address(key: tuple[str, ...]) -> tuple[str, str] | None:
    if len(key) == 6:
        return key[-1], child_cursor(key[-1])
    if key[0] == "claude" and key[3].startswith("agent:"):
        child, _, _ = key[3].partition("/")
        item, _, _ = key[3].rpartition("/")
        if child != item:
            return child, "row:" + item
    return None


def _reconcile(
    native: list[dict[str, Any]],
    local: list[tuple[tuple[str, ...], Retained]],
    more_native: bool,
    gaps: set[str],
    preserved_completions: set[str],
) -> list[dict[str, Any]]:
    """Stitch two newest-first sequences only where their shared positions prove order."""
    positions = [item_position(row) for row in native]
    native_index = {key: index for index, key in enumerate(positions) if key is not None}
    if len(native_index) != sum(key is not None for key in positions):
        gaps.add("provider_projection_unverified")
        return native
    # The one completing journal message lies after its native root input
    # and before that turn's one observed terminal result. Claude can omit
    # the message's addressed live event while still emitting both bounds.
    spans: dict[tuple[str, ...], tuple[int, int]] = {}
    if preserved_completions:
        starts = {
            key[:3] for key, _ in local if key[4] == "user" and key[3].rpartition("/")[0] == key[2]
        }
        results = Counter(
            key[:3]
            for key, entry in local
            if key[4] == "usage" and entry.row is not None and not entry.row.get("workId")
        )
        for index, key in enumerate(positions):
            if (
                key is not None
                and key[0] == "claude"
                and key[3].rpartition("/")[0] in preserved_completions
                and key[:3] in starts
                and results[key[:3]] == 1
            ):
                spans[key[:3]] = (spans.get(key[:3], (index, index))[0], index)
    # Native rows use archive order. A callback can arrive out of order, so
    # bound each retained-only row by every shared position on either side.
    upper = len(native)
    upper_bounds = []
    for key, _ in reversed(local):
        upper = min(upper, native_index.get(key, len(native)))
        if key[4] == "usage" and (span := spans.get(key[:3])) is not None:
            upper = min(upper, span[0])
        upper_bounds.append(upper)
    lower = -1
    inserts: dict[int, list[dict[str, Any]]] = {}
    matched: dict[int, dict[str, Any]] = {}
    for (key, entry), upper in zip(local, reversed(upper_bounds), strict=True):
        if (
            key[4] == "user"
            and key[3].rpartition("/")[0] == key[2]
            and (span := spans.get(key[:3])) is not None
        ):
            lower = max(lower, span[1])
        if (index := native_index.get(key)) is not None:
            lower = max(lower, index)
            if entry.row is not None:
                matched[index] = entry.row
        elif entry.row is not None:
            if upper == lower + 1 and (upper < len(native) or not more_native):
                inserts.setdefault(upper, []).append(entry.row)
            else:
                gaps.add("retained_order_unverified")
    merged = []
    for index, row in enumerate(native):
        merged.extend(inserts.get(index, ()))
        merged.append(_prefer_archived(row, matched.get(index), gaps))
    merged.extend(inserts.get(len(native), ()))
    return merged


def _prefer_archived(
    row: dict[str, Any], retained: dict[str, Any] | None, gaps: set[str]
) -> dict[str, Any]:
    if retained is not None:
        if not row["sealed"] and retained["sealed"]:
            return retained
        if row["visibleText"] != retained["visibleText"] or (
            row["sealed"] and retained["sealed"] and row["source"] != retained["source"]
        ):
            gaps.add("retained_item_disagrees")
            source = dict(retained["source"])
            source.pop("cutoff", None)
            return {**retained, "source": source, "sealed": False}
    return row


class ReviewView:
    def __init__(self) -> None:
        self.cursors: OrderedDict[str, Cursor | Forward] = OrderedDict()
        self.items: OrderedDict[tuple[str, ...], str] = OrderedDict()
        self.previous: OrderedDict[str, tuple[str, str | None]] = OrderedDict()
        self.seeks: dict[str, Seek] = {}

        self.lock = asyncio.Lock()
        self.window: PaneWindow | None = None
        self.window_bound = False
        self.context: tuple[str, str] | None = None
        self.provider_account: tuple[str, str] | None = None
        self.gaps: set[str] = set()
        self.generation = 0
        self.heads: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.scopes: OrderedDict[str, ReviewView] | None = None
        self.cursor_salt = uuid4().hex
        self.revisions: OrderedDict[str, tuple[str, tuple[str, ...]]] = OrderedDict()
        self.revision_counter = 0

    def bind_window(
        self,
        results: Path,
        socket: Path,
        *,
        resumed: bool,
        recap_scope: tuple[str, str] | None = None,
    ) -> None:
        if self.window_bound:
            return
        self.window_bound = True
        if proof := _pane_lifetime():
            self.window = PaneWindow(results, socket.name, *proof, resumed, recap_scope=recap_scope)
        elif resumed:
            self.note_gap("native_window_unavailable")

    @property
    def cut_pending(self) -> bool:
        return self.window is not None and self.window.cut_pending

    def prepare_cut(self) -> None:
        """Fence offline reads before a provider can truncate this conversation."""
        if self.window is not None:
            self.generation += 1
            self.window.cut_pending = True
            if not self.window.save():
                raise OSError("The retained conversation cut could not be fenced")

    def invalidate(
        self,
        removed: Callable[[tuple[str, ...]], bool],
        *,
        kept_children: tuple[str, set[str]] | None = None,
        recap_cut: tuple[str, list[str]] | None = None,
    ) -> None:
        """Forget every address derived from before a confirmed provider cut."""
        self.generation += 1
        self.cursor_salt = uuid4().hex
        for token in tuple(self.seeks):
            self.cancel(token)
        self.cursors.clear()
        self.items.clear()
        self.previous.clear()
        self.heads.clear()
        self.revisions.clear()
        if self.scopes is not None:
            for view in self.scopes.values():
                view.invalidate(removed)
            self.scopes.clear()
        if self.window is not None:
            discarded = [key for key in self.window.items if removed(key)]
            for key in discarded:
                del self.window.items[key]
                self.window.restored.discard(key)
            stale_scopes = []
            if kept_children is not None:
                thread, children = kept_children
                stale_scopes = [
                    key
                    for key in self.window.child_scopes
                    if key[0] == thread and key[1] not in children
                ]
                for key in stale_scopes:
                    del self.window.child_scopes[key]
            if recap_cut is not None:
                self._reconcile_recap_cut(*recap_cut)
            pending = self.window.cut_pending
            if discarded or stale_scopes or pending or recap_cut is not None:
                self.window.cut_pending = False
                if not self.window.save():
                    self.window.cut_pending = pending
                    raise OSError("The retained conversation cut could not be saved")

    def observe(
        self,
        row: dict[str, Any],
        *,
        retain: bool,
        conversation: str = "",
        rendered: bool = False,
        archival: bool = False,
    ) -> None:
        """Accept only a whole projection supplied by the subscribed reader."""
        self.generation += 1
        if conversation:
            row = in_conversation(row, conversation)
        position = item_position(row)
        if position is None or row.get("startByte", 0) or row.get("moreInItem"):
            self.note_gap("provider_projection_unverified")
            return
        window = self._observe_window(position, retain)
        if window is None:
            return
        # The adapter owns its input; a later mutation cannot change a snapshot.
        public = {**row, "source": dict(row["source"])}
        public["source"].pop("account", None)
        if archival or _child_address(position) and row["sealed"] and not rendered:
            if position not in window.items:
                self.note_gap("retained_order_unverified")
                return
            if archival:
                window.confirm_archived([public])
                return
        window.observe(position, public, retain, rendered)

    def observe_output(
        self,
        provider: str,
        conversation: str,
        work_id: str,
        text: str,
        *,
        warning: str = "",
        recap: tuple[str, str] | None = None,
    ) -> bool:
        """Record a public print, atomically with its recap cadence when present."""
        if not conversation or len(work_id.encode()) > 256 or "\0" in work_id:
            self.note_gap("provider_projection_unverified")
            return False
        self.generation += 1
        ident = f"{PANE_OUTPUT}:{uuid4().hex}"
        position = (provider, conversation, work_id, ident)
        window = self._observe_window(position, True)
        if window is None:
            return False
        row = {
            "id": ident,
            "sealed": False,
            "source": {"kind": PANE_OUTPUT, "provider": provider, "thread": conversation},
            "visibleText": visible_text(text),
            **({"workId": work_id} if work_id else {}),
            **({"codex_warning": warning} if warning else {}),
        }
        if recap is None:
            return window.observe(position, row, True, True)
        source, item = recap
        prior = window.codex_recap
        if prior is None or prior.thread != conversation or window.cut_pending:
            return False
        # This private annotation links the visible pane row to its native source
        # on a confirmed rewind. The projection and work row keep their usual IDs.
        row["codex_recap"] = [source, item]
        items, restored, rendered_lines = (
            window.items.copy(),
            window.restored.copy(),
            window.rendered_lines,
        )
        window.codex_recap = RecapCheckpoint(conversation, prior.reserved, source)
        if window.observe(position, row, True, True):
            return True
        window.codex_recap = prior
        window.items, window.restored, window.rendered_lines = items, restored, rendered_lines
        return False

    def recap_checkpoint(self, thread: str) -> RecapCheckpoint | None:
        window = self._observe_window(("codex", thread), False)
        if window is None or window.cut_pending or "retention_store_unavailable" in window.gaps:
            return None
        checkpoint = window.codex_recap
        return (
            checkpoint
            if checkpoint is not None and checkpoint.thread == thread
            else RecapCheckpoint(thread)
        )

    def recover_legacy_recap(self, thread: str, source: str, heading: str) -> None:
        window = self.window
        if (
            window is None
            or window.codex_recap is not None
            or self.recap_checkpoint(thread) is None
        ):
            return
        if any(
            key[:2] == ("codex", thread)
            and len(key) == 4
            and key[2]
            and entry.row is not None
            and entry.row["visibleText"].startswith(heading)
            for key, entry in window.items.items()
        ):
            # Older builds kept the print but did not record its source. Keep
            # the existing result and require two new completions at this tip.
            window.codex_recap = RecapCheckpoint(thread, source, source)
            window.save()

    def reserve_recap(self, thread: str, source: str) -> bool:
        checkpoint = self.recap_checkpoint(thread)
        window = self.window
        if checkpoint is None or window is None:
            return False
        prior = window.codex_recap
        window.codex_recap = RecapCheckpoint(thread, source, checkpoint.displayed)
        if window.save():
            return True
        window.codex_recap = prior
        return False

    def latest_recap(self, thread: str) -> tuple[str, str, str] | None:
        if (checkpoint := self.recap_checkpoint(thread)) is None or not checkpoint.displayed:
            return None
        assert self.window is not None
        for key, entry in reversed(self.window.items.items()):
            if key[:2] == ("codex", thread) and entry.row is not None:
                tag = entry.row.get("codex_recap")
                if isinstance(tag, list) and len(tag) == 2 and tag[0] == checkpoint.displayed:
                    return key[2], tag[1], entry.row["visibleText"]
        return None

    def _reconcile_recap_cut(self, thread: str, retained: list[str]) -> None:
        assert self.window is not None
        window = self.window
        recap = window.codex_recap
        if recap is None or recap.thread != thread:
            return
        retained_ids = set(retained)
        remaining_displays: set[str] = set()
        for key, entry in list(window.items.items()):
            if key[:2] != ("codex", thread) or entry.row is None:
                continue
            tag = entry.row.get("codex_recap")
            if isinstance(tag, list) and len(tag) == 2:
                if tag[0] in retained_ids:
                    remaining_displays.add(tag[0])
                else:
                    del window.items[key]
                    window.restored.discard(key)
        reserved = recap.reserved
        if reserved and reserved not in retained_ids:
            # The surviving tip may already have hosted an older unknown call.
            reserved = retained[0] if retained else ""
        displayed = recap.displayed
        if displayed and displayed not in retained_ids:
            displayed = next((turn for turn in retained if turn in remaining_displays), "")
        window.codex_recap = RecapCheckpoint(thread, reserved, displayed)

    def codex_warnings(self, thread: str) -> list[tuple[str, str]]:
        if (window := self._observe_window(("codex", thread), False)) is None or window.cut_pending:
            return []
        return [
            (kind, entry.row["visibleText"])
            for key, entry in window.items.items()
            if key[:3] == ("codex", thread, thread)
            and len(key) == 4
            and entry.row is not None
            and isinstance(kind := entry.row.get("codex_warning"), str)
        ]

    def remember_child_scope(self, conversation: str, child: str, work: str) -> None:
        if not work or not _valid_child_scope(conversation, child, work):
            self.note_gap("provider_projection_unverified")
            return
        if window := self._observe_window(("claude", conversation), False):
            window.remember_child_scope(conversation, child, work)

    def child_scopes(self, conversation: str) -> dict[str, str]:
        if self.window is None or not self.window.child_scopes:
            return {}
        if window := self._observe_window(("claude", conversation), False):
            return {
                child: work
                for (thread, child), work in window.child_scopes.items()
                if thread == conversation and work
            }
        return {}

    def _observe_window(self, position: tuple[str, ...], retain: bool) -> PaneWindow | None:
        if self.window is None:
            if retain:
                self.note_gap("retention_store_unavailable")
            return None
        provider = position[0]
        if self.provider_account is None:
            # The gateway keys a profile's account by the provider and canonical
            # profile home observed on this worker process.
            paths = {
                "codex": ("Codex", "CODEX_HOME", ".codex"),
                "claude": ("Claude", "CLAUDE_CONFIG_DIR", ".claude"),
            }
            if provider not in paths:
                self.note_gap("provider_projection_unverified")
                return None
            label, variable, default = paths[provider]
            try:
                root = (
                    Path(os.environ[variable]) if variable in os.environ else Path.home() / default
                )
                if not root.is_absolute():
                    raise ValueError("provider profile home is not absolute")
                home = root.resolve(strict=True)
            except (OSError, RuntimeError, ValueError):
                self.note_gap("retention_store_unavailable")
                return None
            self.provider_account = (
                provider,
                hashlib.sha256(f"{label}\0{home}".encode()).hexdigest(),
            )
        observed_provider, account = self.provider_account
        if observed_provider != provider or self.context and self.context != (account, position[1]):
            self.note_gap("provider_projection_unverified")
            return None
        if self.window.account and self.window.account != account:
            self.window.items.clear()
            self.window.child_scopes.clear()
            self.window.codex_recap = None
            self.window.restored.clear()
            self.window.rendered_lines = 0
            self.window.gaps.add("native_window_unavailable")
        self.window.account = account
        return self.window

    def note_gap(self, reason: str) -> None:
        if reason not in GAP_REASONS:
            raise ValueError("unknown review gap")
        self.generation += 1
        self.gaps.add(reason)
        if self.window is not None and reason not in self.window.gaps:
            self.window.gaps.add(reason)
            self.window.save()

    def pin(self, account: str, thread: str) -> None:
        context = (account, thread)
        if self.context is not None and context != self.context:
            raise SessionMismatch("The review conversation changed")
        self.context = context

    async def head(self, read: ReadPage, thread: str) -> tuple[str, set[str]]:
        if self.window is None:
            return "", set(self.gaps)
        if self.window.account and self.context and self.window.account != self.context[0]:
            return "", self.gaps | {"native_window_unavailable"}
        retained = [
            (key, entry) for key, entry in reversed(self.window.items.items()) if key[1] == thread
        ]
        local = [(key, entry) for key, entry in retained if len(key) != 4]
        # Pane output has its own observed order and no position in the native archive.
        output = [
            {
                name: value
                for name, value in entry.row.items()
                if name not in ("codex_warning", "codex_recap")
            }
            for key, entry in retained
            if len(key) == 4 and entry.row is not None
        ]
        gaps = self.gaps | self.window.gaps
        children: dict[str, tuple[str, set[tuple[str, ...]]]] = {}
        child_keys = set()
        for key, _ in local:
            if address := _child_address(key):
                child, start = address
                children.setdefault(child, (start, set()))[1].add(key)
                child_keys.add(key)
        oldest_detail = next(
            (
                i
                for i in reversed(range(len(local)))
                if local[i][1].row is not None or local[i][0] in child_keys
            ),
            None,
        )
        if oldest_detail is None and not output:
            return "", gaps
        anchors = (
            {key for key, _ in local[oldest_detail:] if key not in child_keys}
            if oldest_detail is not None
            else set()
        )
        generation = self.generation
        native = ""
        rows = []
        preserved_completions: set[str] = set()
        seen = set()
        size = 0
        anchored = False
        truncated = False
        for _ in range(2048):
            if native in seen:
                raise SessionMismatch("The provider repeated its page cursor")
            seen.add(native)
            page = await read(native, "desc")
            incoming = page["blocks"]
            size += _wire_size(incoming)
            if size > WINDOW_BYTES:
                gaps.add("retention_limit")
                truncated = True
                break
            rows.extend(incoming)
            preserved_completions.update(page.get("preserved_completions", ()))
            native = page["next_cursor"]
            anchored |= any(item_position(row) in anchors for row in incoming)
            if not native or (anchored or oldest_detail is None) and len(seen) >= 8:
                break
        else:
            gaps.add("retention_limit")
        if truncated and not rows:
            return "", gaps
        child_rows: dict[tuple[str, ...], dict[str, Any]] = {}
        for position, wanted in children.values():
            try:
                while position and wanted:
                    if position in seen:
                        raise SessionMismatch("The provider repeated its child page cursor")
                    if len(seen) >= 2048 or size >= WINDOW_BYTES:
                        gaps.add("retention_limit")
                        break
                    seen.add(position)
                    page = await read(position, "desc")
                    incoming = page["blocks"]
                    size += _wire_size(incoming)
                    if size > WINDOW_BYTES:
                        gaps.add("retention_limit")
                        break
                    for row in incoming:
                        if (key := item_position(row)) in wanted:
                            wanted.remove(key)
                            child_rows[key] = row
                    position = page["next_cursor"]
            except (SessionMismatch, WindowExpired):
                gaps.add("provider_projection_unverified")
        for index, (key, entry) in enumerate(local):
            if key not in child_keys:
                continue
            archived = child_rows.get(key)
            if archived is None:
                if entry.row is None:
                    gaps.add("provider_projection_unverified")
                continue
            if entry.row is not None:
                archived = _prefer_archived(archived, entry.row, gaps)
            local[index] = (key, _retained(key, archived, entry.render_end))
        merged = _reconcile(rows, local, bool(native), gaps, preserved_completions)
        if generation != self.generation:
            return "", gaps | {"snapshot_changed_during_read"}
        self.window.confirm_archived([*rows, *child_rows.values()])
        gaps.update(self.window.gaps)
        head = {"blocks": output + merged, "next_cursor": native}
        if _wire_size(head) > 2 * WINDOW_BYTES:
            gaps.add("retention_limit")
            return "", gaps
        token = "pane:" + _fingerprint(head)
        _remember(self.heads, token, head, 4)
        return token, gaps

    @staticmethod
    def show_live(
        page: dict[str, Any], rows: list[dict[str, Any]], account: str, thread: str, gaps: set[str]
    ) -> None:
        blocks = page["blocks"]
        positions = {item_position(shown): index for index, shown in enumerate(blocks)}
        size = sum(_wire_size(shown) for shown in blocks)
        for row in rows:
            source = row.get("source", {})
            if source.get("thread") != thread:
                gaps.add("provider_projection_unverified")
                continue
            position = item_position(row)
            if position is None:
                gaps.add("provider_projection_unverified")
            live = _scope({**row, "sealed": False}, account)
            live["source"].pop("cutoff", None)
            index = positions.get(position) if position is not None else None
            cost = _wire_size(live)
            if index is not None:
                shown = blocks[index]
                if shown["sealed"] or shown.get("startByte"):
                    continue
                if shown["visibleText"] != live["visibleText"]:
                    gaps.add("provider_projection_unverified")
                    continue
                cost -= _wire_size(shown)
            if size + cost > VIEW_BUDGET:
                gaps.add("retention_limit")
                continue
            size += cost
            if index is None:
                if position is not None:
                    positions[position] = len(blocks)
                blocks.append(live)
            else:
                blocks[index] = live

    def snapshot(self, page: dict[str, Any], since: str, delta: bool) -> dict[str, Any]:
        blocks = tuple(_fingerprint(block) for block in page["blocks"])
        metadata = _fingerprint({key: value for key, value in page.items() if key != "blocks"})
        state = metadata, blocks
        revision = next(reversed(self.revisions), "")
        if not revision or self.revisions[revision] != state:
            self.revision_counter += 1
            revision = f"{page['epoch']}:{self.revision_counter}"
            _remember(self.revisions, revision, state, 32)
        page["revision"] = revision
        if since == revision:
            page.update(unchanged=True, blocks=[])
        elif since:
            if delta and (base := self.revisions.get(since)) is not None:
                retain = 0
                for previous, current in zip(base[1], blocks, strict=False):
                    if previous != current:
                        break
                    retain += 1
                page.update(
                    base_revision=since, retain_blocks=retain, blocks=page["blocks"][retain:]
                )
            else:
                page["reset"] = True
        return page

    async def page(
        self, read: ReadPage, cursor: str, account: str, *, head: str = ""
    ) -> dict[str, Any]:
        location = self.cursors.get(cursor, Cursor(head))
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
        for _ in range(1 if head else 8):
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
            cursor = cursor or self._cursor(Cursor(head))
            pending = Cursor(pending.native, pending.index, pending.offset, pending.digest, cursor)
        return {
            "blocks": list(reversed(blocks)),
            "older_cursor": self._cursor(pending) if pending else "",
            "newer_cursor": newer,
            "omitted_before": omitted,
        }

    async def _read(self, read: ReadPage, native: str) -> dict[str, Any]:
        salt = self.cursor_salt
        if native.startswith("pane:"):
            digest, _, cursor = native.removeprefix("pane:").partition(":")
            head = f"pane:{digest}"
            # The pane label routes backward links to their original head.
            # Only that head needs cached bytes. The archive owns its positions.
            if not cursor and head not in self.heads:
                raise WindowExpired
            page = dict(await read(cursor, "desc") if cursor else self.heads[head])
            for field in ("next_cursor", "previous_cursor"):
                if position := page.get(field):
                    page[field] = f"{head}:{position}"
        else:
            page = await read(native, "desc")
        if salt != self.cursor_salt:
            raise WindowExpired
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
        token = _fingerprint([self.cursor_salt, repr(cursor)])
        _remember(self.cursors, token, cursor, 128)
        return token

    def _index(self, item: dict[str, Any], cursor: str) -> None:
        key = item_position(item)
        if key is not None:
            _remember(self.items, key, cursor, 2048)

    def cancel(self, token: str) -> None:
        if seek := self.seeks.pop(token, None):
            if seek.pending:
                seek.pending.cancel()
            if seek.expiry:
                seek.expiry.cancel()

    async def seek(
        self, read: ReadPage, request: dict[str, Any], account: str, thread: str, *, head: str = ""
    ) -> dict[str, Any]:
        salt = self.cursor_salt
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
            keys = [
                item_position({"source": p["source"], "id": p["source"]["item"]}) for p in parts
            ]
            routes = [_child_address(key) if key is not None else None for key in keys]
            child = routes[-1]
            if child and all(route and route[0] == child[0] for route in routes):
                # A child-only jump's neighbors come from its native history,
                # even if the occurrence has a position in the parent view.
                native = child[1]
            else:
                key = keys[-1]
                native = self.items.get(key) if key is not None else None
                # A fresh seek must use the currently reconciled pane window.
                if native and native.startswith("pane:"):
                    native = None
                if head and any(item_position(row) == key for row in self.heads[head]["blocks"]):
                    native = head
                elif source["provider"] == "codex" and native and native not in self.previous:
                    native = None
                if any(routes) and not (native and native.startswith("pane:")):
                    return {"seek_state": "unavailable", "blocks": []}
                if native is None:
                    native = (
                        source["item"].rpartition("/")[0]
                        if source["provider"] == "claude"
                        else head
                    )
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
            except asyncio.CancelledError:
                if salt != self.cursor_salt:
                    raise WindowExpired from None
                raise
            except TimeoutError:
                if seek.pending.done():
                    raise
                return {"seek_state": "finding", "continuation": token, "blocks": []}
            if salt != self.cursor_salt:
                raise WindowExpired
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


def child_cursor(thread: str, cursor: str = "") -> str:
    return "child:" + json.dumps([thread, cursor], separators=(",", ":"))


def _remember[K, V](cache: OrderedDict[K, V], key: K, value: V, bound: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > bound:
        cache.popitem(last=False)


def _scope(block: dict[str, Any], account: str) -> dict[str, Any]:
    return {**block, "source": {**block["source"], "account": account}}


def _digest(item: dict[str, Any]) -> str:
    return _fingerprint([item["source"], item["visibleText"], item.get("workId")])


def _fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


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
        if "nativeThread" in source and (
            not isinstance(source["nativeThread"], str)
            or not source["nativeThread"]
            or source["nativeThread"] == thread
            or source.get("provider") != "codex"
        ):
            return False
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end
            or source.get("kind") != "item"
            or source.get("projection")
            != item_projection_version(source.get("provider"), source.get("itemKind"))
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
