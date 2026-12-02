"""Focus observations from the interactive tmux pane, using its existing input parser."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from typing import Literal
from uuid import uuid4

from prompt_toolkit.application import Application
from prompt_toolkit.input.vt100 import Vt100Input
from prompt_toolkit.input.vt100_parser import Vt100Parser
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys

type Focus = Literal["focused", "blurred", "closed"]
type ReportFocus = Callable[[str, int, Focus], str]
type ClientID = tuple[int, str]

_FOCUS_BYTES: dict[str, Focus] = {"\x1b[I": "focused", "\x1b[O": "blurred"}
_REFRESH_SECONDS = 45  # Renew the provider's 150-second view lease.


class _FocusParser(Vt100Parser):
    def _get_match(self, prefix: str) -> Keys | tuple[Keys, ...] | None:
        return Keys.Ignore if prefix in _FOCUS_BYTES else super()._get_match(prefix)


def _client_exited(client: ClientID) -> bool:
    try:
        os.kill(client[0], 0)
    except ProcessLookupError:
        return True
    except OSError:
        pass
    return False


class TerminalFocus:
    def __init__(self, lifetime: list[str | int], report: ReportFocus) -> None:
        _, self._server_epoch, self._server_pid, self._server_start, _, self._pane = map(
            str, lifetime
        )
        # PaneWindow has already verified this server, pane and the worker's stdin tty.
        self._socket = os.environ["TMUX"].rsplit(",", 2)[0]
        self._report = report
        self._changed = asyncio.Event()
        self._received: Focus | None = None
        self._viewer = ""
        self._sequence = 0
        self._state: Focus | None = None
        self._attached_clients: set[ClientID] = set()
        self._verified = False

    def _publish(self, focus: Focus) -> str:
        viewer = self._viewer or str(uuid4())
        sequence = self._sequence + (self._state is not None and self._state != focus)
        reply = self._report(viewer, sequence, focus)
        self._verified = reply == "accepted"
        if self._verified or self._viewer:
            self._viewer, self._sequence, self._state = viewer, sequence, focus
        return reply

    def _close(self) -> str:
        reply = self._report(self._viewer, self._sequence + 1, "closed") if self._viewer else ""
        if reply == "accepted":
            self._viewer, self._sequence, self._state = "", 0, None
            self._attached_clients.clear()
        self._verified = False
        return reply

    @asynccontextmanager
    async def observe(self, app: Application[str]) -> AsyncIterator[None]:
        raw = app.input
        if not isinstance(raw, Vt100Input) or not os.isatty(raw.fileno()):
            yield
            return

        parser = raw.vt100_parser
        enabled = False

        def input_key(key: KeyPress) -> None:
            if key.key == Keys.Ignore and key.data in _FOCUS_BYTES:
                self._received = _FOCUS_BYTES[key.data]
                if self._received == "focused" and self._verified and self._state == "blurred":
                    # Cancel an existing away interval before a following focus-out
                    # or a pending tmux lookup can overtake the observed return.
                    self._publish("focused")
                self._changed.set()
            else:
                parser.feed_key_callback(key)

        def enable(_app: Application[str]) -> None:
            nonlocal enabled
            if enabled:
                return
            enabled = True
            app.output.write_raw("\x1b[?1004h")
            app.output.flush()

        raw.vt100_parser = _FocusParser(input_key)
        app.after_render += enable  # Prompt Toolkit enters raw mode before the first draw.
        task = asyncio.create_task(self._watch())
        try:
            yield
        finally:
            task.cancel()
            raw.vt100_parser = parser
            app.after_render -= enable
            if enabled:
                app.output.write_raw("\x1b[?1004l")
                app.output.flush()
            with suppress(asyncio.CancelledError):
                await task

    async def _attached(self) -> dict[ClientID, tuple[str, bool, bool]] | None:
        """Corroborate a pane focus event with the exact server's actual tty clients."""
        args = (
            "tmux",
            "-N",
            "-S",
            self._socket,
            "display-message",
            "-pt",
            self._pane,
            "#{@skid_server_epoch}|#{pid}|#{start_time}",
            ";",
            "show-options",
            "-sv",
            "focus-events",
            ";",
            "list-clients",
            "-F",
            "#{client_pid}|#{client_created}|#{pane_id}|#{client_flags}|#{client_termfeatures}",
        )
        try:
            process = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError:
            return None
        try:
            output, _ = await asyncio.wait_for(process.communicate(), timeout=1)
            server, enabled, *rows = output.decode().splitlines()
            expected = "|".join((self._server_epoch, self._server_pid, self._server_start))
            if process.returncode or server != expected or enabled != "on":
                return None
            clients = {}
            for row in rows:
                pid, created, pane, flags, features = row.split("|")
                flags = flags.split(",")
                if "attached" in flags and "control-mode" not in flags:
                    if not pid.isdecimal() or int(pid) <= 0 or not created.isdecimal():
                        return None
                    clients[(int(pid), created)] = (
                        pane,
                        "focused" in flags,
                        "focus" in features.split(","),
                    )
            return clients
        except (TimeoutError, ValueError):
            return None
        finally:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()

    async def _watch(self) -> None:
        try:
            while True:
                try:
                    await asyncio.wait_for(
                        self._changed.wait(), timeout=_REFRESH_SECONDS if self._viewer else None
                    )
                except TimeoutError:
                    pass
                received, self._received = self._received, None
                self._changed.clear()
                clients = await self._attached()
                if self._changed.is_set():
                    continue
                if clients is None:
                    self._verified = False
                    continue

                attached = self._attached_clients
                shown = {client for client, (pane, _, _) in clients.items() if pane == self._pane}
                unresolved = any(
                    client not in clients and not _client_exited(client) for client in attached
                )
                if attached and not attached & shown and not unresolved:
                    if self._close() != "accepted":
                        continue
                if not shown or not all(clients[client][2] for client in shown):
                    self._verified = False
                    continue
                observed: Focus = (
                    "focused" if any(clients[client][1] for client in shown) else "blurred"
                )
                if received == "focused" == observed and not unresolved:
                    pass
                elif received == "blurred" == observed:
                    # tmux also emits focus-out on selection and client loss.
                    if not self._verified or attached != shown:
                        self._verified = False
                        continue
                elif (
                    received is not None
                    or not self._verified
                    or self._state != observed
                    or not attached <= shown
                ):
                    self._verified = False
                    continue

                reply = self._publish(observed)
                if reply == "changed" and received == "focused" == observed:
                    # An expired id can only close. A real focus-in can rebind it.
                    if self._close() == "accepted":
                        reply = self._publish(observed)
                if reply == "accepted":
                    self._attached_clients = shown
        finally:
            self._close()
