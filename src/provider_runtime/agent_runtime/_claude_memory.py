"""Claude's memory dialog, its user preference writer and exact source handoff."""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ._action_forms import field, form
from ._claude_import import account_paths
from ._review_items import visible_text
from ._review_view import _pane_lifetime
from .errors import AgentRuntimeError, InvalidAgentRequest, ProtocolDefect, UnsupportedCapability

if TYPE_CHECKING:
    from ._worker_claude import ClaudeWorker

INSPECT = "claude.memory.inspect"
SET = "claude.memory.set"
OPEN = "claude.memory.open"


@dataclass(frozen=True)
class Source:
    path: str
    kind: str
    label: str = dataclass_field(compare=False)
    description: str = dataclass_field(compare=False)
    exists: bool | None  # A folder row has no native existence field.


@dataclass(frozen=True)
class Dialog:
    id: str
    account: Path
    workspace: str
    enabled: bool
    toggleable: bool
    status: str
    sources: tuple[Source, ...]


def _editor() -> list[str]:
    # Only the host operator's editor may supply arguments. Source paths never
    # enter shell text. Keep the normal terminal editor available on headless hosts.
    try:
        argv = shlex.split(os.getenv("VISUAL") or os.getenv("EDITOR") or "vi")
    except ValueError:
        return []
    program = shutil.which(argv[0]) if argv else None
    return [program, *argv[1:]] if program else []


def available(worker: ClaudeWorker) -> list[dict[str, Any]]:
    thread = worker.thread_id
    actions = [
        {
            "operation": INSPECT,
            "label": "Inspect memory and instruction sources",
            "target": thread,
            "forms": [form()],
        }
    ]
    dialog = worker.claude_controls.memory
    if (
        not dialog
        or dialog.workspace != worker.review_workspace
        or dialog.account != account_paths(worker)[0]
    ):
        return actions
    reviewed = field("review_id", "Memory inspection", "choice", required=True, choices=[dialog.id])
    if dialog.toggleable and worker.client.options.cli_path is not None:
        actions.append(
            {
                "operation": SET,
                "label": f"Set auto-memory for {dialog.account.name}",
                "target": thread,
                "current": dialog.status,
                "forms": [
                    form(
                        reviewed,
                        field("enabled", "Auto-memory", "boolean", required=True),
                        field(
                            "confirm",
                            f"Save this preference for {dialog.account}",
                            "boolean",
                            required=True,
                            mustBeTrue=True,
                        ),
                    )
                ],
            }
        )
    if dialog.sources and worker.terminal.review_view.window is not None and _editor():
        actions.append(
            {
                "operation": OPEN,
                "label": "Open a memory source in the host editor",
                "target": thread,
                "forms": [
                    form(
                        reviewed,
                        field(
                            "path",
                            "Instruction file or memory folder",
                            "choice",
                            required=True,
                            choices=list(dict.fromkeys(s.path for s in dialog.sources)),
                        ),
                    )
                ],
            }
        )
    return actions


async def _read(worker: ClaudeWorker) -> Dialog:
    from ._claude_controls import _request, _rows

    workspace = worker.review_workspace
    if not workspace:
        raise UnsupportedCapability("Claude has no confirmed working directory")
    identifier, reply = await _request(worker, "get_memory_dialog")
    toggle = reply.get("auto_memory")
    if (
        not isinstance(toggle, dict)
        or type(toggle.get("enabled")) is not bool
        or type(toggle.get("toggleable")) is not bool
        or not isinstance(toggle.get("status"), str)
    ):
        raise ProtocolDefect("Claude did not report its memory preference")
    sources = []
    for name, kinds in (
        ("files", {"user", "project", "project-alt", "local", "other"}),
        ("folders", {"auto", "team", "agent"}),
    ):
        for row in _rows(reply, name):
            path, kind, label, description = (
                row.get(k) for k in ("path", "kind", "label", "description")
            )
            exists = row.get("exists") if name == "files" else None
            if (
                not isinstance(path, str)
                or not Path(path).is_absolute()
                or "\0" in path
                or not isinstance(kind, str)
                or kind not in kinds
                or not isinstance(label, str)
                or not isinstance(description, str)
                or (name == "files" and type(exists) is not bool)
                or (exists is False and kind not in ("user", "project"))
            ):
                raise ProtocolDefect("Invalid Claude memory source")
            sources.append(Source(path, kind, label, description, exists))
    return Dialog(
        identifier,
        account_paths(worker)[0],
        workspace,
        toggle["enabled"],
        toggle["toggleable"],
        toggle["status"],
        tuple(sources),
    )


def _show(worker: ClaudeWorker, dialog: Dialog) -> None:
    lines = [f"Auto-memory · {dialog.status}", f"User preferences · {dialog.account}"]
    for source in dialog.sources:
        lines.append(
            f"{source.label} · {source.path}"
            + (" · create on open" if source.exists is False else "")
        )
        if source.description:
            lines.append(source.description)
    worker._show_output(visible_text("\n".join(lines)))


def _open_source(source: Source, workspace: str) -> str:
    lifetime = _pane_lifetime()
    argv = _editor()
    if lifetime is None or not argv:
        raise UnsupportedCapability("A verified Skid terminal and host editor are required")
    _, epoch, pid, start, session, pane = lifetime[0]
    socket = os.environ["TMUX"].rsplit(",", 2)[0]
    path = Path(source.path)
    name = "instructions-" + uuid4().hex[:12]
    command = [
        "new-session",
        "-d",
        "-P",
        "-F",
        "#{session_id} #{pane_id}",
        "-s",
        name,
        "--",
        *argv,
        source.path,
    ]
    # tmux parses the if-shell branch as tmux tokens. Literal quoting keeps the
    # separately passed editor argv intact, including spaces and apostrophes.
    branch = " ".join("'" + arg.replace("'", "'\\''") + "'" for arg in command)
    observed = "|".join(
        ("#{@skid_server_epoch}", "#{pid}", "#{start_time}", "#{session_id}", "#{pane_id}")
    )
    expected = "|".join(map(str, (epoch, pid, start, session, pane)))
    condition = "#{==:" + observed + "," + expected + "}"
    created = False
    try:
        if source.exists is False:
            with path.open("xb"):
                created = True
        elif source.exists is True and not path.is_file():
            raise UnsupportedCapability(
                "The selected instruction file changed. Inspect memory again."
            )
        elif source.exists is None and not path.is_dir():
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError:
                raise ProtocolDefect(
                    "Creation of the selected memory folder could not be confirmed"
                ) from None
            created = True
    except FileExistsError:
        raise UnsupportedCapability(
            "The selected instruction file changed. Inspect memory again."
        ) from None
    except OSError:
        raise UnsupportedCapability(
            "The selected instruction source could not be opened."
        ) from None
    try:
        result = subprocess.run(
            [
                "tmux",
                "-N",
                "-S",
                socket,
                "if-shell",
                "-F",
                "-t",
                str(pane),
                condition,
                branch,
                "display-message -p -l changed",
            ],
            # tmux treats -c as a format string. The client cwd is literal.
            cwd=workspace,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise ProtocolDefect(
            "The editor terminal could not be confirmed. Inspect the source and sessions."
        ) from None
    target = result.stdout.strip()
    if not re.fullmatch(r"\$[0-9]+ %[0-9]+", target):
        if target == "changed" and not created:
            raise UnsupportedCapability("The source terminal changed. Inspect memory again.")
        raise ProtocolDefect(
            "The editor terminal could not be confirmed. Inspect the source and sessions."
        )
    return f"Editor terminal · {name} ({target})\n{source.path}"


async def apply(
    worker: ClaudeWorker,
    operation: str,
    args: dict[str, Any],
    on_native_reply: Callable[[str], None] | None,
) -> str:
    from ._claude_controls import _cli_json, _request, _rows

    state = worker.claude_controls
    if operation == INSPECT:
        if args:
            raise InvalidAgentRequest("Memory inspection takes no arguments")
        state.memory = await _read(worker)
        _show(worker, state.memory)
        return state.memory.id
    saved = state.memory
    if not saved or args.get("review_id") != saved.id:
        raise UnsupportedCapability("Inspect memory again")
    if operation == SET:
        if (
            set(args) != {"review_id", "enabled", "confirm"}
            or type(args["enabled"]) is not bool
            or args["confirm"] is not True
        ):
            raise InvalidAgentRequest("Confirm the auto-memory preference for this account")
    elif set(args) != {"review_id", "path"} or not isinstance(args["path"], str):
        raise InvalidAgentRequest("Choose one inspected memory source")
    current = await _read(worker)
    if (saved.workspace, saved.account) != (current.workspace, current.account):
        raise UnsupportedCapability("The active memory scope changed. Inspect memory again.")
    if not worker.connected or not worker.permits(operation):
        raise UnsupportedCapability("Memory control is unavailable for this profile")
    if operation == OPEN:
        selected = next((s for s in saved.sources if s.path == args["path"]), None)
        if selected is None or selected not in current.sources:
            raise UnsupportedCapability("The selected memory source changed. Inspect memory again.")
        state.memory = None
        message = await asyncio.to_thread(_open_source, selected, current.workspace)
        # The initiating dialog still authorizes the same paths. Its own creation
        # of a default changes that path's existence, and no other selection.
        if selected.exists is False:
            sources = tuple(
                replace(source, exists=True) if source == selected else source
                for source in saved.sources
            )
            saved = replace(saved, sources=sources)
        state.memory = saved
        worker._show_output(visible_text(message))
        return current.id
    if not current.toggleable or current.enabled != saved.enabled:
        state.memory = current
        _show(worker, current)
        raise UnsupportedCapability(
            "Claude's effective memory preference changed. Inspect memory again."
        )
    state.memory = None
    enabled = args["enabled"]
    result = await _cli_json(
        worker, "edit-memory-settings", "--json", payload={"autoMemoryEnabled": enabled}
    )
    if not isinstance(result, dict) or result.get("ok") is not True:
        raise ProtocolDefect("Claude did not confirm its user preference write")
    # One receipt proves the saved account setting. Its effective value can
    # legitimately differ because Claude also consults the current environment.
    for _ in range(8):
        identifier, settings = await _request(worker, "get_settings")
        if any(
            row.get("source") == "userSettings"
            and isinstance(row.get("settings"), dict)
            and row["settings"].get("autoMemoryEnabled") is enabled
            for row in _rows(settings, "sources")
        ):
            break
        await asyncio.sleep(0.1)
    else:
        raise ProtocolDefect("Claude did not confirm its saved user preference")
    if on_native_reply:
        on_native_reply(identifier)

    after = None
    for attempt in range(8):
        try:
            after = await _read(worker)
        except (AgentRuntimeError, TimeoutError):
            after = None
            break
        if after.enabled is enabled or not after.toggleable or attempt == 7:
            break
        await asyncio.sleep(0.1)
    state.memory = after
    effective = after.status if after else "unavailable"
    worker._show_output(
        visible_text(
            f"Saved user preference · {'on' if enabled else 'off'}\nEffective auto-memory · {effective}\n{current.account}"
        )
    )
    return identifier
