"""Bind native project initialization to the selected local instruction file."""

from __future__ import annotations

from hashlib import file_digest, sha256
from pathlib import Path
from stat import S_ISREG
from typing import TYPE_CHECKING, Any

from ._action_forms import field, form
from .errors import InvalidAgentRequest, ProtocolDefect, UnsupportedCapability

if TYPE_CHECKING:
    from .worker import Outcome

OPERATION = "project.init"
PRESET_GRANT = "preset.command.init"
_EMPTY_FILE = sha256(b"").hexdigest()


def offer(thread: str, cwd: str) -> dict[str, Any]:
    return {
        "operation": OPERATION,
        "target": thread,
        "label": "Initialize project instructions",
        "forms": [form(field("cwd", "Project folder", "choice", required=True, choices=[cwd]))],
    }


def selected_file(args: dict[str, Any], cwd: str | None, name: str) -> Path:
    if set(args) != {"cwd"} or not isinstance(args["cwd"], str):
        raise InvalidAgentRequest("Project initialization requires the selected folder")
    if not cwd or args["cwd"] != cwd:
        raise UnsupportedCapability("The selected project folder changed")
    path = Path(cwd)
    if not path.is_absolute() or not path.is_dir() or path.resolve(strict=True) != path:
        raise UnsupportedCapability("Project initialization requires an exact local folder")
    return path / name


def instructions(path: Path) -> str | None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if not S_ISREG(mode):
        raise UnsupportedCapability("Project instructions must be a regular file")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def readback(
    path: Path,
    before: str | None,
    outcome: Outcome,
    item: str,
) -> tuple[str, str, str]:
    if not item:
        if outcome.reason in ("busy", "provider_refused", "capacity_refused"):
            raise UnsupportedCapability("The provider refused project initialization")
        raise ProtocolDefect("The provider did not identify the project initialization turn")
    try:
        after = instructions(path)
    except UnsupportedCapability as error:
        raise ProtocolDefect("The instructions changed to a non-regular file") from error
    if outcome.state == "unknown":
        if before is None and after is not None:
            reason = (
                "project_init_empty_file_appeared"
                if after == _EMPTY_FILE
                else "project_init_file_appeared"
            )
            return item, "unknown", reason
        return item, "unknown", "outcome_unconfirmed"
    if before is not None and after != before:
        if outcome.state == "answered":
            return item, "failed", "project_init_existing_changed"
        return item, outcome.state, "project_init_existing_changed"
    if before is None and after is not None:
        if after == _EMPTY_FILE:
            state = "refused" if outcome.state == "answered" else outcome.state
            return item, state, "project_init_empty_file_created"
        if outcome.state != "answered":
            return item, outcome.state, "project_init_file_created"
        return item, "applied", ""
    if outcome.state != "answered":
        return item, outcome.state, outcome.reason or "project_init_native_failed"
    if before is not None:
        return item, "refused", "project_init_existing_preserved"
    return item, "refused", "project_init_no_file"
