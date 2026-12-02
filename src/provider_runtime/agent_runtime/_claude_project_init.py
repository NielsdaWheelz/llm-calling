"""Attribute Claude /init file effects to its native tool results."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._project_init import instructions
from .errors import UnsupportedCapability

if TYPE_CHECKING:
    from .worker import Outcome

_EMPTY = sha256(b"").hexdigest()


@dataclass
class ProjectInit:
    path: Path
    before: str | None = None
    dispatched: bool = False
    completed: bool = False
    shared_turn: bool = False
    journal_unavailable: bool = False
    denied: bool = False
    written: str | None = None

    def selects(self, filename: Any) -> bool:
        return isinstance(filename, str) and self.path.parent / filename == self.path

    def observe(self, name: str, result: dict[str, Any], command: Any) -> None:
        if (
            isinstance(command, dict)
            and self.selects(command.get("file_path"))
            and self.selects(result.get("filePath"))
            and result.get("userModified") is False
            and (written := self._written(name, command, result))
        ):
            self.written = written

    def _written(self, name: str, command: dict[str, Any], result: dict[str, Any]) -> str | None:
        previous = self.written or self.before
        original = result.get("originalFile")
        if name == "Write":
            content = result.get("content")
            if (
                not isinstance(content, str)
                or content != command.get("content")
                or result.get("type") != ("create" if previous is None else "update")
            ):
                return None
            if previous is None:
                if original is not None:
                    return None
            elif not isinstance(original, str) or sha256(original.encode()).hexdigest() != previous:
                return None
            return sha256(content.encode()).hexdigest()

        old, new, all_matches = (
            result.get("oldString"),
            result.get("newString"),
            result.get("replaceAll"),
        )
        if (
            not isinstance(original, str)
            or sha256(original.encode()).hexdigest() != previous
            or not isinstance(old, str)
            or not old
            or old != command.get("old_string")
            or not isinstance(new, str)
            or new != command.get("new_string")
            or type(all_matches) is not bool
            or all_matches is not command.get("replace_all", False)
        ):
            return None
        matches = original.count(old)
        if not matches or (matches != 1 and not all_matches):
            return None
        content = original.replace(old, new, -1 if all_matches else 1)
        return sha256(content.encode()).hexdigest()

    def observe_denials(self, denials: Any) -> None:
        if isinstance(denials, list):
            self.denied |= any(
                isinstance(denial, dict)
                and denial.get("tool_name") in ("Write", "Edit")
                and isinstance(command := denial.get("tool_input"), dict)
                and self.selects(command.get("file_path"))
                for denial in denials
            )

    def readback(self, outcome: Outcome, item: str) -> tuple[str, str, str]:
        if not item:
            state = "unknown"
        elif self.completed:
            denied = self.denied and not self.shared_turn and self.written is None
            state = "refused" if denied else "applied"
        else:
            state = outcome.state
        if self.journal_unavailable:
            return item, state, "project_init_readback_unavailable"
        try:
            after = instructions(self.path)
        except (OSError, UnsupportedCapability):
            return item, state, "project_init_readback_unavailable"

        if after != self.before:
            if after is None:
                reason = "project_init_existing_removed"
            elif item and after == self.written:
                if self.before is not None:
                    reason = "project_init_existing_updated"
                elif after == _EMPTY:
                    reason = "project_init_empty_file_created"
                else:
                    reason = "project_init_file_created"
            elif self.before is not None:
                reason = "project_init_existing_changed"
            elif after == _EMPTY:
                reason = "project_init_empty_file_appeared"
            else:
                reason = "project_init_file_appeared"
            return item, state, reason

        if self.completed and item:
            if state == "refused":
                return item, state, "project_init_write_denied"
            return (
                item,
                state,
                ("project_init_no_file" if after is None else "project_init_existing_preserved"),
            )
        return item, state, outcome.reason or "outcome_unconfirmed"
