"""Join an optional approval note to the native tool and its successful hook write."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

_HEADER = "guidance submitted with this skid approval "
_EVENTS = ("PostToolUse", "PostToolUseFailure")


def retained_guidance(attachment: Any) -> str | None:
    if not isinstance(attachment, dict) or attachment.get("type") != "hook_additional_context":
        return None
    event = attachment.get("hookEvent")
    content = attachment.get("content")
    if (
        event not in _EVENTS
        or attachment.get("hookName") != f"{event}:Bash"
        or not isinstance(attachment.get("toolUseID"), str)
        or not isinstance(content, list)
        or len(content) != 1
        or not isinstance(text := content[0], str)
        or not text.startswith(_HEADER)
    ):
        return None
    request, separator, note = text[len(_HEADER) :].partition("\n")
    try:
        if separator and note and str(UUID(request)) == request:
            return text
    except ValueError:
        pass
    return None


@dataclass
class _Note:
    request: str
    tool: str
    work: str
    text: str
    enabled: Callable[[], bool]
    decision_sent: bool = False
    hook_requested: bool = False
    outcome: str = ""


class ClaudeApprovalGuidance:
    def __init__(
        self, submitted: Callable[[str], None], status: Callable[[str, str], None]
    ) -> None:
        self.submitted = submitted
        self.status = status
        self.notes: dict[str, _Note] = {}
        self.hooks: dict[str, tuple[_Note, str]] = {}

    def prepare(
        self, request: str, tool: str, work: str, note: str, enabled: Callable[[], bool]
    ) -> None:
        self.notes[tool] = _Note(request, tool, work, f"{_HEADER}{request}\n{note}", enabled)

    def decision_submitted(self, request: str) -> None:
        for note in self.notes.values():
            if note.request == request:
                note.decision_sent = True
                if note.outcome:
                    self._finish(note)
                else:
                    self.status(
                        f"approval sent for {request} · guidance awaits tool completion", note.work
                    )
                return
        self.submitted(request)

    def received(self, packet: dict[str, Any]) -> None:
        if packet.get("type") == "control_cancel_request":
            identifier = packet.get("request_id")
            if isinstance(identifier, str) and (match := self.hooks.pop(identifier, None)):
                note = match[0]
                note.outcome = "claude closed the guidance request"
                if note.decision_sent:
                    self._finish(note)
            return
        request = packet.get("request") or {}
        if packet.get("type") != "control_request" or request.get("subtype") != "hook_callback":
            return
        inputs = request.get("input") or {}
        tool = request.get("tool_use_id")
        if (
            isinstance(tool, str)
            and (note := self.notes.get(tool))
            and inputs.get("tool_use_id") == tool
            and inputs.get("tool_name") == "Bash"
            and (event := inputs.get("hook_event_name")) in _EVENTS
            and isinstance(request_id := packet.get("request_id"), str)
        ):
            note.hook_requested = True
            self.hooks[request_id] = note, event

    def tool_result(self, message: dict[str, Any]) -> None:
        metadata = message.get("tool_result_meta")
        if not self.notes or not isinstance(metadata, list):
            return
        errors = {
            part.get("tool_use_id")
            for part in (message.get("message") or {}).get("content", ())
            if isinstance(part, dict)
            and part.get("type") == "tool_result"
            and part.get("is_error") is True
        }
        for item in metadata:
            if (
                isinstance(item, dict)
                and item.get("non_execution_kind") == "user-rejected"
                and isinstance(tool := item.get("id"), str)
                and tool in errors
                and (note := self.notes.get(tool)) is not None
                and not note.hook_requested
            ):
                note.outcome = "guidance delivery unconfirmed after claude ended the tool request"
                if note.decision_sent:
                    self._finish(note)

    async def hook(self, inputs: dict[str, Any], tool: str | None, _context: Any) -> dict[str, Any]:
        event = inputs.get("hook_event_name")
        if (
            not tool
            or inputs.get("tool_use_id") != tool
            or inputs.get("tool_name") != "Bash"
            or event not in _EVENTS
            or (note := self.notes.get(tool)) is None
            or not note.enabled()
        ):
            return {}
        return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": note.text}}

    def begin(self, response: dict[str, Any]) -> tuple[tuple[_Note, str] | None, bool]:
        # Once a write starts, a concurrent cancel cannot prove that the note stayed local.
        match = self.hooks.pop(response.get("request_id", ""), None)
        if match and response.get("subtype") == "success" and not match[0].enabled():
            response["response"] = {}
            return match, True
        return match, False

    def wrote(self, match: tuple[_Note, str], response: dict[str, Any]) -> None:
        note, event = match
        if response.get("subtype") == "success" and (response.get("response") or {}).get(
            "hookSpecificOutput"
        ) == {"hookEventName": event, "additionalContext": note.text}:
            note.outcome = "submitted"
        else:
            note.outcome = "guidance was not sent"
        if note.decision_sent:
            self._finish(note)

    def decision_closed(self, request: str) -> None:
        for tool, note in self.notes.items():
            if note.request == request and not note.decision_sent:
                self.notes.pop(tool)
                return

    def disconnected(self) -> None:
        for note in self.notes.values():
            if note.decision_sent and not note.outcome:
                self.status(
                    f"approval sent for {note.request} · guidance delivery unconfirmed", note.work
                )

    def _finish(self, note: _Note) -> None:
        self.notes.pop(note.tool, None)
        if note.outcome == "submitted":
            self.submitted(note.request)
        else:
            self.status(f"approval sent for {note.request} · {note.outcome}", note.work)
