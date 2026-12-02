"""Private receipts and pending entries owned by one managed worker."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unicodedata
from collections.abc import Callable
from pathlib import Path
from time import time_ns
from typing import Any, Literal
from uuid import uuid4

from ._input_attachments import ComposedInput, Input, composed_digest


def replace_file(path: Path, *parts: bytes) -> None:
    descriptor, name = tempfile.mkstemp(prefix=".worker-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            for part in parts:
                stream.write(part)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)


def _encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_encode(value)).hexdigest()


def editor_text(text: str) -> bool:
    return all(char in "\n\t" or unicodedata.category(char) not in ("Cc", "Cs") for char in text)


def segment_units(segments: list[dict[str, Any]]) -> list[str | dict[str, Any]]:
    from wcwidth import iter_graphemes

    units: list[str | dict[str, Any]] = []
    for part in segments:
        if not isinstance(part, dict):
            raise ValueError("invalid editor segment")
        if part.keys() == {"text"} and isinstance(part["text"], str):
            if not editor_text(part["text"]):
                raise ValueError("invalid editor text")
            units.extend(iter_graphemes(part["text"]))
        elif part.keys() == {"citation"} and isinstance(part["citation"], dict):
            citation = part["citation"]
            scope = citation.get("workId", "")
            if (
                citation.keys() - {"workId"} != {"id", "text", "parts", "route"}
                or not isinstance(scope, str)
                or len(scope.encode()) > 256
                or "\0" in scope
                or not isinstance(citation["id"], str)
                or not isinstance(citation["text"], str)
                or not citation["text"]
                or not editor_text(citation["text"])
                or not isinstance(citation["parts"], list)
                or not citation["parts"]
            ):
                raise ValueError("invalid editor citation")
            units.append(part)
        else:
            raise ValueError("invalid editor segment")
    return units


def compact(units: list[str | dict[str, Any]]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    text: list[str] = []
    for unit in units:
        if isinstance(unit, str):
            text.append(unit)
        else:
            if text:
                parts.append({"text": "".join(text)})
                text.clear()
            parts.append(unit)
    if text:
        parts.append({"text": "".join(text)})
    return parts


class ReviewInputs:
    """One event-loop owner atomically commits the draft and its input receipts."""

    def __init__(
        self, path: Path, thread: str, close: Callable[[], None], *, account: str = ""
    ) -> None:
        self.path, self.close = path, close
        self.account = account
        if path.exists():
            data = json.loads(path.read_bytes())
            if data["thread"] != thread:
                raise ValueError("managed conversation changed")
        else:
            data = {
                "thread": thread,
                "editor": {"id": str(uuid4()), "revision": 1, "segments": []},
                "edits": {},
                "entries": {},
            }
        self.data = data
        self.entries: dict[str, dict[str, Any]] = data["entries"]
        self.editor: dict[str, Any] = data["editor"]
        self.epoch = str(uuid4())
        pending = self.editor.get("pending")
        for entry in self.entries.values():
            if entry["state"] != "claimed":
                continue
            if entry.get("input_mode") and not (
                entry.get("start_dispatched") or entry.get("steer_root")
            ):
                entry.update(state="refused", reason="not_dispatched")
                entry.pop("attachment_input", None)
            else:
                entry.update(state="unknown")
                if entry.get("recalling"):
                    entry["reason"] = "recall_unconfirmed"
            if not entry.get("queued") or entry["state"] != "unknown":
                entry.pop("payload", None)
        if pending and (entry := self.entries.get(pending["id"])):
            self._finish_editor(pending["id"], entry["state"])
        self.save()

    def save(self) -> None:
        try:
            replace_file(self.path, _encode(self.data))
        except OSError:
            self.close()
            raise

    def snapshot(self) -> dict[str, Any]:
        editor = dict(self.editor)
        if pending := editor.pop("pending", None):
            editor.update(
                pending=pending["id"],
                pendingClaimed=pending["claimed"],
                pendingMode=pending["mode"],
                pendingRoot=pending["root"],
            )
        return editor

    def replace(
        self,
        start: int,
        end: int,
        segments: list[dict[str, Any]],
        caret: int,
        thread_refs: list[dict[str, str]] | None = None,
    ) -> int:
        before = segment_units(self.editor["segments"])
        inserted = segment_units(segments)
        if not 0 <= start <= end <= len(before):
            raise ValueError("invalid editor range")
        parts = compact([*before[:start], *inserted, *before[end:]])
        if not 0 <= caret <= len(segment_units(parts)):
            raise ValueError("invalid editor caret")
        prior = self.editor.get("threadReferences", [])
        selected = {ref["contextId"]: ref for ref in prior}
        for ref in thread_refs or []:
            if (
                not isinstance(ref, dict)
                or set(ref) != {"contextId", "environmentId", "threadId", "title"}
                or not all(isinstance(value, str) and value for value in ref.values())
                or (ref["contextId"] in selected and ref != selected[ref["contextId"]])
                or not any(
                    f"](t3-context://v1/thread/{ref['contextId']})" in part.get("text", "")
                    for part in segments
                )
            ):
                raise ValueError("invalid thread reference")
            selected[ref["contextId"]] = ref
        refs = [
            ref
            for id, ref in selected.items()
            if any(f"](t3-context://v1/thread/{id})" in part.get("text", "") for part in parts)
        ]
        if len(refs) > 64 or len(_encode([parts, refs])) > 60 * 1024:
            raise ValueError("editor exceeds the request limit")
        if parts != self.editor["segments"] or refs != prior:
            if refs:
                self.editor["threadReferences"] = refs
            else:
                self.editor.pop("threadReferences", None)
            self.editor.update(revision=self.editor["revision"] + 1, segments=parts)
            self.editor.pop("unknownAction", None)
            if start == 0 and end == len(before) and before:
                self.editor.pop("recalledInput", None)
            pending = self.editor.get("pending")
            if pending and not pending["claimed"]:
                self._cancel(pending["id"])
        return caret

    def edit(self, edit_id: str, epoch: str, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("editor") != self.editor["id"]:
            return {"state": "conflict", "editor": self.snapshot()}
        fingerprint = _digest([epoch, request])
        edits = self.data["edits"]
        if previous := edits.get(edit_id):
            if previous["digest"] != fingerprint:
                return {"state": "conflict", "editor": self.snapshot()}
            return {k: v for k, v in previous.items() if k != "digest"} | {
                "editor": self.snapshot()
            }
        if epoch != self.epoch or request["expectedRevision"] != self.editor["revision"]:
            return {"state": "conflict", "editor": self.snapshot()}
        if (
            self.claimed()
            or request.get("requireIdle") is True
            and (self.editor.get("pending") or self.editor.get("unknownAction"))
        ):
            return {"state": "pending", "editor": self.snapshot()}
        caret = self.replace(
            request["start"],
            request["end"],
            request["segments"],
            request["caret"],
            request.get("threadReferences"),
        )
        outcome = {"state": "applied", "caret": caret, "applied_revision": self.editor["revision"]}
        edits[edit_id] = {"digest": fingerprint, **outcome}
        self.save()
        return {**outcome, "editor": self.snapshot()}

    def claimed(self) -> bool:
        return self.editor.get("pending", {}).get("claimed", False)

    def prepare(self, action: str, mode: str, root: str) -> None:
        if current := self.editor.get("pending"):
            self._cancel(current["id"])
        pending = {
            "id": action,
            "revision": self.editor["revision"],
            "mode": mode,
            "root": root,
            "claimed": False,
        }
        self.editor["pending"] = pending
        self.save()

    def pending(self, action: str) -> dict[str, Any] | None:
        pending = self.editor.get("pending")
        if pending and pending["id"] == action:
            return pending
        return None

    def abandon_pending(self, action: str) -> None:
        if (pending := self.pending(action)) and not pending["claimed"]:
            self._cancel(action)
            self.save()

    def _cancel(self, action: str) -> None:
        self.editor.pop("pending")
        self.entries[action] = {
            "state": "refused",
            "reason": "draft_kept",
            "cancelled": True,
            "thread": self.data["thread"],
        }

    def reserve(self, request: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        action = request["action_id"]
        fingerprint = _digest(request)
        if action in self.entries:
            entry = self.entries[action]
            if entry.get("cancelled"):
                if (
                    request.get("op") != "review-input"
                    or request.get("scope") != "main"
                    or request["thread"] != entry["thread"]
                ):
                    return {"state": "conflict", "reason": "action_changed"}, False
                # Cancellation precedes the host's immutable execution claim.
                # Bind that claim to the refusal without reserving the draft.
                entry.update(
                    digest=fingerprint,
                    action_id=action,
                    request_digest=request["digest"],
                    epoch=request["epoch"],
                )
                entry.pop("cancelled")
                self.save()
                return entry, False
            if fingerprint != entry["digest"]:
                return {"state": "conflict", "reason": "action_changed"}, False
            return entry, False
        entry = self.entries[action] = {
            "digest": fingerprint,
            "state": "claimed",
            "thread": request["thread"],
        }
        if digest := request.get("digest"):
            entry.update(action_id=action, request_digest=digest, epoch=request["epoch"])
        if request.get("op") == "review-input":
            entry["input_mode"] = request["mode"]
            if self.account:
                entry["input_account"] = self.account
        if request.get("op") == "interaction-answer":
            entry.update(
                interaction_id=request["interaction_id"],
                native_id=request["native_id"],
                work_id=request["work_id"],
            )
        if request.get("want_result") is True:
            entry["want_result"] = True
        if home := request.get("home"):
            entry["home"] = home
        if request.get("mode") == "queue" and request.get("thread_references"):
            entry["thread_references"] = request["thread_references"]
        if request.get("scope") == "main":
            pending = self.editor.get("pending")
            if (
                request.get("epoch") != self.epoch
                or request.get("editor_revision") != self.editor["revision"]
                or self.editor.get("unknownAction") is not None
                or pending is not None
                and pending["id"] != action
            ):
                entry.update(state="refused", reason="editor_changed")
                self.save()
                return entry, False
            self.editor["pending"] = {
                "id": action,
                "revision": self.editor["revision"],
                "mode": request["mode"],
                "root": request.get("observed_root", ""),
                "claimed": True,
            }
        self.save()
        return entry, True

    def answer(
        self,
        request: dict[str, Any],
        prompt: dict[str, Any] | None,
        deliver: Callable[[], str],
    ) -> dict[str, Any]:
        action = request["action_id"]
        fingerprint = _digest({**request, "op": "interaction-answer"})
        if prior := self.entries.get(action):
            if (
                prior.get("interaction_id") != request["interaction_id"]
                or prior.get("request_digest") != fingerprint
            ):
                return {"state": "changed"}
            if prior["state"] == "refused" and request["op"] == "interaction-answer":
                return {"state": prior["reason"]}
            return self.receipt(prior)
        if request["op"] == "interaction-answer-observe":
            return {"state": "missing"}
        if (
            prompt is None
            or request["epoch"] != self.epoch
            or request["thread"] != self.data["thread"]
        ):
            return {"state": "changed"}
        entry, _ = self.reserve(
            {
                **request,
                "digest": fingerprint,
                "native_id": prompt.get("request_id", ""),
                "work_id": prompt.get("work_id", ""),
            }
        )
        state = deliver()
        if state != "recorded":
            self.settle(action, "refused", reason=state)
            return {"state": state}
        self.settle(action, "recorded")
        return self.receipt(entry)

    def answer_disposition(self, request_id: str, state: Literal["submitted", "closed"]) -> None:
        """Settle only the fields recorded for this native request in this worker epoch."""
        if not request_id:
            return
        changed = False
        for entry in self.entries.values():
            if (
                entry["state"] == "recorded"
                and entry.get("epoch") == self.epoch
                and entry.get("native_id") == request_id
            ):
                entry["state"] = state
                changed = True
        if changed:
            self.save()

    def bind_attachments(self, action: str, request: dict[str, Any], prompt: ComposedInput) -> None:
        self.entries[action].update(
            attachment_input={
                k: request[k]
                for k in (
                    "session_protocol",
                    "scope",
                    "action_id",
                    "epoch",
                    "thread",
                    "brief",
                    "attachments",
                )
                if k in request
            },
            payload_sha256=composed_digest(prompt),
        )
        self.save()

    def admit_queue(self, action: str, text: Input) -> None:
        order = self.data.get("next_queue", 0) + 1
        self.data["next_queue"] = order
        entry = self.entries[action]
        entry.update(
            state="queued",
            queued=True,
            queue_order=order,
        )
        if isinstance(text, str):
            entry.update(payload=text, payload_sha256=composed_digest(text))
        if self.pending(action):
            entry["queued_editor"] = {
                "revision": self.editor["revision"] + 1,
                "segments": self.editor["segments"],
            }
            if source := self.editor.get("recalledInput"):
                entry["queued_editor"]["recalledInput"] = source
        self._finish_editor(action, "queued")
        self.save()

    def queued(self) -> list[tuple[str, dict[str, Any]]]:
        pending = (
            (ident, entry)
            for ident, entry in self.entries.items()
            if entry.get("queued")
            and entry["state"] in ("queued", "claimed", "unknown")
            and not entry.get("accepted_item")
        )
        return sorted(pending, key=lambda item: item[1]["queue_order"])

    def queued_note(self, action: str) -> bool:
        entry = self.entries[action]
        # The gateway assigns a home to main messages and private notes.
        # Main queue admission always also saves the shared editor segments.
        return bool(entry.get("home") and "queued_editor" not in entry)

    def draft_occupied(self) -> bool:
        return bool(
            self.editor["segments"]
            or self.editor.get("recalledInput")
            or self.editor.get("pending")
            or self.editor.get("unknownAction")
            or self.data.get("ttyLater")
        )

    def recall(self, action: str, target: str, revision: int, witness: str, *, note: bool) -> bool:
        """Publish both receipts and the editable input in one save."""
        entry = self.entries[target]
        receipt = self.entries[action]
        receipt.update(state="applied", native_id=witness)
        entry.pop("recalling", None)
        if note:
            receipt["reason"] = "note_kept"
            self.settle(target, "interrupted", reason="queue_recalled")
            return False
        segments = entry.get("queued_editor", {}).get("segments")
        if segments is None:
            text = entry.get("payload") or entry.get("attachment_input", {}).get("brief", "")
            segments = [{"text": text}] if text else []
        restored = self.editor["revision"] == revision and not self.draft_occupied()
        if restored:
            self._restore_draft(target, segments)
        else:
            entry["recalled_draft"] = segments
            receipt["reason"] = "draft_kept"
        self.settle(target, "interrupted", reason="queue_recalled")
        return restored

    def restore_recalled(self, action: str, target: str) -> bool:
        source = self.entries.get(target, {})
        if "recalled_draft" not in source:
            self.settle(action, "refused", reason="draft_unavailable")
            return False
        if self.draft_occupied():
            self.settle(action, "refused", reason="draft_occupied")
            return False
        self._restore_draft(target, source.pop("recalled_draft"))
        self.entries[action]["native_id"] = "skid-draft/" + target
        self.settle(action, "applied")
        return True

    def _restore_draft(self, action: str, segments: list[dict[str, Any]]) -> None:
        self.editor.update(revision=self.editor["revision"] + 1, segments=segments)
        self.editor.pop("recalledInput", None)
        entry = self.entries[action]
        if refs := entry.get("thread_references"):
            self.editor["threadReferences"] = refs
        else:
            self.editor.pop("threadReferences", None)
        if entry.get("home") and (entry.get("task_references") or entry.get("thread_references")):
            self.editor["recalledInput"] = {"actionId": action}

    def settle(
        self,
        action: str,
        state: str,
        *,
        root: str = "",
        item: str = "",
        reason: str = "",
        attachments_consumed: bool = False,
    ) -> None:
        entry = self.entries[action]
        if not entry.get("queued") or state not in ("claimed", "unknown"):
            entry.pop("payload", None)
        if state not in ("claimed", "unknown"):
            if state not in ("accepted", "steered"):
                entry.pop("attachment_input", None)
            elif attachments_consumed and entry.pop("attachment_input", None):
                entry["attachments_consumed"] = True
            draft = entry.pop("queued_editor", None)
            if (
                state == "refused"
                and draft
                and self.editor["revision"] == draft["revision"]
                and not self.editor.get("pending")
            ):
                self.editor.update(revision=draft["revision"] + 1, segments=draft["segments"])
                if refs := entry.get("thread_references"):
                    self.editor["threadReferences"] = refs
                if source := draft.get("recalledInput"):
                    self.editor["recalledInput"] = source
        entry.update(state=state)
        if root:
            entry["actual_root"] = root
        if item:
            entry["accepted_item"] = item
            if entry.get("input_mode"):
                entry.setdefault("admitted_at_ms", time_ns() // 1_000_000)
        if reason:
            entry["reason"] = reason
        else:
            entry.pop("reason", None)
        self._finish_editor(action, state)
        self.save()

    def finish_attachments(self, action: str, root: str) -> None:
        entry = self.entries[action]
        if (
            entry["state"] in ("accepted", "steered")
            and entry.get("actual_root") == root
            and entry.get("accepted_item")
            and entry.pop("attachment_input", None)
        ):
            entry["attachments_consumed"] = True
            self.save()

    def _finish_editor(self, action: str, state: str) -> None:
        if state == "claimed":
            return
        pending = self.pending(action)
        if pending is None:
            return
        if (
            state in ("accepted", "steered", "queued", "unknown")
            and self.editor["revision"] == pending["revision"]
        ):
            self.editor.update(revision=self.editor["revision"] + 1, segments=[])
            self.editor.pop("threadReferences", None)
            self.editor.pop("recalledInput", None)
        self.editor.pop("pending")
        if state == "unknown":
            self.editor["unknownAction"] = action

    @staticmethod
    def receipt(entry: dict[str, Any]) -> dict[str, Any]:
        receipt = {
            k: entry[k]
            for k in (
                "state",
                "actual_root",
                "accepted_item",
                "reason",
                "interaction_id",
                "native_id",
                "saved_fork_root",
            )
            if k in entry
        }
        if entry.get("queued") and (
            entry["state"] == "claimed"
            or entry["state"] == "unknown"
            and entry.get("native_id")
            and not entry.get("recalling")
        ):
            receipt["state"] = "queued"
        if "request_digest" in entry:
            receipt.update(
                action_id=entry["action_id"],
                digest=entry["request_digest"],
                epoch=entry["epoch"],
                thread=entry["thread"],
            )
        return receipt
