"""Private receipts and pending entries owned by one managed worker."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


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


class ReviewInputs:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: dict[str, dict[str, Any]] = (
            json.loads(path.read_bytes()) if path.exists() else {}
        )
        # A restarted process has a different target lifetime.
        for entry in self.entries.values():
            if entry["state"] == "queued":
                entry.update(state="refused", reason="target_changed")
            elif entry["state"] == "claimed":
                entry.update(state="unknown")
            entry.pop("payload", None)
        if self.entries:
            self.save()

    def save(self) -> None:
        replace_file(self.path, json.dumps(self.entries, ensure_ascii=False).encode())

    def reserve(self, request: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        action = request["action_id"]
        digest = hashlib.sha256(
            json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if action in self.entries:
            entry = self.entries[action]
            if digest != entry["digest"]:
                return {"state": "conflict", "reason": "action_changed"}, False
            return entry, False
        entry = self.entries[action] = {
            "digest": digest,
            "state": "claimed",
            "thread": request["thread"],
        }
        if request.get("want_result") is True:
            entry["want_result"] = True
        if request["mode"] == "queue":
            entry.update(state="queued", payload=request["brief"], queued=True)
        self.save()
        return entry, True

    def settle(self, action: str, state: str, *, root: str = "", reason: str = "") -> None:
        entry = self.entries[action]
        entry.pop("payload", None)
        entry.update(state=state, actual_root=root, reason=reason)
        self.save()

    @staticmethod
    def receipt(entry: dict[str, Any]) -> dict[str, Any]:
        if entry["state"] == "claimed" and entry.get("queued"):
            return {"state": "queued"}
        return {k: entry[k] for k in ("state", "actual_root", "reason") if k in entry}
