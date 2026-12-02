"""Read one authenticated aside's sealed first input from its private spool."""

from __future__ import annotations

from typing import Any
from uuid import UUID


def valid_context_request(request: dict[str, Any]) -> bool:
    reference = request.get("sealed_input")
    if not isinstance(reference, dict):
        return False
    try:
        aside = reference["asideId"]
        manifest = reference["manifest"]
        length = manifest["length"]
        digest = manifest["sha256"]
        return (
            isinstance(aside, str)
            and aside == str(UUID(aside))
            and manifest["actionId"] == request["action_id"]
            and aside != request["action_id"]
            and type(length) is int
            and length > 0
            and isinstance(digest, str)
            and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest)
            and isinstance(model := reference["effectiveModel"], str)
            and 0 < len(model.encode()) <= 256
            and request.get("scope") == "child"
            and request.get("mode") == "direct"
            and not request.get("observed_root")
            and not request.get("editor_revision")
            and request.get("want_result") is True
        )
    except (KeyError, ValueError, TypeError):
        return False
