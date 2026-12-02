"""Validate managed attachment descriptions and fingerprint retained native input."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Callable, Iterable
from typing import Any
from unicodedata import category

IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
CLAUDE_TYPES = (*IMAGE_TYPES, "application/pdf")
_IMAGE_LIMIT = 1 << 30


type PartDigest = tuple[str, str, str]


def input_digest(text: str, parts: Iterable[PartDigest] = ()) -> str:
    ordered = tuple(parts)
    data = (
        b"\xff" + json.dumps([text, ordered], ensure_ascii=False, separators=(",", ":")).encode()
        if ordered
        else text.encode()
    )
    return hashlib.sha256(data).hexdigest()


def native_digest(
    content: object, attachment: Callable[[dict[str, Any]], PartDigest | None]
) -> str | None:
    if isinstance(content, str):
        return input_digest(content)
    if not isinstance(content, list) or not content:
        return None
    text = ""
    parts = []
    for index, part in enumerate(content):
        if not isinstance(part, dict):
            return None
        if index == 0 and part.get("type") == "text" and isinstance(part.get("text"), str):
            text = part["text"]
        elif fingerprint := attachment(part):
            parts.append(fingerprint)
        else:
            return None
    return input_digest(text, parts)


def claude_input_digest(content: object) -> str | None:
    def attachment(part: dict[str, Any]) -> PartDigest | None:
        match part:
            case {
                "type": str(kind),
                "source": {"type": "base64", "media_type": str(media), "data": str(data)},
            } if media in CLAUDE_TYPES and kind == (
                "document" if media == "application/pdf" else "image"
            ):
                return base64_part_digest(kind, media, data)
        return None

    return native_digest(content, attachment)


def base64_part_digest(kind: str, media: str, data: str) -> PartDigest | None:
    try:
        value = base64.b64decode(data, validate=True)
    except ValueError:
        return None
    return (kind, media, hashlib.sha256(value).hexdigest()) if value else None


def valid_attachment_request(request: dict[str, Any]) -> bool:
    attachments = request.get("attachments")
    if (
        request.get("session_protocol") != "managed-session/2"
        or request.get("scope") not in ("main", "note")
        or "sealed_input" in request
        or not isinstance(attachments, list)
        or not 0 < len(attachments) <= 512
    ):
        return False
    for part in attachments:
        if not isinstance(part, dict) or part.keys() != {
            "kind",
            "mediaType",
            "name",
            "length",
            "sha256",
        }:
            return False
        kind, media, name, length, digest = (
            part["kind"],
            part["mediaType"],
            part["name"],
            part["length"],
            part["sha256"],
        )
        if (
            not isinstance(name, str)
            or name in ("", ".", "..")
            or any(c in "/\\" or category(c) in ("Cc", "Cs") for c in name)
            or len(name.encode()) > 255
            or type(length) is not int
            or not 0 < length <= _IMAGE_LIMIT
            or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or not isinstance(media, str)
            or not (
                kind == "image"
                and media in IMAGE_TYPES
                or kind == "document"
                and media == "application/pdf"
            )
        ):
            return False
    return True
