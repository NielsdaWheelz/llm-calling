"""Load and verify typed composer bytes staged by the execution gateway."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unicodedata import category

from .errors import UnsupportedCapability

CAPABILITY = "review-attachments/1"
CODEX_ROOT_QUESTION_STEER = "steer.question.root"
IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
CLAUDE_TYPES = (*IMAGE_TYPES, "application/pdf")
_CLAUDE_LIMIT = 32 << 20
_IMAGE_LIMIT = 1 << 30


@dataclass(frozen=True)
class InputAttachment:
    kind: str
    media_type: str
    name: str
    sha256: str
    path: Path
    data: bytes | None


@dataclass(frozen=True)
class ComposedInput:
    text: str
    attachments: tuple[InputAttachment, ...]


type Input = str | ComposedInput
type PartDigest = tuple[str, str, str]


def input_digest(text: str, parts: Iterable[PartDigest] = ()) -> str:
    ordered = tuple(parts)
    data = (
        b"\xff" + json.dumps([text, ordered], ensure_ascii=False, separators=(",", ":")).encode()
        if ordered
        else text.encode()
    )
    return hashlib.sha256(data).hexdigest()


def composed_digest(prompt: Input) -> str:
    if isinstance(prompt, str):
        return input_digest(prompt)
    return input_digest(prompt.text, ((a.kind, a.media_type, a.sha256) for a in prompt.attachments))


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


def attachment_grant(operation: str, media: str) -> str:
    return f"input.{operation}.{media.rsplit('/', 1)[-1]}"


def require_input(
    permits: Callable[[str], bool],
    operation: str,
    prompt: Input,
    *,
    reason: str = "control_unavailable",
) -> None:
    if isinstance(prompt, ComposedInput) and any(
        not permits(attachment_grant(operation, a.media_type)) for a in prompt.attachments
    ):
        raise UnsupportedCapability("attachments are unavailable for this operation", reason=reason)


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


def load_composed_input(
    results: Path, request: dict[str, Any], socket_name: str, provider: str = ""
) -> ComposedInput:
    if (
        not valid_attachment_request(request)
        or re.fullmatch(r"[A-Za-z0-9_-]{22}", socket_name) is None
    ):
        raise ValueError("invalid attachment request")
    directory = (
        results.parent / "review-passages" / "attachments" / socket_name / request["action_id"]
    )
    loaded = []
    inline_total = 0
    for index, descriptor in enumerate(request["attachments"]):
        with (directory / f"{index}.json").open("rb") as stream:
            record = json.loads(stream.read(65536))
        manifest = record.get("manifest", {})
        target = manifest.get("target", {})
        if (
            record.get("sealed") is not True
            or manifest.get("attachment") != descriptor
            or manifest.get("epoch") != request["epoch"]
            or target.get("thread") != request["thread"]
        ):
            raise ValueError("staged attachment identity changed")
        staged_provider = target.get("foreground", {}).get("provider")
        if provider and staged_provider != provider:
            raise ValueError("staged attachment provider changed")
        kind, media, name, length, sha256 = (
            descriptor["kind"],
            descriptor["mediaType"],
            descriptor["name"],
            descriptor["length"],
            descriptor["sha256"],
        )
        path = directory / f"{index}.input"
        if path.stat().st_size != length:
            raise ValueError("staged attachment length changed")
        with path.open("rb") as stream:
            if staged_provider == "Codex" and kind == "image":
                data = None
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            elif staged_provider == "Claude":
                inline_total += length
                if inline_total > _CLAUDE_LIMIT:
                    raise ValueError("staged media exceeds Claude transport limit")
                data = stream.read(length + 1)
                if len(data) != length:
                    raise ValueError("staged attachment length changed")
                digest = hashlib.sha256(data).hexdigest()
            else:
                raise ValueError("unsupported staged media")
        if digest != sha256:
            raise ValueError("staged attachment digest changed")
        loaded.append(InputAttachment(kind, media, name, sha256, path, data))
    return ComposedInput(request.get("brief", ""), tuple(loaded))
