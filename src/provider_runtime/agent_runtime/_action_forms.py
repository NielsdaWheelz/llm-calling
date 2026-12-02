"""Describe the named managed actions without exposing provider RPC methods."""

from typing import Any


def field(key: str, label: str, kind: str = "text", **options: Any) -> dict[str, Any]:
    return {"key": key, "label": label, "kind": kind, **options}


def form(*fields: dict[str, Any], **options: Any) -> dict[str, Any]:
    return {**options, **({"fields": fields} if fields else {})}
