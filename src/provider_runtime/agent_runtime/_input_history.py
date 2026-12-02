"""Read native input text and attachment markers from a retained message."""

from __future__ import annotations

from dataclasses import dataclass

type InputBindings = dict[str, InputBinding]
type TimedInput = tuple[int, str]


@dataclass(frozen=True)
class InputBinding:
    root: str
    item: str
    steered: bool
    observed_at_ms: int | None


def native_input_text(content: object, *, claude: bool = False) -> str:
    """Project a bound ordinary input into the native composer's historical text."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not content:
        return ""
    text, media = "", content
    first = content[0]
    if (
        isinstance(first, dict)
        and first.get("type") == "text"
        and isinstance(caption := first.get("text"), str)
    ):
        text, media = caption, content[1:]
    if not all(
        isinstance(part, dict) and part.get("type") in ("image", "localImage", "document")
        for part in media
    ):
        return ""
    if claude and (images := sum(part["type"] == "image" for part in media)):
        labels = " ".join(f"[Image #{i}]" for i in range(1, images + 1))
        return f"{labels} {text}" if text else labels
    return text
