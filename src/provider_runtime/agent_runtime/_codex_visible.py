"""The keyboard app's public assistant markup and delegated transcript bodies."""

from __future__ import annotations

import re
from secrets import token_hex
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

_FOLLOWUP = ":codex-followup["
_MARKDOWN = MarkdownIt("commonmark").enable(["table", "strikethrough"])
_ATTRIBUTE = re.compile(r"([A-Za-z0-9_-]+)[ \t]*=[ \t]*")
_UNQUOTED = re.compile(r"[^ \t\r\n}]+")
_GIT = re.compile(r"::git-[A-Za-z0-9_-]*")
_LABEL_SYNTAX = re.compile(r"`+|\\.|[\[\]]")
_BACKTICKS = re.compile(r"`+")


def _attributes_end(text: str, start: int, end: int, *, escaped: bool) -> int | None:
    if start >= end or text[start] != "{":
        return None
    keys = set()
    start += 1
    while start < end:
        if text[start] in " \t":
            start += 1
            continue
        if text[start] == "}":
            return start + 1
        attribute = _ATTRIBUTE.match(text, start, end)
        if attribute is None or attribute[1] in keys or attribute.end() == end:
            return None
        keys.add(attribute[1])
        start = attribute.end()
        delimiter = text[start]
        if delimiter in ("'", '"'):
            close = text.find(delimiter, start + 1, end)
            while escaped and close > start + 1 and text[close - 1] == "\\":
                close = text.find(delimiter, close + 1, end)
            if close == -1 or text.find("\r", start + 1, close) != -1:
                return None
            start = close + 1
        elif value := _UNQUOTED.match(text, start, end):
            start = value.end()
        else:
            return None
    return None


def _git_line(line: str, streaming: bool) -> str:
    parts = []
    start = 0
    while marker := _GIT.search(line, start):
        parts.append(line[start : marker.start()])
        if attrs_end := _attributes_end(line, marker.end(), len(line), escaped=False):
            start = attrs_end
        elif streaming:
            return "".join(parts).rstrip()
        else:
            opening = line.find("{", marker.end())
            closing = line.find("}", opening + 1) if opening != -1 else -1
            if closing == -1:
                if not start:
                    return line
                parts.append(line[marker.start() :])
                return "".join(parts).rstrip()
            start = closing + 1
    parts.append(line[start:])
    return "".join(parts).rstrip() if start else line


def _literal_followups(text: str, starts: list[int]) -> set[int]:
    # Tag the prefixes before Markdown parsing. Tokens lose original offsets,
    # but retain the tag in code, HTML, references, and link/image content.
    # A published message can contain Markdown entities decoded into token text.
    # Use a fresh tag so that text cannot impersonate another candidate's offset.
    prefix = "codexliteralprobe" + token_hex(16)
    index = re.compile(prefix + r"(\d+)z", re.IGNORECASE)
    pieces = []
    prior = 0
    for offset, start in enumerate(starts):
        pieces.extend((text[prior : start + 1], f"{prefix}{offset}z"))
        prior = start + len(_FOLLOWUP) - 1
    pieces.append(text[prior:])
    environment: dict[str, Any] = {}
    blocks = _MARKDOWN.parse("".join(pieces), environment)
    literal = set()

    def capture(content: str) -> None:
        literal.update(starts[int(match[1])] for match in index.finditer(content))

    def read(tokens: list[Token], in_link: bool = False) -> None:
        for token in tokens:
            if token.type == "link_open":
                in_link = True
            if in_link or token.type in (
                "code_inline",
                "code_block",
                "fence",
                "html_block",
                "html_inline",
                "image",
            ):
                capture(token.content)
                for attr in token.attrs.values():
                    if isinstance(attr, str):
                        capture(attr)
            if token.children:
                read(token.children, in_link or token.type == "image")
            if token.type == "link_close":
                in_link = False

    read(blocks)
    for label, reference in environment.get("references", {}).items():
        capture(label)
        capture(reference.get("href", ""))
        capture(reference.get("title", ""))
    return literal


def _label_end(text: str, start: int, end: int, budget: int) -> tuple[int | None, int]:
    depth = 1
    code_width = 0
    code_start = 0
    while budget > 0:
        marker = (_BACKTICKS if code_width else _LABEL_SYNTAX).search(text, start, end)
        budget -= (marker.end() if marker else end) - start
        if marker is None:
            if not code_width:
                break
            # An unmatched delimiter is literal. Revisit its brackets.
            start, code_width = code_start, 0
            continue
        start = marker.end()
        if code_width:
            if len(marker[0]) == code_width:
                code_width = 0
        elif marker[0].startswith("`"):
            code_width = len(marker[0])
            code_start = start
        elif marker[0] == "[":
            depth += 1
        elif marker[0] == "]":
            depth -= 1
            if depth == 0:
                return marker.start(), budget
    return None, budget


def assistant_markdown(text: str, *, streaming: bool = False, delegated: bool = False) -> str:
    if not delegated:
        # Native strips git receipts line by line, before Markdown parsing.
        lines = text.replace("\r\n", "\n").split("\n")
        lines = [_git_line(line, streaming) for line in lines]
        while lines and not lines[-1].strip():
            lines.pop()
        text = "\n".join(lines)
    if _FOLLOWUP not in text:
        return text

    starts = [match.start() for match in re.finditer(re.escape(_FOLLOWUP), text)]
    literal = _literal_followups(text, starts)
    parts = []
    previous = 0
    budget = 4 * len(text)
    line_end = -1
    for start in starts:
        if start < previous or start in literal or start > 0 and text[start - 1] == ":":
            continue
        slash = start
        while slash > 0 and text[slash - 1] == "\\":
            slash -= 1
        if (start - slash) % 2:
            continue
        parts.append(text[previous:start])
        label_start = start + len(_FOLLOWUP)
        if line_end < label_start:
            line_end = text.find("\n", label_start)
            if line_end == -1:
                line_end = len(text)
        label_end, budget = _label_end(text, label_start, line_end, budget)
        if budget < 0:
            # Do not publish unchecked markup after an ambiguous scan.
            return "".join(parts)
        if label_end is not None and (
            attrs_end := _attributes_end(text, label_end + 1, line_end, escaped=True)
            or _attributes_end(text, label_end + 1, line_end, escaped=False)
        ):
            label = text[label_start:label_end]
            if label.strip():
                parts.append(label)
                previous = attrs_end
                budget -= previous - label_end
                continue
        if streaming:
            # A partial directive may already contain private attributes.
            return "".join(parts)
        previous = start
    parts.append(text[previous:])
    return "".join(parts)


def delegated_output(item: dict[str, Any]) -> str:
    if item.get("namespace") not in ("codex_tui", "codex_app") or item.get("name") not in (
        "create_thread",
        "send_message_to_thread",
    ):
        return ""
    output = item.get("output")
    if isinstance(output, list):
        output = "\n".join(
            part["text"]
            for part in output
            if isinstance(part, dict)
            and part.get("type") == "input_text"
            and isinstance(part.get("text"), str)
            and part["text"].strip()
        )
    begin = "<codex_delegation>\n  <source_thread_id>"
    end = "</input>\n</codex_delegation>"
    if not isinstance(output, str) or not output.startswith(begin) or not output.endswith(end):
        return ""
    source, separator, prompt = output[len(begin) : -len(end)].partition(
        "</source_thread_id>\n  <input>"
    )
    if not separator:
        return ""

    def unescape(value: str) -> str:
        return value.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")

    return f"Sent by Codex from task {unescape(source)}\n{assistant_markdown(unescape(prompt), delegated=True)}"
