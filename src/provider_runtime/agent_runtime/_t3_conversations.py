"""Saved forks and scoped composer references on the released T3 server."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

import aiohttp

from ._t3_launch import connect
from ._t3_rpc import T3RPC, T3Unavailable
from .errors import LaunchRefused


def side_fork(source: str, child: str) -> dict[str, Any]:
    return {
        "type": "thread.fork",
        "commandId": "skid:launch:" + child,
        "sourceThreadId": source,
        "targetThreadId": child,
        "sourcePoint": {"type": "latest_stable"},
        "sideChat": True,
        "title": "Side chat",
        "createdBy": "user",
        "creationSource": "web",
    }


def matches_fork(head: dict[str, Any], parent: str) -> bool:
    lineage = head["lineage"]
    return (
        lineage["parentThreadId"] == parent
        and lineage["relationshipToParent"] == "fork"
        and lineage.get("sideChat") is True
    )


def visible(thread: dict[str, Any], current: str | None) -> bool:
    lineage = thread["lineage"]
    if thread["id"] == current or thread.get("archivedAt") or thread.get("deletedAt"):
        return False
    if lineage.get("sideChat"):
        return bool(
            current and lineage["parentThreadId"] == current and thread.get("latestUserMessageAt")
        )
    return lineage["relationshipToParent"] != "subagent" and not lineage.get("workflowStep")


async def catalog(rpc: T3RPC, environment: str, current: str | None) -> list[dict[str, str]]:
    shell = await rpc.read("/api/orchestration/shell")
    return [
        {"environmentId": environment, "threadId": row["id"], "title": row["title"]}
        for row in shell["threads"]
        if visible(row, current)
    ]


def search(rows: list[dict[str, str]], query: str) -> list[dict[str, str]]:
    query = query.strip().casefold()
    return [row for row in rows if query and query in row["title"].casefold()][:50]


async def linked(rpc: T3RPC, environment: str) -> list[str]:
    result = await rpc.call("peerLinks.names", {})
    return [
        link["environmentId"] for link in result["links"] if link["environmentId"] != environment
    ]


async def linked_thread(rpc: T3RPC, peer: str, ident: str) -> dict[str, str]:
    # The source uses its existing T3 link. The destination enforces that
    # link's own access before its name is shown or its reference submitted.
    head = await rpc.call(
        "peerLinks.subscribeThread",
        {"environmentId": peer, "threadId": ident},
        first_snapshot=True,
    )
    if head["id"] != ident or not visible(head, None):
        raise T3Unavailable
    return {"environmentId": peer, "threadId": ident, "title": head["title"]}


async def selected_rows(
    rpc: T3RPC, environment: str, current: str, selected: list[dict[str, str]]
) -> list[dict[str, str]]:
    local = any(ref["environmentId"] == environment for ref in selected)
    rows = await catalog(rpc, environment, current) if local else []
    peers = {
        (ref["environmentId"], ref["threadId"])
        for ref in selected
        if ref["environmentId"] != environment
    }
    if peers:
        permitted = await linked(rpc, environment)
        if any(peer not in permitted for peer, _ in peers):
            raise T3Unavailable
        rows.extend(
            await asyncio.gather(*(linked_thread(rpc, peer, ident) for peer, ident in peers))
        )
    return rows


async def host_catalog(path: Path, query: dict[str, Any]) -> dict[str, Any]:
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=4), trust_env=False
    ) as http:
        rpc, environment = await connect(path, http)
        if environment not in query["environmentIds"]:
            return {"threads": []}
        rows = await catalog(rpc, environment, None)
        return {"environmentId": environment, "threads": search(rows, query["query"])}


def catalog_main(path: Path) -> None:
    try:
        query = json.loads(sys.stdin.buffer.read(32769))
        print(json.dumps(asyncio.run(host_catalog(path, query))))
    except (OSError, KeyError, TypeError, ValueError, T3Unavailable, LaunchRefused):
        raise SystemExit(1) from None


def message_context(
    text: str, selected: list[dict[str, str]], available: list[dict[str, str]]
) -> dict[str, Any] | None:
    catalog = {(row["environmentId"], row["threadId"]): row for row in available}
    ids: set[str] = set()
    records = []
    for ref in selected:
        if not isinstance(ref, dict) or set(ref) != {
            "contextId",
            "environmentId",
            "threadId",
            "title",
        }:
            return None
        ident = ref["contextId"]
        row = catalog.get((ref["environmentId"], ref["threadId"]))
        if row is None or ident in ids or f"](t3-context://v1/thread/{ident})" not in text:
            return None
        ids.add(ident)
        # The released schema requires both display fields and silently skips
        # unrecognized records. Match sanitizeComposerContextLabel's UTF-16 bound.
        title = " ".join(re.sub(r"[\[\]\\]", " ", row["title"]).split())
        label = title.encode("utf-16-le")[:400].decode("utf-16-le", errors="ignore") or "thread"
        records.append(
            {
                "version": 1,
                "kind": "thread",
                "contextId": ident,
                **row,
                "label": label,
                "title": label,
            }
        )
    return {"version": 1, "records": records}
