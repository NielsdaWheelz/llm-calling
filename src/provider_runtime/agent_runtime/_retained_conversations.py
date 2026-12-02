"""Metadata-only discovery of conversations in one enrolled native account."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any
from uuid import UUID

from ._archive_codec import object_value, string
from ._codex_archive import conversation
from ._worker_qualification import CODEX_ACCOUNT_OPERATIONS, load_qualification
from .archive import ArchiveError
from .codex_app_server import (
    CODEX_THREAD_SOURCES,
    CodexAppServerClient,
    CodexAppServerConfig,
    CodexAppServerResponseError,
    CodexStdioEndpoint,
)
from .errors import AgentRuntimeDefect, AgentRuntimeError, ProtocolDefect

_PAGE_SIZE = 60
_MAX_PAGES_PER_MEMBERSHIP = 20
_PIN_SECTION = "01984de2-8f74-7c91-a3b2-5c5e937cf318"
# The pinned keyboard picker's user-resumable sources, including managed app-server starts.
_RESUME_SOURCES = ["cli", "vscode", "exec", "appServer"]


def scope(provider: str, home: Path) -> str:
    canonical = home.resolve(strict=True)
    if not home.is_absolute() or not canonical.is_dir():
        raise ArchiveError("unavailable")
    return hashlib.sha256(f"{provider}\0{canonical}".encode()).hexdigest()


def uuid(value: object) -> bool:
    try:
        return isinstance(value, str) and str(UUID(value)) == value
    except ValueError:
        return False


def _display(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(
        "".join(
            c if unicodedata.category(c) not in {"Cc", "Cf", "Cs"} else " " for c in value
        ).split()
    )[:120]


def _codex_project(cwd: str) -> str:
    # The native local overview groups linked checkouts by their shared Git
    # directory and checkout-relative cwd. Show just that heading's tail.
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                cwd,
                "rev-parse",
                "--path-format=absolute",
                "--git-dir",
                "--git-common-dir",
                "--show-prefix",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=0.25,
            text=True,
            check=True,
        )
        git_dir, common, prefix = result.stdout.splitlines()
        common_dir = Path(common)
        if Path(git_dir) != common_dir:
            git_entry = Path(git_dir, "gitdir").read_text().strip()
            if Path(git_dir).parent != common_dir / "worktrees" or (
                Path(git_entry).parent.resolve() / prefix != Path(cwd).resolve()
            ):
                return _display(Path(cwd).name)
        if common_dir.name == ".git" and not common_dir.is_symlink():
            return _display(" · ".join((common_dir.parent.name, *Path(prefix).parts)))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return _display(Path(cwd).name)


def _row(
    provider: str,
    account: str,
    thread: str,
    cwd: str,
    name: object,
    updated: datetime,
    *,
    archived: bool = False,
) -> dict[str, Any]:
    return {
        "conversation": {"provider": provider, "account": account, "thread": thread},
        "cwd": cwd,
        "name": _display(name),
        "project": _display(Path(cwd).name),
        "archived": archived,
        "updatedAt": updated.isoformat(),
    }


async def codex_rows(
    client: CodexAppServerClient,
    account: str,
    cwd: str,
    query: str,
    thread: str,
    grants: frozenset[str] = frozenset(),
    *,
    included_threads: set[str] | None = None,
    task_reference: bool = False,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    pin_order: dict[str, int] = {}
    truncated = False
    query = query.lower()
    included = [thread] if thread else sorted(included_threads) if included_threads else None
    memberships = ("active",) if thread or included_threads is not None else ("pinned", "active")
    # The dashboard separately queries the native interactive group (including
    # local Atlas/ChatGPT roots) and the two resumable non-interactive sources.
    queries: list[tuple[str, list[str]]] = list(product(memberships, ([], ["exec", "appServer"])))
    if not task_reference:
        queries.append(("archived", _RESUME_SOURCES))
    for membership, sources in queries:
        archived = membership == "archived"
        pins = membership == "pinned"
        cursor: str | None = None
        cursors: set[str] = set()
        count = 0
        while True:
            params = {
                "archived": archived,
                "currentAccountOnly": True,
                "modelProviders": [],
                "sourceKinds": sources,
                "sortKey": "section_position" if pins else "updated_at",
                **({"sectionId": _PIN_SECTION, "useStateDbOnly": True} if pins else {}),
                "limit": 1 if thread else _PAGE_SIZE + 1,
                **({"cursor": cursor} if cursor else {}),
                **({"cwd": cwd} if cwd else {}),
                **({"includedThreadIds": included} if included is not None else {}),
            }
            try:
                page = object_value(await client.request("thread/list", params))
            except CodexAppServerResponseError as error:
                if pins and error.code in (-32600, -32601, -32602):
                    grants = frozenset()
                    break
                raise ArchiveError("unavailable") from None
            data, state = page.get("data"), page.get("readStates")
            if not isinstance(data, list) or len(data) > (1 if thread else _PAGE_SIZE + 1):
                raise ArchiveError("unsupported")
            states = object_value(state) if state is not None else {}
            for native in data:
                native = object_value(native)
                item, _ = conversation(native, archived=archived)
                path = item.working_directory
                if (
                    item.internal
                    or item.relation == "child"
                    or native.get("ephemeral") is True
                    or task_reference
                    and native.get("threadSource") == "ambient_suggestions"
                ):
                    continue
                if not uuid(item.native_id) or path is None or not Path(path).is_absolute():
                    continue
                if membership == "active" and item.native_id in pin_order:
                    continue
                if (
                    item.native_id in seen
                    or (thread and item.native_id != thread)
                    or (included_threads is not None and item.native_id not in included_threads)
                    or (cwd and cwd != path)
                ):
                    raise ArchiveError("source_conflict")
                if query:
                    git = native.get("gitInfo") or {}
                    searchable = (
                        native.get("name"),
                        native.get("preview"),
                        path,
                        item.native_id,
                        object_value(git).get("branch"),
                    )
                    if not any(
                        isinstance(value, str) and query in value.lower() for value in searchable
                    ):
                        continue
                seen.add(item.native_id)
                if pins:
                    if (
                        not isinstance(section := native.get("section"), dict)
                        or section.get("id") != _PIN_SECTION
                    ):
                        raise ArchiveError("source_conflict")
                    pin_order[item.native_id] = len(pin_order)
                row = _row(
                    "Codex",
                    account,
                    item.native_id,
                    path,
                    native.get("name"),
                    item.updated_at,
                    archived=archived,
                )
                if "section" in native:
                    section = native["section"]
                    row["pinned"] = (
                        section is not None and object_value(section).get("id") == _PIN_SECTION
                    )
                    operation = "thread.unpin" if row["pinned"] else "thread.pin"
                    if not archived and operation in grants:
                        row["pinOperation"] = operation
                if (
                    archived
                    and object_value(native.get("status")).get("type") == "notLoaded"
                    and "thread.delete_archived" in grants
                ):
                    row["deleteArchived"] = True
                read = states.get(item.native_id)
                if read is not None and "firstUnread" in (position := object_value(read)):
                    row["read"] = position["firstUnread"] is None
                    if isinstance(revision := position.get("revision"), str) and revision:
                        row["readRevision"] = revision
                rows.append(row)
                count += 1
            cursor = string(page.get("nextCursor"), optional=True)
            if cursor is None:
                break
            if thread or cursor in cursors:
                raise ArchiveError("source_conflict")
            if count >= _PAGE_SIZE + 1 or len(cursors) + 1 >= _MAX_PAGES_PER_MEMBERSHIP:
                truncated = True
                break
            cursors.add(cursor)
    rows.sort(key=lambda row: (row["updatedAt"], row["conversation"]["thread"]), reverse=True)
    if pin_order:
        rows.sort(key=lambda row: pin_order.get(row["conversation"]["thread"], len(pin_order)))
    truncated = truncated or len(rows) > _PAGE_SIZE
    rows = rows[:_PAGE_SIZE]
    if not thread and included_threads is None:
        headings: dict[str, str] = {}
        for row in rows:
            path = row["cwd"]
            if path not in headings:
                headings[path] = await asyncio.to_thread(_codex_project, path)
            row["project"] = headings[path]
    return {"conversations": rows, "truncated": truncated}


async def codex_account_action(
    client: CodexAppServerClient,
    account: str,
    cwd: str,
    thread: str,
    operation: str,
    revision: str,
    dispatch: bool,
    permits: Callable[[str], bool],
    *,
    confirmed: bool = False,
) -> dict[str, str]:
    """Act on one exact, account-visible saved root."""
    if (
        operation not in CODEX_ACCOUNT_OPERATIONS
        or not uuid(thread)
        or not Path(cwd).is_absolute()
        or (operation == "thread.read") != bool(revision)
        or (operation == "thread.delete_archived") != confirmed
        or not permits(operation)
    ):
        return {"state": "refused"}

    def check() -> None:
        if not permits(operation):
            raise PermissionError

    if operation == "thread.delete_archived":
        return await _delete_archived(client, cwd, thread, dispatch, check)

    async def current() -> dict[str, Any]:
        rows = (await codex_rows(client, account, cwd, "", thread))["conversations"]
        return rows[0] if len(rows) == 1 else {}

    row = await current()
    if operation == "thread.read":
        if "readRevision" not in row:
            return {"state": "refused"}
        if row["read"]:
            return {"state": "observed", "nativeId": row["readRevision"]}
        if row["readRevision"] != revision:
            return {"state": "conflict"}
        method = "thread/readState/update"
        params = {"threadId": thread, "expectedRevision": revision, "operation": {"type": "read"}}
    else:
        desired = operation == "thread.pin"
        if row.get("archived", True) or "pinned" not in row:
            return {"state": "refused"}
        if row["pinned"] == desired:
            return {"state": "observed", "nativeId": thread}
        method = "thread/section/move"
        params = {"threadId": thread, "sectionId": _PIN_SECTION if desired else None}
    if not dispatch:
        return {"state": "unknown"}

    try:
        reply = object_value(await client.request(method, params, on_write=check))
    except PermissionError:
        return {"state": "refused"}
    except CodexAppServerResponseError as error:
        if isinstance(error.data, dict) and error.data.get("reason") == "readStateConflict":
            return {"state": "conflict"}
        raise
    if operation == "thread.read":
        state = object_value(reply.get("readState"))
        if (
            state.get("firstUnread", True) is None
            and isinstance(after := state.get("revision"), str)
            and after
        ):
            return {"state": "applied", "nativeId": after}
    elif not reply and (await current()).get("pinned") is (operation == "thread.pin"):
        return {"state": "applied", "nativeId": thread}
    return {"state": "unknown"}


async def thread_membership(
    client: CodexAppServerClient,
    thread_id: str,
    *,
    archived: bool,
    current_account: bool = False,
    sources: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    reply = object_value(
        await client.request(
            "thread/list",
            {
                "includedThreadIds": [thread_id],
                "modelProviders": [],
                "archived": archived,
                "currentAccountOnly": current_account,
                "limit": 2,
                **({"sourceKinds": list(sources)} if sources else {}),
            },
        )
    )
    data = reply.get("data")
    if not isinstance(data, list) or reply.get("nextCursor") is not None or len(data) > 1:
        raise ProtocolDefect("Codex did not report exact thread membership")
    if not data:
        return None
    row = object_value(data[0])
    if row.get("id") != thread_id:
        raise ProtocolDefect("Codex returned a different thread")
    return row


async def _delete_archived(
    client: CodexAppServerClient,
    cwd: str,
    thread: str,
    dispatch: bool,
    check: Callable[[], None],
) -> dict[str, str]:
    async def absent() -> bool:
        # Unscoped membership distinguishes deletion from account invisibility.
        for archived in (False, True):
            if (
                await thread_membership(
                    client, thread, archived=archived, sources=CODEX_THREAD_SOURCES
                )
                is not None
            ):
                return False
        try:
            await client.request("thread/read", {"threadId": thread, "includeTurns": False})
        except CodexAppServerResponseError as error:
            if error.code == -32600 and error.detail == f"thread not loaded: {thread}":
                return True
            raise
        return False

    if not dispatch:
        if await absent():
            return {"state": "observed", "nativeId": thread}
        return {"state": "unknown"}

    # An exact UUID can belong to a managed app-server or CLI history.
    row = await thread_membership(
        client, thread, archived=True, current_account=True, sources=tuple(_RESUME_SOURCES)
    )
    if (
        row is None
        or row.get("cwd") != cwd
        or row.get("ephemeral") is True
        or object_value(row.get("status")).get("type") != "notLoaded"
    ):
        return {"state": "refused"}
    item, _ = conversation(row, archived=True)
    if (
        item.internal
        or item.relation == "child"
        or (
            await thread_membership(client, thread, archived=False, sources=CODEX_THREAD_SOURCES)
            is not None
        )
    ):
        return {"state": "refused"}
    try:
        reply = await client.request("thread/delete", {"threadId": thread}, on_write=check)
    except PermissionError:
        return {"state": "refused"}
    if reply == {} and await absent():
        return {"state": "applied", "nativeId": thread}
    return {"state": "unknown"}


def claude_rows(
    home: Path,
    account: str,
    cwd: str,
    query: str,
    thread: str,
    *,
    included_threads: set[str] | None = None,
) -> dict[str, Any]:
    from ._claude_history import saved_workspace
    from .claude_sdk import ClaudeSdkAdapter

    sdk = ClaudeSdkAdapter._load_sdk()

    # This code runs in a process whose native config is already account-bound.
    # Exact lookup checks for a duplicate id before SDK worktree fallback can
    # select an arbitrary copy. An explicit cwd must match the native record.
    projects = home / "projects"
    journals: dict[str, list[Path]] = {}
    for journal in projects.glob(f"*/{thread or '*'}.jsonl"):
        journals.setdefault(journal.stem, []).append(journal)
    if thread:
        if len(journals.get(thread, ())) > 1:
            raise ArchiveError("source_conflict")
        if thread not in journals:
            return {"conversations": [], "truncated": False}
        item = sdk.get_session_info(thread)
        items = [item] if item is not None else []
    else:
        items = sdk.list_sessions()
    marker = home / ".provider-runtime" / "archive-internal"
    rows = []
    for item in items:
        if not uuid(item.session_id) or (marker / item.session_id).is_file():
            continue
        if included_threads is not None and item.session_id not in included_threads:
            continue
        name = _display(item.custom_title)
        if query and query.casefold() not in name.casefold():
            continue
        matching = journals.get(item.session_id, [])
        if len(matching) != 1:
            continue
        try:
            current = saved_workspace(matching[0], item.session_id, item.cwd)
        except FileNotFoundError:
            continue  # Native relocation crossed this metadata read.
        if not current or (cwd and current != cwd):
            continue
        updated = datetime.fromtimestamp(item.last_modified / 1000, UTC)
        row = _row("Claude", account, item.session_id, current, name, updated)
        if tag := _display(item.tag):
            row["tag"] = tag
        rows.append(row)
        if len(rows) > _PAGE_SIZE:
            break
    return {"conversations": rows[:_PAGE_SIZE], "truncated": len(rows) > _PAGE_SIZE}


async def _read(options: argparse.Namespace) -> dict[str, Any]:
    provider = options.provider.title()
    home = options.account_home
    account = scope(provider, home)
    if account != options.expected_account:
        raise ArchiveError("source_conflict")
    if options.worktrees and (
        provider != "Codex"
        or not options.cwd
        or options.operation
        or options.query
        or options.thread
        or options.observe
        or options.confirm
        or options.revision
    ):
        raise ArchiveError("unsupported")
    if options.after and not options.worktrees:
        raise ArchiveError("unsupported")
    removal = options.operation == "worktree.remove"
    if removal:
        if (
            not options.cwd
            or not options.revision
            or not options.worktree_root
            or not options.registration
            or options.query
            or options.confirm == options.observe
            or options.confirm != bool(options.worktree_lock)
            or options.confirm != options.check_holders
        ):
            raise ArchiveError("unsupported")
    elif (
        options.worktree_root
        or options.registration
        or options.worktree_lock
        or options.check_holders
    ):
        raise ArchiveError("unsupported")
    if options.thread and not uuid(options.thread):
        raise ArchiveError("unsupported")
    query, thread = options.query.strip(), options.thread
    if not thread and uuid(query):
        query, thread = "", query
    if provider == "Claude":
        if options.operation:
            raise ArchiveError("unsupported")
        os.environ["CLAUDE_CONFIG_DIR"] = str(home)
        return claude_rows(home, account, options.cwd, query, thread)
    environment = {
        key: os.environ[key]
        for key in ("HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR")
        if key in os.environ
    }
    environment["CODEX_HOME"] = str(home)
    os.environ["CODEX_HOME"] = str(home)
    grants = load_qualification(options.executable, "codex", options) & CODEX_ACCOUNT_OPERATIONS
    if options.worktrees or removal:
        from ._codex_worktree import helper_ready

        if ("worktree.remove" if removal else "worktree.list") not in grants or not helper_ready():
            raise ArchiveError("unsupported")
    if options.operation and options.operation not in grants:
        return {"state": "refused"}
    endpoint = CodexStdioEndpoint(options.executable, environment)
    async with CodexAppServerClient(
        CodexAppServerConfig(
            endpoint=endpoint, request_policy="observe_only", experimental_api=True
        ),
    ) as client:
        if options.worktrees:
            from ._codex_worktree_browser import browse

            return await browse(
                client,
                home,
                account,
                options.cwd,
                options.after,
                can_remove="worktree.remove" in grants,
            )
        if removal:
            from ._codex_worktree_browser import remove

            return await remove(client, home, account, options)
        if options.operation:
            return await codex_account_action(
                client,
                account,
                options.cwd,
                options.thread,
                options.operation,
                options.revision,
                not options.observe,
                lambda operation: operation in grants and scope(provider, home) == account,
                confirmed=options.confirm,
            )
        return await codex_rows(client, account, options.cwd, query, thread, grants)


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(description="read retained local conversation metadata")
    parser.add_argument("provider", choices=("codex", "claude"))
    parser.add_argument("--account-home", type=Path, required=True)
    parser.add_argument("--expected-account", required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--cwd", default="")
    parser.add_argument("--query", default="")
    parser.add_argument("--thread", default="")
    parser.add_argument("--worktrees", action="store_true")
    parser.add_argument("--worktree-root", default="")
    parser.add_argument("--worktree-lock", type=Path)
    parser.add_argument("--check-holders", action="store_true")
    parser.add_argument("--registration", default="")
    parser.add_argument("--after", default="")
    parser.add_argument(
        "--operation", choices=sorted(CODEX_ACCOUNT_OPERATIONS - {"worktree.list"}), default=""
    )
    parser.add_argument("--revision", default="")
    parser.add_argument("--observe", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    options = parser.parse_args(arguments)
    try:
        print(json.dumps(asyncio.run(_read(options)), separators=(",", ":")))
    except (
        AgentRuntimeError,
        AgentRuntimeDefect,
        CodexAppServerResponseError,
        OSError,
        subprocess.SubprocessError,
        ImportError,
        ValueError,
        OverflowError,
    ):
        print("retained conversations unavailable", file=sys.stderr)
        raise SystemExit(1) from None
