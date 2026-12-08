"""List the selected repository's native checkout pool and its saved conversation owners."""

from __future__ import annotations

import fcntl
import os
import socket
from pathlib import Path
from typing import Any

from ._codex_worktree import WorktreeNotDispatched, manager_request, manager_settings
from ._retained_conversations import codex_rows, uuid
from .archive import ArchiveError
from .codex_app_server import CodexAppServerClient


async def browse(
    client: CodexAppServerClient,
    home: Path,
    account: str,
    cwd: str,
    after: str,
    *,
    can_remove: bool = False,
) -> dict[str, Any]:
    source = Path(cwd)
    if not source.is_absolute() or source.resolve(strict=True) != source or not source.is_dir():
        raise ArchiveError("source_conflict")
    settings = await manager_settings(client, home)
    page = await manager_request(settings, "browse", {"source": cwd, "after": after})
    if not isinstance(page, dict) or not isinstance(page.get("worktrees"), list):
        raise ArchiveError("unsupported")
    rows = []
    owners = {}
    registrations = {}
    for checkout in page["worktrees"]:
        if not isinstance(checkout, dict) or not isinstance(checkout.get("root"), str):
            raise ArchiveError("unsupported")
        root = checkout["root"]
        row = {
            "root": root,
            "head": checkout["head"],
            "state": checkout.get("state", "unavailable"),
        }
        if uuid(owner := checkout.get("ownerThread")):
            owners[root] = owner
        if can_remove and checkout.get("registration") and not source.is_relative_to(root):
            registrations[root] = checkout["registration"]
        rows.append(row)
    if owners:
        selected = await codex_rows(
            client, account, "", "", "", included_threads=set(owners.values())
        )
        if selected["truncated"]:
            raise ArchiveError("unsupported")
        saved = {row["conversation"]["thread"]: row for row in selected["conversations"]}
        for row in rows:
            owner = saved.get(owners.get(row["root"], ""))
            if owner is not None:
                row["owner"] = owner
                row["state"] = "archived" if owner["archived"] else "resumable"
    for row in rows:
        if row["state"] in ("unowned", "resumable", "archived") and row["root"] in registrations:
            row["registration"] = registrations[row["root"]]
    return {"account": account, "cwd": cwd, "worktrees": rows, "next": page.get("next") or ""}


async def remove(client: CodexAppServerClient, home: Path, account: str, options) -> dict:
    source, checkout = Path(options.cwd), Path(options.worktree_root)
    if (
        not source.is_absolute()
        or source.resolve(strict=True) != source
        or not checkout.is_absolute()
    ):
        return {"state": "refused", "reason": "selection_changed"}
    settings = await manager_settings(client, home)
    if options.observe:
        # Only absence confirms the old checkout is gone. A replacement,
        # an inaccessible path or a failed native inventory leaves it unresolved.
        await manager_request(settings, "browse", {"source": str(source), "after": ""})
        try:
            checkout.lstat()
        except FileNotFoundError:
            return {"state": "observed"}
        return {"state": "unknown"}
    if source.is_relative_to(checkout) or not options.confirm:
        return {"state": "refused", "reason": "current_checkout"}
    if options.thread:
        page = await codex_rows(client, account, "", "", options.thread)
        if (
            len(page["conversations"]) != 1
            or page["conversations"][0]["conversation"]["thread"] != options.thread
        ):
            return {"state": "refused", "reason": "owner_unavailable"}
    try:
        # The host acquired this open description before inspecting all holders.
        # Git inherits it, including when one of the two parents dies.
        lease = 3
        if not os.path.samestat(os.fstat(lease), options.worktree_lock.stat()):
            return {"state": "refused", "reason": "manager_unavailable"}
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return {"state": "refused", "reason": "checkout_allocation_pending"}
    except OSError:
        return {"state": "refused", "reason": "manager_unavailable"}
    # Recheck terminal holders after native preflight. Only a live host can
    # authorize this exact invocation. An exited host closes its socket.
    try:
        with socket.socket(fileno=4) as gate:
            gate.settimeout(5)
            gate.sendall(b"?")
            if gate.recv(1) != b"Y":
                return {"state": "refused", "reason": "writer_unconfirmed"}
    except OSError:
        return {"state": "refused", "reason": "writer_unconfirmed"}
    try:
        reply = await manager_request(
            settings,
            "remove",
            {
                "source": str(source),
                "checkout": str(checkout),
                "head": options.revision,
                "thread": options.thread,
                "registration": options.registration,
            },
            lease=lease,
        )
    except WorktreeNotDispatched:
        return {"state": "refused", "reason": "manager_unavailable"}
    state = reply["state"]
    if state == "refused":
        return {"state": state, "reason": "selection_changed"}
    if state == "retained":
        return {"state": state, "reason": "checkout_retained"}
    return {"state": state}
