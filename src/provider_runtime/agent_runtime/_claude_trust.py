"""Inspect Claude's own trust decision without loading settings from the project."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import unicodedata
from pathlib import Path


def _locations(cwd: Path, home: Path) -> tuple[Path, tuple[Path, ...]]:
    parents = (cwd, *cwd.parents)
    checkout = next((p for p in parents if os.path.lexists(p / ".git")), None)
    if checkout is None:
        return cwd, tuple(p for p in parents if p != home)
    if (checkout / ".git").is_symlink():
        raise ValueError("cannot establish the native git root")
    # A linked worktree shares the registered main checkout. A nested
    # repository can never inherit trust from the enclosing repository.
    output = subprocess.check_output(
        ["/usr/bin/git", "-C", str(checkout), "worktree", "list", "--porcelain", "-z"],
        stdin=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={"PATH": os.defpath, "HOME": str(home), "GIT_OPTIONAL_LOCKS": "0"},
        timeout=2,
    )
    records = [row.split(b"\0") for row in output.split(b"\0\0") if row]
    if not records or b"bare" in records[0] or not records[0][0].startswith(b"worktree "):
        raise ValueError("cannot establish the native main checkout")
    main = Path(os.fsdecode(records[0][0][9:])).resolve(strict=True)
    if not main.is_dir() or not any(
        fields[0].startswith(b"worktree ")
        and Path(os.fsdecode(fields[0][9:])).resolve() == checkout
        and b"bare" not in fields
        for fields in records
    ):
        raise ValueError("unregistered native checkout")
    candidates = tuple(p for p in parents if p == checkout or checkout in p.parents)
    return main, (main, *candidates)


def _config(path: Path) -> dict:
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict) or not isinstance(value.get("projects", {}), dict):
        raise ValueError("invalid native account settings")
    return value


def inspect(directory: Path, *, session_home: bool = False) -> dict[str, str]:
    cwd = directory.resolve(strict=True)
    home = Path.home().resolve(strict=True)
    if not directory.is_absolute() or not cwd.is_dir():
        raise ValueError("workspace must be an existing absolute directory")
    if cwd == home:
        return {
            "cwd": str(cwd),
            "root": str(cwd),
            "scope": "session",
            "state": "trusted" if session_home else "needs_approval",
        }
    account = Path(os.environ.get("CLAUDE_CONFIG_DIR") or home)
    if not account.is_absolute():
        raise ValueError("invalid native account")
    root, candidates = _locations(cwd, home)
    if root == home:
        # A git worktree with the home directory as its registered main root
        # cannot turn a home decision into durable account-wide authority.
        raise ValueError("unsupported native home checkout scope")
    projects = _config(account / ".claude.json").get("projects", {})
    for candidate in candidates:
        if candidate == home:
            continue
        grant = projects.get(unicodedata.normalize("NFC", str(candidate)))
        if isinstance(grant, dict) and grant.get("hasTrustDialogAccepted") is True:
            return {
                "cwd": str(cwd),
                "root": str(root),
                "scope": "project",
                "state": "trusted",
                "trustedBy": str(candidate),
            }
    return {"cwd": str(cwd), "root": str(root), "scope": "project", "state": "needs_approval"}


def workspace_trusted(directory: Path, *, session_home: bool = False) -> bool:
    try:
        return inspect(directory, session_home=session_home)["state"] == "trusted"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return False


def _covers_root(view: dict[str, str]) -> bool:
    # A repository grant is checked first. A remaining subfolder grant
    # admits the selected cwd without granting its whole repository.
    return view["state"] == "trusted" and (
        view["cwd"] == view["root"] or view.get("trustedBy") == view["root"]
    )


async def _native_grant(executable: Path, cwd: Path, root: Path) -> bool | None:
    from .claude_sdk import ClaudeSdkAdapter, session_client

    options = ClaudeSdkAdapter._load_sdk().ClaudeAgentOptions(
        cli_path=executable,
        cwd=cwd,
        tools=[],
        setting_sources=[],
        strict_mcp_config=True,
        mcp_servers={},
        settings='{"disableAllHooks":true}',
        extra_args={"bare": None, "no-session-persistence": None},
    )
    client = session_client(options, root)
    try:
        await client.connect()
        reply = await client.get_server_info() or {}
        return reply.get("workspace_trust_recorded")
    finally:
        await client.disconnect()


def main(arguments: list[str]) -> None:
    from ._retained_conversations import scope
    from ._worker_qualification import qualification_checker
    from .errors import AgentRuntimeError

    parser = argparse.ArgumentParser(description="inspect or grant one native Claude workspace")
    parser.add_argument("provider", choices=["claude"])
    parser.add_argument("--account-home", required=True, type=Path)
    parser.add_argument("--expected-account", required=True)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--cwd", required=True, type=Path)
    parser.add_argument("--grant", type=Path)
    options = parser.parse_args(arguments)
    account = options.account_home
    try:
        if not account.is_absolute() or scope("Claude", account) != options.expected_account:
            raise ValueError("the native account changed")
        os.environ["CLAUDE_CONFIG_DIR"] = str(account)
        if options.grant is not None and "workspace.trust" not in qualification_checker(
            options.executable, "claude", options
        )(None):
            raise ValueError("the account operation is unqualified")
        view = inspect(options.cwd)
    except (OSError, ValueError, RuntimeError, AgentRuntimeError, subprocess.SubprocessError):
        if options.grant is None:
            raise SystemExit(1) from None
        # No native writer has been opened. Return the requested selection so
        # the host can settle this exact decision even if its directory moved.
        print(
            json.dumps(
                {
                    "cwd": str(options.cwd),
                    "root": str(options.grant),
                    "scope": "project",
                    "state": "refused",
                    "reason": "workspace_inspection_failed",
                }
            )
        )
        return
    if options.grant is not None:
        if view["scope"] != "project" or str(options.grant) != view["root"]:
            view.update(
                root=str(options.grant),
                scope="project",
                state="refused",
                reason="workspace_selection_changed",
            )
        elif _covers_root(view):
            view["state"] = "observed"
        else:
            # The native owner performs its own locked account write. No model
            # input, project settings, tools, or saved conversation are needed.
            recorded = asyncio.run(_native_grant(options.executable, options.cwd, options.grant))
            confirmed = inspect(options.cwd)
            if recorded is True and confirmed["root"] == view["root"] and _covers_root(confirmed):
                view["state"] = "applied"
                view["trustedBy"] = confirmed["trustedBy"]
            elif (
                recorded is False
                and confirmed["root"] == view["root"]
                and not _covers_root(confirmed)
            ):
                view["state"] = "refused"
                view["reason"] = "native_workspace_trust_not_recorded"
            else:
                view["state"] = "unknown"
    print(json.dumps(view))
