"""Access the pinned Codex checkout manager for saved-account inventory."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from .codex_app_server import CodexAppServerClient

_PROTOCOL = "codex-worktree/3 ccf9be8cc458bd6b8336fe84d68d8893f2691a5e"


def _helper() -> Path:
    # The installed worker and the attested platform helper share an environment.
    return Path(sys.executable).parent / "skid-codex-worktree"


def helper_ready() -> bool:
    try:
        result = subprocess.run(
            [_helper(), "--protocol"], capture_output=True, timeout=2, check=True
        )
        return result.stdout == (_PROTOCOL + "\n").encode()
    except (OSError, subprocess.SubprocessError):
        return False


async def manager_settings(client: CodexAppServerClient, home: Path) -> dict:
    # The native TUI ignores project config when deciding whether the source
    # may create a checkout. Ask this account for its config without a cwd.
    result = await client.request("config/read", {"includeLayers": False})
    if not isinstance(result, dict) or not isinstance(result.get("config"), dict):
        raise ValueError("Codex account settings unavailable")
    config = result["config"]
    desktop = config.get("desktop", {})
    if desktop is None:
        desktop = {}
    projects = config.get("projects")
    if not isinstance(desktop, dict) or not (projects is None or isinstance(projects, dict)):
        raise ValueError("invalid Codex worktree settings")
    if not home.is_absolute():
        raise ValueError("invalid Codex account home")
    return {
        "codexHome": str(home),
        "rootSetting": desktop.get("git-worktree-root"),
        "projects": projects,
    }


class WorktreeNotDispatched(OSError):
    pass


async def manager_request(
    settings: dict,
    operation: str,
    arguments: dict[str, str | None],
    *,
    on_dispatch: Callable[[], None] | None = None,
    lease: int | None = None,
    timeout: float = 120,
) -> Any:
    envelope = {**settings, "request": {"operation": operation, **arguments}}
    body = json.dumps(envelope).encode()
    try:
        proc = await asyncio.create_subprocess_exec(
            _helper(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            pass_fds=(lease,) if lease is not None else (),
        )
    except OSError as error:
        raise WorktreeNotDispatched("checkout helper did not start") from error
    try:
        if on_dispatch is not None:
            on_dispatch()
        async with asyncio.timeout(timeout):
            output, error = await proc.communicate(body)
    except BaseException:
        # A Git child can still own the pipes and the checkout lease after the
        # helper exits. This process group contains only this one manager call.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        with suppress(TimeoutError):
            async with asyncio.timeout(1):
                await proc.wait()
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        async with asyncio.timeout(2):
            await proc.wait()
        raise
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, str(_helper()), stderr=error)
    return json.loads(output)
