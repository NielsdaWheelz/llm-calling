"""Create a Codex checkout through the same manager as its pinned terminal client."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from ._worker_review import replace_file
from .codex_app_server import CodexAppServerClient, CodexThread
from .errors import AgentRuntimeError, LaunchRefused, SessionMismatch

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


@contextmanager
def checkout_guard(path: Path) -> Iterator[int]:
    # All local accounts share their host's checkout allocator. Never remove a
    # newly materialized checkout while its writer is still selecting an owner.
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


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


@dataclass
class CodexWorktreeLaunch:
    source: Path
    launch_id: str
    record: Path
    fork_from: str | None = None
    root: Path | None = None
    cwd: Path | None = None
    lease: int | None = None

    def _record(self, state: str, thread: str = "") -> None:
        row = {"launchId": self.launch_id, "state": state, "source": str(self.source)}
        if self.root is not None and self.cwd is not None:
            row.update(root=str(self.root), cwd=str(self.cwd))
        if thread:
            row["thread"] = thread
        replace_file(self.record, json.dumps(row).encode())

    async def _call(
        self, client: CodexAppServerClient, home: Path, operation: str, **args: str
    ) -> object:
        settings = await manager_settings(client, home)
        return await manager_request(
            settings, operation, {"source": str(self.source), **args}, lease=self.lease
        )

    async def _check_source(self, client: CodexAppServerClient, home: Path) -> None:
        if self.fork_from:
            from ._retained_conversations import codex_rows, scope

            selection = await codex_rows(
                client, scope("Codex", home), str(self.source), "", self.fork_from
            )
            rows = selection["conversations"]
            if len(rows) != 1 or rows[0]["archived"]:
                raise LaunchRefused("retained_selection_changed")
        await self._call(client, home, "check")

    async def create(self, client: CodexAppServerClient, home: Path) -> Path:
        if self.record.exists():
            raise SessionMismatch("this launch already attempted worktree creation")
        try:
            if not self.source.is_absolute():
                raise ValueError("invalid Codex workspace")
            self.source = self.source.resolve(strict=True)
            await self._check_source(client, home)
        except LaunchRefused:
            raise
        except (OSError, ValueError, KeyError, AgentRuntimeError, subprocess.SubprocessError):
            raise LaunchRefused("worktree_source_unavailable") from None
        # Once allocation can have happened, even a lost reply leaves the checkout
        # in place. A later launch observation must never dispatch it again.
        self._record("allocating")
        row = await self._call(client, home, "create")
        if not isinstance(row, dict) or row.get("sourceCwd") != str(self.source):
            raise SessionMismatch("the returned worktree source could not be confirmed")
        root, cwd, source_root = Path(row["root"]), Path(row["cwd"]), Path(row["sourceRoot"])
        if (
            root.resolve(strict=True) != root
            or cwd.resolve(strict=True) != cwd
            or not cwd.is_dir()
            or source_root == root
            or not self.source.is_relative_to(source_root)
            or cwd != root / self.source.relative_to(source_root)
        ):
            raise SessionMismatch("the returned worktree directory could not be confirmed")
        self.root, self.cwd = root, cwd
        self._record("allocated")
        # Source trust or the effective environment can change during creation.
        await self._check_source(client, home)
        return cwd

    async def bind(self, client: CodexAppServerClient, home: Path, thread: CodexThread) -> None:
        if self.fork_from:
            metadata = thread.settings.get("thread")
            if (
                not isinstance(metadata, dict)
                or metadata.get("forkedFromId") != self.fork_from
                or thread.id == self.fork_from
            ):
                raise SessionMismatch("Codex did not confirm the selected fork source")
        if (
            self.root is None
            or thread.settings.get("cwd") != str(self.cwd)
            or str(UUID(thread.id)) != thread.id
        ):
            raise SessionMismatch("Codex did not start an exact thread in this checkout")
        self._record("binding", thread.id)
        if (
            await self._call(client, home, "bind", checkout=str(self.root), thread=thread.id)
            != thread.id
        ):
            raise SessionMismatch("the native checkout did not acknowledge this conversation")
        self._record("bound", thread.id)
