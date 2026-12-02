"""Own the foreground supervisor separately from any Claude conversation."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import socket
import stat
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

from ._worker_review import replace_file
from .claude_control import ClaudeControlError, process_start_identity
from .errors import LaunchRefused, SdkUnavailable, UnsupportedCapability

_OWNER = ".skid-claude-supervisor"
# Darwin's LOCAL_PEERPID is not exposed by Python's socket module.
_SOL_LOCAL = 0
_LOCAL_PEERPID = 2


@dataclass(frozen=True)
class Selection:
    target: str
    pid: int | None
    account: str


class ProfileBusy(UnsupportedCapability):
    """Another managed operation holds the selected account lease."""


def _entry(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _owned_directory(entry: os.stat_result) -> bool:
    return (
        stat.S_ISDIR(entry.st_mode) and entry.st_uid == os.geteuid() and not entry.st_mode & 0o022
    )


def control_path(profile: Path) -> Path:
    scope = hashlib.sha256(os.fsencode(profile)).hexdigest()[:8]
    return Path("/tmp") / f"cc-daemon-{os.getuid()}" / scope / "control.sock"


def _owner(profile: Path) -> bytes:
    path = profile / _OWNER
    if _entry(path) is None:
        return b""
    return path.read_bytes()


def _birth(pid: int) -> bytes:
    return f"{pid} {process_start_identity(pid)}\n".encode()


def select(profile: Path, pid: int | None) -> Selection | None:
    """Build a fence from local ownership evidence without contacting a listener."""
    if sys.platform != "darwin" or not profile.is_absolute():
        return None
    try:
        account = profile.lstat()
        if not _owned_directory(account) or profile.resolve(strict=True) != profile:
            return None
        path = control_path(profile)
        for directory in (path.parent.parent, path.parent):
            if (entry := _entry(directory)) is not None and not _owned_directory(entry):
                return None
        endpoint = _entry(path)
        owner = _owner(profile)
        identity = [str(profile), account.st_dev, account.st_ino, owner.hex()]
        if pid is None:
            if endpoint is not None or _entry(profile / "daemon.lock") is not None:
                return None
        elif (
            endpoint is None
            or not stat.S_ISSOCK(endpoint.st_mode)
            or endpoint.st_uid != os.geteuid()
            or owner != _birth(pid)
        ):
            return None
        else:
            identity.extend((endpoint.st_dev, endpoint.st_ino))
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        return Selection(f"claude-supervisor-{digest}", pid, profile.name)
    except (ClaudeControlError, OSError, ValueError):
        return None


def _connect(profile: Path, selection: Selection, client: socket.socket) -> None:
    client.settimeout(3)
    try:
        client.connect(str(control_path(profile)))
        peer = client.getsockopt(_SOL_LOCAL, _LOCAL_PEERPID, 4)
    except OSError:
        raise UnsupportedCapability("Claude supervisor endpoint is unavailable") from None
    if (
        int.from_bytes(peer, sys.byteorder) != selection.pid
        or select(profile, selection.pid) != selection
    ):
        raise UnsupportedCapability("Claude supervisor selection changed")


def _reply(client: socket.socket, frame: bytes) -> object:
    try:
        client.sendall(frame)
        with client.makefile("rb") as stream:
            line = stream.readline(4096)
        if line.endswith(b"\n"):
            return json.loads(line)
    except (OSError, ValueError):
        pass
    raise SdkUnavailable("Claude did not acknowledge the supervisor request")


@contextmanager
def lock_profile(profile: Path) -> Iterator[None]:
    """Serialize Skid's supervisor effects and Claude resume admission."""
    if not profile.is_absolute():
        raise UnsupportedCapability("Claude has no selected local account")
    try:
        descriptor = os.open(profile, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(descriptor)
            if isinstance(error, BlockingIOError):
                raise ProfileBusy("Claude supervisor account is busy") from None
            raise
    except OSError:
        raise UnsupportedCapability("Claude supervisor account is unavailable") from None
    try:
        yield
    finally:
        os.close(descriptor)


@asynccontextmanager
async def wait_for_profile(
    profile: Path, stopping: asyncio.Event, *, timeout: float | None = None
) -> AsyncIterator[None]:
    """Wait for a resume slot before checking for a native writer or connecting."""
    clock = asyncio.get_running_loop().time
    deadline = clock() + (5.0 if timeout is None else timeout)
    with ExitStack() as lease:
        while True:
            if stopping.is_set():
                raise LaunchRefused("launch_cancelled")
            try:
                lease.enter_context(lock_profile(profile))
            except ProfileBusy:
                remaining = deadline - clock()
                if remaining <= 0:
                    raise
                await asyncio.sleep(min(0.05, remaining))
                if clock() >= deadline and not stopping.is_set():
                    raise
            else:
                break
        yield


def act(
    selection: Selection,
    executable: Path,
    environment: dict[str, str],
    version: str,
    *,
    reap_workers: bool = False,
) -> tuple[Selection, int]:
    """Return the selected supervisor and Claude's acknowledged worker count."""
    if reap_workers and selection.pid is None:
        raise UnsupportedCapability("Claude has no selected supervisor to stop")
    profile = Path(environment.get("CLAUDE_CONFIG_DIR", ""))
    if select(profile, selection.pid) != selection:
        raise UnsupportedCapability("Claude supervisor selection changed")
    with lock_profile(profile):
        if select(profile, selection.pid) != selection:
            raise UnsupportedCapability("Claude supervisor selection changed")
        if selection.pid is None:
            try:
                process = subprocess.Popen(
                    [executable, "daemon", "run"],
                    cwd=profile,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except OSError:
                raise SdkUnavailable("Claude could not launch the local supervisor") from None
            Thread(target=process.wait, daemon=True).start()
            try:
                replace_file(profile / _OWNER, _birth(process.pid))
            except (ClaudeControlError, OSError):
                raise SdkUnavailable("Claude supervisor ownership could not be recorded") from None
            deadline = monotonic() + 8
            while monotonic() < deadline and process.returncode is None:
                if running := select(profile, process.pid):
                    try:
                        with socket.socket(socket.AF_UNIX) as client:
                            _connect(profile, running, client)
                            reply = _reply(client, b'{"proto":1,"op":"ping"}\n')
                        if (
                            isinstance(reply, dict)
                            and reply.get("ok") is True
                            and reply.get("op") == "ping"
                            and reply.get("proto") == 1
                            and reply.get("version") == version
                        ):
                            return running, 0
                    except (SdkUnavailable, UnsupportedCapability):
                        pass
                sleep(0.05)
            raise SdkUnavailable("Claude did not confirm the launched supervisor")

        with socket.socket(socket.AF_UNIX) as client:
            _connect(profile, selection, client)
            # The pinned native CLI uses the same request for both stop choices.
            frame = {
                "proto": 1,
                "op": "shutdown",
                "reapWorkers": reap_workers,
            }
            reply = _reply(client, json.dumps(frame).encode() + b"\n")
        if (
            not isinstance(reply, dict)
            or reply.keys() != {"ok", "op", "reaped"}
            or reply.get("ok") is not True
            or reply.get("op") != "shutdown"
            or type(reaped := reply.get("reaped")) is not int
            or reaped < 0
            or not reap_workers
            and reaped != 0
        ):
            raise SdkUnavailable("Claude did not confirm the requested supervisor shutdown")
        deadline = monotonic() + 5
        while monotonic() < deadline:
            try:
                exited = _birth(selection.pid) != _owner(profile)
            except ClaudeControlError:
                exited = True
            if exited:
                return selection, reaped
            sleep(0.05)
        raise SdkUnavailable("Claude did not confirm supervisor exit")
