"""Local Codex account-daemon lifecycle, separate from conversation writers."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._action_forms import field, form
from .errors import InvalidAgentRequest, ProtocolDefect, UnsupportedCapability

if TYPE_CHECKING:
    from ._worker_codex import CodexWorker

_LABELS = {
    "start": "Start Codex account daemon",
    "restart": "Restart Codex account daemon",
    "stop": "Stop Codex account daemon",
}
OPERATIONS = {f"codex.daemon.{name}" for name in _LABELS}
_SOCKET = "app-server-control/app-server-control.sock"
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][a-zA-Z0-9.-]+)?")
_DISRUPTION = "Active or queued work on this account daemon may be interrupted"


def _account(worker: CodexWorker) -> tuple[Path, Path] | None:
    if worker.daemon_cli is None:
        return None
    executable, account = worker.daemon_cli
    home = Path(os.environ.get("HOME", ""))
    if (
        home.is_absolute()
        and account == home / account.name
        and os.environ.get("CODEX_HOME") == str(account)
    ):
        return executable, account
    return None


def _socket_identity(account: Path) -> str:
    path = account / _SOCKET
    try:
        link = path.lstat()
        # The pinned daemon advertises a deterministic link to its protected
        # native socket. A direct socket can belong to a forwarded app server.
        directory = Path("/tmp").resolve() / f"codex-daemon-{os.geteuid()}"
        native = directory / hashlib.sha256(os.fsencode(path)).hexdigest()
        if (
            path.parent.resolve() != path.parent
            or not stat.S_ISLNK(link.st_mode)
            or link.st_uid != os.geteuid()
            or path.readlink() != native
        ):
            raise UnsupportedCapability("Codex account daemon socket is not provider managed")
        metadata = directory.lstat()
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or stat.S_IMODE(metadata.st_mode) != 0o700
        ):
            raise UnsupportedCapability("Codex account daemon socket is not provider managed")
        info = native.lstat()
    except FileNotFoundError:
        return ""
    except (OSError, RuntimeError):
        raise UnsupportedCapability("Codex account daemon socket identity unavailable") from None
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
        raise UnsupportedCapability("Codex account daemon socket ownership unavailable")

    return f"{info.st_dev:x}-{info.st_ino:x}-{info.st_ctime_ns:x}"


def _target(account: Path, identity: str) -> str:
    scope = hashlib.sha256(os.fsencode(account)).hexdigest()[:16]
    return f"daemon/{scope}/{identity or 'absent'}"


def available(worker: CodexWorker) -> list[dict[str, Any]]:
    selected = _account(worker)
    if selected is None or not any(worker.permits(operation) for operation in OPERATIONS):
        return []
    account = selected[1]
    try:
        identity = _socket_identity(account)
    except UnsupportedCapability:
        return []
    target = _target(account, identity)
    try:
        _launch_flags(account)
        launch_reason = ""
    except UnsupportedCapability:
        launch_reason = (
            "local daemon launch requires automatic updates and remote control to be off"
        )
    return [
        {
            "operation": f"codex.daemon.{command}",
            "target": target,
            "label": label,
            "scope": f"Local Codex account {account.name}",
            **({"reason": launch_reason} if launch_reason and command != "stop" else {}),
            "forms": [
                form()
                if command == "start"
                else form(field("confirm", _DISRUPTION, "boolean", required=True, mustBeTrue=True))
            ],
        }
        for command, label in _LABELS.items()
        if command == "start" or identity
    ]


def _native(executable: Path, account: Path, *args: str, timeout: int) -> dict[str, Any]:
    result = subprocess.run(
        [executable, "app-server", "daemon", *args],
        cwd=account,
        env={"HOME": str(account.parent), "CODEX_HOME": str(account), "PATH": "/usr/bin:/bin"},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=timeout,
    )
    reply = json.loads(result.stdout)
    if not isinstance(reply, dict) or reply.get("socketPath") != str(account / _SOCKET):
        raise ValueError("unexpected daemon reply")
    return reply


def _launch_flags(account: Path) -> list[str]:
    # Native start replaces saved feature overrides with the CLI flags and can
    # start an updater. Retain the overrides and qualify local-only launches.
    try:
        settings = json.loads((account / "app-server-daemon/settings.json").read_bytes())
        updater = settings.get("updater", {})
        features = settings.get("featureOverrides", {})
        if (
            settings.get("remoteControlEnabled", False) is not False
            or updater.get("autoUpdateEnabled") is not False
            or not isinstance(features, dict)
            or any(
                not re.fullmatch(r"[a-z][a-z0-9_]*", name) or type(enabled) is not bool
                for name, enabled in features.items()
            )
        ):
            raise ValueError("unqualified daemon settings")
    except (OSError, ValueError, AttributeError):
        raise UnsupportedCapability(
            "Codex daemon launch requires verified local settings"
        ) from None
    return [
        flag
        for name, enabled in features.items()
        for flag in ("--enable" if enabled else "--disable", name)
    ]


def _apply(worker: CodexWorker, operation: str, target: str) -> tuple[str, str]:
    selected = _account(worker)
    if selected is None:
        raise UnsupportedCapability("Codex daemon account changed")
    executable, account = selected
    command = operation.rsplit(".", 1)[1]

    # All managed workers for this account share the admission check, including
    # a worker on a different thread. The CLI owns native lifecycle serialization.
    try:
        directory = os.open(account, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        raise UnsupportedCapability("Codex daemon account unavailable") from None
    try:
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise UnsupportedCapability("Codex daemon account operation in progress") from None
        identity = _socket_identity(account)
        if target != _target(account, identity):
            raise UnsupportedCapability("Codex account daemon selection changed")
        flags = _launch_flags(account) if command in ("start", "restart") else []
        if command != "start":
            try:
                current = _native(executable, account, "version", timeout=4)
            except (OSError, subprocess.SubprocessError, ValueError):
                raise UnsupportedCapability("Codex account daemon ownership unavailable") from None
            if current.get("status") != "running" or current.get("backend") != "pid":
                raise UnsupportedCapability("Codex account daemon is not provider managed")
        if identity != _socket_identity(account):
            raise UnsupportedCapability("Codex account daemon selection changed")
        worker.require_permits(operation)
        try:
            reply = _native(executable, account, command, *flags, timeout=380)
        except (OSError, subprocess.SubprocessError, ValueError):
            raise ProtocolDefect("Codex account daemon outcome unavailable") from None
    finally:
        os.close(directory)

    status = reply.get("status")
    allowed = {
        "start": ("started", "alreadyRunning"),
        "restart": ("restarted",),
        "stop": ("stopped",),
    }
    if status not in allowed[command] or reply.get("backend") != "pid":
        raise ProtocolDefect("Codex account daemon effect unconfirmed")
    if command == "stop":
        return f"codex-daemon/{identity}/stopped", "Codex account daemon stopped."
    version = reply.get("appServerVersion")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ProtocolDefect("Codex account daemon version unavailable")
    if status == "alreadyRunning":
        return (
            f"codex-daemon/{identity}/running",
            f"Codex account daemon already running · {version}.",
        )
    pid = reply.get("pid")
    if type(pid) is not int or pid <= 0:
        raise ProtocolDefect("Codex account daemon replacement identity unavailable")
    return f"codex-daemon/{pid}/{status}", f"Codex account daemon {status} · {version}."


async def apply(worker: CodexWorker, operation: str, target: str, args: dict[str, Any]) -> str:
    if operation == "codex.daemon.start":
        if args:
            raise InvalidAgentRequest("starting the account daemon takes no arguments")
    elif args.keys() != {"confirm"} or args["confirm"] is not True:
        raise InvalidAgentRequest("confirm the account daemon operation")
    native, summary = await asyncio.to_thread(_apply, worker, operation, target)
    worker._show_output(summary)
    return native
