"""Stream the current Codex thread's native local feedback ZIP."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._worker_codex import CodexWorker
from .codex_app_server import CodexAppServerResponseError
from .errors import AgentRuntimeDefect, AgentRuntimeError, SessionMismatch

if TYPE_CHECKING:
    from .worker import Worker

# Native save limits decoded contents to 200 MiB. Allow for ZIP encoding.
_ARCHIVE_BYTES = 202 << 20
_CHUNK_BYTES = 64 << 10


def _require_feedback(
    worker: Worker,
    provider: CodexWorker,
    account: str,
    thread: str,
    epoch: str,
    include_logs: bool,
) -> None:
    if (
        worker.provider is not provider
        or provider.thread_id != thread
        or provider.feedback_account != account
        or worker.editor.epoch != epoch
        or worker.closed.is_set()
        or worker.retiring
        or not provider.connected
    ):
        raise SessionMismatch("feedback source changed")
    provider.require_permits("feedback.save")
    if include_logs:
        provider.require_permits("feedback.save.logs")


def feedback_offers(worker: Worker, account: str, thread: str, epoch: str) -> dict[str, bool]:
    provider = worker.provider
    if not isinstance(provider, CodexWorker):
        return {}
    try:
        _require_feedback(worker, provider, account, thread, epoch, False)
    except AgentRuntimeError:
        return {}
    return {
        "feedback_available": True,
        "feedback_logs_available": provider.permits("feedback.save.logs"),
    }


async def stream_feedback(
    worker: Worker,
    writer: asyncio.StreamWriter,
    account: str,
    thread: str,
    epoch: str,
    report: str,
    include_logs: bool,
) -> dict[str, Any] | None:
    provider = worker.provider
    unavailable = {"state": "unavailable"}
    changed = {"state": "changed"}
    if not isinstance(provider, CodexWorker):
        return unavailable

    def check_current() -> None:
        _require_feedback(worker, provider, account, thread, epoch, include_logs)

    try:
        check_current()
    except SessionMismatch:
        return changed
    except AgentRuntimeError:
        return unavailable

    with tempfile.TemporaryDirectory(prefix=".feedback-", dir=worker.results.resolve()) as staging:
        path = Path(staging) / "feedback.zip"
        try:
            observed = await provider.thread.read()
            native = observed.get("thread") if isinstance(observed, dict) else None
            if not isinstance(native, dict) or native.get("id") != thread:
                return changed
            result = await provider.client.request(
                "feedback/save",
                {
                    "savePath": str(path),
                    "classification": "bug",
                    "reason": report or None,
                    "threadId": thread,
                    "includeLogs": include_logs,
                },
                on_write=check_current,
                timeout_seconds=45,
            )
            check_current()
        except SessionMismatch:
            return changed
        except (AgentRuntimeError, AgentRuntimeDefect, CodexAppServerResponseError):
            return unavailable

        if (
            not isinstance(result, dict)
            or result.get("savedPath") != str(path)
            or result.get("threadId") != thread
        ):
            return unavailable
        try:
            archive = path.open("rb")
        except OSError:
            return unavailable
        with archive:
            info = os.fstat(archive.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or stat.S_IMODE(info.st_mode) != 0o600
                or not (0 < info.st_size <= _ARCHIVE_BYTES)
            ):
                return unavailable
            try:
                with zipfile.ZipFile(archive) as zipped:
                    names = set(zipped.namelist())
                    required = {"report.json", "manifest.json"}
                    if not required <= names or not include_logs and len(zipped.infolist()) != 2:
                        return unavailable
            except zipfile.BadZipFile:
                return unavailable
            archive.seek(0)
            writer.write(
                json.dumps(
                    {
                        "state": "archive",
                        "thread": thread,
                        "epoch": epoch,
                        "size": info.st_size,
                    }
                ).encode()
                + b"\n"
            )
            remaining = info.st_size
            while remaining:
                chunk = archive.read(min(remaining, _CHUNK_BYTES))
                if not chunk:
                    break  # a short body makes the save fail at the client
                writer.write(chunk)
                async with asyncio.timeout(15):
                    await writer.drain()
                remaining -= len(chunk)
    return None
