"""Read Claude's supervisor jobs and start the first writer of a verified saved fork."""

from __future__ import annotations

import asyncio
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from . import claude_control
from ._review_items import visible_text
from .errors import AgentRuntimeError, LaunchRefused, SdkUnavailable

if TYPE_CHECKING:
    from ._worker_claude import ClaudeWorker

INSPECT = "claude.background.inspect"
FORK = "claude.background.fork"


async def check_resume(executable: Path, cwd: Path, thread: str) -> None:
    try:
        rows = await claude_control.list_sessions(str(executable), cwd=cwd)
    except claude_control.ClaudeControlError:
        raise LaunchRefused("native_writer_unverified") from None
    if any(
        row.session_id == thread and (row.pid is not None or row.state in ("working", "blocked"))
        for row in rows
    ):
        raise LaunchRefused("native_writer_active")


def _line(row: claude_control.ClaudeSession, birth: str | None) -> str:
    identity = f" · PID {row.pid} · born {birth}" if birth else ""
    return f"{row.job_id} · {row.session_id or 'root unconfirmed'} · {row.state}{identity}"


async def inspect(worker: ClaudeWorker, executable: str, cwd: Path) -> None:
    try:

        async def roster() -> list[claude_control.ClaudeSession]:
            return [
                row
                for row in await claude_control.list_sessions(executable, cwd=cwd)
                if row.kind == "background" and row.cwd == str(cwd)
            ]

        rows = await roster()
        births = {
            row.pid: claude_control.process_start_identity(row.pid) for row in rows if row.pid
        }
        if births and rows != await roster():
            raise claude_control.ClaudeControlError("stale")
        for pid, birth in births.items():
            claude_control.verify_process(pid, birth)
        lines = [_line(row, births[row.pid] if row.pid else None) for row in rows]
    except claude_control.ClaudeControlError:
        raise SdkUnavailable("Claude could not read the background job roster") from None
    worker._show_output(
        f"Claude background jobs · {visible_text(str(cwd))}\n"
        + ("\n".join(lines) or "No background jobs in this directory.")
    )


async def start(worker: ClaudeWorker, executable: str, cwd: Path, branch: str) -> str:
    """Admit only an unowned root just copied by the saved-session SDK."""
    options = worker.client.options
    argv = [
        "--bg",
        "--resume",
        branch,
        "--setting-sources",
        ",".join(options.setting_sources or ()),
    ]
    try:
        await check_resume(Path(executable), cwd, branch)
        if not worker.connected or not worker.permits(FORK):
            raise LaunchRefused("control_unavailable")
        effective = worker.qualification_settings()
        for key in ("model", "effort", "permission_mode"):
            value = effective.get(key)
            if isinstance(value, str):
                argv.extend(("--" + key.replace("_", "-"), value))
        await claude_control._command(executable, *argv, cwd=cwd, mutating=True)
    except (LaunchRefused, claude_control.ClaudeControlError) as error:
        if isinstance(error, LaunchRefused) or error.dispatch == "not_sent":
            raise AgentRuntimeError(
                "Claude's first writer request was not sent", code="background_writer_not_started"
            ) from None
        raise AgentRuntimeError(
            "Claude did not acknowledge the fork's first writer",
            code="background_writer_unconfirmed",
        ) from None

    try:
        deadline = monotonic() + 4
        while monotonic() < deadline:
            rows = await claude_control.list_sessions(executable, cwd=cwd)
            matches = [row for row in rows if row.session_id == branch]
            if len(matches) > 1:
                break
            if matches and (row := matches[0]).pid is not None:
                if row.kind != "background" or not row.job_id or row.cwd != str(cwd):
                    break
                birth = claude_control.process_start_identity(row.pid)
                observed = await claude_control.list_sessions(executable, cwd=cwd)
                if [other for other in observed if other.session_id == branch] == matches:
                    claude_control.verify_process(row.pid, birth)
                    worker._show_output(
                        f"Claude background fork · {visible_text(str(cwd))}\n{_line(row, birth)}"
                    )
                    return row.job_id
            await asyncio.sleep(0.1)
    except claude_control.ClaudeControlError:
        pass
    raise AgentRuntimeError(
        "Claude could not confirm the fork's background job", code="background_writer_unconfirmed"
    )
