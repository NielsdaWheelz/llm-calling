"""Bounded readback for native Claude diagnostics."""

from __future__ import annotations

import asyncio
import json
import os
import re
import stat
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from ._claude_import import account_paths
from .errors import ProtocolDefect, SdkUnavailable, UnsupportedCapability

if TYPE_CHECKING:
    from ._worker_claude import ClaudeWorker

DOCTOR = "claude.diagnostics.doctor"
HEAPDUMP = "claude.diagnostics.heapdump"
SKILL_DOCTOR = "claude.diagnostics.skill_doctor"
SESSION_DOCTOR = "claude.diagnostics.session_doctor"
SESSION_DEBUG = "claude.diagnostics.session_debug"
SESSION_DIAGNOSTICS = {SESSION_DOCTOR: "doctor", SESSION_DEBUG: "debug"}
SESSION_DIAGNOSTIC_STARTED = "claude_diagnostic_started"
_SKILL_SANDBOX = Path("/usr/bin/sandbox-exec")
_MAX_SKILL_RECEIPT = 256 * 1024
LABELS = {
    DOCTOR: "Inspect Claude installation diagnostics",
    HEAPDUMP: "Capture Claude heap diagnostics",
    SKILL_DOCTOR: "Inspect Claude skill usage",
}


def doctor(worker: ClaudeWorker) -> dict[str, object]:
    options = worker.client.options
    try:
        result = subprocess.run(
            [str(options.cli_path), "doctor"],
            cwd=worker.cwd,
            env={
                **os.environ,
                **options.env,
                "NO_COLOR": "1",
                "DISABLE_TELEMETRY": "1",
                "DISABLE_AUTOUPDATER": "1",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            },
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
            check=True,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise SdkUnavailable("Claude installation diagnostics unavailable") from None
    text = result.stdout
    running = re.search(
        r"^Running: (native|global|local|unknown|development) \((2\.1\.334)\)$", text, re.M
    )
    search = re.search(r"^Search: (OK|Not working) \(", text, re.M)
    warnings = re.search(r"^[^\w\n]*([0-9]{1,6}) warnings? found$", text, re.M)
    if (
        not text.startswith("Claude Code doctor\n")
        or not running
        or not search
        or "\n- Not tested: CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC is set\n" not in text
        or not (warnings or "\nNo installation issues found.\n" in text)
    ):
        raise ProtocolDefect("Claude did not report the expected local installation diagnostics")
    return {
        "version": running[2],
        "installation": running[1],
        "searchWorking": search[1] == "OK",
        "installationWarnings": int(warnings[1]) if warnings else 0,
        "apiConnectivity": "not tested",
    }


def skill_doctor_available(worker: ClaudeWorker) -> bool:
    return (
        sys.platform == "darwin"
        and _SKILL_SANDBOX.is_file()
        and worker.client.options.cli_path is not None
        and worker.commands.get("skill-doctor", {}).get("builtin") is True
    )


async def skill_doctor(worker: ClaudeWorker) -> tuple[str, str]:
    if not skill_doctor_available(worker):
        raise UnsupportedCapability("Claude did not advertise the local skill report")
    options = worker.client.options
    try:
        executable = Path(str(options.cli_path)).resolve(strict=True)
        account, _ = account_paths(worker)
        projects = (account / "projects").resolve()
        # The pinned report ordinarily reads prior JSONL for seven-day attribution.
        # A missing built-in can fall through to model input. Enforce both boundaries
        # before executing, while letting Claude load native skill metadata and counters.
        policy = (
            "(version 1) (allow default) (deny network*)"
            ' (deny file-write*) (allow file-write* (literal "/dev/null"))'
            f" (deny file-read* (subpath {json.dumps(str(projects), ensure_ascii=False)}))"
            ' (deny file-read-data (regex #"\\.jsonl$"))'
            " (deny process-exec)"
            f" (allow process-exec (literal {json.dumps(str(executable), ensure_ascii=False)}))"
        )
        async with asyncio.timeout(15):
            proc = await asyncio.create_subprocess_exec(
                str(_SKILL_SANDBOX),
                "-p",
                policy,
                str(executable),
                "-p",
                "--no-session-persistence",
                "--strict-mcp-config",
                "--tools",
                "",
                "--settings",
                '{"disableAllHooks":true,"disableSkillShellExecution":true}',
                "--output-format",
                "json",
                "--model",
                worker.model,
                "--permission-mode",
                worker.claude_controls.mode or "default",
                "/skill-doctor",
                cwd=worker.cwd,
                env={
                    **os.environ,
                    **options.env,
                    # Avoid first-party startup probes. The sandbox also denies
                    # all network access if the command falls through.
                    "ANTHROPIC_BASE_URL": "http://127.0.0.1:0",
                    "MAX_RETRIES": "0",
                    "NO_COLOR": "1",
                    "DISABLE_AUTOUPDATER": "1",
                },
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                assert proc.stdout is not None
                try:
                    await proc.stdout.readexactly(_MAX_SKILL_RECEIPT + 1)
                except asyncio.IncompleteReadError as done:
                    raw = done.partial
                else:
                    raise ProtocolDefect("Claude skill report exceeded its output bound")
                if await proc.wait():
                    raise SdkUnavailable("Claude could not read local skill usage")
            finally:
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()
    except (OSError, TimeoutError):
        raise SdkUnavailable("Claude could not read local skill usage") from None

    try:
        reply = json.loads(raw)
        identifier = reply["uuid"]
        report = reply["result"]
        if (
            reply.get("type") != "result"
            or reply.get("subtype") != "success"
            or reply.get("is_error") is not False
            or reply.get("local_command") != "skill_doctor"
            or reply.get("modelUsage")
            or any(
                reply.get(key) != 0 for key in ("num_turns", "duration_api_ms", "total_cost_usd")
            )
            or not isinstance(identifier, str)
            or str(UUID(identifier)) != identifier
            or not isinstance(report, str)
            or not report.startswith("Skills loaded this session\n")
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ProtocolDefect("Claude did not confirm a zero-turn local skill report") from None
    return identifier, report


def heap_artifacts(thread: str) -> tuple[Path, Path]:
    home = Path.home()
    directory = home / "Desktop"
    if sys.platform != "darwin" and not directory.is_dir():
        directory = home
    return directory / f"{thread}.heapsnapshot", directory / f"{thread}-diagnostics.json"


def heap_signatures(artifacts: tuple[Path, Path]) -> list[tuple[int, int, int] | None]:
    signatures = []
    for artifact in artifacts:
        try:
            info = artifact.lstat()
        except FileNotFoundError:
            signatures.append(None)
            continue
        except OSError:
            raise SdkUnavailable("Claude heap artifacts could not be inspected") from None
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise SdkUnavailable("Claude heap artifact path is unavailable")
        signatures.append((info.st_ino, info.st_mtime_ns, info.st_ctime_ns))
    return signatures


def heap_readback(
    thread: str, artifacts: tuple[Path, Path], before: list[tuple[int, int, int] | None]
) -> dict[str, object]:
    # Read only the small, separate native diagnostic object. The heap itself
    # contains session and authentication memory and stays on the session host.
    if any(
        new is None or new == old
        for old, new in zip(before, heap_signatures(artifacts), strict=True)
    ):
        raise ProtocolDefect("Claude did not produce both fresh heap artifacts")
    heap, diagnostic = artifacts
    try:
        if heap.stat().st_size == 0:
            raise OSError("empty heap artifact")
        with diagnostic.open("rb") as stream:
            content = stream.read(1 << 20)
        if len(content) >= 1 << 20:
            raise ValueError("oversized diagnostic artifact")
        payload = json.loads(content)
    except (OSError, ValueError):
        raise ProtocolDefect(
            "Claude heap diagnostics were not verified on the session host"
        ) from None
    if (
        not isinstance(payload, dict)
        or payload.get("sessionId") != thread
        or payload.get("trigger") != "manual"
        or not isinstance(memory := payload.get("memoryUsage"), dict)
    ):
        raise ProtocolDefect("Claude did not identify the current session's heap diagnostics")
    keys = ("rss", "heapUsed", "heapTotal", "external", "arrayBuffers")
    if any(type(memory.get(key)) is not int or memory[key] < 0 for key in keys):
        raise ProtocolDefect("Claude did not report the expected heap counters")
    return {"artifacts": "session host only", "bytes": {key: memory[key] for key in keys}}
