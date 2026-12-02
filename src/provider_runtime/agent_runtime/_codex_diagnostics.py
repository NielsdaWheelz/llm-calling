"""Qualified local observations of a managed Codex session and its account daemon."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

from provider_runtime.errors import sanitize_provider_text

from ._review_items import visible_text
from .errors import ProtocolDefect

if TYPE_CHECKING:
    from ._worker_codex import CodexWorker

LABELS = {
    "codex.config.inspect": ("Inspect Codex configuration sources", "current workspace"),
    "codex.warnings.inspect": ("Inspect Codex warnings", "current conversation"),
    "codex.server.inspect": ("Inspect managed Codex server", "private app server"),
    "codex.daemon.inspect": ("Inspect Codex account daemon", "local provider account"),
}
_LAYERS = {
    "packagedDefaults": "packaged defaults",
    "mdm": "managed preferences",
    "system": "system",
    "enterpriseManaged": "enterprise",
    "user": "user",
    "project": "project",
    "sessionFlags": "session flags",
    "legacyManagedConfigTomlFromFile": "legacy managed file",
    "legacyManagedConfigTomlFromMdm": "legacy managed preferences",
}
_SETTINGS = ("model", "model_provider", "model_reasoning_effort", "approval_policy", "sandbox_mode")
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][a-zA-Z0-9.-]+)?")


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProtocolDefect("invalid Codex diagnostic reply")
    return value


def _layer(value: object) -> str:
    kind = _object(_object(value).get("name")).get("type")
    if not isinstance(kind, str) or kind not in _LAYERS:
        raise ProtocolDefect("unknown Codex configuration layer")
    return _LAYERS[kind]


def warning_text(method: str, params: dict[str, Any]) -> str:
    if method in ("configWarning", "deprecationNotice"):
        summary, details = params["summary"], params.get("details")
        message = summary
        if method == "deprecationNotice" and details:
            message += "\n" + details
        if method == "configWarning":
            # Native parser errors can quote configuration values. The typed
            # source range conveys the actionable location without the value.
            span = params.get("range")
            start = span.get("start") if isinstance(span, dict) else None
            if isinstance(start, dict):
                line, column = start.get("line"), start.get("column")
                if (
                    type(line) is int
                    and type(column) is int
                    and 0 < line < 2**32
                    and 0 < column < 2**32
                ):
                    path = params.get("path")
                    source = (
                        "Custom rules"
                        if isinstance(path, str) and path.endswith(".rules")
                        else "Configuration"
                    )
                    message += f"\n{source} · line {line}, column {column}"
            if details:
                message += "\nRaw diagnostic detail is available in Codex."
    else:
        message = params["message"]
    safe = sanitize_provider_text(message, limit=len(message))
    return visible_text(safe[:4096]) + ("\n[warning truncated]" if len(safe) > 4096 else "")


def _daemon(executable: Path, home: Path) -> str:
    socket = home / "app-server-control/app-server-control.sock"
    try:
        socket.stat()
    except FileNotFoundError:
        return "Account daemon socket absent."
    except OSError:
        raise ProtocolDefect("Codex account daemon socket could not be inspected") from None
    try:
        result = subprocess.run(
            [executable, "app-server", "daemon", "version"],
            cwd=home,
            env={"HOME": str(home.parent), "CODEX_HOME": str(home), "PATH": "/usr/bin:/bin"},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=2,
        )
        reply = _object(json.loads(result.stdout))
    except (OSError, subprocess.SubprocessError, ValueError):
        raise ProtocolDefect("Codex account daemon status unavailable") from None
    version = reply.get("appServerVersion")
    if (
        reply.get("status") != "running"
        or reply.get("socketPath") != str(socket)
        or not isinstance(version, str)
        or not _VERSION.fullmatch(version)
    ):
        raise ProtocolDefect("Codex account daemon identity could not be verified")
    management = "provider managed" if reply.get("backend") else "management unverified"
    return f"Account daemon running · Codex {version} · {management}."


async def inspect(worker: CodexWorker, operation: str) -> str:
    ids: list[int] = []
    lines = [LABELS[operation][0]]
    match operation:
        case "codex.config.inspect":
            data = _object(
                await worker.client.request(
                    "config/read",
                    {"includeLayers": True, "cwd": worker.effective["cwd"]},
                    on_result_id=ids.append,
                )
            )
            layers = data.get("layers")
            if not isinstance(layers, list):
                raise ProtocolDefect("Codex configuration layers unavailable")
            lines.append("Configuration layers (highest precedence first):")
            for value in layers:
                row = _object(value)
                state = "disabled" if row.get("disabledReason") else "enabled"
                lines.append(f"{_layer(row)} · {state}")
            origins = _object(data.get("origins"))
            lines.extend(f"{key} · {_layer(origins[key])}" for key in _SETTINGS if key in origins)
            required = _object(await worker.client.request("configRequirements/read", {}))
            if "requirements" not in required:
                raise ProtocolDefect("Codex configuration requirements unavailable")
            if required["requirements"] is None:
                lines.append("No configuration requirements reported.")
            else:
                _object(required["requirements"])
                lines.append("Configuration requirements reported. Source provenance unavailable.")
        case "codex.server.inspect":
            data = _object(
                await worker.client.request("server/diagnostics", {}, on_result_id=ids.append)
            )
            process = _object(data.get("process"))
            if type(process.get("id")) is not int or process["id"] <= 0:
                raise ProtocolDefect("Codex managed app-server process unavailable")
            lines.append(f"Private app-server PID: {process['id']}")
            for key, label in (
                ("residentMemoryBytes", "Resident memory"),
                ("physicalFootprintBytes", "Physical footprint"),
            ):
                value = process.get(key)
                if type(value) is int and value >= 0:
                    lines.append(f"{label}: {value} bytes")
        case "codex.warnings.inspect" | "codex.daemon.inspect":
            reply = _object(
                await worker.client.request(
                    "thread/read", {"threadId": worker.thread.id}, on_result_id=ids.append
                )
            )
            if _object(reply.get("thread")).get("id") != worker.thread.id:
                raise ProtocolDefect("Codex diagnostic thread changed")
            if operation == "codex.daemon.inspect":
                if worker.daemon_cli is None:
                    raise ProtocolDefect("Codex account daemon identity unavailable")
                worker.require_permits(operation)
                lines.append(await asyncio.to_thread(_daemon, *worker.daemon_cli))
            else:
                observed = [*worker.view.codex_warnings(worker.thread_id), *worker.warnings]
                # Ordinary warnings can contain arbitrary hook output. The
                # conversation already shows that output in its original scope.
                warnings = list(
                    dict.fromkeys(
                        text
                        if method in ("configWarning", "deprecationNotice")
                        else "Codex reported warnings in the conversation output."
                        for method, text in reversed(observed)
                    )
                )
                if len(warnings) > 20:
                    lines.append("Showing the 20 most recent distinct warnings.")
                lines.extend(
                    list(reversed(warnings[:20]))
                    or ("No warnings in the available conversation history.",)
                )
    worker._show_output("\n".join(lines))
    return f"codex-rpc/{ids[0]}"
