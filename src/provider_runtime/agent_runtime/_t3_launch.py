"""Bind a Skid-authorized launch to the pinned host-local T3 destination."""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import aiohttp

from ._claude_trust import workspace_trusted
from ._retained_conversations import scope
from ._t3_rpc import T3RPC, T3Unavailable
from .archive import ArchiveError
from .errors import LaunchRefused, SessionMismatch

_VERSION = "0.1.13"
_PROTOCOL = 2
_DRIVERS = {"codex": "codex", "claude": "claudeAgent"}
_CODEX_MODES = {
    ("untrusted", "read-only"): "approval-required",
    ("on-request", "workspace-write"): "auto-accept-edits",
    ("never", "danger-full-access"): "full-access",
}
_CLAUDE_MODES = {
    "default": "approval-required",
    "plan": "approval-required",
    "acceptEdits": "auto-accept-edits",
    "auto": "auto",
    "bypassPermissions": "full-access",
}


def _environment_matches(record: dict[str, Any], expected: str) -> bool:
    return (
        record["environmentId"] == expected
        and record["serverVersion"] == _VERSION
        and record["orchestrationProtocolVersion"] == _PROTOCOL
    )


async def connect(root: Path, http: aiohttp.ClientSession) -> tuple[T3RPC, str]:
    userdata = root / "userdata"
    try:
        runtime = json.loads((userdata / "server-runtime.json").read_bytes())
        expected = (userdata / "environment-id").read_text().strip()
        port = runtime["port"]
        origin = f"http://127.0.0.1:{port}"
        if (
            type(port) is not int
            or not 1024 <= port <= 65535
            or runtime["version"] != 1
            or runtime["host"] != "127.0.0.1"
            or runtime["origin"] != origin
            or runtime["serverVersion"] != _VERSION
            or not expected
        ):
            raise ValueError
        async with http.get(origin + "/.well-known/t3/environment", allow_redirects=False) as reply:
            if reply.status != 200 or not _environment_matches(await reply.json(), expected):
                raise ValueError
        # Only the verified loopback environment receives the local bearer.
        with (root / "skid.bearer").open("rb") as file:
            info = os.fstat(file.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) != 0o600
                or info.st_size > 4096
            ):
                raise ValueError
            token = file.read().decode("ascii").strip()
        if not re.fullmatch(r"[A-Za-z0-9._~-]+", token):
            raise ValueError
    except (aiohttp.ClientError, OSError, TimeoutError, KeyError, TypeError, ValueError):
        raise LaunchRefused("t3_setup_required") from None
    return T3RPC(origin, token, http), expected


def _selection(
    options: argparse.Namespace,
    instance: str,
    provider: dict[str, Any],
    project: dict[str, Any],
    settings: dict[str, Any],
    saved: dict[str, Any] | None,
) -> dict[str, Any]:
    override = settings["projectSettingsOverrides"].get(project["id"], {})
    if override.get("providerInstances", {}).get(instance, {}).get("enabled") is False:
        raise LaunchRefused("t3_destination_unverified")
    if saved is not None:
        default = saved["modelSelection"]
    else:
        default = override.get(
            "defaultModelSelection",
            project["defaultModelSelection"] or settings.get("defaultModelSelection"),
        )
        if default and default["instanceId"] != instance:
            default = None
    model = options.model or (default and default["model"])
    candidates = provider["models"]
    if model:
        matching = [item for item in candidates if item["slug"] == model]
        if not matching:
            matching = [item for item in candidates if model in item.get("aliases", ())]
    else:
        matching = [item for item in candidates if item.get("isDefault")]
    if len(matching) != 1:
        raise LaunchRefused("t3_model_unavailable")
    model = matching[0]["slug"]
    selected: dict[str, Any] = {"instanceId": instance, "model": model}
    choices = default.get("options", []) if default and default["model"] == model else []
    if options.effort:
        key = "reasoningEffort" if options.provider == "codex" else "effort"
        choices = [choice for choice in choices if choice["id"] != key]
        choices.append({"id": key, "value": options.effort})
    if choices:
        selected["options"] = choices
    return selected


def bound_thread(head: dict[str, Any], ident: str, member: dict[str, Any]) -> bool:
    return (
        head["id"] == ident
        and head["projectId"] == member["projectId"]
        and head["providerInstanceId"] == member["modelSelection"]["instanceId"]
        and head["modelSelection"]["instanceId"] == head["providerInstanceId"]
        and head["interactionMode"] == member["interactionMode"]
        and head["worktreePath"] == member.get("worktreePath")
        and head["archivedAt"] is None
        and head["deletedAt"] is None
    )


async def _workspace_project(rpc: T3RPC, workspace: Path) -> dict[str, Any] | None:
    matches = []
    for project in (await rpc.read("/api/projects"))["projects"]:
        if project["deletedAt"] is not None:
            continue
        root = Path(project["workspaceRoot"])
        if root.resolve() == workspace or (root.exists() and root.samefile(workspace)):
            matches.append(project)
    if len(matches) > 1:
        raise LaunchRefused("t3_project_unavailable")
    return matches[0] if matches else None


async def destination(
    options: argparse.Namespace,
    http: aiohttp.ClientSession,
    saved: dict[str, Any] | None,
    *,
    fork_source: tuple[str, str] | None = None,
    fresh_launch: str | None = None,
) -> tuple[T3RPC, dict[str, Any]]:
    if (
        options.add_dir
        or options.fork_from
        or options.home_trust_launch
        or os.getenv("SKID_RESTORE_ARCHIVE")
        or os.getenv("SKID_RETAINED_ACCOUNT")
    ):
        raise LaunchRefused("t3_launch_options_unavailable")
    instance_id = os.environ.get("SKID_MANAGED_PROFILE", "")
    selector = "CODEX_HOME" if options.provider == "codex" else "CLAUDE_CONFIG_DIR"
    try:
        if not instance_id:
            raise ValueError
        home = Path(os.environ[selector])
        account = scope(options.provider.title(), home)
        workspace = Path.cwd().resolve(strict=True)
        if options.provider == "codex":
            mode = _CODEX_MODES[options.approval_policy, options.sandbox]
        else:
            mode = _CLAUDE_MODES[options.permission_mode]
    except (ArchiveError, OSError, KeyError, ValueError):
        raise LaunchRefused("t3_launch_options_unavailable") from None
    interaction = "plan" if options.permission_mode == "plan" else "default"

    if options.provider == "claude" and not workspace_trusted(workspace):
        raise LaunchRefused("workspace_trust_required")
    rpc, environment = await connect(options.results.parent / "t3", http)
    source = None
    if fork_source is not None:
        source_environment, thread = fork_source
        if source_environment != environment:
            raise LaunchRefused("t3_fork_source_unverified")
        if saved is None:
            try:
                snapshot = await rpc.call("orchestration.getThreadProjection", {"threadId": thread})
                source = snapshot["thread"]
                if not isinstance(source, dict) or source.get("id") != thread:
                    raise T3Unavailable
            except (KeyError, TypeError, T3Unavailable):
                raise LaunchRefused("t3_fork_source_unverified") from None
    try:
        config = await rpc.call("server.getConfig", {})
        settings = config["settings"]
        provider = next(p for p in config["providers"] if p["instanceId"] == instance_id)
        instance = settings["providerInstances"][instance_id]
        native = instance["config"]
        native_home = Path(native["homePath"])
        supported_modes = provider.get("supportedRuntimeModes")
        if (
            not _environment_matches(config["environment"], environment)
            or provider["driver"] != _DRIVERS[options.provider]
            or instance["driver"] != provider["driver"]
            or provider["enabled"] is not True
            or provider["installed"] is not True
            or not Path(native["binaryPath"]).is_absolute()
            or not native_home.is_absolute()
            or (options.provider == "codex" and native["setupMode"] != "existing")
            or (options.provider == "claude" and home != native_home)
            or scope(options.provider.title(), native_home) != account
        ):
            raise ValueError
        project = await _workspace_project(rpc, workspace)
        if project is None or project.get("archivedAt") is not None:
            if fresh_launch is None:
                raise LaunchRefused("t3_project_unavailable")
            command_id = "skid:project:" + fresh_launch
            if project is None:
                path = str(workspace)
                if path != path.strip():
                    raise LaunchRefused("t3_project_unavailable")
                project_id = str(uuid5(NAMESPACE_URL, command_id))
                project = {"id": project_id, "defaultModelSelection": None}
                command = {
                    "type": "project.create",
                    "commandId": command_id,
                    "projectId": project_id,
                    "title": workspace.name.strip() or "project",
                    "workspaceRoot": path,
                }
            else:
                command = {
                    "type": "project.update",
                    "commandId": command_id,
                    "projectId": project["id"],
                    "archived": False,
                }
        else:
            command = None

        # T3 copies the complete source selection and modes at fork time. A
        # reopened child keeps its own binding even if the parent later changes.
        inherited = source or (saved if saved and saved.get("sideChatFrom") else None)
        if inherited is not None:
            mode, interaction = inherited["runtimeMode"], inherited["interactionMode"]
        if supported_modes and mode not in supported_modes:
            raise ValueError
        selection = _selection(
            options, instance_id, provider, project, settings, inherited or saved
        )
        if inherited is not None:
            original = inherited["modelSelection"]
            if original["instanceId"] != instance_id or original["model"] != selection["model"]:
                raise LaunchRefused("t3_fork_source_unverified")
            selection = original
        if command is not None:
            try:
                await rpc.mutate_project(command)
            except T3Unavailable:
                # T3 owns workspace uniqueness. A competing create or a lost reply
                # can leave the requested project ready under the winning id.
                pass
            try:
                confirmed = await _workspace_project(rpc, workspace)
                if confirmed is None or confirmed.get("archivedAt") is not None:
                    raise T3Unavailable
            except (T3Unavailable, OSError, KeyError, TypeError, ValueError):
                raise SessionMismatch("T3 project registration unconfirmed") from None
            project = confirmed
            selection = _selection(options, instance_id, provider, project, settings, saved)
    except (T3Unavailable, ArchiveError, OSError, KeyError, StopIteration, TypeError, ValueError):
        raise LaunchRefused("t3_destination_unverified") from None
    worktree = saved.get("worktreePath") if saved else None
    if worktree is not None and (
        not isinstance(worktree, str)
        or not Path(worktree).is_absolute()
        or not Path(worktree).is_dir()
        or (options.provider == "claude" and not workspace_trusted(Path(worktree)))
    ):
        raise LaunchRefused("t3_project_unavailable")
    member = {
        **({"worktreePath": worktree} if worktree else {}),
        "account": account,
        "environment": environment,
        "projectId": project["id"],
        "workspace": str(workspace),
        "modelSelection": selection,
        "runtimeMode": mode,
        "interactionMode": interaction,
    }
    if source is not None:
        try:
            if not bound_thread(source, source["id"], member):
                raise T3Unavailable
        except (KeyError, TypeError, T3Unavailable):
            raise LaunchRefused("t3_fork_source_unverified") from None
    return rpc, member
