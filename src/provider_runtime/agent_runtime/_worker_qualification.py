"""Match reviewed managed operations against their native execution contract."""

from __future__ import annotations

import hashlib
import json
import os
import re
from argparse import Namespace
from collections.abc import Iterator, Mapping
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from typing import Protocol, TypeGuard

from ._action_forms import WORKFLOW_START_GRANTS
from ._claude_diagnostics import SESSION_DIAGNOSTICS

_REGISTRY = "_worker_qualification.json"
# Change a revision when the adapter's qualified launch or effect contract changes.
_ADAPTER_REVISIONS = {"codex": "codex-3", "claude": "claude-1"}
_ACCOUNT_ENV = {"codex": "CODEX_HOME", "claude": "CLAUDE_CONFIG_DIR"}
_LAUNCH_KEYS = {
    "codex": {"model", "effort", "approval_policy", "sandbox"},
    "claude": {"model", "effort", "permission_mode"},
}
_EFFECTIVE_KEYS = {
    "codex": _LAUNCH_KEYS["codex"]
    | {"model_provider", "goals", "wake_on_agent_messages", "in_app_local_automation"},
    "claude": _LAUNCH_KEYS["claude"] | {"model_provider"},
}
_OPTIONAL_EFFECTIVE_KEYS = {
    "codex": {
        "approvals_reviewer",
        "default_mode_request_user_input",
        "history_mode",
        "permission_profile",
        "service_tier",
    }
}
_NATIVE_MAGIC = {
    b"\x7fELF",
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf",
    b"\xbf\xba\xfe\xca",
}
_SHA256 = re.compile(r"[a-f0-9]{64}\Z")
_OPERATION = re.compile(r"[a-z][a-z0-9_.-]*\Z")
_PRECONTACT_OPERATIONS = {
    "session.start",
    "session.add_dirs",
    "resume",
    "thread.restore",
    "worktree.create",
    "worktree.fork",
    "worktree.model.list",
    "worktree.model.tools",
}
CODEX_ACCOUNT_OPERATIONS = frozenset(
    {
        "thread.pin",
        "thread.unpin",
        "thread.read",
        "thread.delete_archived",
        "worktree.list",
        "worktree.remove",
    }
)
ACCOUNT_OPERATIONS = {"codex": CODEX_ACCOUNT_OPERATIONS, "claude": frozenset({"workspace.trust"})}
# These named controls run only after the selected worker connects. The daemon
# validates its owner; the memory dialog rechecks the current policy and source.
_LIVE_LOCAL_OPERATIONS = {
    "codex": {"codex.daemon.start", "codex.daemon.stop", "codex.daemon.restart"},
    "claude": {
        "claude.daemon.start",
        "claude.daemon.stop_keep_workers",
        "claude.daemon.stop_with_workers",
        "claude.memory.inspect",
        "claude.memory.set",
        "claude.memory.open",
    },
}
Profile = Mapping[str, object]


class QualificationCheck(Protocol):
    def __call__(self, effective: Profile | None = None) -> frozenset[str]: ...


def _native_digest(path: Path) -> str | None:
    if not path.is_file() or not os.access(path, os.X_OK):
        return None
    with path.open("rb") as stream:
        if stream.read(4) not in _NATIVE_MAGIC:
            return None
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _profile(values: object, keys: set[str]) -> TypeGuard[dict[str, str]]:
    return (
        isinstance(values, dict)
        and values.keys() <= keys
        and all(isinstance(value, str) and value for value in values.values())
    )


def _launch_profile(values: object, keys: set[str]) -> TypeGuard[dict[str, str | None]]:
    return (
        isinstance(values, dict)
        and values.keys() <= keys
        and all(value is None or isinstance(value, str) and value for value in values.values())
    )


def _verified_grants(
    executable: Path, provider: str
) -> Iterator[tuple[str, Mapping[str, str | None], dict[str, str]]]:
    if provider not in _ADAPTER_REVISIONS:
        return
    home = Path(os.environ.get("HOME", ""))
    selector = os.environ.get(_ACCOUNT_ENV[provider], "")
    account = Path(selector)
    account_profile = account.name
    if (
        not home.is_absolute()
        or not account_profile
        or selector != str(home / account_profile)
        or account.is_symlink()
        or not account.is_dir()
    ):
        return
    try:
        registry = json.loads(files(__package__).joinpath(_REGISTRY).read_bytes())
        if not isinstance(registry, dict) or registry.get("version") != 2:
            return
        rows = registry.get("candidates")
        if not isinstance(rows, list):
            return
        rows = [
            row
            for row in rows
            if isinstance(row, dict)
            and row.get("provider") == provider
            and row.get("adapter_revision") == _ADAPTER_REVISIONS[provider]
            and row.get("scope") == "ordinary"
            # Reviewed provenance, independent of the live selector and native settings.
            and row.get("evidence_scope") in ("fixture", "ordinary")
            and "sdk_version" in row
            and row.get("account_profile") == account_profile
        ]
        if not rows:
            return
        sdk_version = version("claude-agent-sdk") if provider == "claude" else None
        executable_sha256 = _native_digest(executable.resolve(strict=True))
    except (OSError, ImportError, ValueError, RuntimeError):
        return
    if executable_sha256 is None:
        return

    required = _EFFECTIVE_KEYS[provider]
    supported = required | _OPTIONAL_EFFECTIVE_KEYS.get(provider, set())
    for row in rows:
        operations = row.get("operations")
        if (
            row.get("executable_sha256") != executable_sha256
            or row["sdk_version"] != sdk_version
            or not isinstance(operations, dict)
        ):
            continue
        for operation, grant in operations.items():
            if not _OPERATION.fullmatch(operation) or not isinstance(grant, dict):
                continue
            if operation == "workflow.start" or (
                provider != "claude"
                and (
                    operation in WORKFLOW_START_GRANTS.values()
                    or operation in ("workflow.stop", "workflow.stop.child", "workflow.save")
                )
            ):
                continue
            launch_values = grant.get("launch")
            effective_values = grant.get("effective")
            receipt = grant.get("receipt_sha256")
            if (
                not _launch_profile(launch_values, _LAUNCH_KEYS[provider])
                or not _profile(effective_values, supported)
                or not isinstance(receipt, str)
                or not _SHA256.fullmatch(receipt)
            ):
                continue
            if provider == "codex":
                if (
                    operation == "settings.permissions"
                    or operation.startswith("settings.permissions.")
                ) and not {"permission_profile", "approvals_reviewer"} <= effective_values.keys():
                    continue
                model_change = operation == "settings.update" or operation.startswith(
                    "settings.update."
                )
                if (
                    model_change
                    or operation in ("send", "steer", "queue", "queue.recall")
                    or operation.startswith("input.")
                ) and effective_values.get("history_mode") not in ("legacy", "paginated"):
                    continue
                if model_change and "service_tier" not in effective_values:
                    continue
            if operation in _LIVE_LOCAL_OPERATIONS[provider]:
                if launch_values != {} or effective_values:
                    continue
            elif any(operation in names for names in ACCOUNT_OPERATIONS.values()):
                # These operations run against a saved account. They never start
                # or resume a thread and have no model settings.
                if (
                    operation not in ACCOUNT_OPERATIONS[provider]
                    or launch_values != {}
                    or effective_values != {}
                ):
                    continue
            elif operation in _PRECONTACT_OPERATIONS:
                if launch_values.keys() != _LAUNCH_KEYS[provider] or effective_values:
                    continue
            elif not required <= effective_values.keys():
                continue
            yield operation, launch_values, effective_values


CLAUDE_ENDPOINT_KEY = "ANTHROPIC_BASE_URL"
CLAUDE_ENROLLED_ENDPOINT = "https://api.anthropic.com"
_EXPLICIT_AUTH_ENV = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "CLAUDE_CODE_OAUTH_TOKEN",
)
_PROVIDER_FLAGS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_MANTLE",
    "CLAUDE_CODE_USE_GOOGLE_CLOUD",
)
_ROUTE_HEADERS = {"authorization", "x-api-key", "host", "anthropic-organization-id"}


def enrolled_claude_inference_route(settings: object) -> bool:
    if not isinstance(settings, dict) or settings.get("apiKeyHelper"):
        return False
    env = settings.get("env", {})
    if not isinstance(env, dict):
        return False
    # Native applies a configured endpoint over the inherited one.
    endpoint = env.get(CLAUDE_ENDPOINT_KEY)
    if endpoint is None or endpoint == "":
        endpoint = os.environ.get(CLAUDE_ENDPOINT_KEY, "")
    if endpoint not in ("", CLAUDE_ENROLLED_ENDPOINT, CLAUDE_ENROLLED_ENDPOINT + "/"):
        return False
    # Auth inputs have their own precedence; avoid recording any value.
    for values in (os.environ, env):
        if any(values.get(key) for key in _EXPLICIT_AUTH_ENV):
            return False
        if any(
            str(values.get(key, "")).lower() in ("1", "true", "yes", "on")
            for key in _PROVIDER_FLAGS
        ):
            return False
        headers = values.get("ANTHROPIC_CUSTOM_HEADERS", "")
        if not isinstance(headers, str) or any(
            line.partition(":")[0].strip().lower() in _ROUTE_HEADERS
            for line in headers.splitlines()
        ):
            return False
    return True


def claude_requires_inference_route(operation: str) -> bool:
    # An enrolled inference witness covers the default endpoint and account
    # auth. Native local effects have their own witnesses and keep their grants.
    return (
        operation
        in {
            "send",
            "steer",
            "queue",
            "compact",
            "side_question",
            "goal.set",
            "project.init",
            "claude.recap",
            "claude.fast.set",
            "claude.usage.inspect",
            "claude.loop.run",
            "claude.schedule.start",
            *SESSION_DIAGNOSTICS,
            "workflow.start",
        }
        or operation.startswith(("input.", "workflow.start."))
        or (
            operation.startswith("request.answer.")
            and (operation.endswith(".note") or operation.startswith("request.answer.question."))
        )
    )


def qualification_checker(
    executable: Path, provider: str, options: Namespace
) -> QualificationCheck:
    """Read exact identity once and select grants over public effective settings."""
    launch = vars(options)
    candidates = [
        (operation, effective_values)
        for operation, launch_values, effective_values in _verified_grants(executable, provider)
        if all(
            launch.get(key) == value or launch.get(key) is None and key in effective_values
            for key, value in launch_values.items()
        )
    ]

    def check(effective: Profile | None = None) -> frozenset[str]:
        settings = effective if effective is not None else {}
        return frozenset(
            operation
            for operation, expected in candidates
            if (effective is not None or operation not in _LIVE_LOCAL_OPERATIONS.get(provider, ()))
            and (
                provider != "claude"
                or not claude_requires_inference_route(operation)
                or settings.get("inference_route") == "enrolled"
            )
            and all(settings.get(key) == value for key, value in expected.items())
        )

    return check


def load_qualification(
    executable: Path,
    provider: str,
    options: Namespace,
    *,
    effective: Profile | None = None,
) -> frozenset[str]:
    """Return operation names supported by the exact launch and effective profile."""
    return qualification_checker(executable, provider, options)(effective)
