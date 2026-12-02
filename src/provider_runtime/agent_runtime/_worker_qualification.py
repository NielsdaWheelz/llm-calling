"""Read the enrolled account commands and explicit checkout right for a native binary."""

from __future__ import annotations

import hashlib
import json
import os
import re
from argparse import Namespace
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

_REGISTRY = "_worker_qualification.json"
_ADAPTER_REVISIONS = {"codex": "codex-3", "claude": "claude-1"}
_ACCOUNT_ENV = {"codex": "CODEX_HOME", "claude": "CLAUDE_CONFIG_DIR"}
_LAUNCH_KEYS = {
    "codex": {"model", "effort", "approval_policy", "sandbox"},
    "claude": {"model", "effort", "permission_mode"},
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


def _native_digest(path: Path) -> str | None:
    if not path.is_file() or not os.access(path, os.X_OK):
        return None
    with path.open("rb") as stream:
        if stream.read(4) not in _NATIVE_MAGIC:
            return None
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_qualification(executable: Path, provider: str, options: Namespace) -> frozenset[str]:
    if provider not in ACCOUNT_OPERATIONS:
        return frozenset()
    home = Path(os.environ.get("HOME", ""))
    selector = os.environ.get(_ACCOUNT_ENV[provider], "")
    account = Path(selector)
    if (
        not home.is_absolute()
        or not account.name
        or selector != str(home / account.name)
        or account.is_symlink()
        or not account.is_dir()
    ):
        return frozenset()
    try:
        registry = json.loads(files(__package__).joinpath(_REGISTRY).read_bytes())
        if not isinstance(registry, dict) or registry.get("version") != 2:
            return frozenset()
        candidates = registry.get("candidates")
        if not isinstance(candidates, list):
            return frozenset()
        rows = [
            row
            for row in candidates
            if isinstance(row, dict)
            and row.get("provider") == provider
            and row.get("adapter_revision") == _ADAPTER_REVISIONS[provider]
            and row.get("scope") == "ordinary"
            and row.get("evidence_scope") in ("fixture", "ordinary")
            and row.get("account_profile") == account.name
            and "sdk_version" in row
        ]
        if not rows:
            return frozenset()
        sdk = version("claude-agent-sdk") if provider == "claude" else None
        digest = _native_digest(executable.resolve(strict=True))
    except (OSError, ImportError, ValueError, RuntimeError):
        return frozenset()
    if digest is None:
        return frozenset()

    checkout = {key: getattr(options, key, None) for key in _LAUNCH_KEYS[provider]}
    grants = set()
    for row in rows:
        operations = row.get("operations")
        if (
            row.get("executable_sha256") != digest
            or row["sdk_version"] != sdk
            or not isinstance(operations, dict)
        ):
            continue
        for operation, grant in operations.items():
            if not isinstance(grant, dict) or grant.get("effective") != {}:
                continue
            receipt = grant.get("receipt_sha256")
            if not isinstance(receipt, str) or not _SHA256.fullmatch(receipt):
                continue
            launch = grant.get("launch")
            if operation in ACCOUNT_OPERATIONS[provider] and launch == {}:
                grants.add(operation)
            elif (
                operation == "worktree.create"
                and launch == checkout
                and all(
                    value is None or isinstance(value, str) and value for value in checkout.values()
                )
            ):
                grants.add(operation)
    return frozenset(grants)
