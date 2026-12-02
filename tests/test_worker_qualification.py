import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from provider_runtime.agent_runtime import _worker_qualification as qualification


@pytest.mark.parametrize(
    "account",
    [".qualified", ".alternate", "nested/.qualified", "symlink", "missing", None],
)
def test_ordinary_grants_require_the_exact_account(tmp_path, monkeypatch, account):
    executable_sha256 = "a" * 64
    launch = {"model": None, "effort": None, "approval_policy": "never", "sandbox": "read-only"}
    row = {
        "provider": "codex",
        "adapter_revision": qualification._ADAPTER_REVISIONS["codex"],
        "executable_sha256": executable_sha256,
        "sdk_version": None,
        "scope": "ordinary",
        "evidence_scope": "fixture",
        "operations": {
            "worktree.create": {"launch": launch, "effective": {}, "receipt_sha256": "b" * 64},
            "thread.read": {"launch": {}, "effective": {}, "receipt_sha256": "c" * 64},
            "session.start": {"launch": launch, "effective": {}, "receipt_sha256": "d" * 64},
        },
    }
    registry = {"version": 2, "candidates": [row, {**row, "account_profile": ".qualified"}]}
    (tmp_path / qualification._REGISTRY).write_text(json.dumps(registry))
    monkeypatch.setattr(qualification, "files", lambda _: tmp_path)
    monkeypatch.setattr(qualification, "_native_digest", lambda _: executable_sha256)
    monkeypatch.setenv("HOME", str(tmp_path))
    if account is None:
        monkeypatch.delenv("CODEX_HOME", raising=False)
    else:
        selected = tmp_path / (".qualified" if account in {"symlink", "missing"} else account)
        if account == "symlink":
            sibling = tmp_path / ".alternate"
            sibling.mkdir()
            selected.symlink_to(sibling, target_is_directory=True)
        elif account != "missing":
            selected.mkdir(parents=True)
        monkeypatch.setenv("CODEX_HOME", str(selected))

    def granted(**settings):
        return qualification.load_qualification(
            Path(sys.executable), "codex", Namespace(**settings)
        )

    assert granted(**launch) == (
        {"worktree.create", "thread.read"} if account == ".qualified" else set()
    )
    assert granted(**{**launch, "sandbox": "workspace-write"}) == (
        {"thread.read"} if account == ".qualified" else set()
    )
