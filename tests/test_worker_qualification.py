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
    effective = {
        "model": "gpt-6.2-sol",
        "effort": "low",
        "approval_policy": "never",
        "sandbox": '{"networkAccess":false,"type":"readOnly"}',
        "model_provider": "openai",
        "goals": "true",
        "wake_on_agent_messages": "false",
        "in_app_local_automation": "true",
    }
    row = {
        "provider": "codex",
        "adapter_revision": qualification._ADAPTER_REVISIONS["codex"],
        "executable_sha256": executable_sha256,
        "sdk_version": None,
        "scope": "ordinary",
        "evidence_scope": "fixture",
        "operations": {
            "session.start": {"launch": launch, "effective": {}, "receipt_sha256": "b" * 64},
            "goal.set": {"launch": launch, "effective": effective, "receipt_sha256": "c" * 64},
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

    check = qualification.qualification_checker(Path(sys.executable), "codex", Namespace(**launch))
    assert check() == ({"session.start"} if account == ".qualified" else set())
    assert check(effective) == ({"session.start", "goal.set"} if account == ".qualified" else set())


def test_claude_model_grants_require_route_readback(monkeypatch):
    effective = {
        "model": "claude-fable-5-2",
        "effort": "xhigh",
        "permission_mode": "bypassPermissions",
        "model_provider": "firstParty",
    }
    local = {
        "rename_conversation",
        "model.set",
        "model.set.sonnet.claude-sonnet-5-5.medium",
        "effort.set",
    }
    monkeypatch.setattr(
        qualification,
        "_verified_grants",
        lambda executable, provider: iter(
            [
                ("session.start", {}, {}),
                ("send", {}, effective),
                ("queue", {}, effective),
                ("workflow.start.saved", {}, effective),
                ("side_question", {}, effective),
                ("project.init", {}, effective),
                *((operation, {}, effective) for operation in local),
            ]
        ),
    )
    check = qualification.qualification_checker(Path(sys.executable), "claude", Namespace())
    assert check() == {"session.start"}
    assert check(effective) == {"session.start", *local}
    assert check({**effective, "inference_route": "enrolled"}) == {
        "session.start",
        *local,
        "send",
        "queue",
        "workflow.start.saved",
        "side_question",
        "project.init",
    }


@pytest.mark.parametrize(
    ("environment", "settings", "expected"),
    [
        ({}, {}, True),
        ({}, None, False),
        ({}, {"env": None}, False),
        ({}, {"env": {"ANTHROPIC_BASE_URL": "https://api.anthropic.com/"}}, True),
        ({"ANTHROPIC_BASE_URL": "http://localhost:19999"}, {}, False),
        (
            {"ANTHROPIC_BASE_URL": "http://localhost:19999"},
            {"env": {"ANTHROPIC_BASE_URL": "https://api.anthropic.com"}},
            True,
        ),
        ({}, {"env": {"ANTHROPIC_BASE_URL": "https://api.anthropic.com/another-route"}}, False),
        ({}, {"env": {"ANTHROPIC_API_KEY": "fixture-value"}}, False),
        ({"ANTHROPIC_AUTH_TOKEN": "fixture-value"}, {}, False),
        ({}, {"apiKeyHelper": "/usr/bin/false"}, False),
        ({}, {"env": {"ANTHROPIC_CUSTOM_HEADERS": "Authorization: fixture-value"}}, False),
        ({}, {"env": {"ANTHROPIC_CUSTOM_HEADERS": "X-Trace-Id: fixture-value"}}, True),
        ({}, {"env": {"CLAUDE_CODE_USE_VERTEX": "1"}}, False),
    ],
)
def test_claude_inference_route_uses_native_settings_and_inherited_env(
    monkeypatch, environment, settings, expected
):
    monkeypatch.setattr(qualification.os, "environ", environment)
    assert qualification.enrolled_claude_inference_route(settings) is expected
