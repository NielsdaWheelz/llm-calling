from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from provider_runtime.agent_runtime.antigravity_acp import AcpPermission


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path, Path]:
    cwd = tmp_path / "workspace"
    cwd.mkdir()
    home = tmp_path / "profile"
    settings = home / ".gemini/antigravity-cli/settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(
        json.dumps(
            {
                "useG1Credits": False,
                "enableTerminalSandbox": True,
                "toolPermission": "request-review",
                "agentMode": "",
            }
        )
    )
    binary = tmp_path / "agy"
    source = Path(__file__).parent / "fixtures/agent_runtime/acp/agy.py"
    binary.write_text(f"#!{sys.executable}\n" + source.read_text())
    binary.chmod(0o700)
    return binary, home, cwd


def session(pair: tuple[Path, Path, Path], *, resume: bool = False, digest: str | None = None):
    from provider_runtime.agent_runtime.antigravity_acp import (
        AcpLaunch,
        AcpSelection,
        open_or_resume,
    )

    binary, home, cwd = pair
    return open_or_resume(
        AcpLaunch(binary, digest or hashlib.sha256(binary.read_bytes()).hexdigest(), home),
        session_id="native-session" if resume else None,
        cwd=cwd,
        selection=AcpSelection("gemini-4-neon", "high"),
        mcp_servers=({"name": "app", "command": "/usr/bin/true", "args": [], "env": []},),
        instructions="app instructions",
        client_name="acp-spec-test",
        client_version="1",
    )


async def test_stock_probe_only_initializes(pair: tuple[Path, Path, Path]) -> None:
    from provider_runtime.agent_runtime.antigravity_acp import probe

    binary, _, cwd = pair
    result = await probe(binary, sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    assert result["protocolVersion"] == 1
    assert not (cwd / "calls").exists()


@pytest.mark.parametrize("resume", [False, True])
async def test_acp_process_qualifies_exact_options_and_delivers_prior_updates_before_terminal(
    pair: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "discarded-test-value")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "discarded-test-value")
    updates: list[tuple[str, object]] = []
    written = asyncio.Event()
    first_update = asyncio.Event()

    async def update(source: str, event: dict[str, object]) -> None:
        assert written.is_set()
        await asyncio.sleep(0)
        updates.append((source, event["content"]))
        first_update.set()

    async def approve(request: AcpPermission) -> str:
        assert written.is_set()
        assert request.request_id == "permission" and request.session_id == "native-session"
        assert [(option.id, option.label, option.kind) for option in request.options] == [
            ("once", "allow it", "allow_once")
        ]
        await first_update.wait()
        return "once"

    async with asyncio.timeout(5), session(pair, resume=resume) as peer:
        assert peer.session_id == "native-session"
        stop_reason = await peer.prompt(
            [{"type": "text", "text": "question"}],
            on_update=update,
            on_permission=approve,
            on_prompt_written=written.set,
        )
    assert stop_reason == "end_turn"
    assert updates == [
        (source, {"type": "text", "text": value})
        for source, value in (
            ("native-session", "one"),
            ("child-session", "two"),
            ("native-session", "three"),
        )
    ]


@pytest.mark.parametrize("scenario", ["cancel", "orphan", "disconnect"])
async def test_cancellation_and_disconnect_fence_the_process(
    pair: tuple[Path, Path, Path], scenario: str
) -> None:
    from provider_runtime.agent_runtime.antigravity_acp import AcpDisconnected

    _, _, cwd = pair
    (cwd / "scenario").write_text(scenario)
    waiting = asyncio.Event()

    async def update(source: str, event: dict[str, object]) -> None:
        pass

    async def approve(request: AcpPermission) -> str:
        waiting.set()
        await asyncio.Event().wait()
        raise AssertionError("approval was never selected")

    async with asyncio.timeout(5), session(pair) as peer:
        turn = asyncio.create_task(
            peer.prompt(
                [{"type": "text", "text": "question"}], on_update=update, on_permission=approve
            )
        )
        if scenario == "disconnect":
            with pytest.raises(AcpDisconnected):
                await turn
        else:
            await waiting.wait()
            await peer.cancel()
            if scenario == "cancel":
                assert await turn == "cancelled"
            else:
                turn.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await turn
    if scenario == "orphan":
        await asyncio.sleep(0.8)
        assert not (cwd / "orphan").exists()


@pytest.mark.parametrize(
    "scenario", ["binary digest", "profile policy", "unsafe mode", "misreports-effort"]
)
async def test_configuration_failure_never_sends_a_prompt(
    pair: tuple[Path, Path, Path], scenario: str
) -> None:
    from provider_runtime.agent_runtime.antigravity_acp import AcpError

    _, home, cwd = pair
    (cwd / "scenario").write_text(scenario)
    if scenario == "profile policy":
        settings = home / ".gemini/antigravity-cli/settings.json"
        settings.write_text(json.dumps({"useG1Credits": True}))
    if scenario == "unsafe mode":
        settings = home / ".gemini/antigravity-cli/settings.json"
        policy = json.loads(settings.read_text())
        policy.pop("agentMode")
        settings.write_text(json.dumps(policy))
    digest = "0" * 64 if scenario == "binary digest" else None
    with pytest.raises(AcpError):
        async with asyncio.timeout(5), session(pair, digest=digest):
            raise AssertionError("unqualified ACP session opened")
    calls = cwd / "calls"
    assert not calls.exists() or "session/prompt" not in calls.read_text()


async def test_in_turn_model_drift_does_not_publish(pair: tuple[Path, Path, Path]) -> None:
    from provider_runtime.agent_runtime.antigravity_acp import AcpError

    _, _, cwd = pair
    (cwd / "scenario").write_text("model-drift")

    async def unexpected(*args: object) -> None:
        raise AssertionError("drifted turn must not show updates or request permissions")

    async with asyncio.timeout(5), session(pair) as peer:
        with pytest.raises(AcpError, match="did not preserve"):
            await peer.prompt(
                [{"type": "text", "text": "question"}],
                on_update=unexpected,
                on_permission=unexpected,
            )


async def test_unannounced_child_cannot_request_authority(pair: tuple[Path, Path, Path]) -> None:
    _, _, cwd = pair
    (cwd / "scenario").write_text("unannounced-child")

    async def show_update(source: str, update: dict[str, object]) -> None:
        pass

    async def reject_unexpected(request: AcpPermission) -> None:
        raise AssertionError("the app must not be asked to authorize an unknown child")

    async with asyncio.timeout(5), session(pair) as peer:
        reason = await peer.prompt(
            [{"type": "text", "text": "question"}],
            on_update=show_update,
            on_permission=reject_unexpected,
        )
    assert reason == "end_turn"


async def test_expired_personal_login_cannot_start_login_or_prompt(
    pair: tuple[Path, Path, Path],
) -> None:
    from provider_runtime.agent_runtime.antigravity_acp import AcpRpcError

    _, _, cwd = pair
    (cwd / "scenario").write_text("auth-required")
    with pytest.raises(AcpRpcError) as raised:
        async with asyncio.timeout(5), session(pair):
            raise AssertionError("session without cached personal auth opened")
    assert raised.value.code == -32000
    assert (cwd / "calls").read_text().splitlines() == ["session/new"]
