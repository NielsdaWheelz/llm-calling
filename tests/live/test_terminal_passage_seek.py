"""Temporary macbook journey through the private managed socket and real providers.

Run with SKID_PASSAGE_LIVE=1 and the release profile environment already loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("SKID_PASSAGE_LIVE") != "1", reason="requires macbook profiles"
)


@pytest.mark.parametrize("provider", ("codex", "claude"))
def test_jumps_to_second_identical_passage(provider: str) -> None:
    token = "seek-" + uuid.uuid4().hex[:10]
    profile = (
        "codex-work2"
        if provider == "codex"
        else os.getenv("SKID_TEST_CLAUDE_PROFILE", "claude-work2")
    )
    assert profile in ("codex-work2", "claude-work", "claude-work2")
    with tempfile.TemporaryDirectory(prefix="skid-seek-", dir="/tmp") as scratch:
        path = Path(scratch) / "worker.sock"
        command = [
            "env",
            f"{'CODEX_HOME' if provider == 'codex' else 'CLAUDE_CONFIG_DIR'}={Path.home() / f'.{profile}'}",
            sys.executable,
            "-m",
            "provider_runtime.agent_runtime.worker",
            provider,
            "--socket",
            str(path),
            "--results",
            scratch,
            "--executable",
            shutil.which(profile) or provider,
        ]
        subprocess.run(
            [
                "tmux",
                "-L",
                token,
                "-f",
                "/dev/null",
                "new-session",
                "-d",
                "-c",
                os.getcwd(),
                ";",
                "set-option",
                "remain-on-exit",
                "on",
                ";",
                "send-keys",
                "-l",
                shlex.join(command),
                ";",
                "send-keys",
                "Enter",
            ],
            check=True,
        )

        def call(**body: object) -> dict:
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(3)
                client.connect(str(path))
                if body.get("op") == "review_page":
                    body.setdefault("account", "macbook-live-test")
                client.sendall(json.dumps(body, ensure_ascii=False).encode() + b"\n")
                return json.loads(client.makefile("rb").readline())

        try:
            deadline = time.monotonic() + 30
            while not path.exists() and time.monotonic() < deadline:
                pane_dead = subprocess.run(
                    ["tmux", "-L", token, "display-message", "-p", "#{pane_dead}"],
                    capture_output=True,
                    text=True,
                ).stdout.strip()
                if pane_dead == "1":
                    break
                time.sleep(0.1)
            assert path.exists(), subprocess.run(
                ["tmux", "-L", token, "capture-pane", "-p"], capture_output=True, text=True
            ).stdout
            first = call(op="review_page", latest=True)
            assert first.get("state") == "page", first
            thread = first["thread"]
            phrase = "skid repeated café-family sentinel"
            for turn in range(2):
                job = str(uuid.uuid4())
                assert call(
                    op="submit",
                    job_id=job,
                    brief=(
                        "Startup handoff for this isolated fixture: parent completed and inherited "
                        "the frozen shared view through 43992. It does not establish recent capture. "
                        "No historical details are relevant to this synthetic test. "
                        f"Reply with exactly this line, no decoration: {phrase}. "
                        f"this is test {turn}; omit the test number"
                    ),
                ) == {"state": "accepted"}
                body = Path(scratch) / f"{job}.result"
                until = time.monotonic() + 90
                answered = set()
                while not body.is_file() and time.monotonic() < until:
                    controls = call(op="review-controls")
                    pending = controls.get("pending_interaction")
                    if pending and pending["id"] not in answered:
                        assert provider == "claude" and pending["kind"] == "approval", (
                            pending["kind"],
                            pending["message"].splitlines()[0],
                        )
                        assert (
                            pending["message"].splitlines()[0]
                            == "claude requested mcp__jarvis-memory__memory_view"
                        )
                        assert call(
                            op="interaction-answer",
                            interaction_id=pending["id"],
                            thread=thread,
                            epoch=controls["epoch"],
                            answer="allow",
                        ) == {"state": "answered"}
                        answered.add(pending["id"])
                    time.sleep(0.3)
                assert body.is_file(), subprocess.run(
                    ["tmux", "-L", token, "capture-pane", "-p"],
                    capture_output=True,
                    text=True,
                ).stdout
                outcome = json.loads(body.read_bytes().split(b"\n", 1)[0])
                assert outcome.get("state") == "answered", outcome
            page = call(op="review_page", latest=True, thread=thread)
            hits = [
                b
                for b in page["blocks"]
                if b["sealed"]
                and b["source"]["itemKind"] in ("assistant", "agentMessage")
                and phrase in b["visibleText"]
            ]
            assert len(hits) == 2, hits
            first, second = hits
            assert first["source"]["item"] != second["source"]["item"]
            raw = second["visibleText"].encode()
            start = raw.index(phrase.encode())
            end = start + len(phrase.encode())
            part = {"source": second["source"], "startByte": start, "endByte": end, "text": phrase}
            sealed = call(op="review_page", thread=thread, seek={"seal": True, "parts": [part]})
            assert sealed.get("seek_state") == "found", sealed
            anchor = sealed["citation"]["parts"][0]
            assert anchor["prefixDigest"] == hashlib.sha256(raw[:end]).hexdigest()
            seek = {"parts": [anchor]}
            jumped = call(op="review_page", thread=thread, seek=seek)
            until = time.monotonic() + 30
            while jumped.get("seek_state") == "finding" and time.monotonic() < until:
                seek["continuation"] = jumped["continuation"]
                jumped = call(op="review_page", thread=thread, seek=seek)
            assert jumped.get("seek_state") == "found", jumped
            assert any(b["source"] == second["source"] for b in jumped["blocks"])
            seek = {"parts": [{**anchor, "prefixDigest": "0" * 64}]}
            invalid = call(op="review_page", thread=thread, seek=seek)
            until = time.monotonic() + 30
            while invalid.get("seek_state") == "finding" and time.monotonic() < until:
                seek["continuation"] = invalid["continuation"]
                invalid = call(op="review_page", thread=thread, seek=seek)
            assert invalid.get("seek_state") == "unavailable", invalid

            first_raw = first["visibleText"].encode()
            seek = {
                "parts": [
                    {
                        "source": first["source"],
                        "startByte": 0,
                        "endByte": len(first_raw),
                        "prefixDigest": hashlib.sha256(first_raw).hexdigest(),
                    }
                ]
            }
            earlier = call(op="review_page", thread=thread, seek=seek)
            until = time.monotonic() + 30
            while earlier.get("seek_state") == "finding" and time.monotonic() < until:
                seek["continuation"] = earlier["continuation"]
                earlier = call(op="review_page", thread=thread, seek=seek)
            assert earlier.get("seek_state") == "found", earlier
            forward = call(op="review_page", thread=thread, cursor=earlier["newer_cursor"])
            assert forward["blocks"][0]["source"]["itemKind"] in ("user", "userMessage")
            assert "this is test 1" in forward["blocks"][0]["visibleText"]
        finally:
            subprocess.run(["tmux", "-L", token, "kill-server"], check=False, capture_output=True)
