"""A stock-shaped ACP peer. Drive it over real stdio with no credentials."""

import json
import os
import subprocess
import sys
from pathlib import Path

assert sys.argv[1:] == ["acp", "--stdio", "--sandbox"]
assert set(os.environ) <= {"HOME", "PATH", "LANG", "LC_CTYPE", "__CF_USER_TEXT_ENCODING"}

scenario = Path("scenario").read_text() if Path("scenario").exists() else "happy"
expected_session = "native-session"
config = {"model": "old", "thought_level": "low"}
prompt_id = None


def send(**frame):
    print(json.dumps({"jsonrpc": "2.0", **frame}), flush=True)


def options():
    return [
        {
            "id": name,
            "type": "select",
            "category": name,
            "currentValue": value,
            "options": [{"value": candidate, "name": candidate} for candidate in values],
        }
        for (name, value), values in zip(
            config.items(), (("old", "gemini-4-neon"), ("low", "high")), strict=True
        )
    ]


def update(text, session=expected_session):
    send(
        method="session/update",
        params={
            "sessionId": session,
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": text},
            },
        },
    )


for line in sys.stdin:
    frame = json.loads(line)
    method, request_id, params = frame.get("method"), frame.get("id"), frame.get("params")
    if method == "initialize":
        assert params["protocolVersion"] == 1 and params["clientInfo"]["name"]
        send(
            id=request_id,
            result={
                "protocolVersion": 1,
                "agentCapabilities": {
                    "sessionCapabilities": {"resume": {}},
                    "_meta": {"antigravity": {"systemPrompt": {"append": True}}},
                },
                "authMethods": [{"id": "oauth-personal"}, {"id": "gemini-api-key"}],
            },
        )
    else:
        with Path("calls").open("a") as stream:
            stream.write(f"{method or 'permission answer'}\n")
    if method == "authenticate":
        assert params == {"methodId": "oauth-personal"}
        send(id=request_id, result={})
    if method in {"session/new", "session/resume"}:
        if scenario == "auth-required":
            send(id=request_id, error={"code": -32000, "message": "Authentication required"})
            continue
        assert params["cwd"] == str(Path.cwd())
        assert params["_meta"] == {"antigravity": {"systemPrompt": {"append": "app instructions"}}}
        assert params["mcpServers"] == [
            {"name": "app", "command": "/usr/bin/true", "args": [], "env": []}
        ]
        if method == "session/resume":
            assert params["sessionId"] == expected_session
            update("prior history")
        else:
            assert "sessionId" not in params
        send(id=request_id, result={"sessionId": expected_session, "configOptions": options()})
    if method == "session/set_config_option":
        assert params["sessionId"] == expected_session
        option = params["configId"]
        if scenario != "misreports-effort" or option != "thought_level":
            config[option] = params["value"]
        send(id=request_id, result={"configOptions": options()})
    if method == "session/prompt":
        assert params["sessionId"] == expected_session
        assert params["prompt"] == [{"type": "text", "text": "question"}]
        assert config == {"model": "gemini-4-neon", "thought_level": "high"}
        prompt_id = request_id
        if scenario == "disconnect":
            raise SystemExit
        if scenario == "model-drift":
            config["model"] = "old"
            send(
                method="session/update",
                params={
                    "sessionId": expected_session,
                    "update": {"sessionUpdate": "config_option_update", "configOptions": options()},
                },
            )
            send(id=prompt_id, result={"stopReason": "end_turn"})
            continue
        if scenario == "quiet":
            update("one")
            update("two")
            send(id=prompt_id, result={"stopReason": "end_turn"})
            continue
        if scenario == "orphan":
            subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import time; from pathlib import Path; time.sleep(.7); Path('orphan').touch()",
                ]
            )
        if scenario == "unannounced-child":
            update("not app-authorized", "other-child")
        send(
            id="permission",
            method="session/request_permission",
            params={
                "sessionId": "other-child" if scenario == "unannounced-child" else expected_session,
                "toolCall": {"toolCallId": "tool", "title": "write outline.md"},
                "options": [{"optionId": "once", "name": "allow it", "kind": "allow_once"}],
            },
        )
        update("one")
    if method == "session/cancel":
        assert params == {"sessionId": expected_session}
        Path("cancel-request").touch()
    if method is None:
        assert request_id == "permission"
        outcome = frame["result"]["outcome"]
        if scenario in {"cancel", "orphan"}:
            assert Path("cancel-request").exists()
            assert outcome == {"outcome": "cancelled"}
            if scenario == "orphan":
                continue
            send(id=prompt_id, result={"stopReason": "cancelled"})
        elif scenario == "unannounced-child":
            assert outcome == {"outcome": "cancelled"}
            send(id=prompt_id, result={"stopReason": "end_turn"})
        else:
            assert outcome == {"outcome": "selected", "optionId": "once"}
            update("two", "child-session")
            update("three")
            send(id=prompt_id, result={"stopReason": "end_turn"})
