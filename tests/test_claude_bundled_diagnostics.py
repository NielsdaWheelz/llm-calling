import json
from pathlib import Path

import pytest

from provider_runtime.agent_runtime._claude_history import ClaudeHistory


@pytest.mark.parametrize(
    ("parent_changes", "child_changes", "started"),
    [
        ({}, {}, True),
        ({"promptId": "other"}, {}, False),
        ({}, {"sessionId": "other"}, False),
        ({}, {"parentUuid": "other"}, False),
        ({}, {"turnCompanion": False}, False),
        ({}, {"isSidechain": True}, False),
        (
            {},
            {
                "message": {
                    "content": [
                        {
                            "type": "text",
                            "text": "Base directory for this skill: /project/.claude/skills/doctor",
                        }
                    ]
                }
            },
            False,
        ),
        (
            {},
            {
                "message": {
                    "content": [
                        {
                            "type": "text",
                            "text": "Base directory for this skill: /tmp/bundled-skills/2.1.334/fixture/claude-api",
                        }
                    ]
                }
            },
            True,
        ),
        ({"message": {"content": "/doctor"}}, {}, False),
        ({"message": {"content": "<command-name>/checkup</command-name>"}}, {}, False),
    ],
)
def test_bundled_diagnostic_receipt_binds_canonical_native_expansion(
    tmp_path: Path, parent_changes: dict, child_changes: dict, started: bool
) -> None:
    path = tmp_path / "journal.jsonl"
    parent = {
        "type": "user",
        "uuid": "input",
        "sessionId": "thread",
        "promptId": "prompt",
        "message": {
            "content": "<command-message>doctor</command-message>\n"
            "<command-name>/doctor</command-name>\n"
            "<command-args>prompt-audit CLAUDE.md</command-args>"
        },
        **parent_changes,
    }
    child = {
        "type": "user",
        "uuid": "companion",
        "parentUuid": "input",
        "sessionId": "thread",
        "promptId": "prompt",
        "turnCompanion": True,
        "isMeta": True,
        "message": {
            "content": [
                {"type": "text", "text": "# Claude Code Doctor\nPrivate native instructions."}
            ]
        },
        **child_changes,
    }
    path.write_text("".join(json.dumps(row) + "\n" for row in (parent, child)))
    history = ClaudeHistory(
        "thread", tmp_path, lambda *_: path, lambda rows: rows, lambda rows: rows
    )
    assert bool(history.command_state("input", diagnostic="doctor")[1]) is started
    assert history.command_state("input", diagnostic="debug") == (None, {})
    assert all(row["uuid"] != "companion" for row in history.visible)
