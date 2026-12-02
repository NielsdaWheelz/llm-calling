"""Describe the named managed actions without exposing provider RPC methods."""

from typing import Any

GOAL_STATUSES = ("active", "paused", "blocked", "usageLimited", "budgetLimited", "complete")
WORKFLOW_LOCATIONS = ("project", "personal")
WORKFLOW_START_GRANTS = {
    "name": "workflow.start.saved",
    "template": "workflow.start.bundled",
    "objective": "workflow.start.new",
}
APPROVAL_POLICIES = ("never", "on-request", "on-failure", "untrusted")
REASONING_SUMMARIES = ("auto", "concise", "detailed", "none")


def field(key: str, label: str, kind: str = "text", **options: Any) -> dict[str, Any]:
    return {"key": key, "label": label, "kind": kind, **options}


def form(*fields: dict[str, Any], **options: Any) -> dict[str, Any]:
    return {**options, **({"fields": fields} if fields else {})}


_CONVERSATION_REWIND_FORM = [
    form(
        field("target_message_uuid", "Rewind from user message ID", required=True),
        field("last_seen_user_message_uuid", "Latest observed user message ID", required=True),
    )
]

_FIXED_FORMS: dict[str, tuple[str, list[dict[str, Any]]]] = {
    "work.stop": ("Stop work", [form()]),
    "session.interrupt": ("Interrupt current turn", [form()]),
    "workflow.orchestration": (
        "Change workflow orchestration",
        [
            form(field("enabled", "Enabled", "boolean", required=True)),
        ],
    ),
    "local_automation.lifecycle": ("Local automation", []),
    "goal.clear": ("Clear goal", [form()]),
    "workflow.save": (
        "Save workflow",
        [
            form(
                field(
                    "location", "Save location", "choice", required=True, choices=WORKFLOW_LOCATIONS
                ),
                field("overwrite", "Overwrite existing workflow", "boolean"),
            )
        ],
    ),
    "side_question": ("Ask a side question", [form(field("question", "Question", required=True))]),
    "compact": ("Compact conversation", [form(field("instructions", "Instructions"))]),
    "fork_conversation": ("Fork conversation", [form()]),
    "rewind_conversation": ("Rewind conversation", _CONVERSATION_REWIND_FORM),
    "rewind_both": ("Restore code and conversation", _CONVERSATION_REWIND_FORM),
    "rewind_files": (
        "Rewind files",
        [form(field("target_message_uuid", "Checkpoint user message ID", required=True))],
    ),
    "draft.restore": ("Restore recalled message", [form()]),
    "queue.recall": ("Recall last queued message", [form()]),
    "thread.compact": ("Compact conversation", [form()]),
    "thread.fork": (
        "Fork conversation",
        [
            form(label="Entire conversation"),
            form(
                field("lastTurnId", "Last retained turn ID", required=True), label="Through a turn"
            ),
            form(
                field("beforeTurnId", "First excluded turn ID", required=True),
                label="Before a turn",
            ),
        ],
    ),
    "thread.aside": ("Ask a side question", [form(field("prompt", "Question", required=True))]),
    "thread.side": ("Start side conversation", [form()]),
    "thread.rewind": (
        "Rewind conversation",
        [form(field("beforeTurnId", "First removed turn ID", required=True))],
    ),
    "shell.run": (
        "Run local shell command",
        [
            form(
                field("command", "Command", required=True),
                field("timeoutMs", "Timeout in milliseconds", "integer", min=0),
                field(
                    "allowUnsandboxed",
                    "Authorize unsandboxed execution",
                    "boolean",
                    required=True,
                    mustBeTrue=True,
                ),
            )
        ],
    ),
    "input.skill": ("Run skill", [form(field("text", "Prompt", required=True))]),
    "skills.update": (
        "Change skill availability",
        [form(field("enabled", "Enabled", "boolean", required=True))],
    ),
    "attachment.add": (
        "Add thread attachment record",
        [
            form(
                field("attachmentType", "Attachment type", required=True),
                field("identityKey", "Identity key", required=True),
                field("payload", "Attachment payload", "json", required=True),
            )
        ],
    ),
    "attachment.remove": ("Remove thread attachment", [form()]),
    "background.stop": ("Stop background terminal", [form()]),
    "background.clean": ("Clean up background terminals", [form()]),
}

_CHOICE_FIELDS = {
    "model.set": ("Change model", "model", "Model"),
    "mode.set": ("Change permission mode", "mode", "Permission mode"),
    "effort.set": ("Change reasoning effort", "effort", "Reasoning effort"),
    "settings.mode": ("Change collaboration mode", "mode", "Collaboration mode"),
}


def goal_form(existing: bool) -> list[dict[str, Any]]:
    return [
        form(
            field("objective", "Objective", required=not existing),
            field("status", "Status", "choice", choices=GOAL_STATUSES),
            field("tokenBudget", "Token budget", "integer", min=1, nullable=existing),
            requireAny=existing,
        )
    ]


def describe_action(offer: dict[str, Any], unavailable: str = "") -> dict[str, Any]:
    operation = offer["operation"]
    choices = offer.get("choices", ())
    label, forms = _FIXED_FORMS.get(operation, (operation, []))
    if operation in _CHOICE_FIELDS:
        label, key, name = _CHOICE_FIELDS[operation]
        if choices:
            forms = [form(field(key, name, "choice", required=True, choices=choices))]
    elif operation == "goal.set":
        label = "Set goal"
    elif operation == "settings.update":
        label = "Change conversation settings"
    result = {"label": label, "forms": forms, **offer}
    if reason := offer.get("reason") or unavailable:
        result["reason"] = reason
    elif not result["forms"]:
        result["reason"] = "argument description unavailable for this operation"
    return result
