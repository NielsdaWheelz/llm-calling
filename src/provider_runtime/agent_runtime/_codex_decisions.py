"""Decisions offered by the Codex keyboard client for its native callback types."""

from __future__ import annotations

import shlex
from typing import Any
from urllib.parse import urlsplit

from .errors import ProtocolDefect


def policy_effect(decision: object) -> str:
    """Identify choices that change more than the immediate tool decision."""
    match decision:
        case "acceptForSession" | "approved_for_session" | "session":
            return "session"
        case "strict":
            return "strict-review"
        case {"_meta": {"persist": ("session" | "always") as scope}}:
            return scope
        case {"acceptWithExecpolicyAmendment": _}:
            return "command-rule"
        case {"applyNetworkPolicyAmendment": {"network_policy_amendment": {"action": str(action)}}}:
            return f"network-rule-{action}"
    return ""


def mcp_family(params: dict[str, Any]) -> str:
    mode = params.get("mode")
    meta = params.get("_meta") or {}
    if not isinstance(meta, dict):
        return ""
    if mode == "url":
        try:
            url = urlsplit(params["url"])
            valid = (
                url.scheme == "https" and url.hostname and not url.username and url.password is None
            )
        except (KeyError, TypeError, ValueError):
            return ""
        # The built-in connector has its own authentication and refresh flow.
        return "mcp-url" if valid and params.get("serverName") != "codex_apps" and not meta else ""
    schema = params.get("requestedSchema")
    if mode != "form" or not isinstance(schema, dict) or schema.get("type") != "object":
        return ""
    fields = schema.get("properties")
    if not isinstance(fields, dict):
        return ""
    if kind := meta.get("codex_approval_kind"):
        return "mcp-permission" if kind == "mcp_tool_call" and not fields else ""
    if not fields:
        return "mcp-confirm"
    # The native TUI uses its simple approval dialog if any field cannot be entered.
    if any(
        not isinstance(field, dict) or field.get("type") not in ("string", "boolean")
        for field in fields.values()
    ):
        return "mcp-fallback"
    return "mcp-form"


def mcp_choices(family: str, params: dict[str, Any]) -> dict[str, dict[str, Any]]:
    allow: dict[str, Any] = {"action": "accept", "content": None}
    decline = {"action": "decline", "content": None}
    cancel: dict[str, Any] = {"action": "cancel", "content": None}
    if family == "mcp-url":
        return {"finished external step": allow, "decline": decline}
    choices = {"allow once": allow}
    if family in ("mcp-confirm", "mcp-permission"):
        persistence = (params.get("_meta") or {}).get("persist", [])
        if isinstance(persistence, str):
            persistence = [persistence]
        for value, label in (("session", "allow this session"), ("always", "always allow")):
            if isinstance(persistence, list) and value in persistence:
                choices[label] = {**allow, "_meta": {"persist": value}}
    if family == "mcp-permission":
        cancel["_meta"] = {"codex_approval_cancellation_reason": "user"}
    else:
        choices["decline"] = decline
    choices["cancel"] = cancel
    return choices


def command_choices(params: dict[str, Any]) -> dict[str, Any]:
    offered = params.get("availableDecisions")
    if offered is None:
        # Match the TUI's default_exec_approval_decisions when the optional list is absent.
        defaults: list[Any] = ["accept"]
        if params.get("networkApprovalContext") is not None:
            defaults.append("acceptForSession")
            for rule in params.get("proposedNetworkPolicyAmendments") or []:
                if rule.get("action") == "allow":
                    defaults.append(
                        {"applyNetworkPolicyAmendment": {"network_policy_amendment": rule}}
                    )
                    break
        elif params.get("additionalPermissions") is None and (
            prefix := params.get("proposedExecpolicyAmendment")
        ):
            defaults.append({"acceptWithExecpolicyAmendment": {"execpolicy_amendment": prefix}})
        defaults.append("cancel")
        offered = defaults
    if not isinstance(offered, list):
        raise ProtocolDefect("Codex returned invalid approval choices")
    choices: dict[str, Any] = {}
    labels = {
        "accept": "allow once",
        "acceptForSession": "allow this session",
        "decline": "deny and continue",
        "cancel": "cancel turn",
    }
    for decision in offered:
        match decision:
            case str() if decision in labels:
                label = labels[decision]
            case {"acceptWithExecpolicyAmendment": {"execpolicy_amendment": list(prefix)}}:
                if not prefix or not all(isinstance(part, str) for part in prefix):
                    continue
                command = shlex.join(prefix)
                if "\n" in command or "\r" in command:
                    continue
                label = f"allow future commands starting with {command}"
            case {
                "applyNetworkPolicyAmendment": {
                    "network_policy_amendment": {
                        "host": str(host),
                        "action": ("allow" | "deny") as action,
                    }
                }
            }:
                label = f"{action} future network access to {host}"
            case _:
                continue
        choices[label] = decision
    return choices
