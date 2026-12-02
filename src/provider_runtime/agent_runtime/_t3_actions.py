"""Skid's typed session controls for the published T3 orchestration client."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from ._action_forms import field, form
from ._t3_automation import T3Automation
from ._t3_rpc import T3Unavailable
from .errors import InvalidAgentRequest, UnsupportedCapability

if TYPE_CHECKING:
    from ._t3_worker import T3Thread, T3Worker

_RUNTIME_MODES = {
    "approval-required": "Supervised",
    "auto-accept-edits": "Auto-accept edits",
    "auto": "Auto",
    "full-access": "Full access",
}
_GOAL_COMMANDS = {"goal.get": "/goal", "goal.clear": "/goal clear"}


def goal_text(goal: dict[str, Any] | None) -> str:
    if goal is None:
        return "No goal is set."
    status = goal["status"].replace("_", " ")
    return f"Goal {status}: {goal['objective']}"


def receipt_text(value: str) -> str:
    # The shared action receipt has a 256-byte reason, and clients render one line.
    text = " ".join(value.split())
    encoded = text.encode()
    return text if len(encoded) <= 256 else encoded[:253].decode(errors="ignore") + "…"


class T3Actions:
    def __init__(self, worker: T3Worker) -> None:
        self.worker = worker
        self.automation = T3Automation(worker)
        self.catalogue: dict[str, Any] = {}
        self.environment: dict[str, Any] = {}
        self.mode_denials: dict[str, str] = {}

    async def refresh_catalogue(self, thread: T3Thread) -> None:
        catalogue, capabilities, denials = {}, {}, {}
        instance = thread.member["modelSelection"]["instanceId"]
        try:
            config, limits = await asyncio.gather(
                thread.rpc.call("server.getConfig", {}),
                thread.rpc.call(
                    "server.getProviderRuntimeModeLimits",
                    {
                        "instanceId": instance,
                        "cwd": thread.review_workspace,
                    },
                ),
                return_exceptions=True,
            )
            if isinstance(config, BaseException):
                raise config
            environment = config["environment"]
            if environment["environmentId"] == thread.environment_id:
                await self.automation.refresh(thread, config)
                capabilities = environment["capabilities"]
                ceiling = config.get("managedPolicy", {}).get("limits", {}).get("maxRuntimeMode")
                modes = list(_RUNTIME_MODES)
                if ceiling in modes:
                    denials = dict.fromkeys(
                        modes[modes.index(ceiling) + 1 :],
                        f"Organization limits this thread to {_RUNTIME_MODES[ceiling]}",
                    )
                if not isinstance(limits, BaseException):
                    for limit in limits["limits"]:
                        source = {
                            "managed-settings": "Organization",
                            "project-settings": "Project",
                            "user-settings": "User",
                        }.get(limit["reason"], "Provider")
                        denials.setdefault(
                            limit["mode"],
                            f"{source} settings disable {_RUNTIME_MODES[limit['mode']]} mode",
                        )
                catalogue = next(
                    (
                        row
                        for row in config["providers"]
                        if row["instanceId"] == instance and row["enabled"] and row["installed"]
                    ),
                    {},
                )
        except (T3Unavailable, KeyError, TypeError, ValueError):
            pass
        self.catalogue, self.environment, self.mode_denials = catalogue, capabilities, denials

    def provider_thread(self, ident: str | None) -> dict[str, Any]:
        return next(
            (
                row
                for row in self.worker.provider.projection["providerThreads"]
                if row["id"] == ident
            ),
            {},
        )

    def effort_descriptor(self) -> dict[str, Any]:
        thread = self.worker.provider
        model = next(
            (row for row in self.catalogue.get("models", []) if row["slug"] == thread.model), {}
        )
        descriptors = (model.get("capabilities") or {}).get("optionDescriptors", [])
        driver = self.catalogue.get("driver")
        key = "reasoningEffort" if driver == "codex" else "effort"
        return next(
            (row for row in descriptors if row["id"] == key and row["type"] == "select"),
            {},
        )

    def offers(self) -> list[dict[str, Any]]:
        thread = self.worker.provider
        if not thread.connected or not thread.projection:
            return []
        projection = thread.projection
        head = projection["thread"]
        active_thread = self.provider_thread(head.get("activeProviderThreadId"))
        sessions = {row["id"]: row for row in projection["providerSessions"]}
        offers: list[dict[str, Any]] = []

        def offer(
            operation: str,
            label: str,
            *fields: dict[str, Any],
            target: str = thread.thread_id,
            current: str = "",
            reason: str = "",
        ) -> None:
            offers.append(
                {
                    "operation": operation,
                    "target": target,
                    "label": label,
                    "current": current,
                    "reason": reason,
                    "forms": [form(*fields)] if not reason else [],
                }
            )

        if self.catalogue:
            current_goal = receipt_text(goal_text(active_thread.get("goal")))
            if self.catalogue["driver"] in ("codex", "claudeAgent"):
                offer(
                    "goal.set",
                    "Set goal",
                    field("objective", "Objective", required=True),
                    current=current_goal,
                )
                offer("goal.get", "Inspect goal", current=current_goal)
                offer("goal.clear", "Clear goal", current=current_goal)
            models = [row["slug"] for row in self.catalogue.get("models", [])]
            offer(
                "model.set",
                "Choose model",
                field("model", "Model", "choice", required=True, choices=models),
                current=thread.model,
                reason="" if models else "No models are available",
            )
            descriptor = self.effort_descriptor()
            if descriptor:
                options = {
                    option["id"]: option["value"] for option in thread.selection.get("options", [])
                }
                choices = [
                    option["id"]
                    for option in descriptor["options"]
                    if option["id"] not in descriptor.get("promptInjectedValues", [])
                ]
                default = next(
                    (option["id"] for option in descriptor["options"] if option.get("isDefault")),
                    "",
                )
                offer(
                    "effort.set",
                    "Choose effort",
                    field("effort", descriptor["label"], "choice", required=True, choices=choices),
                    current=options.get(descriptor["id"]) or default,
                    reason="" if choices else "No effort choices are available",
                )
            supported = self.catalogue.get("supportedRuntimeModes") or _RUNTIME_MODES
            modes = [
                mode
                for mode in _RUNTIME_MODES
                if mode in supported and mode not in self.mode_denials
            ]
            offer(
                "mode.set",
                "Choose runtime mode",
                field("mode", "Mode", "choice", required=True, choices=modes),
                current=_RUNTIME_MODES.get(head["runtimeMode"]) or head["runtimeMode"] or "",
                reason="" if modes else "No runtime modes are available",
            )
            workspace = next(
                (
                    row
                    for row in self.catalogue.get("workspaceSnapshots", [])
                    if row["cwd"] == thread.review_workspace
                ),
                self.catalogue,
            )
            commands = workspace.get("slashCommands", [])
            has_history = any(
                row["role"] == "user" and row["text"].strip().lower() != "/compact"
                for row in projection["messages"]
            )
            if has_history and any(row["name"] == "compact" for row in commands):
                offer(
                    "compact",
                    "Compact context",
                    reason="Wait for the current turn to finish" if thread.busy() else "",
                )
            if has_history and self.environment.get("freshContext"):
                offer(
                    "context.clear",
                    "Start fresh context",
                    field("prompt", "First message", required=True),
                    reason="Answer the pending request first" if self.worker.pending() else "",
                )

        if active_session := sessions.get(active_thread.get("providerSessionId")):
            if active_session["status"] not in ("stopped", "error"):
                offer("session.restart", "Restart agent session", target=active_session["id"])

        stopping = {
            effect["target"]
            for entry in self.worker.inputs.entries.values()
            if entry["state"] in ("claimed", "unknown")
            and (effect := entry.get("t3_control"))
            and effect["operation"] == "work.stop"
        }
        for run in projection["runs"]:
            if run["id"] in stopping:
                continue
            if run["status"] not in ("preparing", "starting", "running", "waiting"):
                continue
            provider_thread = self.provider_thread(run["providerThreadId"])
            session = sessions.get(provider_thread.get("providerSessionId"))
            if session and session["capabilities"]["turns"]["supportsInterrupt"]:
                offer("work.stop", "Stop turn", target=run["id"])
        return offers + self.automation.offers()

    async def apply(self, request: dict[str, Any]) -> dict[str, Any]:
        worker = self.worker
        action, operation, target = (
            request["action_id"],
            request["operation"],
            request.get("target_id", ""),
        )
        thread = worker.provider
        async with worker.mutation_lock:
            entry, fresh = worker.inputs.reserve(request)
            if not fresh:
                return worker.inputs.receipt(entry)
            if (
                request["thread"] != thread.thread_id
                or request["epoch"] != worker.editor.epoch
                or worker.closed.is_set()
            ):
                worker.inputs.settle(action, "refused", reason="target_changed")
                return worker.inputs.receipt(entry)
            try:
                if not await worker.confirm_destination() or not await worker.refresh():
                    worker.inputs.settle(action, "refused", reason="session_unavailable")
                    return worker.inputs.receipt(entry)
                offer = next(
                    (
                        row
                        for row in self.offers()
                        if row["operation"] == operation and row["target"] == target
                    ),
                    None,
                )
                if offer is None or offer["reason"]:
                    worker.inputs.settle(
                        action,
                        "refused",
                        reason=(offer or {}).get("reason") or "control_unavailable",
                    )
                    return worker.inputs.receipt(entry)
                if operation.startswith(("t3.task.", "t3.schedule.", "t3.workflow.")):
                    entry["native_id"] = await self.automation.apply(
                        operation, target, request.get("arguments", {}), action
                    )
                    worker.inputs.settle(action, "applied")
                    return worker.inputs.receipt(entry)
                if operation == "mode.set":
                    args = request.get("arguments", {})
                    mode = args.get("mode")
                    if (
                        set(args) == {"mode"}
                        and isinstance(mode, str)
                        and mode in self.mode_denials
                    ):
                        worker.inputs.settle(action, "refused", reason=self.mode_denials[mode])
                        return worker.inputs.receipt(entry)
                command, evidence = self.command(request, offer, entry)
                entry["t3_control"] = evidence
                worker.inputs.save()
                if command is not None:
                    await thread.rpc.dispatch(
                        {
                            "commandId": (
                                "skid:action:" if operation == "work.stop" else "skid:control:"
                            )
                            + action,
                            "threadId": thread.thread_id,
                            **command,
                        }
                    )
                    evidence["acknowledged"] = True
                    worker.inputs.save()
                if await worker.refresh():
                    self.reconcile(action, entry)
            except UnsupportedCapability as error:
                worker.inputs.settle(action, "refused", reason=error.reason)
            except InvalidAgentRequest:
                worker.inputs.settle(action, "invalid", reason="invalid_arguments")
            except asyncio.CancelledError:
                worker.inputs.settle(action, "unknown", reason="t3_control_unconfirmed")
                raise
            except T3Unavailable:
                if await worker.refresh():
                    self.reconcile(action, entry)
                if entry["state"] == "claimed":
                    worker.inputs.settle(action, "unknown", reason="t3_control_unconfirmed")
            return worker.inputs.receipt(entry)

    def command(
        self,
        request: dict[str, Any],
        offer: dict[str, Any],
        entry: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        args = request.get("arguments", {})
        fields = offer["forms"][0].get("fields", ())
        if set(args) != {item["key"] for item in fields}:
            raise InvalidAgentRequest("Unexpected session control arguments")
        for item in fields:
            value = args[item["key"]]
            if (
                not isinstance(value, str)
                or not value.strip()
                or "\0" in value
                or item["kind"] == "choice"
                and value not in item["choices"]
            ):
                raise InvalidAgentRequest("Invalid session control choice")

        thread = self.worker.provider
        op, target = offer["operation"], offer["target"]
        evidence: dict[str, Any] = {"operation": op, "target": target}
        if op == "work.stop":
            return {"type": "run.interrupt", "runId": target, "holdQueue": True}, evidence
        if op == "session.restart":
            return {
                "type": "provider-session.detach",
                "providerSessionId": target,
                "reason": "client-requested",
            }, evidence
        if op == "mode.set":
            evidence["runtimeMode"] = args["mode"]
            return {"type": "thread.runtime-mode.set", "runtimeMode": args["mode"]}, evidence
        if op in ("model.set", "effort.set"):
            selection = thread.selection
            if op == "model.set" and args["model"] != thread.model:
                selection = {"instanceId": selection["instanceId"], "model": args["model"]}
            if op == "effort.set":
                key = self.effort_descriptor()["id"]
                options = [item for item in selection.get("options", []) if item["id"] != key]
                selection = {
                    **selection,
                    "options": [*options, {"id": key, "value": args["effort"]}],
                }
            evidence["modelSelection"] = selection
            return {"type": "thread.model-selection.set", "modelSelection": selection}, evidence
        if op == "goal.get":
            active = self.provider_thread(thread.projection["thread"].get("activeProviderThreadId"))
            # The upstream goal banner remains live between autonomous turns.
            if active.get("nativeThreadRef") and (thread.busy() or active.get("goal")):
                evidence["readGoal"] = receipt_text(goal_text(active.get("goal")))
                return None, evidence
        if op == "goal.set":
            objective = args["objective"].strip()
            # T3 reserves these spellings for other /goal controls.
            if objective.lower() in ("edit", "clear", "pause", "resume"):
                raise InvalidAgentRequest("Reserved goal objective")
            text = "/goal " + objective
        elif op == "compact":
            text = "/compact"
        elif op == "context.clear":
            text = args["prompt"]
            evidence["previousProviderThread"] = thread.projection["thread"].get(
                "activeProviderThreadId"
            )
        else:
            text = _GOAL_COMMANDS[op]
        item = f"skid:control:{request['action_id']}:{entry['request_digest']}"
        evidence["message"] = item
        return {
            "type": "message.dispatch",
            "messageId": item,
            "createdBy": "user",
            "creationSource": "web",
            "modelSelection": thread.selection,
            "text": text,
            "attachments": [],
            "dispatchMode": {"type": "start_immediately"},
            "deliveryIntent": "auto",
            **({"freshContext": True} if op == "context.clear" else {}),
        }, evidence

    def reconcile(self, action: str, entry: dict[str, Any]) -> None:
        if entry["state"] not in ("claimed", "unknown") or not (effect := entry.get("t3_control")):
            return
        result = self.confirm(effect)
        if result is not None:
            state, ident, reason = result
            if state == entry["state"] and reason == entry.get("reason"):
                return
            if ident:
                entry["native_id"] = ident
            self.worker.inputs.settle(action, state, reason=reason)

    def confirm(self, effect: dict[str, Any]) -> tuple[str, str, str] | None:
        projection = self.worker.provider.projection
        op, target = effect["operation"], effect["target"]
        if "readGoal" in effect:
            return "applied", target, effect["readGoal"]
        if "message" not in effect and not effect.get("acknowledged"):
            return None
        if op == "work.stop":
            result = next(
                (
                    item
                    for item in projection["turnItems"]
                    if item["runId"] == target
                    and item["threadId"] == self.worker.provider.thread_id
                    and item["type"] == "run_interrupt_result"
                    and item["status"] == "interrupted"
                ),
                None,
            )
            if result:
                return "applied", result["id"], ""
            if any(
                run["id"] == target and run["status"] in ("completed", "failed", "rolled_back")
                for run in projection["runs"]
            ):
                return "unknown", "", "t3_interrupt_unconfirmed"
            return None
        if op == "session.restart":
            active = any(
                row["id"] == target and row["status"] != "stopped"
                for row in projection["providerSessions"]
            )
            return None if active else ("applied", target, "The next message restarts the agent")
        head = projection["thread"]
        if op == "mode.set":
            return ("applied", target, "") if head["runtimeMode"] == effect["runtimeMode"] else None
        if op in ("model.set", "effort.set"):
            current, expected = head["modelSelection"], effect["modelSelection"]
            same = current["model"] == expected["model"] and (
                {item["id"]: item["value"] for item in current.get("options", [])}
                == {item["id"]: item["value"] for item in expected.get("options", [])}
            )
            return ("applied", target, "") if same else None

        run = next(
            (row for row in projection["runs"] if row["userMessageId"] == effect["message"]), None
        )
        if not run:
            return None
        ident, status = run["id"], run["status"]
        native = self.provider_thread(run["providerThreadId"])
        goal = native.get("goal")
        if op == "goal.set" and goal and status in ("running", "waiting", "completed"):
            message = next(
                (row for row in projection["messages"] if row["id"] == effect["message"]), {}
            )
            if message.get("text", "").removeprefix("/goal ") == goal["objective"]:
                return "applied", ident, receipt_text(goal_text(goal))
        if op == "context.clear" and native and native["id"] != effect["previousProviderThread"]:
            if any(
                row["runAttemptId"] == run["activeAttemptId"]
                and row.get("startedAt")
                and not row.get("promptDropped")
                for row in projection["providerTurns"]
            ):
                return "applied", ident, ""
        if status in ("failed", "cancelled", "interrupted", "rolled_back"):
            return "failed", "", "t3_control_run_" + status
        if status != "completed":
            return None
        if op == "goal.get":
            reply = next(
                (
                    row["text"]
                    for row in reversed(projection["messages"])
                    if row["runId"] == ident and row["role"] == "assistant" and not row["streaming"]
                ),
                "",
            )
            return "applied", ident, receipt_text(reply or goal_text(goal))
        if op == "goal.clear" and native and goal is None:
            return "applied", ident, "No goal is set"
        if op == "compact":
            for item in projection["turnItems"]:
                if item["runId"] == ident and item["type"] == "compaction":
                    if item["status"] == "completed":
                        return "applied", ident, ""
                    if item["status"] in ("failed", "interrupted"):
                        return "failed", "", "t3_compaction_" + item["status"]
        return "unknown", "", "t3_control_effect_unconfirmed"
