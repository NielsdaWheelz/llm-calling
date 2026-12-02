"""Scoped native Codex configuration and extension registries."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from ._action_forms import field as action_field
from ._action_forms import form
from ._review_items import visible_text
from .codex_app_server import CodexAppServerResponseError
from .errors import InvalidAgentRequest, ProtocolDefect, UnsupportedCapability

if TYPE_CHECKING:
    from ._worker_codex import CodexWorker

_Args = dict[str, Any]
DEFAULT_KEYS = {"model": "model", "effort": "model_reasoning_effort", "serviceTier": "service_tier"}
OPERATIONS = frozenset(
    {
        "settings.defaults",
        "project.trust",
        "hooks.enabled",
        "hooks.trust",
        "plugin.enabled",
        "plugin.install",
        "plugin.uninstall",
        "app.enabled",
        "mcp.enabled",
        "mcp.register",
        "mcp.remove",
        "mcp.reload",
        "mcp.refresh",
        "config.refresh",
    }
)


@dataclass
class Registry:
    user_file: str | None = None
    user_version: str | None = None
    can_read_config: bool = False
    defaults: _Args = field(default_factory=dict)
    mode_efforts: _Args | None = None
    default_provider: str | None = None
    trust_target: str | None = None
    trust_level: str | None = None
    project_loaded: bool | None = None
    hooks: dict[str, _Args] = field(default_factory=dict)
    plugins: dict[str, _Args] = field(default_factory=dict)
    apps: dict[str, _Args] = field(default_factory=dict)
    mcp: dict[str, _Args] = field(default_factory=dict)
    mcp_status: dict[str, _Args] = field(default_factory=dict)


def _object(value: object) -> _Args:
    if not isinstance(value, dict):
        raise ProtocolDefect("Codex returned invalid registry data")
    return value


def _identity(value: object) -> str:
    if not isinstance(value, str) or not value or any(ord(char) < 32 for char in value):
        raise ProtocolDefect("Codex returned an invalid registry identity")
    return value


def _native_key(section: str, identity: str, suffix: str = "") -> str:
    return f"{section}.{json.dumps(identity, ensure_ascii=False)}{suffix}"


def _trust(state: Registry, scoped: _Args, cwd: str) -> None:
    projects = _object(scoped["config"].get("projects") or {})
    project_layers = [layer for layer in scoped["layers"] if layer["name"]["type"] == "project"]
    # Use the same native trust diagnostic consumed by the TUI. Without a
    # diagnostic, scope a write only to a confirmed existing key or project layer.
    candidates: set[str] = set()
    for layer in project_layers:
        reason = layer.get("disabledReason")
        if not isinstance(reason, str):
            continue
        if " is marked as untrusted in the effective configuration." in reason:
            candidates.add(
                reason.split(" is marked as untrusted in the effective configuration.", 1)[0]
            )
        elif ", add " in reason and " as a trusted project in " in reason:
            candidates.add(reason.split(", add ", 1)[1].rsplit(" as a trusted project in ", 1)[0])
    if not candidates:
        if cwd in projects:
            candidates.add(cwd)
        else:
            candidates.update(
                str(PurePath(layer["name"]["dotCodexFolder"]).parent)
                for layer in project_layers[-1:]
            )
    target = next(iter(candidates)) if len(candidates) == 1 else None
    state.trust_target = target if target and PurePath(target).is_absolute() else None
    state.trust_level = projects.get(state.trust_target or "", {}).get("trust_level")
    state.project_loaded = (
        all(layer.get("disabledReason") is None for layer in project_layers)
        if project_layers
        else None
    )


async def _config(worker: CodexWorker, state: Registry, ids: list[int]) -> None:
    cwd = _identity(worker.effective.get("cwd"))
    user = _object(
        await worker.client.request("config/read", {"includeLayers": True}, on_result_id=ids.append)
    )
    scoped = _object(
        await worker.client.request("config/read", {"includeLayers": True, "cwd": cwd})
    )
    user_layer = next((layer for layer in user["layers"] if layer["name"]["type"] == "user"), None)
    state.user_file = user_layer["name"]["file"] if user_layer else None
    state.user_version = user_layer["version"] if user_layer else None
    state.defaults = {key: user["config"].get(native) for key, native in DEFAULT_KEYS.items()}
    if state.defaults["serviceTier"] == "fast":
        state.defaults["serviceTier"] = "priority"
    state.default_provider = user["config"].get("model_provider")
    state.can_read_config = True
    _trust(state, scoped, cwd)

    configured = scoped["config"]
    state.mode_efforts = {
        key: configured.get(key) for key in ("model_reasoning_effort", "plan_mode_reasoning_effort")
    }
    editable_servers = (user_layer["config"].get("mcp_servers") or {}) if user_layer else {}
    origins = scoped["origins"]
    state.mcp = {}
    for name, server in (configured.get("mcp_servers") or {}).items():
        if not isinstance(server, dict):
            continue
        configured_origin = origins.get(f"mcp_servers.{name}.enabled", {}).get("name", {})
        state.mcp[name] = {
            "enabled": server.get("enabled", True) is True,
            "editable": name in editable_servers
            and (not configured_origin or configured_origin["type"] == "user"),
        }
    state.apps = {
        name: {"name": name, "enabled": item.get("enabled", True) is True, "installed": False}
        for name, item in (configured.get("apps") or {}).items()
        if name != "_default" and isinstance(item, dict)
    }


async def _hooks(worker: CodexWorker, state: Registry) -> None:
    result = _object(await worker.client.request("hooks/list", {"threadId": worker.thread.id}))
    state.hooks = {
        _identity(hook["key"]): {
            key: hook[key]
            for key in (
                "eventName",
                "handlerType",
                "source",
                "enabled",
                "isManaged",
                "trustStatus",
                "currentHash",
                "environmentId",
            )
        }
        for entry in result["data"]
        for hook in entry["hooks"]
    }


async def _plugins(worker: CodexWorker, state: Registry) -> None:
    result = _object(
        await worker.client.request(
            "plugin/list", {"cwds": [worker.effective["cwd"]], "marketplaceKinds": ["local"]}
        )
    )
    plugins: dict[str, _Args] = {}
    duplicates: set[str] = set()
    for market in result["marketplaces"]:
        for plugin in market["plugins"]:
            identity = _identity(plugin["id"])
            if identity in plugins:
                duplicates.add(identity)
            plugins[identity] = {
                **{
                    key: plugin[key]
                    for key in ("name", "installed", "enabled", "availability", "installPolicy")
                },
                "marketplacePath": market["path"],
                "localSource": plugin["source"]["type"] == "local",
            }
    state.plugins = {key: value for key, value in plugins.items() if key not in duplicates}


async def _apps(worker: CodexWorker, state: Registry) -> None:
    result = _object(
        await worker.client.request(
            "app/installed", {"threadId": worker.thread.id, "forceRefresh": False}
        )
    )
    state.apps.update(
        {
            _identity(app["id"]): {
                "name": app["runtimeName"] or app["id"],
                "enabled": app["enabled"],
                "installed": True,
                "callable": app["callable"],
            }
            for app in result["apps"]
        }
    )


async def refresh(
    worker: CodexWorker, state: Registry, features: dict[str, bool], ids: list[int]
) -> None:
    state.can_read_config = False
    state.user_file = None
    state.user_version = None
    state.defaults = {}
    state.mode_efforts = None
    state.default_provider = None
    state.trust_target = None
    state.trust_level = None
    state.project_loaded = None
    state.hooks = {}
    state.plugins = {}
    state.apps = {}
    state.mcp = {}
    try:
        await _config(worker, state, ids)
    except CodexAppServerResponseError:
        pass
    if features.get("apps") is not True:
        state.apps = {}
    for feature, discover in (("hooks", _hooks), ("plugins", _plugins), ("apps", _apps)):
        if features.get(feature) is True:
            try:
                await discover(worker, state)
            except CodexAppServerResponseError:
                pass


def _offer(
    operation: str, target: str, label: str, scope: str, *fields: _Args, current: str | None = None
) -> _Args:
    return {
        "operation": operation,
        "target": target,
        "label": label,
        "scope": scope,
        "forms": [form(*fields)],
        **({"current": current} if current is not None else {}),
    }


def _confirmation(label: str) -> _Args:
    return action_field("confirm", label, "boolean", required=True, mustBeTrue=True)


def _enabled_offer(
    operation: str, key: str, label: str, scope: str, item: _Args, *fields: _Args
) -> _Args:
    return _offer(
        operation,
        key,
        f"Change {label} availability",
        scope,
        action_field("enabled", "Enabled", "boolean", required=True),
        *fields,
        current="enabled" if item["enabled"] else "disabled",
    )


def available(worker: CodexWorker, state: Registry) -> list[_Args]:
    thread = worker.thread.id
    rows = [
        _offer("config.refresh", thread, "Read local registries", "provider profile and project")
    ]
    if state.mcp or state.plugins or state.mcp_status:
        rows.extend(
            [
                _offer(
                    "mcp.refresh",
                    thread,
                    "Probe MCP connections",
                    "current conversation",
                    _confirmation("Contact configured MCP servers"),
                ),
                _offer(
                    "mcp.reload",
                    thread,
                    "Reload MCP configuration",
                    "all conversations on this app-server",
                    _confirmation("Reload configured MCP servers"),
                ),
            ]
        )
    if not state.user_file:
        return rows
    rows.append(
        _offer(
            "mcp.register",
            thread,
            "Register an MCP HTTP endpoint",
            "saved provider registration",
            action_field("name", "Server name", required=True),
            action_field("url", "Endpoint URL", required=True),
        )
    )
    profile = "provider profile"
    if state.trust_target is not None:
        rows.append(
            _offer(
                "project.trust",
                state.trust_target,
                "Change saved project trust",
                "project on next load",
                action_field(
                    "trust",
                    "Trust level",
                    "choice",
                    required=True,
                    choices=("trusted", "untrusted"),
                ),
                _confirmation("Change trust for this exact project"),
                current=state.trust_level or "unset",
            )
        )
    for key, hook in state.hooks.items():
        if hook["isManaged"] or hook["environmentId"] is not None:
            continue
        version = action_field(
            "hash", "Observed hook hash", "choice", required=True, choices=(hook["currentHash"],)
        )
        rows.append(
            _enabled_offer(
                "hooks.enabled", key, f"{hook['eventName']} hook", profile, hook, version
            )
        )
        if hook["trustStatus"] in ("untrusted", "modified"):
            rows.append(
                _offer(
                    "hooks.trust",
                    key,
                    f"Trust {hook['eventName']} hook",
                    profile,
                    version,
                    _confirmation("Trust this version of the hook"),
                    current=hook["trustStatus"],
                )
            )
    for key, plugin in state.plugins.items():
        if plugin["availability"] != "AVAILABLE":
            continue
        if plugin["installed"]:
            rows.append(_enabled_offer("plugin.enabled", key, plugin["name"], profile, plugin))
            rows.append(
                _offer(
                    "plugin.uninstall",
                    key,
                    f"Uninstall {plugin['name']}",
                    profile,
                    _confirmation("Remove this plugin"),
                )
            )
        elif (
            plugin["marketplacePath"]
            and plugin["localSource"]
            and plugin["installPolicy"] in ("AVAILABLE", "INSTALLED_BY_DEFAULT")
        ):
            rows.append(
                _offer(
                    "plugin.install",
                    key,
                    f"Install {plugin['name']}",
                    profile,
                    action_field(
                        "marketplace",
                        "Marketplace",
                        "choice",
                        required=True,
                        choices=(plugin["marketplacePath"],),
                    ),
                    _confirmation("Install this local plugin"),
                )
            )
    rows.extend(
        _enabled_offer("app.enabled", key, app["name"], profile, app)
        for key, app in state.apps.items()
    )
    for key, server in state.mcp.items():
        if server["editable"]:
            rows.append(
                _enabled_offer("mcp.enabled", key, key, "saved provider registration", server)
            )
            rows.append(
                _offer(
                    "mcp.remove",
                    key,
                    f"Remove {key}",
                    "saved provider registration",
                    _confirmation("Remove this user registration"),
                )
            )
    return rows


def work(thread: str, state: Registry) -> list[_Args]:
    def row(kind: str, key: str, label: str, status: str, **fields: Any) -> _Args:
        return {
            "id": f"{kind}/{key}",
            "parent_id": thread,
            "kind": kind,
            "state": status,
            "label": visible_text(label),
            "native_id": key,
            **fields,
        }

    return [
        *(
            row(
                "hook",
                key,
                f"{hook['eventName']} · {hook['source']}",
                hook["trustStatus"] if hook["enabled"] else "disabled",
                event=hook["eventName"],
                source=hook["source"],
                enabled=hook["enabled"],
                trust=hook["trustStatus"],
                handler=hook["handlerType"],
                managed=hook["isManaged"],
            )
            for key, hook in state.hooks.items()
        ),
        *(
            row(
                "plugin",
                key,
                plugin["name"],
                "installed" if plugin["installed"] else "available",
                enabled=plugin["enabled"],
            )
            for key, plugin in state.plugins.items()
        ),
        *(
            row(
                "app",
                key,
                app["name"],
                "installed" if app["installed"] else "configured",
                enabled=app["enabled"],
                callable=app.get("callable"),
            )
            for key, app in state.apps.items()
        ),
        *(
            row(
                "mcp",
                key,
                key,
                "configured" if server["enabled"] else "disabled",
                enabled=server["enabled"],
            )
            for key, server in state.mcp.items()
        ),
        *(
            row(
                "mcp_runtime",
                key,
                server["name"],
                server["status"] or "unknown",
                auth=server["auth"],
                environment_id=server["environment"],
                tools=server["tools"],
                resources=server["resources"],
            )
            for key, server in state.mcp_status.items()
        ),
    ]


async def _write(
    worker: CodexWorker,
    state: Registry,
    operation: str,
    edits: list[_Args],
    *,
    reload: bool,
) -> int:
    if not state.user_file or not state.user_version:
        raise UnsupportedCapability("Codex did not identify the active user config")
    ids: list[int] = []
    result = _object(
        await worker.client.request(
            "config/batchWrite",
            {
                "filePath": state.user_file,
                "expectedVersion": state.user_version,
                "edits": edits,
                "reloadUserConfig": reload,
            },
            on_result_id=ids.append,
            on_write=lambda: worker.require_permits(operation),
        )
    )
    if result["status"] != "ok" or result["filePath"] != state.user_file:
        raise ProtocolDefect("Codex did not confirm the requested user config write")
    return ids[0]


def _edit(key: str, value: object, *, strategy: str = "replace") -> _Args:
    return {"keyPath": key, "value": value, "mergeStrategy": strategy}


async def save_defaults(
    worker: CodexWorker, state: Registry, args: _Args, features: dict[str, bool]
) -> str:
    rpc = await _write(
        worker,
        state,
        "settings.defaults",
        [
            _edit(
                DEFAULT_KEYS[key], "fast" if key == "serviceTier" and value == "priority" else value
            )
            for key, value in args.items()
        ],
        reload=False,
    )
    await refresh(worker, state, features, [])
    if any(state.defaults.get(key) != value for key, value in args.items()):
        raise ProtocolDefect("Codex did not retain the requested model defaults")
    return f"codex-rpc/{rpc}"


async def _mcp_status(worker: CodexWorker, state: Registry, operation: str, ids: list[int]) -> None:
    statuses = {}
    cursor = None
    seen = set()
    while True:
        try:
            result = _object(
                await worker.client.request(
                    "mcpServerStatus/list",
                    {"threadId": worker.thread.id, "limit": 16, "cursor": cursor},
                    on_result_id=ids.append,
                    on_write=lambda: worker.require_permits(operation),
                )
            )
        except UnsupportedCapability:
            if ids:
                raise ProtocolDefect("qualification changed during MCP discovery") from None
            raise
        for server in result["data"]:
            name = _identity(server["name"])
            environment = server.get("environmentId")
            key = json.dumps([environment, name], separators=(",", ":"))
            statuses[key] = {
                "name": name,
                "environment": environment,
                "status": server.get("runtimeStatus"),
                "auth": server["authStatus"],
                "tools": len(server["tools"]),
                "resources": len(server["resources"]),
            }
        cursor = result["nextCursor"]
        if cursor is None:
            state.mcp_status = statuses
            return
        if cursor in seen:
            raise ProtocolDefect("Codex repeated the MCP status cursor")
        seen.add(cursor)


async def _register_mcp(worker: CodexWorker, state: Registry, args: _Args) -> int:
    name, url = args["name"], args["url"]
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name)
        or name == "codex_apps"
    ):
        raise InvalidAgentRequest("invalid MCP server name")
    if name in state.mcp:
        raise InvalidAgentRequest("MCP server name is already configured")
    if (
        not isinstance(url, str)
        or not url.isascii()
        or len(url) > 2048
        or any(ord(char) <= 32 for char in url)
    ):
        raise InvalidAgentRequest("invalid MCP endpoint URL")
    try:
        endpoint = urlsplit(url)
        port = endpoint.port
    except ValueError:
        raise InvalidAgentRequest("invalid MCP endpoint URL") from None
    if (
        not endpoint.hostname
        or endpoint.username is not None
        or "?" in url
        or "#" in url
        or "\\" in url
        or port == 0
        or endpoint.scheme != "https"
        and not (
            endpoint.scheme == "http" and endpoint.hostname in ("localhost", "127.0.0.1", "::1")
        )
    ):
        raise InvalidAgentRequest(
            "use HTTPS or local HTTP without URL credentials, queries, or fragments"
        )
    rpc = await _write(
        worker,
        state,
        "mcp.register",
        [_edit(_native_key("mcp_servers", name), {"url": url, "enabled": False})],
        reload=False,
    )
    result = _object(await worker.client.request("config/read", {"cwd": worker.effective["cwd"]}))
    registered = (result["config"].get("mcp_servers") or {}).get(name, {})
    if registered.get("url") != url or registered.get("enabled") is not False:
        raise ProtocolDefect("Codex did not confirm the disabled MCP HTTP registration")
    return rpc


async def apply(
    worker: CodexWorker,
    state: Registry,
    features: dict[str, bool],
    operation: str,
    target: str,
    args: _Args,
) -> str:
    # Retain the previous offer's direction. A concurrent native change must
    # invalidate that offer, never reverse what the operator selected.
    previous = next(
        row
        for row in available(worker, state)
        if row["operation"] == operation and row["target"] == target
    )
    if operation == "config.refresh":
        if args:
            raise InvalidAgentRequest("registry discovery takes no arguments")
        ids: list[int] = []
        await refresh(worker, state, features, ids)
        if not state.can_read_config:
            raise ProtocolDefect("Codex did not refresh the local configuration")
        return f"codex-rpc/{ids[-1]}"
    if operation == "mcp.refresh":
        if args != {"confirm": True} or args["confirm"] is not True:
            raise InvalidAgentRequest("MCP discovery requires confirmation")
        ids = []
        await _mcp_status(worker, state, operation, ids)
        return f"codex-rpc/{ids[-1]}"

    await refresh(worker, state, features, [])
    if previous not in available(worker, state):
        raise UnsupportedCapability("native registry target changed")
    fields = previous["forms"][0].get("fields", ())
    if set(args) != {entry["key"] for entry in fields}:
        raise InvalidAgentRequest("invalid native registry arguments")
    if operation == "mcp.register":
        rpc = await _register_mcp(worker, state, args)
        await refresh(worker, state, features, [])
        return f"codex-rpc/{rpc}"
    for entry in fields:
        value = args[entry["key"]]
        if entry["kind"] == "boolean":
            valid = type(value) is bool and (not entry.get("mustBeTrue") or value is True)
        else:
            valid = value in entry["choices"]
        if not valid:
            raise InvalidAgentRequest("invalid native registry arguments")
    if "enabled" in args and previous["current"] == ("enabled" if args["enabled"] else "disabled"):
        raise InvalidAgentRequest("this setting already has the requested value")

    ids = []
    if operation == "mcp.reload":
        reply = await worker.client.request(
            "config/mcpServer/reload",
            {},
            on_result_id=ids.append,
            on_write=lambda: worker.require_permits(operation),
        )
        if reply != {}:
            raise ProtocolDefect("Codex returned an invalid MCP reload receipt")
        state.mcp_status = {}
        return f"codex-rpc/{ids[0]}"
    if operation in ("plugin.install", "plugin.uninstall"):
        plugin = state.plugins[target]
        installing = operation == "plugin.install"
        await worker.client.request(
            "plugin/install" if installing else "plugin/uninstall",
            {"marketplacePath": plugin["marketplacePath"], "pluginName": plugin["name"]}
            if installing
            else {"pluginId": target},
            on_result_id=ids.append,
            on_write=lambda: worker.require_permits(operation),
        )
        await _plugins(worker, state)
        stored = state.plugins.get(target)
        if stored is None or stored["installed"] is not installing:
            raise ProtocolDefect("Codex did not confirm the plugin installation state")
        return f"codex-rpc/{ids[0]}"

    value: str | bool | None = None
    match operation:
        case "project.trust":
            value = args["trust"]
            if value == state.trust_level:
                raise InvalidAgentRequest("this project already has the requested trust")
            edit = _edit(_native_key("projects", target, ".trust_level"), value)
        case "hooks.trust":
            edit = _edit("hooks.state", {target: {"trusted_hash": args["hash"]}}, strategy="upsert")
        case "hooks.enabled":
            value = args["enabled"]
            edit = _edit("hooks.state", {target: {"enabled": value}}, strategy="upsert")
        case "plugin.enabled":
            value = args["enabled"]
            edit = _edit(_native_key("plugins", target, ".enabled"), value)
        case "app.enabled":
            value = args["enabled"]
            edit = _edit(_native_key("apps", target, ".enabled"), value)
        case "mcp.enabled":
            value = args["enabled"]
            edit = _edit(_native_key("mcp_servers", target, ".enabled"), value)
        case "mcp.remove":
            edit = _edit(_native_key("mcp_servers", target), None)
        case _:
            raise UnsupportedCapability("unknown Codex registry operation")

    rpc = await _write(
        worker,
        state,
        operation,
        [edit],
        reload=operation in ("hooks.trust", "hooks.enabled", "plugin.enabled", "app.enabled"),
    )
    await refresh(worker, state, features, [])
    match operation:
        case "project.trust":
            verified = (
                state.trust_target == target
                and state.trust_level == value
                and (state.project_loaded is None or state.project_loaded is (value == "trusted"))
            )
        case "hooks.trust":
            hook = state.hooks.get(target, {})
            verified = (
                hook.get("trustStatus") == "trusted" and hook.get("currentHash") == args["hash"]
            )
        case "hooks.enabled":
            hook = state.hooks.get(target, {})
            verified = hook.get("enabled") is value and hook.get("currentHash") == args["hash"]
        case "plugin.enabled":
            verified = state.plugins.get(target, {}).get("enabled") is value
        case "app.enabled":
            verified = state.apps.get(target, {}).get("enabled") is value
        case "mcp.enabled":
            state.mcp_status = {}
            verified = state.mcp.get(target, {}).get("enabled") is value
        case "mcp.remove":
            state.mcp_status = {}
            verified = state.can_read_config and target not in state.mcp
        case _:
            verified = False
    if not verified:
        raise ProtocolDefect("Codex did not report the requested registry state")
    return f"codex-rpc/{rpc}"
