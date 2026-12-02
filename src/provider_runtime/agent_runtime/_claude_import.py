"""Verify the user-wide destinations in Claude's own noninteractive import plan."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from uuid import UUID

from .errors import (
    AgentRuntimeError,
    IncompleteNativeAction,
    ProtocolDefect,
    SdkUnavailable,
    UnsupportedCapability,
)

if TYPE_CHECKING:
    from ._worker_claude import ClaudeWorker


def account_paths(worker: ClaudeWorker) -> tuple[Path, Path]:
    env = worker.client.options.env
    directory = env.get("CLAUDE_CONFIG_DIR", os.environ.get("CLAUDE_CONFIG_DIR"))
    home = Path(env.get("HOME") or Path.home())
    if directory:
        account = Path(directory)
        return account, account / ".claude.json"
    return home / ".claude", home / ".claude.json"


def changed_digest(report: str, given: str) -> str | None:
    match = re.match(
        rf"Refusing: the config on disk no longer matches the preview this digest came from "
        rf"\(given `{re.escape(given)}`, current scan is `([0-9a-f]{{32}})`\)\.",
        report,
    )
    return match[1] if match else None


async def dry_run(worker: ClaudeWorker, source: str) -> tuple[str, str | None, str]:
    # Without an expected digest Claude may start a model turn. Its explicit
    # read-only comparison reports the current digest on a mismatch.
    probe = "0" * 32
    options = worker.client.options

    async def compare(digest: str) -> tuple[str, str]:
        if (
            not worker.connected
            or not worker.permits("claude.import.preview")
            or options.cli_path is None
        ):
            raise UnsupportedCapability("Claude did not qualify this import preview")
        try:
            result = await asyncio.to_thread(
                subprocess.run,
                [
                    str(options.cli_path),
                    "-p",
                    "--safe-mode",
                    "--no-session-persistence",
                    "--output-format",
                    "json",
                    f"/import {source} --dry-run --yes={digest}",
                ],
                cwd=worker.cwd,
                env={**os.environ, **options.env, "NO_COLOR": "1"},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=30,
                check=True,
            )
        except subprocess.TimeoutExpired:
            raise SdkUnavailable("Claude’s local import scan timed out") from None
        except (OSError, subprocess.SubprocessError):
            raise SdkUnavailable("Claude could not read the local import plan") from None
        try:
            reply = json.loads(result.stdout)
            identifier = reply["uuid"]
            if (
                reply.get("type") != "result"
                or reply.get("subtype") != "success"
                or reply.get("is_error") is not False
                or reply.get("local_command") != "import"
                or any(
                    reply.get(k) != 0 for k in ("num_turns", "duration_api_ms", "total_cost_usd")
                )
                or not isinstance(identifier, str)
                or str(UUID(identifier)) != identifier
                or not isinstance(reply.get("result"), str)
            ):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise ProtocolDefect("Claude did not confirm a local, zero-turn import scan") from None
        return identifier, reply["result"]

    identifier, report = await compare(probe)
    if report == "No importable agent config found.":
        return identifier, None, report
    if report.startswith("Dry run — would import "):
        # Even a matching all-zero digest needs positive proof that this CLI
        # checks the supplied value. A different digest must name the real one.
        probe = "f" * 32
        identifier, report = await compare(probe)
    digest = changed_digest(report, probe)
    if digest is None:
        raise ProtocolDefect("Claude did not provide a local import scan")
    identifier, report = await compare(digest)
    if changed_digest(report, digest):
        raise AgentRuntimeError(
            "The source changed. Preview the import again", code="import_source_changed"
        )
    return identifier, digest, report


class Preview(NamedTuple):
    source: str
    digest: str
    label: str
    account: Path
    config_file: Path
    destinations: tuple[tuple[Path, Path], ...]
    review_id: str
    planned_items: int
    receipts: tuple[str, ...]

    def destinations_match(self) -> bool:
        try:
            return all(logical.resolve() == reviewed for logical, reviewed in self.destinations)
        except (OSError, RuntimeError):
            return False

    def confirm(self, identifier: str, report: str) -> None:
        lines = report.splitlines()
        header = re.fullmatch(r"Imported ([0-9]+) items?:", lines[0]) if lines else None
        if not header:
            raise ProtocolDefect("Claude did not confirm the import. Check the native report")
        effects = []
        for line in lines[1:]:
            effect = line.strip()
            if (
                not effect
                or effect.startswith("⚠")
                or effect
                == ("Run /import-to-claude-code to finish the unmapped items interactively.")
            ):
                continue
            if not effect.startswith(("✓ ", "✗ ", "- skipped ")):
                raise ProtocolDefect("Claude returned an unrecognized import result")
            effects.append(effect)
        helper = self.account / "skills" / "import-to-claude-code" / "SKILL.md"
        confirmed = [effect for effect in effects if effect.startswith("✓ ")]
        item_count = sum(effect != f"✓ wrote `{helper}`" for effect in confirmed)
        if item_count != int(header[1]):
            raise ProtocolDefect("Claude’s import count disagreed with its item receipts")
        if item_count != self.planned_items or sorted(effects) != sorted(self.receipts):
            raise IncompleteNativeAction(identifier, partial=bool(confirmed))


def reviewed_plan(
    source: str, digest: str, plan: str, account: Path, config_file: Path
) -> Preview | None:
    lines = plan.splitlines()
    count = re.fullmatch(r"Dry run — would import ([0-9]+) items?:", lines[0]) if lines else None
    if count is None:
        raise UnsupportedCapability("The native scan changed. Preview the import again")
    helper = account / "skills" / "import-to-claude-code" / "SKILL.md"
    paths: list[Path] = []
    receipts: list[str] = []
    items = 0
    for line in lines[1:]:
        effect = line.strip()
        if not effect or effect.startswith("⚠"):
            continue
        if effect.startswith("- skipped "):
            receipts.append(effect)
            continue
        if re.fullmatch(r"✓ would add MCP server .+ \(user\)", effect):
            paths.append(config_file)
            receipts.append(effect.replace("would add ", "added ", 1))
        elif match := re.fullmatch(r"✓ would (copy|append) (.+) → `([^`]+)`", effect):
            path = Path(match[3])
            if not path.is_relative_to(account) or ".." in path.parts:
                raise UnsupportedCapability(
                    "The native plan directly selects a project destination"
                )
            paths.append(path)
            verb = "copied" if match[1] == "copy" else f"appended {match[2]}"
            receipts.append(f"✓ {verb} → `{path}`")
        elif effect == f"✓ would write `{helper}`" and helper not in paths:
            paths.append(helper)
            receipts.append(f"✓ wrote `{helper}`")
            continue
        else:
            raise UnsupportedCapability(
                "Claude did not confirm a user-wide destination for every change"
            )
        items += 1
    if items != int(count[1]):
        raise UnsupportedCapability("Claude did not confirm every destination in the import plan")
    if not paths:
        return None
    if not account.is_absolute() or not config_file.is_absolute():
        raise UnsupportedCapability("Claude did not identify the absolute account destinations")
    try:
        destinations = tuple((p, p.resolve()) for p in dict.fromkeys(paths))
    except (OSError, RuntimeError):
        raise UnsupportedCapability("Claude could not resolve an import destination") from None
    label = (
        f"Import reviewed {source} settings for {account}"
        if items
        else f"Create import follow-up skill at {helper}"
    )
    linked = [str(actual) for logical, actual in destinations if logical != actual]
    if linked:
        label += (
            f" · writes to {linked[0]}" if len(linked) == 1 else " · includes linked destinations"
        )
    reviewed = [source, digest, str(account), plan, [str(actual) for _, actual in destinations]]
    review_id = hashlib.sha256(json.dumps(reviewed, ensure_ascii=False).encode()).hexdigest()
    return Preview(
        source, digest, label, account, config_file, destinations, review_id, items, tuple(receipts)
    )
