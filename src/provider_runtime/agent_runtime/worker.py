"""Run a coding conversation in one tmux pane with one assignment slot."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import signal
import socket
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import UUID, uuid4

from ._limits import _MAX_FINAL_TEXT_BYTES
from ._review_items import bounded_page
from ._worker_review import ReviewInputs, replace_file
from .codex_app_server import CodexAppServerResponseError
from .errors import AgentRuntimeDefect, AgentRuntimeError, SessionMismatch

_BRIEF_BYTES = 32 * 1024
_WIRE_BYTES = 6 * _BRIEF_BYTES + 1024  # The private JSON hop can escape every input byte.
type JobState = Literal["answered", "failed", "interrupted", "unknown"]
type Control = Literal["steer", "interrupt"]
LAUNCH_ENVIRONMENT = (
    "SKID_MANAGED_SOCKET",
    "SKID_MANAGED_RESULTS",
    "SKID_MANAGED_PROVIDER",
    "SKID_REVIEW_THREAD",
    "SKID_REVIEW_CUTOFF",
    "SKID_REVIEW_EVIDENCE",
    "SKID_REVIEW_SETTINGS",
)


@dataclass(frozen=True)
class Outcome:
    state: JobState
    reason: str = ""
    answer: str = ""

    def __post_init__(self) -> None:
        try:
            size = len(self.answer.encode("utf-8"))
        except UnicodeError:
            size = -1
        reason = ""
        if size < 0 or "\0" in self.answer:
            reason = "invalid_final_answer"
        elif size > _MAX_FINAL_TEXT_BYTES:
            reason = "output_limit"
        elif self.state == "answered" and not self.answer.strip():
            reason = "no_final_answer"
        if reason:
            object.__setattr__(self, "answer", "")
            if self.state == "answered":
                object.__setattr__(self, "state", "failed")
                object.__setattr__(self, "reason", reason)


class Provider(Protocol):
    @property
    def connected(self) -> bool: ...
    def busy(self) -> bool: ...
    @property
    def thread_id(self) -> str: ...
    @property
    def root_id(self) -> str | None: ...
    async def capture_settings(self) -> dict[str, Any]: ...
    async def page(self, cursor: str) -> dict[str, Any]: ...
    async def run(self, text: str, admitted: Callable[[str], None]) -> Outcome: ...
    async def steer(self, text: str, action: str) -> str | None: ...
    async def interrupt(self, expected: str | None = None) -> None: ...


class Worker:
    def __init__(self, results: Path) -> None:
        from ._worker_terminal import WorkerTerminal

        self.results = results
        self.terminal = WorkerTerminal(self.input, self.interrupt)
        self.provider: Provider
        self.turn: asyncio.Task[None] | None = None
        self.controls: dict[Control, asyncio.Task[None]] = {}
        self.job: str | None = None
        self.inputs: ReviewInputs
        self.review_actions: list[str] = []
        self.queue_wake: asyncio.TimerHandle | None = None
        self.rollover: tuple[str, str, float] | None = None
        self.review_changed: dict[str, asyncio.Event] = {}
        self.fenced: set[str] = set()
        self.finished = asyncio.Event()
        self.root_done = asyncio.Event()
        self.closed = asyncio.Event()

    async def serve(self, path: Path, provider: Provider) -> None:
        self.provider = provider
        self.inputs = ReviewInputs(self.results / f"{path.name}.review")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(path))
            try:
                path.chmod(0o600)
                async with await asyncio.start_unix_server(
                    self.request, sock=listener, limit=_WIRE_BYTES
                ) as server:
                    terminal = asyncio.create_task(self.terminal.run())
                    closed = asyncio.create_task(self.closed.wait())
                    tasks = (terminal, closed)
                    try:
                        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        if terminal in done:
                            terminal.result()
                    finally:
                        server.close()
                        all_tasks = [*tasks, *self.controls.values()]
                        if self.turn is not None:
                            all_tasks.append(self.turn)
                        for task in all_tasks:
                            task.cancel()
                        await asyncio.gather(*all_tasks, return_exceptions=True)
                        self.finished.set()
            finally:
                if self.queue_wake:
                    self.queue_wake.cancel()
                path.unlink(missing_ok=True)

    def input(self, text: str) -> None:
        state = self.enter(text)
        if state != "accepted":
            self.terminal.show(f"input refused · {state}")

    def enter(self, text: str, job: str | None = None) -> str:
        if not _valid_brief(text):
            return "invalid_input"
        if (
            not self.provider.connected
            or self.closed.is_set()
            or (job is not None and job in self.fenced)
        ):
            return "unavailable"
        idle = self.turn is None
        self._drain_queue()
        if idle and self.turn is not None:
            return "busy"
        if self.terminal.interaction:
            return "dialog"
        if self.controls:
            return "busy"
        if self.turn is not None:
            if job is not None:
                return "busy"
            self.controls["steer"] = asyncio.create_task(
                self._control("steer", lambda: self.provider.steer(text, str(uuid4())))
            )
            return "accepted"
        if self.provider.busy():
            return "busy"
        self.job = job
        self.finished = asyncio.Event()
        self.turn = asyncio.create_task(self._turn(text))
        return "accepted"

    def interrupt(self) -> None:
        if (
            self.provider.connected
            and "interrupt" not in self.controls
            and (self.turn is not None or self.provider.busy())
        ):
            self.controls["interrupt"] = asyncio.create_task(
                self._control("interrupt", self.provider.interrupt)
            )

    async def _control(self, name: Control, operation: Callable[[], Awaitable[str | None]]) -> None:
        try:
            result = await operation()
            if name == "steer" and result is None:
                self.terminal.show("steer refused · the turn ended")
        except (AgentRuntimeError, AgentRuntimeDefect, OSError, TimeoutError):
            self.terminal.show("provider control unconfirmed")
        finally:
            del self.controls[name]
            self._drain_queue()

    def _record(self, action: str, state: str, *, root: str = "", reason: str = "") -> None:
        self.inputs.settle(action, state, root=root, reason=reason)
        if state in ("accepted", "steered") and self.inputs.entries[action].get("want_result"):
            self.review_actions.append(action)
        if event := self.review_changed.get(action):
            event.set()

    def _drain_queue(self) -> None:
        if self.queue_wake:
            self.queue_wake.cancel()
            self.queue_wake = None
        if self.turn is not None or self.controls or self.closed.is_set():
            return
        for action, entry in self.inputs.entries.items():
            if entry["state"] != "queued":
                continue
            if self.terminal.interaction or self.provider.busy():
                # No worker-owned turn will wake us for an unsolicited provider root.
                self.queue_wake = asyncio.get_running_loop().call_later(0.25, self._drain_queue)
                return
            if not self.provider.connected or entry["thread"] != self.provider.thread_id:
                self._record(action, "refused", reason="target_changed")
                continue
            text = entry["payload"]
            self._record(action, "claimed")  # custody persists through provider admission
            self.finished = asyncio.Event()
            self.turn = asyncio.create_task(self._turn(text, action))
            return

    async def _review_steer(self, text: str, action: str, deadline: float) -> None:
        try:
            root = await self.provider.steer(text, action)
            if root:
                self._record(action, "steered", root=root)
            elif deadline and self.turn is not None:
                # A refusal can precede the native completion notification. The
                # owning turn publishes release before waiting on this control.
                try:
                    async with asyncio.timeout_at(deadline):
                        await self.root_done.wait()
                except TimeoutError:
                    self._record(action, "refused", reason="turn_ended")
                else:
                    self.rollover = (action, text, deadline)
            else:
                self._record(action, "refused", reason="turn_ended")
        except (AgentRuntimeError, AgentRuntimeDefect, OSError, TimeoutError):
            self._record(action, "unknown")
        finally:
            self.controls.pop("steer")
            self._drain_queue()

    async def _review_input(self, request: dict[str, Any]) -> dict[str, Any]:
        action, mode = request["action_id"], request["mode"]
        self._drain_queue()
        entry, fresh = self.inputs.reserve(request)
        if not fresh:
            return self.inputs.receipt(entry)
        if (
            request["thread"] != self.provider.thread_id
            or not self.provider.connected
            or self.closed.is_set()
        ):
            self._record(action, "refused", reason="target_changed")
        elif mode == "queue":
            self._drain_queue()
            return {"state": "queued"}
        elif self.terminal.interaction:
            self._record(action, "refused", reason="dialog")
        elif mode == "insert":
            if self.terminal.insert(request.get("editor_revision", -1), request["brief"]):
                self._record(action, "inserted")
            else:
                self._record(action, "refused", reason="editor_changed")
        elif self.controls or (self.turn is None and self.provider.busy()):
            self._record(action, "refused", reason="busy")
        else:
            event = self.review_changed[action] = asyncio.Event()
            if self.turn is None:
                self.finished = asyncio.Event()
                self.turn = asyncio.create_task(self._turn(request["brief"], action))
            else:
                self.controls["steer"] = asyncio.create_task(
                    self._review_steer(
                        request["brief"], action, asyncio.get_running_loop().time() + 25
                    )
                )
            try:
                async with asyncio.timeout(25):
                    await event.wait()
            except TimeoutError:
                pass
            finally:
                self.review_changed.pop(action)
        return self.inputs.receipt(entry)

    async def _turn(self, text: str, action: str | None = None) -> None:
        job = self.job
        self.root_done = asyncio.Event()
        try:
            self.terminal.show("working…")
            try:

                def admitted(root: str) -> None:
                    if action and self.inputs.entries[action]["state"] == "claimed":
                        self._record(action, "accepted", root=root)

                outcome = (
                    await self.provider.run(text, admitted)
                    if self.provider.connected
                    else Outcome("failed", "unavailable")
                )
            except (AgentRuntimeError, AgentRuntimeDefect, OSError):
                outcome = Outcome("unknown", "provider_lost")
                self.closed.set()
            self.root_done.set()
            if action and self.inputs.entries[action]["state"] == "claimed":
                if outcome.reason in ("busy", "provider_refused", "unavailable"):
                    self._record(action, "refused", reason=outcome.reason)
                else:
                    self._record(action, "unknown")
            if steer := self.controls.get("steer"):
                await asyncio.shield(steer)
            for review_action in self.review_actions:
                _seal(self.results / f"review-{review_action}.result", outcome)
            if job is not None:
                _seal(self.results / f"{job}.result", outcome)
            if outcome.answer:
                self.terminal.show(outcome.answer)
            if outcome.state != "answered":
                self.terminal.show(
                    f"{outcome.state} · {outcome.reason}" if outcome.reason else outcome.state
                )
        except Exception:
            self.terminal.show("worker stopped · result unavailable")
            self.closed.set()
        finally:
            self.root_done.set()
            self.turn = None
            self.job = None
            self.review_actions.clear()
            self.finished.set()
            self._drain_queue()
            if self.rollover:
                pending, brief, deadline = self.rollover
                self.rollover = None
                if (
                    asyncio.get_running_loop().time() >= deadline
                    or self.closed.is_set()
                    or not self.provider.connected
                    or self.terminal.interaction
                    or self.controls
                    or self.provider.thread_id != self.inputs.entries[pending]["thread"]
                ):
                    self._record(pending, "refused", reason="turn_ended")
                elif self.turn is not None:
                    self.controls["steer"] = asyncio.create_task(
                        self._review_steer(brief, pending, 0)
                    )
                elif not self.provider.busy():
                    self.finished = asyncio.Event()
                    self.turn = asyncio.create_task(self._turn(brief, pending))
                else:
                    self._record(pending, "refused", reason="busy")

    async def request(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(5):
                request = json.loads(await reader.readline())
            if not isinstance(request, dict):
                return
            match request:
                case {"op": op} if op in ("status", "review-controls") and request.keys() == {"op"}:
                    interaction = self.terminal.interaction
                    state = (
                        "unavailable"
                        if not self.provider.connected
                        else "needs-input"
                        if interaction
                        else "working"
                        if self.turn is not None or self.controls or self.provider.busy()
                        else "idle"
                    )
                    response = {"state": state, "draft": self.terminal.draft}
                    if interaction:
                        response["interaction"] = interaction
                    if op == "review-controls":
                        modes = []
                        if state != "unavailable":
                            modes.append("queue")
                            if not interaction:
                                modes.append("insert")
                                if not self.controls and (
                                    self.turn is not None or not self.provider.busy()
                                ):
                                    modes.append("direct")
                        response.update(
                            thread=self.provider.thread_id,
                            current_root=self.provider.root_id or "",
                            available_modes=modes,
                            editor_revision=self.terminal.revision,
                        )
                case {
                    "op": "review-input",
                    "action_id": str(action),
                    "thread": str(),
                    "mode": mode,
                    "brief": str(brief),
                } if (
                    not request.keys()
                    - {
                        "op",
                        "action_id",
                        "thread",
                        "mode",
                        "brief",
                        "observed_root",
                        "editor_revision",
                        "want_result",
                    }
                    and _valid_uuid(action)
                    and _valid_brief(brief)
                    and isinstance(request.get("want_result", False), bool)
                    and mode in ("insert", "direct", "queue")
                ):
                    response = await self._review_input(request)
                case {"op": op, "action_id": str(action), "thread": str(thread)} if op in (
                    "review-receipt",
                    "review-stop",
                ) and _valid_uuid(action):
                    entry = self.inputs.entries.get(action)
                    if entry is None:
                        response = {"state": "missing"}
                    elif thread != entry["thread"]:
                        response = {"state": "refused", "reason": "target_changed"}
                    elif op == "review-receipt":
                        response = self.inputs.receipt(entry)
                    elif (
                        self.turn is not None
                        and request.get("observed_root")
                        and request["observed_root"]
                        == entry.get("actual_root")
                        == self.provider.root_id
                        and thread == self.provider.thread_id
                        and "interrupt" not in self.controls
                    ):
                        stop = asyncio.create_task(
                            self.provider.interrupt(request["observed_root"])
                        )
                        self.controls["interrupt"] = stop
                        try:
                            await stop
                            response = {"state": "stopped"}
                        except ValueError:
                            response = {"state": "refused", "reason": "turn_ended"}
                        except (AgentRuntimeError, AgentRuntimeDefect, OSError, TimeoutError):
                            response = {"state": "unknown"}
                        finally:
                            self.controls.pop("interrupt")
                            self._drain_queue()
                    else:
                        response = {"state": "refused", "reason": "turn_ended"}
                case {"op": "review_page"} if not request.keys() - {"op", "cursor", "thread"}:
                    thread = self.provider.thread_id
                    if request.get("thread", thread) != thread:
                        response = {"state": "changed"}
                    else:
                        try:
                            response = await bounded_page(
                                self.provider.page, request.get("cursor", "")
                            )
                            response["thread"] = thread
                            response.update(await self.provider.capture_settings())
                            if len(json.dumps(response, ensure_ascii=False).encode()) > 1024 * 1024:
                                response = {"state": "oversize"}
                        except SessionMismatch:
                            response = {"state": "changed"}
                        except (
                            AgentRuntimeError,
                            AgentRuntimeDefect,
                            CodexAppServerResponseError,
                            ValueError,
                            OSError,
                        ):
                            response = {"state": "unavailable"}
                case {"op": "submit", "job_id": str(job), "brief": str(brief)} if (
                    request.keys() == {"op", "job_id", "brief"}
                    and _valid_uuid(job)
                    and _valid_brief(brief)
                ):
                    state = self.enter(brief, job)
                    response = (
                        {"state": "accepted"}
                        if state == "accepted"
                        else {
                            "state": "failed",
                            "reason": "busy" if state == "dialog" else state,
                        }
                    )
                case {"op": "peer", "brief": str(brief)} if request.keys() == {
                    "op",
                    "brief",
                } and _valid_brief(brief):
                    state = "draft" if self.terminal.draft else self.enter(brief)
                    response = (
                        {"state": "accepted"}
                        if state == "accepted"
                        else {
                            "state": "failed",
                            "reason": state if state in ("draft", "dialog") else "unknown",
                        }
                    )
                case {"op": "wait", "job_id": str(job)} if request.keys() == {
                    "op",
                    "job_id",
                } and _valid_uuid(job):
                    path = self.results / f"{job}.result"
                    if self.job == job:
                        finished = asyncio.create_task(self.finished.wait())
                        disconnect = asyncio.create_task(reader.read(1))
                        try:
                            await asyncio.wait(
                                (finished, disconnect), return_when=asyncio.FIRST_COMPLETED
                            )
                            if disconnect.done():
                                return
                        finally:
                            finished.cancel()
                            disconnect.cancel()
                            await asyncio.gather(finished, disconnect, return_exceptions=True)
                    if path.is_file():
                        response = {"state": "ready"}
                    else:
                        # A crash can leave a submit in another socket's receive
                        # buffer. The missing observation must fence that input.
                        self.fenced.add(job)
                        response = {"state": "missing"}
                case _:
                    return
            writer.write(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")
            await writer.drain()
        except (ValueError, TimeoutError, OSError):
            return
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass


def _valid_uuid(value: str) -> bool:
    try:
        return value == str(UUID(value))
    except ValueError:
        return False


def _valid_brief(brief: str) -> bool:
    return bool(brief) and "\0" not in brief and len(brief.encode("utf-8")) <= _BRIEF_BYTES


def _seal(path: Path, outcome: Outcome) -> None:
    answer = outcome.answer.encode("utf-8")
    header = {
        "state": outcome.state,
        "length": len(answer),
        "sha256": hashlib.sha256(answer).hexdigest(),
        **({"reason": outcome.reason} if outcome.reason else {}),
    }
    replace_file(path, json.dumps(header, separators=(",", ":")).encode() + b"\n", answer)


async def _run(options: argparse.Namespace) -> None:
    if (
        len(
            {
                bool(os.getenv(key))
                for key in (
                    "SKID_REVIEW_THREAD",
                    "SKID_REVIEW_CUTOFF",
                    "SKID_REVIEW_EVIDENCE",
                    "SKID_REVIEW_SETTINGS",
                )
            }
        )
        != 1
    ):
        raise ValueError("an inclusive fork requires a source thread and a cutoff")
    worker = Worker(options.results)
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGHUP, signal.SIGTERM):
        loop.add_signal_handler(signum, worker.closed.set)
    command = options.executable or shutil.which(options.provider)
    if not command:
        raise FileNotFoundError
    if options.provider == "codex":
        from ._worker_codex import CodexWorker

        async with CodexWorker.open(
            Path(command),
            Path.cwd(),
            worker.terminal,
            options.model,
            options.effort,
            options.approval_policy,
            options.sandbox,
        ) as provider:
            await worker.serve(options.socket, provider)
    else:
        from ._worker_claude import ClaudeWorker

        async with ClaudeWorker.open(
            Path(command),
            Path.cwd(),
            worker.terminal,
            options.model,
            options.effort,
            options.permission_mode,
        ) as provider:
            await worker.serve(options.socket, provider)


def main() -> None:
    parser = argparse.ArgumentParser(description="run one managed coding conversation")
    parser.add_argument("provider", choices=("codex", "claude"))
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--executable")
    parser.add_argument("--model")
    parser.add_argument("--effort")
    parser.add_argument("--permission-mode")
    parser.add_argument("--approval-policy")
    parser.add_argument("--sandbox")
    options = parser.parse_args()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("attach a terminal to start a worker")
    if options.provider == "codex" and options.permission_mode:
        parser.error("--permission-mode applies to claude")
    if options.provider == "claude" and (options.sandbox or options.approval_policy):
        parser.error("--sandbox and --approval-policy apply to codex")
    try:
        asyncio.run(_run(options))
    except SessionMismatch:
        # Only a proven historical refusal before readiness earns this marker.
        replace_file(options.results / f"launch-{options.socket.name}.failed", b"refused\n")
        print("worker unavailable · historical source changed", file=sys.stderr)
        raise SystemExit(1) from None
    except (EOFError, KeyboardInterrupt):
        return
    except (AgentRuntimeError, AgentRuntimeDefect, ImportError, OSError, ExceptionGroup) as error:
        print(f"worker unavailable · {type(error).__name__}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
