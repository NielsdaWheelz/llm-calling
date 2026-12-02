"""The live tmux pane for a managed worker."""

from __future__ import annotations

import asyncio
from bisect import bisect_right
from collections.abc import Callable, Coroutine, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

from prompt_toolkit import PromptSession
from prompt_toolkit.application import set_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.search import stop_search
from wcwidth import iter_graphemes

from ._review_items import visible_text
from ._review_view import ReviewView
from ._worker_review import ReviewInputs, segment_units
from ._worker_terminal_focus import ReportFocus, TerminalFocus

type Interaction = Literal["approval", "question"]
_ANSWER_UNAVAILABLE = "answer not verified for this request on this provider build and profile"


@dataclass
class _Prompt:
    id: str
    kind: Interaction
    enabled: Callable[[], bool]
    message: str
    instructions: str
    accepts: Callable[[str], bool]
    answer: asyncio.Future[tuple[str, str]]
    request_id: str
    work_id: str
    choices: tuple[str, ...]
    allows_text: bool
    note_available: bool | Callable[[], bool]
    allows_skip: bool
    selected: str = ""

    @property
    def allows_note(self) -> bool:
        return self.note_available() if callable(self.note_available) else self.note_available


class WorkerTerminal:
    def __init__(
        self,
        submit: Callable[[str], None],
        control: Callable[[str], Coroutine[Any, Any, None]],
        reply: Callable[[str, str, str], Coroutine[Any, Any, None]],
    ) -> None:
        self.review_view = ReviewView()
        self.answers_enabled: Callable[[str], bool] = lambda _: False
        self._prompts: list[_Prompt] = []
        self._editor: ReviewInputs | None = None
        self._caret = 0
        self._draft_positions = [0]
        self._parked_draft: Document | None = None
        self._later = ""
        typing = Condition(lambda: not self._prompts)
        keys = KeyBindings()

        @keys.add("c-r", filter=~typing, eager=True)
        @keys.add("c-s", filter=~typing, eager=True)
        def _keep_answer_focused(event: KeyPressEvent) -> None:
            pass

        @keys.add("c-c", eager=True)
        def _interrupt(event: KeyPressEvent) -> None:
            if self._prompts:
                event.current_buffer.reset()
            event.app.create_background_task(control("interrupt"))

        @keys.add("enter", eager=True)
        def _submit(event: KeyPressEvent) -> None:
            if not self._prompts:
                submit("direct")
                return
            buffer = event.current_buffer
            text = buffer.text
            prompt = self._prompts[0]
            answer = prompt.selected or text
            if not prompt.enabled():
                self.show(_ANSWER_UNAVAILABLE)
                return
            if not answer or not prompt.accepts(answer):
                self.show(prompt.instructions)
                return
            buffer.reset()
            event.app.create_background_task(
                reply(prompt.id, answer, text if prompt.selected else "")
            )

        @keys.add(
            "tab",
            filter=Condition(lambda: bool(self._prompts) and self._prompts[0].allows_note),
            eager=True,
        )
        def _choice_note(event: KeyPressEvent) -> None:
            prompt = self._prompts[0]
            buffer = event.current_buffer
            if not prompt.selected and buffer.text in prompt.choices:
                prompt.selected = buffer.text
                buffer.reset()
                event.app.invalidate()

        @keys.add(
            "c-g",
            filter=Condition(lambda: bool(self._prompts) and self._prompts[0].allows_skip),
            eager=True,
        )
        def _skip(event: KeyPressEvent) -> None:
            if self._prompts[0].enabled():
                event.app.create_background_task(reply(self._prompts[0].id, "", ""))

        @keys.add("escape", "up", filter=typing, eager=True)
        @keys.add("s-left", filter=typing, eager=True)
        def _recall(event: KeyPressEvent) -> None:
            event.app.create_background_task(control("queue.recall"))

        @keys.add("tab", filter=typing, eager=True)
        def _queue(event: KeyPressEvent) -> None:
            submit("queue")

        # The display buffer is read-only. Its default search keys are draft text here.
        @keys.add("n", filter=typing)
        @keys.add("N", filter=typing)
        @keys.add("/", filter=typing)
        @keys.add("?", filter=typing)
        @keys.add(Keys.Any, filter=typing)
        @keys.add(Keys.BracketedPaste, filter=typing, eager=True)
        def _type(event: KeyPressEvent) -> None:
            self._insert(event.data.replace("\r\n", "\n").replace("\r", "\n"))

        @keys.add("escape", "enter", filter=typing, eager=True)
        def _newline(event: KeyPressEvent) -> None:
            self._insert("\n")

        @keys.add("backspace", filter=typing, eager=True)
        def _backspace(event: KeyPressEvent) -> None:
            if self._editor is not None and self._editor.claimed():
                self._later = "".join(list(iter_graphemes(self._later))[:-1])
                self._editor.data["ttyLater"] = self._later
                self._editor.save()
                self.changed()
            elif self._caret > 0:
                self._edit(self._caret - 1, self._caret, "", self._caret - 1)

        @keys.add("delete", filter=typing, eager=True)
        def _delete(event: KeyPressEvent) -> None:
            if self._caret < len(self._units()):
                self._edit(self._caret, self._caret + 1, "", self._caret)

        @keys.add("left", filter=typing, eager=True)
        @keys.add("c-b", filter=typing, eager=True)
        def _left(event: KeyPressEvent) -> None:
            self._caret = max(0, self._caret - 1)
            self.changed()

        @keys.add("right", filter=typing, eager=True)
        @keys.add("c-f", filter=typing, eager=True)
        def _right(event: KeyPressEvent) -> None:
            self._caret = min(len(self._units()), self._caret + 1)
            self.changed()

        @keys.add("home", filter=typing, eager=True)
        @keys.add("c-a", filter=typing, eager=True)
        def _home(event: KeyPressEvent) -> None:
            self._caret = 0
            self.changed()

        @keys.add("end", filter=typing, eager=True)
        @keys.add("c-e", filter=typing, eager=True)
        def _end(event: KeyPressEvent) -> None:
            self._caret = len(self._units())
            self.changed()

        self._input: PromptSession[str] = PromptSession(
            self._label, key_bindings=keys, multiline=True
        )
        self._input.default_buffer.read_only = typing
        self._input.default_buffer.on_cursor_position_changed += self._move_caret

    def _move_caret(self, buffer: Buffer) -> None:
        if not self._prompts and not (self._editor and self._editor.claimed()):
            self._caret = bisect_right(self._draft_positions, buffer.cursor_position) - 1

    def attach(self, editor: ReviewInputs) -> None:
        self._editor = editor
        self._later = editor.data.get("ttyLater", "")
        self._caret = len(self._units())
        self.changed()

    def _units(self) -> list[str | dict[str, Any]]:
        return segment_units(self._editor.editor["segments"]) if self._editor else []

    def _insert(self, text: str) -> None:
        if self._editor is None:
            return
        if self._editor.claimed():
            if len((self._later + text).encode()) > 32 << 10:
                self.show("local text exceeds the editor limit")
                return
            self._later += text
            self._editor.data["ttyLater"] = self._later
            self._editor.save()
            self.changed()
            return
        prefix = self._units()[: self._caret]
        # Only the trailing text run can join the first inserted grapheme.
        tail = []
        for unit in reversed(prefix):
            if not isinstance(unit, str):
                break
            tail.append(unit)
        left = "".join(reversed(tail))
        caret = self._caret - len(tail) + sum(1 for _ in iter_graphemes(left + text))
        self._edit(self._caret, self._caret, text, caret)

    def _edit(self, start: int, end: int, text: str, caret: int) -> None:
        if self._editor is None or self._editor.claimed():
            return
        try:
            self._caret = self._editor.replace(start, end, [{"text": text}], caret)
        except ValueError:
            self.show("draft exceeds the editor limit")
            return
        self._editor.save()
        self.changed()

    def changed(self, *, restored_draft: bool = False) -> None:
        if restored_draft:
            self._caret = len(self._units())
            self._parked_draft = None
        if self._prompts:
            return
        if self._later and self._editor and not self._editor.claimed() and not self.draft:
            text, self._later = self._later, ""
            self._editor.data.pop("ttyLater", None)
            self._caret = 0
            self._insert(text)
            return
        units = self._units()
        self._caret = min(self._caret, len(units))
        display = []
        positions = [0]
        number = 0
        for unit in units:
            if not isinstance(unit, str):
                number += 1
                unit = f"[{number}]"
            display.append(unit)
            positions.append(positions[-1] + len(unit))
        self._draft_positions = positions
        position = positions[self._caret]
        text = "".join(display)
        if self._later:
            text += f"  · local text: {self._later}"
            if self._editor and self._editor.claimed():
                position = len(text)
        parked, self._parked_draft = self._parked_draft, None
        # Restore the exact visible position only if it still describes this draft.
        if parked is not None and parked.text == text:
            position = parked.cursor_position
        self._input.default_buffer.set_document(Document(text, position), bypass_readonly=True)
        self._input.app.invalidate()

    @property
    def revision(self) -> int:
        return self._editor.editor["revision"] if self._editor else 0

    @property
    def draft(self) -> bool:
        return bool(self._editor and self._editor.editor["segments"])

    @property
    def interaction(self) -> Interaction | None:
        return self._prompts[0].kind if self._prompts else None

    @property
    def pending_interactions(self) -> list[dict[str, Any]]:
        return [
            {
                "id": prompt.id,
                "kind": prompt.kind,
                "message": visible_text(prompt.message),
                "instructions": visible_text(prompt.instructions),
                **({"request_id": prompt.request_id} if prompt.request_id else {}),
                **({"work_id": prompt.work_id} if prompt.work_id else {}),
                **({"choices": list(prompt.choices)} if prompt.choices else {}),
                "allows_text": prompt.allows_text,
                **({"allows_note": True} if prompt.allows_note else {}),
                **({"allows_skip": True} if prompt.allows_skip else {}),
                **({} if prompt.enabled() else {"answer_unavailable_reason": _ANSWER_UNAVAILABLE}),
            }
            for prompt in self._prompts
            if not prompt.answer.done()
        ]

    def answer(self, interaction: str, text: str, note: str = "") -> str:
        for prompt in self._prompts:
            if prompt.id == interaction and not prompt.answer.done():
                if not prompt.enabled():
                    return "unavailable"
                if note and text not in prompt.choices:
                    return "invalid"
                if note and not prompt.allows_note:
                    return "unavailable" if callable(prompt.note_available) else "invalid"
                if not (
                    (text and prompt.accepts(text))
                    or (not text and prompt.allows_skip and not note)
                ):
                    return "invalid"
                prompt.answer.set_result((text, note))
                return "recorded"
        return "changed"

    def answer_submitted(self, request_id: str) -> None:
        if self._editor is not None:
            self._editor.answer_disposition(request_id, "submitted")

    def answer_closed(self, request_id: str) -> None:
        if self._editor is not None:
            self._editor.answer_disposition(request_id, "closed")

    def _label(self) -> str:
        if not self._prompts:
            return "> "
        if self._prompts[0].selected:
            return "note> "
        return "approve> " if self._prompts[0].kind == "approval" else "answer> "

    def show(self, message: str) -> None:
        print(visible_text(message), flush=True)

    def _show_prompt(self) -> None:
        prompt = self._prompts[0]
        enabled = prompt.enabled()
        self.show(f"{prompt.message}\n{prompt.instructions if enabled else _ANSWER_UNAVAILABLE}")
        if enabled and prompt.allows_note:
            self.show("enter a choice, then tab to add a note")
        if enabled and prompt.allows_skip:
            self.show("ctrl-g to leave this question unanswered")
        self._input.app.invalidate()

    async def ask(
        self,
        kind: Interaction,
        message: str,
        instructions: str,
        accepts: Callable[[str], bool],
        *,
        operation: str,
        source_available: Callable[[], bool] | None = None,
        request_id: str = "",
        work_id: str = "",
        choices: Sequence[str] = (),
        allows_text: bool = False,
        allows_note: bool | Callable[[], bool] = False,
        allows_skip: bool = False,
        prompt_id: str = "",
    ) -> tuple[str, str]:
        prompt = _Prompt(
            prompt_id or str(uuid4()),
            kind,
            lambda: (
                self.answers_enabled(operation) and (source_available is None or source_available())
            ),
            message,
            instructions,
            accepts,
            asyncio.get_running_loop().create_future(),
            request_id,
            work_id,
            tuple(choices),
            allows_text or (kind == "question" and not choices),
            allows_note,
            allows_skip,
        )
        buffer = self._input.default_buffer
        first = not self._prompts
        if first:
            with set_app(self._input.app):
                stop_search()
            self._parked_draft = buffer.document
        self._prompts.append(prompt)
        if first:
            buffer.reset()
            self._show_prompt()
        try:
            return await prompt.answer
        finally:
            active = self._prompts[0] is prompt
            self._prompts.remove(prompt)
            if active:
                buffer.reset()
                if self._prompts:
                    self._show_prompt()
                else:
                    self.changed()

    async def run(self, report_focus: ReportFocus | None = None) -> None:
        window = self.review_view.window
        focus = TerminalFocus(window.lifetime, report_focus) if window and report_focus else None
        with patch_stdout():
            async with focus.observe(self._input.app) if focus else nullcontext():
                self.show("worker ready. enter to send · tab to queue · ctrl-c to interrupt")
                self.changed()
                await self._input.prompt_async(default=self._input.default_buffer.document)
