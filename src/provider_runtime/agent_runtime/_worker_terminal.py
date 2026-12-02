"""The live tmux pane for a managed worker."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Coroutine
from typing import Any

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


class WorkerTerminal:
    def __init__(
        self,
        submit: Callable[[str], None],
        control: Callable[[], Coroutine[Any, Any, None]],
        reply: Callable[[str, str], Coroutine[Any, Any, None]],
    ) -> None:
        self.review_view = ReviewView()
        self._approval: dict[str, Any] | None = None
        self._editor: ReviewInputs | None = None
        self._caret = 0
        self._draft_positions = [0]
        self._parked_draft: Document | None = None
        self._later = ""
        typing = Condition(lambda: self._approval is None)
        keys = KeyBindings()

        @keys.add("c-r", filter=~typing, eager=True)
        @keys.add("c-s", filter=~typing, eager=True)
        def _keep_answer_focused(event: KeyPressEvent) -> None:
            pass

        @keys.add("c-c", eager=True)
        def _interrupt(event: KeyPressEvent) -> None:
            if self._approval is not None:
                event.current_buffer.reset()
            event.app.create_background_task(control())

        @keys.add("enter", eager=True)
        def _submit(event: KeyPressEvent) -> None:
            prompt = self._approval
            if prompt is None:
                submit("direct")
                return
            answer = event.current_buffer.text
            if reason := prompt.get("answer_unavailable_reason"):
                self.show(reason)
            elif answer not in prompt["choices"]:
                self.show(prompt["instructions"])
            else:
                event.current_buffer.reset()
                event.app.create_background_task(reply(prompt["id"], answer))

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
        if self._approval is None and not (self._editor and self._editor.claimed()):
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

    def changed(self) -> None:
        if self._approval is not None:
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

    def _label(self) -> str:
        return "approve> " if self._approval else "> "

    def show(self, message: str) -> None:
        print(visible_text(message), flush=True)

    def set_approvals(self, pending: dict[str, dict[str, Any]]) -> None:
        previous = self._approval
        current = pending.get(previous["id"]) if previous else None
        current = current or next(iter(pending.values()), None)
        if current == previous:
            return
        buffer = self._input.default_buffer
        if previous is None:
            with set_app(self._input.app):
                stop_search()
            self._parked_draft = buffer.document
        if previous is None or current is None or previous["id"] != current["id"]:
            buffer.reset()
        self._approval = current
        if current is None:
            self.changed()
        else:
            description = current.get("answer_unavailable_reason") or current["instructions"]
            self.show(f"{current['message']}\n{description}")
            self._input.app.invalidate()

    async def run(self) -> None:
        with patch_stdout():
            self.show("worker ready. enter to send · tab to queue · ctrl-c to interrupt")
            self.changed()
            await self._input.prompt_async(default=self._input.default_buffer.document)
