"""The live tmux pane for a managed worker."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

from prompt_toolkit import PromptSession
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.patch_stdout import patch_stdout
from wcwidth import iter_graphemes

from ._review_items import visible_text
from ._worker_review import ReviewInputs, segment_units

type Interaction = Literal["approval", "question"]


@dataclass
class _Prompt:
    id: str
    kind: Interaction
    message: str
    instructions: str
    accepts: Callable[[str], bool]
    answer: asyncio.Future[str]


class WorkerTerminal:
    def __init__(self, submit: Callable[[str], None], interrupt: Callable[[], None]) -> None:
        self._prompts: list[_Prompt] = []
        self._editor: ReviewInputs | None = None
        self._caret = 0
        self._later = ""
        typing = Condition(lambda: not self._prompts)
        keys = KeyBindings()

        @keys.add("c-c", eager=True)
        def _interrupt(event: KeyPressEvent) -> None:
            if self._prompts:
                event.current_buffer.reset()
            interrupt()

        @keys.add("enter", eager=True)
        def _submit(event: KeyPressEvent) -> None:
            if not self._prompts:
                submit("direct")
                return
            buffer = event.current_buffer
            text = buffer.text
            buffer.reset()
            if not self.answer(self._prompts[0].id, text):
                self.show(self._prompts[0].instructions)

        @keys.add("tab", filter=typing, eager=True)
        def _queue(event: KeyPressEvent) -> None:
            submit("queue")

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
        number = 0
        for unit in units:
            if not isinstance(unit, str):
                number += 1
                unit = f"[{number}]"
            display.append(unit)
        position = sum(len(part) for part in display[: self._caret])
        text = "".join(display)
        if self._later:
            text += f"  · local text: {self._later}"
            if self._editor and self._editor.claimed():
                position = len(text)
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
    def pending_interaction(self) -> dict[str, str] | None:
        if self._prompts and not self._prompts[0].answer.done():
            prompt = self._prompts[0]
            return {
                "id": prompt.id,
                "kind": prompt.kind,
                "message": visible_text(prompt.message),
                "instructions": visible_text(prompt.instructions),
            }
        return None

    def answer(self, interaction: str, text: str) -> bool:
        if not self._prompts:
            return False
        prompt = self._prompts[0]
        if prompt.id != interaction or prompt.answer.done() or not prompt.accepts(text):
            return False
        prompt.answer.set_result(text)
        return True

    def _label(self) -> str:
        if not self._prompts:
            return "> "
        return "approve> " if self._prompts[0].kind == "approval" else "answer> "

    def show(self, message: str) -> None:
        print(visible_text(message), flush=True)

    def _show_prompt(self) -> None:
        if self._prompts:
            prompt = self._prompts[0]
            self.show(f"{prompt.message}\n{prompt.instructions}")
        self._input.app.invalidate()

    async def ask(
        self,
        kind: Interaction,
        message: str,
        instructions: str,
        accepts: Callable[[str], bool],
    ) -> str:
        prompt = _Prompt(
            str(uuid4()),
            kind,
            message,
            instructions,
            accepts,
            asyncio.get_running_loop().create_future(),
        )
        self._prompts.append(prompt)
        if len(self._prompts) == 1:
            self._input.default_buffer.reset()
            self._show_prompt()
        try:
            return await prompt.answer
        finally:
            active = self._prompts[0] is prompt
            self._prompts.remove(prompt)
            if active:
                self._input.default_buffer.reset()
                self._show_prompt()
                self.changed()

    async def approve(self, message: str) -> bool:
        answer = await self.ask(
            "approval", message, "type allow or deny.", lambda text: text in ("allow", "deny")
        )
        return answer == "allow"

    async def run(self) -> None:
        with patch_stdout():
            self.show("worker ready. enter to send · tab to queue · ctrl-c to interrupt")
            self.changed()
            await self._input.prompt_async(default=self._input.default_buffer.document)
