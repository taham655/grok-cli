from __future__ import annotations

import asyncio
import os
import random
import shutil
import sys
from contextlib import suppress
from dataclasses import dataclass, field
from pprint import pformat
from textwrap import indent

from .commands import COMMAND_HELP


THINKING_WORDS = [
    "Thinking",
    "Reasoning",
    "Pondering",
    "Exploring",
    "Sketching",
    "Tracing",
    "Inspecting",
    "Mapping",
    "Composing",
    "Meandering",
    "Shaping",
    "Drafting",
]

TOOL_PARAM_PREVIEW_LIMIT = 120
MAX_TOOL_HISTORY = 5

try:  # pragma: no cover - optional dependency at runtime
    from prompt_toolkit import PromptSession
    from prompt_toolkit.application import run_in_terminal
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.document import Document
    from prompt_toolkit.formatted_text import ANSI
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.shortcuts.prompt import CompleteStyle
except ImportError:  # pragma: no cover - optional dependency at runtime
    PromptSession = None
    run_in_terminal = None
    Completer = object
    Completion = None
    Document = None
    ANSI = None
    KeyBindings = None
    CompleteStyle = None


class SlashCommandCompleter(Completer):
    def get_completions(self, document: Document, complete_event):  # type: ignore[override]
        text = document.text.lstrip()
        if not text.startswith("/") or " " in text:
            return

        for command, description in COMMAND_HELP.items():
            if command.startswith(text):
                yield Completion(
                    command,
                    start_position=-len(document.text_before_cursor.strip()),
                    display=command,
                    display_meta=description,
                )


@dataclass
class ToolCallRecord:
    name: str
    params_preview: str
    params_full: str
    expanded: bool = False


@dataclass
class TerminalUI:
    color_enabled: bool
    assistant_stream_open: bool = False
    final_output_ready: bool = False
    pending_text_parts: dict[int, str] = field(default_factory=dict)
    thinking_line_open: bool = False
    thinking_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    recent_tool_calls: list[ToolCallRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.reset = "\033[0m" if self.color_enabled else ""
        self.bold = "\033[1m" if self.color_enabled else ""
        self.dim = "\033[2m" if self.color_enabled else ""
        self.white = "\033[97m" if self.color_enabled else ""
        self.red = "\033[91m" if self.color_enabled else ""
        self.warm = "\033[38;5;215m" if self.color_enabled else ""

    @classmethod
    def build(cls) -> "TerminalUI":
        return cls(color_enabled=sys.stdout.isatty() and os.getenv("NO_COLOR") is None)

    def _style(self, text: str, *codes: str) -> str:
        if not self.color_enabled:
            return text
        return f"{''.join(codes)}{text}{self.reset}"

    def render_header(self, workspace: str, model: str) -> None:
        columns = shutil.get_terminal_size((80, 20)).columns
        width = max(60, min(columns - 4, 100))
        header_div = self._style("─" * (width - 4), self.dim)
        title_lines = [
            " ██████   ██████    ████   ██   ██      █████   ██      ██████ ",
            "██       ██   ██  ██    ██ ██  ██      ██       ██        ██   ",
            "██   ███ ██████   ██    ██ █████       ██       ██        ██   ",
            "██    ██ ██   ██  ██    ██ ██  ██      ██       ██        ██   ",
            " ██████  ██   ██   ██████  ██   ██      ██████  ███████ ██████ ",
        ]

        print()
        for line in title_lines:
            print(self._style(line, self.bold, self.white).center(width))
        print()
        print(self._style("GROK CLI", self.bold, self.white).center(width))
        print()
        print("  " + header_div)
        print(self._style(f"  workspace  {workspace}", self.dim))
        print(self._style(f"  model      openrouter:{model}", self.dim))
        print(self._style("  commands   /  /help  /compact  /reset  /exit", self.dim))
        print("  " + header_div)
        print()

    def show_commands(self) -> None:
        self._close_stream()
        print(self._style("Available commands", self.bold, self.white))
        for command, description in COMMAND_HELP.items():
            print(self._style(f"  {command:<9} {description}", self.dim))

    def system(self, message: str) -> None:
        self._close_stream()
        print(self._style(message, self.dim))

    def error(self, message: str) -> None:
        self._close_stream()
        print(self._style(message, self.red))

    def prompt_approval(self, tool_name: str, params_preview: str) -> str:
        self.prepare_for_blocking_prompt()
        print(self._style(f"Approval required for {tool_name}", self.bold, self.warm))
        if params_preview:
            for line in params_preview.splitlines():
                print(self._style(f"  {line}", self.dim))

        prompt = self._style("[y] yes  [f] yes for this folder  [n] no > ", self.bold, self.white)
        while True:
            choice = input(prompt).strip().lower()
            if choice in {"y", "yes"}:
                return "yes"
            if choice in {"f", "folder", "yes for this folder", "yes to this for this folder"}:
                return "yes_for_folder"
            if choice in {"n", "no"}:
                return "no"
            print(self._style("Please enter y, f, or n.", self.red))

    def record_tool_call(self, tool_name: str, params: object | None = None) -> None:
        params_full = self._format_tool_params_full(params)
        params_preview = self._truncate(self._flatten(params_full), TOOL_PARAM_PREVIEW_LIMIT)
        self.recent_tool_calls.append(
            ToolCallRecord(name=tool_name, params_preview=params_preview, params_full=params_full)
        )
        self.recent_tool_calls = self.recent_tool_calls[-MAX_TOOL_HISTORY:]

    def show_tool_call(self, tool_name: str, params: object | None = None) -> None:
        self.record_tool_call(tool_name, params)
        record = self.recent_tool_calls[-1]
        self._close_stream()
        if record.params_preview:
            line = f"[tool] {record.name}({record.params_preview})"
        else:
            line = f"[tool] {record.name}"
        print(self._style(line, self.dim))
        if record.params_full and record.params_full != record.params_preview:
            print(self._style("       Ctrl+O for full params", self.dim))

    def prompt(self) -> str:
        return self._style("> ", self.bold, self.white)

    def prompt_plain(self) -> str:
        return "> "

    def reset_turn_state(self) -> None:
        self.assistant_stream_open = False
        self.final_output_ready = False
        self.thinking_line_open = False
        self.pending_text_parts.clear()

    def start_thinking(self, message: str | None = None) -> None:
        if self.thinking_task is not None:
            return
        chosen_message = message or random.choice(THINKING_WORDS)
        self.thinking_task = asyncio.create_task(self._animate_thinking(chosen_message))

    async def stop_thinking(self) -> None:
        if self.thinking_task is None:
            return

        task = self.thinking_task
        self.thinking_task = None
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

        if self.thinking_line_open:
            sys.stdout.write("\r\033[2K")
            sys.stdout.flush()
            self.thinking_line_open = False

    def mark_final_output(self) -> None:
        self.final_output_ready = True
        buffered = "".join(self.pending_text_parts[idx] for idx in sorted(self.pending_text_parts))
        if buffered:
            self.write_assistant(buffered)
            self.pending_text_parts.clear()

    def add_text_part(self, index: int, content: str) -> None:
        if not content:
            return
        if self.final_output_ready:
            self.write_assistant(content)
            return
        self.pending_text_parts[index] = self.pending_text_parts.get(index, "") + content

    def add_text_delta(self, index: int, delta: str) -> None:
        if not delta:
            return
        if self.final_output_ready:
            self.write_assistant(delta)
            return
        self.pending_text_parts[index] = self.pending_text_parts.get(index, "") + delta

    def write_assistant(self, text: str) -> None:
        if not text:
            return
        self._clear_thinking_line()
        if not self.assistant_stream_open:
            sys.stdout.write(f"\n{self._style('GROK CLI', self.bold, self.white)}  ")
            self.assistant_stream_open = True
        sys.stdout.write(text)
        sys.stdout.flush()

    def finish_turn(self) -> None:
        self._close_stream()
        self.reset_turn_state()

    def prepare_for_blocking_prompt(self) -> None:
        if self.thinking_task is not None:
            self.thinking_task.cancel()
            self.thinking_task = None
        self._close_stream()

    def _close_stream(self) -> None:
        self._clear_thinking_line()
        if self.assistant_stream_open:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self.assistant_stream_open = False

    async def _animate_thinking(self, message: str) -> None:
        frames = ["[    ]", "[=   ]", "[==  ]", "[=== ]", "[ ===]", "[  ==]", "[   =]"]
        index = 0

        while True:
            frame = frames[index % len(frames)]
            line = self._style(f"{frame} {message}...", self.warm, self.bold)
            sys.stdout.write(f"\r\033[2K{line}")
            sys.stdout.flush()
            self.thinking_line_open = True
            index += 1
            await asyncio.sleep(0.12)

    def _clear_thinking_line(self) -> None:
        if self.thinking_line_open:
            sys.stdout.write("\r\033[2K")
            sys.stdout.flush()
            self.thinking_line_open = False

    def reveal_latest_tool_call(self) -> None:
        if not self.recent_tool_calls:
            return

        record = self.recent_tool_calls[-1]
        if not record.params_full or record.expanded:
            return

        record.expanded = True
        self._close_stream()
        print(self._style(f"       full params for {record.name}:", self.dim))
        print(self._style(indent(record.params_full, "         "), self.dim))

    def _format_tool_params_full(self, params: object | None) -> str:
        if params is None:
            return ""

        if isinstance(params, str):
            return params

        return pformat(params, compact=False, width=88, sort_dicts=False)

    def _truncate(self, text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        return text[: limit - 3] + "..."

    def _flatten(self, text: str) -> str:
        return " ".join(text.split())


def build_prompt_session(ui: TerminalUI):
    if PromptSession is None or ANSI is None or CompleteStyle is None or KeyBindings is None or run_in_terminal is None:
        return None

    bindings = KeyBindings()

    @bindings.add("c-o")
    def _(event) -> None:
        if not ui.recent_tool_calls:
            return
        event.app.create_background_task(run_in_terminal(ui.reveal_latest_tool_call))

    return PromptSession(
        completer=SlashCommandCompleter(),
        complete_while_typing=True,
        complete_style=CompleteStyle.COLUMN,
        reserve_space_for_menu=6,
        message=ANSI(ui.prompt()),
        key_bindings=bindings,
    )
