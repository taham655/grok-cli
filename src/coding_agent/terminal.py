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

from .commands import BASE_COMMAND_HELP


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

try:  # pragma: no cover - optional dependency at runtime
    from rich.console import Console
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.spinner import Spinner
    from rich.style import Style
    from rich.text import Text
    from rich.table import Table
    from rich import box
except ImportError:  # pragma: no cover - optional dependency at runtime
    Console = None
    Live = None
    Markdown = None
    Panel = None
    Spinner = None
    Style = None
    Text = None
    Table = None
    box = None


class SlashCommandCompleter(Completer):
    def __init__(self, get_command_help) -> None:
        self.get_command_help = get_command_help

    def get_completions(self, document: Document, complete_event):  # type: ignore[override]
        text = document.text.lstrip()
        if not text.startswith("/") or " " in text:
            return

        for command, description in self.get_command_help().items():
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
    command_help: dict[str, str] = field(default_factory=lambda: dict(BASE_COMMAND_HELP))
    assistant_stream_open: bool = False
    final_output_ready: bool = False
    thinking_line_open: bool = False
    thinking_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    recent_tool_calls: list[ToolCallRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.reset = "\033[0m" if self.color_enabled else ""
        self.bold = "\033[1m" if self.color_enabled else ""
        self.dim = "\033[2m" if self.color_enabled else ""
        self.white = "\033[97m" if self.color_enabled else ""
        self.red = "\033[91m" if self.color_enabled else ""
        self.green = "\033[92m" if self.color_enabled else ""
        self.warm = "\033[38;5;215m" if self.color_enabled else ""
        self.red_bg = "\033[41m" if self.color_enabled else ""
        self.green_bg = "\033[42m" if self.color_enabled else ""
        self.console = (
            Console(
                file=sys.stdout,
                force_terminal=self.color_enabled,
                color_system="auto" if self.color_enabled else None,
                soft_wrap=True,
                highlight=False,
            )
            if Console is not None
            else None
        )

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

        # Use Rich for fancy header if available
        if self.console is not None and Panel is not None and Text is not None and Table is not None:
            self._render_rich_header(workspace, model, width)
        else:
            self._render_simple_header(workspace, model, width)

    def _render_rich_header(self, workspace: str, model: str, width: int) -> None:
        """Render header using Rich library."""
        title_lines = [
            " ██████   ██████    ████   ██   ██      █████   ██      ██████ ",
            "██       ██   ██  ██    ██ ██  ██      ██       ██        ██   ",
            "██   ███ ██████   ██    ██ █████       ██       ██        ██   ",
            "██    ██ ██   ██  ██    ██ ██  ██      ██       ██        ██   ",
            " ██████  ██   ██   ██████  ██   ██      ██████  ███████ ██████ ",
        ]

        self.console.print()

        # Print ASCII art logo
        for line in title_lines:
            self.console.print(line, style="bold white", justify="center")

        self.console.print()
        self.console.print("Grokk it", style="bold white", justify="center")
        self.console.print()

        # Create info table
        info_table = Table(
            show_header=False,
            box=box.ROUNDED,
            border_style="dim",
            padding=(0, 1),
            width=min(width, 80),
        )
        info_table.add_column("Key", style="dim")
        info_table.add_column("Value", style="white")

        info_table.add_row("📁 workspace", workspace)
        info_table.add_row("🧠 model", f"openrouter:{model}")

        self.console.print(info_table, justify="center")
        self.console.print()

        # Create commands table (vertical list)
        cmd_table = Table(
            title="⌨️  Commands",
            show_header=False,
            box=box.ROUNDED,
            border_style="dim",
            padding=(0, 1),
            width=min(width, 50),
        )
        cmd_table.add_column("Command", style="bold yellow")
        cmd_table.add_column("Description", style="dim")

        commands = [
            ("/", "Show all commands"),
            ("/help", "Help & documentation"),
            ("/skills", "List available skills"),
            ("/checkpoint", "Save checkpoint"),
            ("/revert", "Restore last checkpoint"),
            ("/compact", "Compress context"),
            ("/tokens", "Show token usage"),
            ("/reset", "Clear history"),
            ("/exit", "Quit"),
        ]
        for cmd, desc in commands:
            cmd_table.add_row(cmd, desc)

        self.console.print(cmd_table, justify="center")
        self.console.print()

    def _render_simple_header(self, workspace: str, model: str, width: int) -> None:
        """Fallback simple header without Rich."""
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
        print(self._style("  commands   /  /help  /skills  /checkpoint  /revert  /compact  /tokens  /reset  /exit", self.dim))
        print("  " + header_div)
        print()

    def show_commands(self) -> None:
        self._close_stream()
        if self.console is not None and Table is not None:
            table = Table(
                title="📋 Available Commands",
                show_header=True,
                header_style="bold cyan",
                box=box.ROUNDED,
                border_style="dim",
                padding=(0, 1),
            )
            table.add_column("Command", style="bold yellow")
            table.add_column("Description", style="white")

            for command, description in self.command_help.items():
                table.add_row(command, description)

            self.console.print(table)
        else:
            print(self._style("Available commands", self.bold, self.white))
            for command, description in self.command_help.items():
                print(self._style(f"  {command:<9} {description}", self.dim))

    def set_command_help(self, command_help: dict[str, str]) -> None:
        self.command_help = command_help

    def system(self, message: str) -> None:
        self._close_stream()
        if self.console is not None:
            self.console.print(f"[dim]ℹ {message}[/dim]")
        else:
            print(self._style(message, self.dim))

    def error(self, message: str) -> None:
        self._close_stream()
        if self.console is not None:
            self.console.print(f"[bold red]✗ {message}[/bold red]")
        else:
            print(self._style(message, self.red))

    def success(self, message: str) -> None:
        self._close_stream()
        if self.console is not None:
            self.console.print(f"[bold green]✓ {message}[/bold green]")
        else:
            print(self._style(f"✓ {message}", self.green))

    def separator(self) -> None:
        """Print a visual separator line."""
        self._close_stream()
        width = shutil.get_terminal_size((80, 20)).columns
        line_width = min(width - 4, 80)
        if self.console is not None:
            self.console.print("─" * line_width, style="dim")
        else:
            print(self._style("─" * line_width, self.dim))

    def print_input_hint(self) -> None:
        """Print a hint line before input."""
        if self.console is not None:
            self.console.print()  # Empty line for spacing

    def prompt_approval(self, tool_name: str, params_preview: str) -> str:
        self.prepare_for_blocking_prompt()
        print(self._style(f"Approval required for {tool_name}", self.bold, self.warm))
        if params_preview:
            for line in params_preview.splitlines():
                print(self._style(f"  {line}", self.dim))

        return self._prompt_approval_choice()

    def prompt_edit_approval(
        self,
        path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> str:
        """Display a colored diff for edit_file approval."""
        self.prepare_for_blocking_prompt()

        print(self._style(f"Approval required for edit_file", self.bold, self.warm))
        print(self._style(f"  file: {path}", self.dim))
        if replace_all:
            print(self._style(f"  replace_all: True", self.dim))
        print()

        # Show the diff
        self._display_diff(old_string, new_string)
        print()

        return self._prompt_approval_choice()

    def _display_diff(self, old_string: str, new_string: str) -> None:
        """Display old/new strings with red/green diff colors."""
        old_lines = old_string.splitlines()
        new_lines = new_string.splitlines()

        max_lines = 20  # Limit display

        if self.console is not None and Text is not None:
            # Use Rich for styled diff
            diff_text = Text()

            # Show removed lines (red)
            if old_lines:
                displayed = old_lines[:max_lines]
                for line in displayed:
                    diff_text.append("  - ", style="bold red")
                    diff_text.append(f"{line}\n", style="red")
                if len(old_lines) > max_lines:
                    diff_text.append(f"  ... ({len(old_lines) - max_lines} more lines removed)\n", style="dim")

            # Show added lines (green)
            if new_lines:
                displayed = new_lines[:max_lines]
                for line in displayed:
                    diff_text.append("  + ", style="bold green")
                    diff_text.append(f"{line}\n", style="green")
                if len(new_lines) > max_lines:
                    diff_text.append(f"  ... ({len(new_lines) - max_lines} more lines added)\n", style="dim")

            self.console.print(diff_text)
        else:
            # Fallback to ANSI codes
            if old_lines:
                displayed = old_lines[:max_lines]
                for line in displayed:
                    print(self._style(f"  - {line}", self.red))
                if len(old_lines) > max_lines:
                    print(self._style(f"  ... ({len(old_lines) - max_lines} more lines removed)", self.dim))

            if new_lines:
                displayed = new_lines[:max_lines]
                for line in displayed:
                    print(self._style(f"  + {line}", self.green))
                if len(new_lines) > max_lines:
                    print(self._style(f"  ... ({len(new_lines) - max_lines} more lines added)", self.dim))

    def show_diff(self, path: str, old_string: str, new_string: str) -> None:
        """Display a diff for a file edit (always shown, not for approval)."""
        self._close_stream()
        if self.console is not None:
            self.console.print(f"[dim]📝 {path}[/dim]")
        else:
            print(self._style(f"📝 {path}", self.dim))
        self._display_diff(old_string, new_string)

    def show_new_file(self, path: str, content: str) -> None:
        """Display preview of a newly created file."""
        self._close_stream()
        lines = content.splitlines()
        max_lines = 15

        if self.console is not None and Text is not None:
            self.console.print(f"[dim]📄 {path} (new file)[/dim]")
            preview = Text()
            displayed = lines[:max_lines]
            for line in displayed:
                preview.append("  + ", style="bold green")
                preview.append(f"{line}\n", style="green")
            if len(lines) > max_lines:
                preview.append(f"  ... ({len(lines) - max_lines} more lines)\n", style="dim")
            self.console.print(preview)
        else:
            print(self._style(f"📄 {path} (new file)", self.dim))
            displayed = lines[:max_lines]
            for line in displayed:
                print(self._style(f"  + {line}", self.green))
            if len(lines) > max_lines:
                print(self._style(f"  ... ({len(lines) - max_lines} more lines)", self.dim))

    def _prompt_approval_choice(self) -> str:
        """Prompt user for approval choice."""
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

    def prompt_user_question(
        self,
        question: str,
        options: list[str],
    ) -> str:
        """Display a question and get user response."""
        self.prepare_for_blocking_prompt()

        print()
        print(self._style(f"❓ {question}", self.bold, self.white))

        # If no options, just get free text input
        if not options:
            print()
            return input(self._style("> ", self.bold, self.white)).strip()

        print()

        # Display options with numbers
        for i, opt in enumerate(options, 1):
            print(self._style(f"  [{i}] {opt}", self.bold, self.warm))

        # Add "Other" option for custom input
        other_idx = len(options) + 1
        print(self._style(f"  [{other_idx}] Other", self.dim))
        print()

        prompt_text = self._style(f"Choice (1-{other_idx}) > ", self.bold, self.white)
        while True:
            choice = input(prompt_text).strip()

            # Allow typing the option text directly
            if choice in options:
                return choice

            try:
                num = int(choice)
            except ValueError:
                print(self._style(f"Enter 1-{other_idx} or type your choice.", self.red))
                continue

            if num < 1 or num > other_idx:
                print(self._style(f"Enter 1-{other_idx}.", self.red))
                continue

            if num == other_idx:
                return input(self._style("> ", self.bold, self.white)).strip()

            return options[num - 1]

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

        # Use Rich for styled tool output if available
        if self.console is not None and Text is not None:
            tool_text = Text()
            tool_text.append("⚡ ", style="yellow")
            tool_text.append(record.name, style="bold cyan")
            if record.params_preview:
                tool_text.append("(", style="dim")
                tool_text.append(record.params_preview, style="dim italic")
                tool_text.append(")", style="dim")
            self.console.print(tool_text)
            if record.params_full and record.params_full != record.params_preview:
                self.console.print("   [dim]Ctrl+O for full params[/dim]")
        else:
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

    def add_text_part(self, index: int, content: str) -> None:
        if not content:
            return
        self.write_assistant(content)

    def add_text_delta(self, index: int, delta: str) -> None:
        if not delta:
            return
        self.write_assistant(delta)

    def write_assistant(self, text: str) -> None:
        if not text:
            return
        self._clear_thinking_line()
        if not self.assistant_stream_open:
            sys.stdout.write(f"\n{self._style('GROK CLI', self.bold, self.white)}  ")
            self.assistant_stream_open = True
        sys.stdout.write(text)
        sys.stdout.flush()

    def render_assistant_markdown(self, text: str) -> None:
        if not text:
            return

        self._clear_thinking_line()
        self._close_stream()
        print(f"\n{self._style('GROK CLI', self.bold, self.white)}")
        if self.console is not None and Markdown is not None:
            self.console.print(Markdown(text, code_theme="monokai"))
        else:
            print(text)
        # Mark stream as already opened so subsequent text doesn't re-print prefix
        self.assistant_stream_open = True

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
        # Fancy spinner frames
        spinner_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        # Alternative: dots = ["⣾", "⣽", "⣻", "⢿", "⡿", "⣟", "⣯", "⣷"]
        # Alternative: arrows = ["←", "↖", "↑", "↗", "→", "↘", "↓", "↙"]
        index = 0

        while True:
            frame = spinner_frames[index % len(spinner_frames)]
            if self.color_enabled:
                line = f"\033[1;33m{frame}\033[0m \033[1;38;5;215m{message}...\033[0m"
            else:
                line = f"{frame} {message}..."
            sys.stdout.write(f"\r\033[2K{line}")
            sys.stdout.flush()
            self.thinking_line_open = True
            index += 1
            await asyncio.sleep(0.08)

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

    # Import prompt_toolkit styles for the input box
    try:
        from prompt_toolkit.styles import Style as PTStyle
        from prompt_toolkit.lexers import PygmentsLexer
    except ImportError:
        PTStyle = None
        PygmentsLexer = None

    # Create a custom style for the prompt
    custom_style = None
    if PTStyle is not None:
        custom_style = PTStyle.from_dict({
            # Input area styling
            '': '#ffffff',  # Default text color
            'prompt': '#d7875f bold',  # The > symbol
            'bottom-toolbar': 'bg:#1a1a1a #666666',
            # Completion menu
            'completion-menu': 'bg:#1a1a1a #aaaaaa',
            'completion-menu.completion': 'bg:#1a1a1a #ffffff',
            'completion-menu.completion.current': 'bg:#d7875f #000000',
            'completion-menu.meta.completion': 'bg:#1a1a1a #666666 italic',
            'completion-menu.meta.completion.current': 'bg:#d7875f #000000 italic',
            # Scrollbar
            'scrollbar.background': 'bg:#1a1a1a',
            'scrollbar.button': 'bg:#444444',
        })

    def get_toolbar():
        """Bottom toolbar with hints."""
        return [
            ('class:bottom-toolbar', ' Ctrl+C: cancel | Ctrl+D: exit | Tab: complete | /help: commands ')
        ]

    return PromptSession(
        completer=SlashCommandCompleter(lambda: ui.command_help),
        complete_while_typing=True,
        complete_style=CompleteStyle.MULTI_COLUMN,
        reserve_space_for_menu=6,
        message=[('class:prompt', '❯ ')],
        style=custom_style,
        bottom_toolbar=get_toolbar,
        key_bindings=bindings,
        multiline=False,
        wrap_lines=True,
    )


class RichInputBox:
    """A fancy input box using Rich for display."""

    def __init__(self, console: Console | None = None):
        self.console = console or (Console() if Console else None)

    def render_input_prompt(self) -> None:
        """Render a styled input area indicator."""
        if self.console is None or Panel is None or Text is None:
            print("\n> ", end="", flush=True)
            return

        # Create a subtle separator line before input
        width = shutil.get_terminal_size((80, 20)).columns
        self.console.print()
        self.console.print("─" * min(width - 4, 80), style="dim")

    def show_thinking_spinner(self, message: str = "Thinking") -> "Live | None":
        """Show an animated thinking spinner using Rich."""
        if self.console is None or Live is None or Spinner is None or Panel is None:
            return None

        spinner = Spinner("dots", text=f" {message}...", style="bold yellow")
        live = Live(
            spinner,
            console=self.console,
            refresh_per_second=10,
            transient=True,
        )
        return live


def create_rich_input_box() -> RichInputBox | None:
    """Create a RichInputBox if Rich is available."""
    if Console is None:
        return None
    return RichInputBox()
