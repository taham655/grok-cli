from __future__ import annotations

import glob as glob_module
import shutil
import subprocess
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional
from urllib.parse import parse_qs, quote_plus, unquote, urlparse
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from .background import BackgroundTaskManager

ApprovalHandler = Callable[[str, dict[str, Any]], bool]
UserQuestionHandler = Callable[[str, list[str]], str]
ToolEventHandler = Callable[[str, dict[str, str]], None]
ToolMutationHandler = Callable[[str, dict[str, Any]], None]


class DuckDuckGoResultParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._current_href: str | None = None
        self._current_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return

        attributes = dict(attrs)
        href = attributes.get("href")
        if not href:
            return

        self._current_href = href
        self._current_parts = []

    def handle_data(self, data: str) -> None:
        if self._current_href is not None:
            self._current_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or self._current_href is None:
            return

        title = " ".join(part.strip() for part in self._current_parts if part.strip()).strip()
        if title:
            self.links.append((title, self._current_href))

        self._current_href = None
        self._current_parts = []


@dataclass(frozen=True)
class WorkspaceTools:
    workspace: Path
    max_read_bytes: int
    max_search_results: int
    max_shell_output: int
    shell_timeout_seconds: int  # Default timeout (2 min)
    max_shell_timeout_seconds: int = 600  # Max timeout (10 min)
    approval_handler: ApprovalHandler | None = None
    user_question_handler: UserQuestionHandler | None = None
    tool_event_handler: ToolEventHandler | None = None
    tool_mutation_handler: ToolMutationHandler | None = None
    background_manager: "BackgroundTaskManager | None" = None

    def _resolve_path(self, path: str) -> tuple[Path | None, str | None]:
        """Resolve path safely. Returns (resolved_path, error_message)."""
        try:
            candidate = Path(path)
            resolved = (candidate if candidate.is_absolute() else self.workspace / candidate).resolve()
            if self.workspace != resolved and self.workspace not in resolved.parents:
                return None, f"ERROR: Path escapes workspace: {path}"
            return resolved, None
        except Exception as e:
            return None, f"ERROR: Invalid path '{path}': {e}"

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: Optional[int] = None,
    ) -> str:
        """Read a file or a line range from a file inside the workspace."""
        resolved, err = self._resolve_path(path)
        if err:
            return err

        try:
            text = resolved.read_text(encoding="utf-8")
        except FileNotFoundError:
            return f"ERROR: File not found: {path}"
        except PermissionError:
            return f"ERROR: Permission denied reading: {path}"
        except Exception as e:
            return f"ERROR: Could not read {path}: {e}"

        lines = text.splitlines()
        if start_line < 1:
            return "ERROR: start_line must be >= 1"
        if end_line is not None and end_line < start_line:
            return "ERROR: end_line must be >= start_line"

        start_index = start_line - 1
        end_index = end_line if end_line is not None else len(lines)
        selected = lines[start_index:end_index]

        numbered = [f"{idx}: {line}" for idx, line in enumerate(selected, start=start_line)]
        result = self._truncate_preserving_ends(
            "\n".join(numbered),
            self.max_read_bytes,
            label=f"read_file {path}",
        )
        self._emit_tool_event(
            "read_file",
            {
                "path": path,
                "summary": f"Read {path}:{start_line}-{end_line or len(lines)}",
            },
        )
        return result

    def write_file(self, path: str, content: str) -> str:
        """Write a full file inside the workspace, creating parents if needed."""
        resolved, err = self._resolve_path(path)
        if err:
            return err

        self._emit_tool_mutation("write_file", {"path": path})

        # Read old content for diff (if file exists)
        old_content = ""
        try:
            if resolved.exists():
                old_content = resolved.read_text(encoding="utf-8")
        except Exception:
            pass

        try:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(content, encoding="utf-8")
        except PermissionError:
            return f"ERROR: Permission denied writing: {path}"
        except Exception as e:
            return f"ERROR: Could not write {path}: {e}"

        self._emit_tool_event(
            "write_file",
            {
                "path": path,
                "summary": f"Wrote {path} ({len(content)} chars)",
                "old_content": old_content,
                "new_content": content,
            },
        )
        return f"Wrote {path} ({len(content)} chars)"

    def edit_file(self, path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
        """Replace exact text inside a file to support inline code edits."""
        if not old_string:
            return "ERROR: old_string must not be empty"

        if not self._request_approval(
            "edit_file",
            {
                "path": path,
                "old_string": old_string,
                "new_string": new_string,
                "replace_all": replace_all,
            },
        ):
            return "edit_file was denied by the user. Do not retry this exact edit without a new request."

        resolved, err = self._resolve_path(path)
        if err:
            return err

        self._emit_tool_mutation("edit_file", {"path": path})

        try:
            text = resolved.read_text(encoding="utf-8")
        except FileNotFoundError:
            return f"ERROR: File not found: {path}"
        except PermissionError:
            return f"ERROR: Permission denied reading: {path}"
        except Exception as e:
            return f"ERROR: Could not read {path}: {e}"

        occurrences = text.count(old_string)

        if occurrences == 0:
            return f"ERROR: old_string was not found in {path}. Read the file first to see its current contents."
        if occurrences > 1 and not replace_all:
            return f"ERROR: old_string matched {occurrences} times in {path}. Use a more specific string or set replace_all=true."

        updated = text.replace(old_string, new_string, -1 if replace_all else 1)
        try:
            resolved.write_text(updated, encoding="utf-8")
        except Exception as e:
            return f"ERROR: Could not write {path}: {e}"

        replaced = occurrences if replace_all else 1
        self._emit_tool_event(
            "edit_file",
            {
                "path": path,
                "summary": f"Edited {path} ({replaced} replacement{'s' if replaced != 1 else ''})",
                "old_string": old_string,
                "new_string": new_string,
            },
        )
        return f"Updated {path} with {replaced} replacement(s)"

    def glob_files(self, pattern: str, path: str | None = None) -> list[str] | str:
        """Return files matching a glob pattern, sorted by modification time (most recent first).

        Args:
            pattern: Glob pattern like "**/*.py" or "src/**/*.ts"
            path: Optional subdirectory to search in. Defaults to workspace root.
        """
        if path:
            search_root, err = self._resolve_path(path)
            if err:
                return err
        else:
            search_root = self.workspace

        try:
            matches = glob_module.glob(str(search_root / pattern), recursive=True)
        except Exception as e:
            return f"ERROR: Glob failed: {e}"

        # Collect files with their modification times
        files_with_mtime: list[tuple[float, str]] = []
        for match in matches:
            file_path = Path(match)
            if file_path.is_file():
                try:
                    mtime = file_path.stat().st_mtime
                    relative = str(file_path.resolve().relative_to(self.workspace))
                    files_with_mtime.append((mtime, relative))
                except (OSError, ValueError):
                    continue

        # Sort by modification time descending (most recent first)
        files_with_mtime.sort(key=lambda x: x[0], reverse=True)

        return [f[1] for f in files_with_mtime[: self.max_search_results]]

    def grep_code(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        case_sensitive: bool = False,
        context: int | None = None,
        before_context: int | None = None,
        after_context: int | None = None,
        multiline: bool = False,
        output_mode: str = "files_with_matches",
        head_limit: int = 0,
        offset: int = 0,
    ) -> str:
        """Search code with ripgrep (falls back to grep if rg unavailable).

        Args:
            pattern: Regular expression pattern to search for.
            path: File or directory to search in (defaults to workspace root).
            glob: Glob pattern to filter files (e.g., "*.py", "*.{ts,tsx}").
            case_sensitive: Whether to match case (default: False).
            context: Lines of context before and after each match (rg -C).
            before_context: Lines to show before each match (rg -B).
            after_context: Lines to show after each match (rg -A).
            multiline: Enable multiline mode where . matches newlines (rg -U).
            output_mode: "content" shows matching lines with line numbers,
                         "files_with_matches" shows only file paths (default),
                         "count" shows match counts per file.
            head_limit: Limit output to first N entries (0 = unlimited).
            offset: Skip first N entries before applying head_limit.
        """
        if path:
            search_path, err = self._resolve_path(path)
            if err:
                return err
        else:
            search_path = self.workspace

        if shutil.which("rg"):
            command = ["rg", "--no-heading", "--color", "never"]

            # Output mode
            if output_mode == "files_with_matches":
                command.append("-l")
            elif output_mode == "count":
                command.append("-c")
            else:  # content mode
                command.append("-n")

            # Case sensitivity
            if not case_sensitive:
                command.append("-i")

            # Context options (only for content mode)
            if output_mode == "content":
                if context is not None:
                    command.extend(["-C", str(context)])
                if before_context is not None:
                    command.extend(["-B", str(before_context)])
                if after_context is not None:
                    command.extend(["-A", str(after_context)])

            # Multiline mode
            if multiline:
                command.extend(["-U", "--multiline-dotall"])

            # Glob filter
            if glob:
                command.extend(["-g", glob])

            command.extend([pattern, str(search_path)])
        else:
            # Fallback to grep
            command = ["grep", "-R", "-n"]
            if not case_sensitive:
                command.append("-i")
            if output_mode == "files_with_matches":
                command.append("-l")
            elif output_mode == "count":
                command.append("-c")
            if context is not None:
                command.extend(["-C", str(context)])
            if before_context is not None:
                command.extend(["-B", str(before_context)])
            if after_context is not None:
                command.extend(["-A", str(after_context)])
            if glob:
                command.extend(["--include", glob])
            command.extend([pattern, str(search_path)])

        try:
            result = subprocess.run(
                command,
                cwd=self.workspace,
                capture_output=True,
                text=True,
                timeout=self.shell_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"ERROR: Search timed out after {self.shell_timeout_seconds}s"
        except Exception as e:
            return f"ERROR: Search failed: {e}"

        if result.returncode not in (0, 1):
            return f"ERROR: Search failed: {result.stderr.strip() or 'unknown error'}"

        output = result.stdout.strip()
        if not output:
            return "No matches found"

        lines = output.splitlines()

        # Apply offset and head_limit pagination
        if offset > 0:
            lines = lines[offset:]
        if head_limit > 0:
            lines = lines[:head_limit]

        lines = lines[: self.max_search_results]
        result_text = "\n".join(lines)
        result_text = self._truncate_preserving_ends(
            result_text,
            self.max_shell_output,
            label=f"grep_code {pattern}",
        )
        self._emit_tool_event(
            "grep_code",
            {
                "summary": f"Searched code for '{pattern}' in {path or '.'}",
            },
        )
        return result_text

    def web_search(self, query: str, max_results: int = 5) -> str:
        """Search the web with DuckDuckGo and return a small list of result titles and URLs."""
        if not query.strip():
            return "ERROR: query must not be empty"

        requested_results = max(1, min(max_results, 10, self.max_search_results))
        encoded_query = quote_plus(query)
        url = f"https://html.duckduckgo.com/html/?q={encoded_query}"
        request = Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; GROK-CLI/0.1; +https://duckduckgo.com/)"
            },
        )

        try:
            with urlopen(request, timeout=self.shell_timeout_seconds) as response:
                html = response.read().decode("utf-8", errors="replace")
        except Exception as exc:
            return f"Web search failed: {exc}"

        parser = DuckDuckGoResultParser()
        parser.feed(html)

        results: list[tuple[str, str]] = []
        seen_urls: set[str] = set()
        for title, raw_href in parser.links:
            normalized_url = self._normalize_duckduckgo_href(raw_href)
            if normalized_url is None:
                continue
            if normalized_url in seen_urls:
                continue

            seen_urls.add(normalized_url)
            results.append((title, normalized_url))
            if len(results) >= requested_results:
                break

        if not results:
            return "No web results found"

        rendered = "\n".join(
            f"{index}. {title} - {url}" for index, (title, url) in enumerate(results, start=1)
        )
        result_text = "\n".join(
            [
                f"Search query: {query}",
                f"Results shown: {len(results)}",
                rendered,
            ]
        )
        self._emit_tool_event(
            "web_search",
            {
                "summary": f"Web searched '{query}' ({len(results)} results)",
            },
        )
        return result_text

    def run_shell(self, command: str, timeout: int | None = None) -> str:
        """Run a shell command from the workspace and return truncated output.

        Args:
            command: The shell command to execute.
            timeout: Optional timeout in seconds (max 600s / 10 min).
                     Defaults to shell_timeout_seconds (120s / 2 min).
        """
        if not self._request_approval("run_shell", {"command": command, "timeout": timeout}):
            return "run_shell was denied by the user. Do not retry this exact command without a new request."

        self._emit_tool_mutation("run_shell", {"command": command, "timeout": timeout})

        # Validate and clamp timeout
        effective_timeout = self.shell_timeout_seconds
        if timeout is not None:
            effective_timeout = max(1, min(timeout, self.max_shell_timeout_seconds))

        try:
            completed = subprocess.run(
                ["bash", "-lc", command],
                cwd=self.workspace,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"ERROR: Command timed out after {effective_timeout}s. Consider using background=true for long-running commands."
        except Exception as e:
            return f"ERROR: Command failed: {e}"
        output = completed.stdout
        if completed.stderr:
            output = f"{output}\n[stderr]\n{completed.stderr}" if output else f"[stderr]\n{completed.stderr}"

        output = output.strip()
        output = self._truncate_preserving_ends(
            output or "(no output)",
            self.max_shell_output,
            label=f"run_shell {command}",
        )

        status = "success" if completed.returncode == 0 else "failure"
        result_text = "\n".join(
            [
                f"status={status}",
                f"exit_code={completed.returncode}",
                f"command={command}",
                output,
            ]
        )
        self._emit_tool_event(
            "run_shell",
            {
                "command": command,
                "summary": f"Shell command exited {completed.returncode}: {command[:80]}",
            },
        )
        return result_text

    async def run_shell_background(self, command: str, timeout: int | None = None) -> str:
        """Run a shell command in the background and return immediately.

        Args:
            command: The shell command to execute.
            timeout: Optional timeout in seconds (max 600s / 10 min).

        Returns:
            Task ID and confirmation message.
        """
        if not self._request_approval("run_shell", {"command": command, "background": True}):
            return "run_shell was denied by the user. Do not retry this exact command without a new request."

        if self.background_manager is None:
            return "Background execution not available."

        self._emit_tool_mutation("run_shell", {"command": command, "background": True, "timeout": timeout})

        effective_timeout = self.max_shell_timeout_seconds
        if timeout is not None:
            effective_timeout = max(1, min(timeout, self.max_shell_timeout_seconds))

        task = await self.background_manager.run_background(
            command=command,
            cwd=str(self.workspace),
            timeout=effective_timeout,
        )

        self._emit_tool_event(
            "run_shell",
            {
                "command": command,
                "summary": f"Started background shell task #{task.id}: {command[:80]}",
            },
        )
        return f"Started background task #{task.id}: {command[:50]}..."

    def get_background_task(self, task_id: str) -> str:
        """Get the status and output of a background task.

        Args:
            task_id: The task ID returned from run_shell_background.

        Returns:
            Task status and output if completed.
        """
        if self.background_manager is None:
            return "Background execution not available."

        task = self.background_manager.get(task_id)
        if task is None:
            return f"Task #{task_id} not found."

        lines = [task.summary()]
        if task.status.value != "running":
            lines.append(f"exit_code={task.exit_code}")
            output = task.output.strip()
            if len(output) > self.max_shell_output:
                output = output[: self.max_shell_output] + "\n... [truncated]"
            lines.append(output if output else "(no output)")

        return "\n".join(lines)

    def list_background_tasks(self) -> str:
        """List all background tasks."""
        if self.background_manager is None:
            return "Background execution not available."

        tasks = self.background_manager.list_all()
        if not tasks:
            return "No background tasks."

        return "\n".join(task.summary() for task in tasks)

    def ask_user(
        self,
        question: str,
        options: list[str] | None = None,
    ) -> str:
        """Ask the user a question.

        Args:
            question: The question to ask.
            options: Optional list of choices (e.g., ["Yes", "No"] or ["Option A", "Option B"]).
                     If not provided, user can type any response.

        Returns:
            The user's response.
        """
        if self.user_question_handler is None:
            # Fallback: return first option or empty
            return options[0] if options else ""

        return self.user_question_handler(question, options or [])

    def _request_approval(self, tool_name: str, params: dict[str, Any]) -> bool:
        if self.approval_handler is None:
            return True
        return self.approval_handler(tool_name, params)

    def _emit_tool_event(self, tool_name: str, payload: dict[str, str]) -> None:
        if self.tool_event_handler is None:
            return
        self.tool_event_handler(tool_name, payload)

    def _emit_tool_mutation(self, tool_name: str, payload: dict[str, Any]) -> None:
        if self.tool_mutation_handler is None:
            return
        self.tool_mutation_handler(tool_name, payload)

    def _truncate_preserving_ends(self, text: str, limit: int, *, label: str) -> str:
        if len(text) <= limit:
            return text

        head_budget = max(0, (limit // 2) - 80)
        tail_budget = max(0, limit - head_budget - 160)
        head = text[:head_budget].rstrip()
        tail = text[-tail_budget:].lstrip() if tail_budget else ""
        marker = (
            f"\n[TRUNCATED: {label} was {len(text)} chars; "
            f"showing first {len(head)} and last {len(tail)} chars]\n"
        )
        return f"{head}{marker}{tail}".strip()

    def _normalize_duckduckgo_href(self, href: str) -> str | None:
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            return None

        if href.startswith("//"):
            href = "https:" + href

        parsed = urlparse(href)
        if href.startswith("/"):
            parsed = urlparse("https://duckduckgo.com" + href)

        if parsed.netloc.endswith("duckduckgo.com"):
            redirect_url = parse_qs(parsed.query).get("uddg", [None])[0]
            if redirect_url:
                return unquote(redirect_url)
            return None

        if parsed.scheme in {"http", "https"}:
            return href

        return None
