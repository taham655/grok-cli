from __future__ import annotations

import glob as glob_module
import shutil
import subprocess
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, quote_plus, unquote, urlparse
from urllib.request import Request, urlopen


ApprovalHandler = Callable[[str, dict[str, Any]], bool]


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
    shell_timeout_seconds: int
    approval_handler: ApprovalHandler | None = None

    def _resolve_path(self, path: str) -> Path:
        candidate = Path(path)
        resolved = (candidate if candidate.is_absolute() else self.workspace / candidate).resolve()
        if self.workspace != resolved and self.workspace not in resolved.parents:
            raise ValueError(f"Path escapes workspace: {path}")
        return resolved

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: Optional[int] = None,
    ) -> str:
        """Read a file or a line range from a file inside the workspace."""
        resolved = self._resolve_path(path)
        text = resolved.read_text(encoding="utf-8")
        if len(text.encode("utf-8")) > self.max_read_bytes:
            raise ValueError(f"File is too large to read in one call: {path}")

        lines = text.splitlines()
        if start_line < 1:
            raise ValueError("start_line must be >= 1")
        if end_line is not None and end_line < start_line:
            raise ValueError("end_line must be >= start_line")

        start_index = start_line - 1
        end_index = end_line if end_line is not None else len(lines)
        selected = lines[start_index:end_index]

        numbered = [f"{idx}: {line}" for idx, line in enumerate(selected, start=start_line)]
        return "\n".join(numbered)

    def write_file(self, path: str, content: str) -> str:
        """Write a full file inside the workspace, creating parents if needed."""
        resolved = self._resolve_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding="utf-8")
        return f"Wrote {path} ({len(content)} chars)"

    def edit_file(self, path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
        """Replace exact text inside a file to support inline code edits."""
        if not old_string:
            raise ValueError("old_string must not be empty")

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

        resolved = self._resolve_path(path)
        text = resolved.read_text(encoding="utf-8")
        occurrences = text.count(old_string)

        if occurrences == 0:
            raise ValueError("old_string was not found in the file")
        if occurrences > 1 and not replace_all:
            raise ValueError(
                f"old_string matched {occurrences} times. Provide a more specific block or set replace_all=true."
            )

        updated = text.replace(old_string, new_string, -1 if replace_all else 1)
        resolved.write_text(updated, encoding="utf-8")
        replaced = occurrences if replace_all else 1
        return f"Updated {path} with {replaced} replacement(s)"

    def glob_files(self, pattern: str) -> list[str]:
        """Return files matching a glob pattern relative to the workspace."""
        matches = glob_module.glob(str(self.workspace / pattern), recursive=True)
        normalized: list[str] = []
        for match in matches:
            path = Path(match)
            if path.is_file():
                normalized.append(str(path.resolve().relative_to(self.workspace)))
        normalized.sort()
        return normalized[: self.max_search_results]

    def grep_code(
        self,
        pattern: str,
        path_glob: Optional[str] = None,
        case_sensitive: bool = False,
    ) -> str:
        """Search code with ripgrep when available, otherwise fall back to grep."""
        if shutil.which("rg"):
            command = ["rg", "-n", "--no-heading", "--color", "never"]
            if not case_sensitive:
                command.append("-i")
            if path_glob:
                command.extend(["-g", path_glob])
            command.extend([pattern, str(self.workspace)])
        else:
            command = ["grep", "-R", "-n"]
            if not case_sensitive:
                command.append("-i")
            if path_glob:
                command.extend(["--include", path_glob])
            command.extend([pattern, str(self.workspace)])

        result = subprocess.run(
            command,
            cwd=self.workspace,
            capture_output=True,
            text=True,
            timeout=self.shell_timeout_seconds,
            check=False,
        )

        if result.returncode not in (0, 1):
            raise RuntimeError(result.stderr.strip() or "Search command failed")

        output = result.stdout.strip()
        if not output:
            return "No matches found"

        lines = output.splitlines()[: self.max_search_results]
        return "\n".join(lines)

    def web_search(self, query: str, max_results: int = 5) -> str:
        """Search the web with DuckDuckGo and return a small list of result titles and URLs."""
        if not query.strip():
            raise ValueError("query must not be empty")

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

        return "\n".join(f"{index}. {title} - {url}" for index, (title, url) in enumerate(results, start=1))

    def run_shell(self, command: str) -> str:
        """Run a shell command from the workspace and return truncated output."""
        if not self._request_approval("run_shell", {"command": command}):
            return "run_shell was denied by the user. Do not retry this exact command without a new request."

        completed = subprocess.run(
            ["bash", "-lc", command],
            cwd=self.workspace,
            capture_output=True,
            text=True,
            timeout=self.shell_timeout_seconds,
            check=False,
        )
        output = completed.stdout
        if completed.stderr:
            output = f"{output}\n[stderr]\n{completed.stderr}" if output else f"[stderr]\n{completed.stderr}"

        output = output.strip()
        if len(output) > self.max_shell_output:
            output = output[: self.max_shell_output] + "\n... [truncated]"

        if not output:
            output = "(no output)"

        return f"exit_code={completed.returncode}\n{output}"

    def _request_approval(self, tool_name: str, params: dict[str, Any]) -> bool:
        if self.approval_handler is None:
            return True
        return self.approval_handler(tool_name, params)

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
