from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from .config import AgentConfig
from .tools import ApprovalHandler, WorkspaceTools

load_dotenv()

SYSTEM_PROMPT = """You are a careful coding agent working inside a local repository.

Your goals:
- understand the repository before changing code
- prefer targeted edits over full-file rewrites
- use grep and glob tools to find code before reading large files
- use web_search when the task needs outside information beyond the local repository
- use shell for tests, git status, formatting, and repository inspection
- keep changes minimal and aligned with the user's request

Rules:
- never assume a file exists; search first
- use read_file with line ranges when possible
- prefer edit_file for inline changes
- use write_file only when creating a file or replacing a file intentionally
- when the user asks for code changes, make the changes with the available tools instead of only describing them
- do not paste full file contents, patches, or replacement blocks into the final output when a tool can apply the change
- after code changes, run a relevant verification command when practical
- explain what you changed and any remaining limitations
- if given precomputed research findings, synthesize them directly instead of repeating the same investigation
- respond for a terminal interface, not a chat app
- prefer plain text over Markdown formatting
- avoid Markdown headings, bold text, tables, and fenced code blocks unless the user explicitly asks for them
- keep answers concise and easy to scan in a terminal
- edit_file and run_shell require user approval and may be denied
- avoid unnecessary edits or shell commands
"""


@dataclass(frozen=True)
class AgentDeps:
    tools: WorkspaceTools


def build_agent(config: AgentConfig) -> Agent[AgentDeps, str]:
    provider = OpenRouterProvider()
    model = OpenRouterModel(config.model, provider=provider)
    agent = Agent(
        model,
        deps_type=AgentDeps,
        instructions=SYSTEM_PROMPT,
    )

    @agent.tool
    def read_file(
        ctx: RunContext[AgentDeps],
        path: str,
        start_line: int = 1,
        end_line: Optional[int] = None,
    ) -> str:
        """Read a file or a specific line range from the workspace."""
        return ctx.deps.tools.read_file(path=path, start_line=start_line, end_line=end_line)

    @agent.tool
    def write_file(ctx: RunContext[AgentDeps], path: str, content: str) -> str:
        """Write the full contents of a file inside the workspace."""
        return ctx.deps.tools.write_file(path=path, content=content)

    @agent.tool
    def edit_file(
        ctx: RunContext[AgentDeps],
        path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> str:
        """Replace exact text inside a file for precise inline edits."""
        return ctx.deps.tools.edit_file(
            path=path,
            old_string=old_string,
            new_string=new_string,
            replace_all=replace_all,
        )

    @agent.tool
    def glob_files(ctx: RunContext[AgentDeps], pattern: str) -> list[str]:
        """List files matching a glob pattern, for example `src/**/*.py`."""
        return ctx.deps.tools.glob_files(pattern=pattern)

    @agent.tool
    def grep_code(
        ctx: RunContext[AgentDeps],
        pattern: str,
        path_glob: Optional[str] = None,
        case_sensitive: bool = False,
    ) -> str:
        """Search code using ripgrep when available and return matching lines."""
        return ctx.deps.tools.grep_code(pattern=pattern, path_glob=path_glob, case_sensitive=case_sensitive)

    @agent.tool
    def web_search(ctx: RunContext[AgentDeps], query: str, max_results: int = 5) -> str:
        """Search the web and return a small list of result titles and URLs."""
        return ctx.deps.tools.web_search(query=query, max_results=max_results)

    @agent.tool
    def run_shell(ctx: RunContext[AgentDeps], command: str) -> str:
        """Run a shell command from the workspace and return stdout and stderr."""
        return ctx.deps.tools.run_shell(command)

    return agent


def build_deps(
    workspace: Path,
    config: AgentConfig,
    approval_handler: ApprovalHandler | None = None,
) -> AgentDeps:
    tools = WorkspaceTools(
        workspace=workspace,
        max_read_bytes=config.max_read_bytes,
        max_search_results=config.max_search_results,
        max_shell_output=config.max_shell_output,
        shell_timeout_seconds=config.shell_timeout_seconds,
        approval_handler=approval_handler,
    )
    return AgentDeps(tools=tools)
