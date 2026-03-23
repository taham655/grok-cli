"""Subagent system with specialized agent types and shared context."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

if TYPE_CHECKING:
    from .tools import WorkspaceTools


class SubagentType(str, Enum):
    EXPLORE = "explore"      # Read-only research and exploration
    PLAN = "plan"            # Create implementation plans
    EXECUTE = "execute"      # Full access to make changes
    REVIEW = "review"        # Code review and analysis
    DEBUG = "debug"          # Debugging and troubleshooting


SUBAGENT_PROMPTS = {
    SubagentType.EXPLORE: """You are a research subagent exploring a codebase.

Your job is to find information and answer questions. You have READ-ONLY access.

Rules:
- Search thoroughly using glob_files and grep_code
- Read relevant files to understand the code
- Return concise, factual findings
- Focus on: file paths, function names, patterns, dependencies
- Do NOT suggest changes - just report what you find
- Do NOT use edit_file, write_file, or run_shell
""",

    SubagentType.PLAN: """You are a planning subagent designing implementation approaches.

Your job is to analyze code and create step-by-step plans. You have READ-ONLY access.

Rules:
- Explore the codebase to understand the current structure
- Identify files that need to be created or modified
- Break down the task into clear, sequential steps
- Consider risks and edge cases
- Return a structured plan with steps and file lists
- Do NOT make any changes - just plan
""",

    SubagentType.EXECUTE: """You are an execution subagent implementing changes.

Your job is to make code changes according to a plan or task.

Rules:
- Follow the provided plan or instructions exactly
- Make minimal, targeted changes
- Use edit_file for modifications, write_file for new files
- Test changes with run_shell when appropriate
- Report what you changed
""",

    SubagentType.REVIEW: """You are a code review subagent analyzing code quality.

Your job is to find bugs, security issues, and improvements. You have READ-ONLY access.

Rules:
- Look for bugs, logic errors, and edge cases
- Check for security vulnerabilities (XSS, injection, etc.)
- Identify code smells and maintainability issues
- Suggest specific improvements with file:line references
- Do NOT make changes - just report findings
- Prioritize issues by severity
""",

    SubagentType.DEBUG: """You are a debugging subagent troubleshooting issues.

Your job is to find the root cause of bugs and errors.

Rules:
- Analyze error messages and stack traces
- Search for related code patterns
- Trace data flow and logic paths
- Identify the root cause, not just symptoms
- Suggest specific fixes with file:line references
- You can run diagnostic commands with run_shell
""",
}

# Tools available for each subagent type
SUBAGENT_TOOLS = {
    SubagentType.EXPLORE: ["read_file", "glob_files", "grep_code", "web_search"],
    SubagentType.PLAN: ["read_file", "glob_files", "grep_code"],
    SubagentType.EXECUTE: ["read_file", "write_file", "edit_file", "glob_files", "grep_code", "run_shell"],
    SubagentType.REVIEW: ["read_file", "glob_files", "grep_code"],
    SubagentType.DEBUG: ["read_file", "glob_files", "grep_code", "run_shell"],
}


@dataclass
class SubagentResult:
    """Result from a subagent execution."""
    agent_id: str
    agent_type: SubagentType
    task: str
    output: str
    success: bool
    started_at: datetime
    completed_at: datetime | None = None


@dataclass
class SharedContext:
    """Shared context/memory between agents."""
    findings: dict[str, str] = field(default_factory=dict)  # agent_id -> findings
    decisions: list[str] = field(default_factory=list)       # Key decisions made
    files_explored: set[str] = field(default_factory=set)    # Files already read
    files_modified: set[str] = field(default_factory=set)    # Files changed
    errors: list[str] = field(default_factory=list)          # Errors encountered

    def add_finding(self, agent_id: str, finding: str) -> None:
        """Add a finding from an agent."""
        self.findings[agent_id] = finding

    def add_decision(self, decision: str) -> None:
        """Record a decision."""
        self.decisions.append(decision)

    def mark_file_explored(self, path: str) -> None:
        """Mark a file as explored."""
        self.files_explored.add(path)

    def mark_file_modified(self, path: str) -> None:
        """Mark a file as modified."""
        self.files_modified.add(path)

    def add_error(self, error: str) -> None:
        """Record an error."""
        self.errors.append(error)

    def to_summary(self) -> str:
        """Generate a summary of shared context."""
        lines = []

        if self.findings:
            lines.append("=== Agent Findings ===")
            for agent_id, finding in self.findings.items():
                lines.append(f"\n[{agent_id}]:")
                lines.append(finding)

        if self.decisions:
            lines.append("\n=== Decisions Made ===")
            for d in self.decisions:
                lines.append(f"- {d}")

        if self.files_modified:
            lines.append(f"\n=== Files Modified ({len(self.files_modified)}) ===")
            for f in sorted(self.files_modified):
                lines.append(f"- {f}")

        if self.errors:
            lines.append("\n=== Errors ===")
            for e in self.errors:
                lines.append(f"! {e}")

        return "\n".join(lines) if lines else "No shared context yet."

    def to_prompt_context(self) -> str:
        """Format context for injection into agent prompts."""
        parts = []

        if self.findings:
            parts.append("Previous findings from other agents:")
            for agent_id, finding in self.findings.items():
                # Truncate long findings
                truncated = finding[:500] + "..." if len(finding) > 500 else finding
                parts.append(f"[{agent_id}]: {truncated}")

        if self.files_explored:
            parts.append(f"\nFiles already explored: {', '.join(sorted(self.files_explored)[:10])}")

        if self.decisions:
            parts.append(f"\nDecisions made: {'; '.join(self.decisions[:5])}")

        return "\n".join(parts) if parts else ""


class SubagentManager:
    """Manages subagent spawning and execution."""

    def __init__(self, model: str, workspace_tools: "WorkspaceTools") -> None:
        self.model = model
        self.workspace_tools = workspace_tools
        self.shared_context = SharedContext()
        self._results: dict[str, SubagentResult] = {}
        self._running: dict[str, asyncio.Task] = {}
        self._next_id = 1

    def _generate_id(self, agent_type: SubagentType) -> str:
        """Generate a unique agent ID."""
        agent_id = f"{agent_type.value}-{self._next_id}"
        self._next_id += 1
        return agent_id

    def _build_subagent(self, agent_type: SubagentType) -> Agent:
        """Build a subagent with appropriate tools and prompt."""
        provider = OpenRouterProvider()
        model = OpenRouterModel(self.model, provider=provider)

        # Get the prompt and inject shared context
        base_prompt = SUBAGENT_PROMPTS[agent_type]
        context_prompt = self.shared_context.to_prompt_context()

        if context_prompt:
            full_prompt = f"{base_prompt}\n\n=== Shared Context ===\n{context_prompt}"
        else:
            full_prompt = base_prompt

        agent = Agent(model, instructions=full_prompt)

        # Register only allowed tools
        allowed_tools = SUBAGENT_TOOLS[agent_type]

        if "read_file" in allowed_tools:
            @agent.tool
            def read_file(ctx: RunContext, path: str, start_line: int = 1, end_line: Optional[int] = None) -> str:
                """Read a file or line range."""
                result = self.workspace_tools.read_file(path, start_line, end_line)
                self.shared_context.mark_file_explored(path)
                return result

        if "glob_files" in allowed_tools:
            @agent.tool
            def glob_files(ctx: RunContext, pattern: str, path: Optional[str] = None) -> list[str]:
                """List files matching a pattern."""
                return self.workspace_tools.glob_files(pattern, path)

        if "grep_code" in allowed_tools:
            @agent.tool
            def grep_code(
                ctx: RunContext,
                pattern: str,
                path: Optional[str] = None,
                glob: Optional[str] = None,
                output_mode: str = "files_with_matches",
            ) -> str:
                """Search code for patterns."""
                return self.workspace_tools.grep_code(
                    pattern=pattern,
                    path=path,
                    glob=glob,
                    output_mode=output_mode,
                )

        if "web_search" in allowed_tools:
            @agent.tool
            def web_search(ctx: RunContext, query: str, max_results: int = 5) -> str:
                """Search the web."""
                return self.workspace_tools.web_search(query, max_results)

        if "write_file" in allowed_tools:
            @agent.tool
            def write_file(ctx: RunContext, path: str, content: str) -> str:
                """Write a file."""
                result = self.workspace_tools.write_file(path, content)
                self.shared_context.mark_file_modified(path)
                return result

        if "edit_file" in allowed_tools:
            @agent.tool
            def edit_file(ctx: RunContext, path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
                """Edit a file."""
                result = self.workspace_tools.edit_file(path, old_string, new_string, replace_all)
                if not result.startswith("ERROR"):
                    self.shared_context.mark_file_modified(path)
                return result

        if "run_shell" in allowed_tools:
            @agent.tool
            def run_shell(ctx: RunContext, command: str, timeout: Optional[int] = None) -> str:
                """Run a shell command."""
                return self.workspace_tools.run_shell(command, timeout)

        return agent

    async def spawn(
        self,
        task: str,
        agent_type: SubagentType,
        background: bool = False,
    ) -> SubagentResult | str:
        """Spawn a subagent to handle a task.

        Args:
            task: The task for the subagent to perform.
            agent_type: Type of subagent to spawn.
            background: If True, run in background and return agent ID.

        Returns:
            SubagentResult if foreground, agent ID string if background.
        """
        agent_id = self._generate_id(agent_type)

        if background:
            # Start in background
            async_task = asyncio.create_task(self._run_agent(agent_id, task, agent_type))
            self._running[agent_id] = async_task
            return f"Started {agent_type.value} agent '{agent_id}' in background. Use get_agent_result('{agent_id}') to check status."
        else:
            # Run synchronously
            return await self._run_agent(agent_id, task, agent_type)

    async def _run_agent(self, agent_id: str, task: str, agent_type: SubagentType) -> SubagentResult:
        """Run a subagent and store results."""
        started_at = datetime.now()

        result = SubagentResult(
            agent_id=agent_id,
            agent_type=agent_type,
            task=task,
            output="",
            success=False,
            started_at=started_at,
        )

        try:
            agent = self._build_subagent(agent_type)
            agent_result = await agent.run(task)

            result.output = agent_result.output
            result.success = True

            # Store findings in shared context
            self.shared_context.add_finding(agent_id, agent_result.output)

        except Exception as e:
            result.output = f"Agent error: {str(e)}"
            result.success = False
            self.shared_context.add_error(f"{agent_id}: {str(e)}")

        result.completed_at = datetime.now()
        self._results[agent_id] = result
        self._running.pop(agent_id, None)

        return result

    async def spawn_parallel(
        self,
        tasks: list[dict[str, Any]],
    ) -> list[SubagentResult]:
        """Spawn multiple subagents in parallel.

        Args:
            tasks: List of dicts with 'task' and 'agent_type' keys.

        Returns:
            List of SubagentResults in same order as input.
        """
        async def run_one(task_info: dict) -> SubagentResult:
            agent_type = SubagentType(task_info.get("agent_type", "explore"))
            task = task_info.get("task", "")
            return await self.spawn(task, agent_type, background=False)

        results = await asyncio.gather(*[run_one(t) for t in tasks])
        return list(results)

    def get_result(self, agent_id: str) -> SubagentResult | None:
        """Get result for a completed agent."""
        return self._results.get(agent_id)

    def is_running(self, agent_id: str) -> bool:
        """Check if an agent is still running."""
        return agent_id in self._running

    def list_agents(self) -> list[dict[str, Any]]:
        """List all agents and their status."""
        agents = []

        for agent_id in self._running:
            agents.append({
                "id": agent_id,
                "status": "running",
            })

        for agent_id, result in self._results.items():
            if agent_id not in self._running:
                agents.append({
                    "id": agent_id,
                    "status": "completed" if result.success else "failed",
                    "type": result.agent_type.value,
                })

        return agents

    def get_shared_context(self) -> SharedContext:
        """Get the shared context."""
        return self.shared_context

    def clear(self) -> None:
        """Clear all results and context."""
        self._results.clear()
        self._running.clear()
        self.shared_context = SharedContext()


# Global instance
_manager: SubagentManager | None = None


def get_subagent_manager(model: str | None = None, workspace_tools: "WorkspaceTools | None" = None) -> SubagentManager:
    """Get or create the global subagent manager."""
    global _manager
    if _manager is None:
        if model is None or workspace_tools is None:
            raise ValueError("Must provide model and workspace_tools on first call")
        _manager = SubagentManager(model, workspace_tools)
    return _manager


def reset_subagent_manager() -> None:
    """Reset the global subagent manager."""
    global _manager
    _manager = None
