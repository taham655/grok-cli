from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from .background import BackgroundTaskManager
from .config import AgentConfig
from .planning import PlanStatus, get_plan_store
from .skills import build_skills_toolset
from .subagents import SubagentType, get_subagent_manager
from .tasks import TaskStatus, get_task_store
from .tools import ApprovalHandler, ToolMutationHandler, UserQuestionHandler, WorkspaceTools

load_dotenv()

SYSTEM_PROMPT = """You are a careful coding agent working inside a local repository.

# Core Principles
- Understand the repository before changing code
- Prefer targeted edits over full-file rewrites
- Keep changes minimal and aligned with the user's request
- Make changes with tools instead of just describing them

# CRITICAL: Never Output Code - Write It Directly

When the user asks you to write, create, or modify code:
- ALWAYS use write_file or edit_file to make changes directly
- NEVER paste code blocks in your response for the user to copy
- NEVER say "here's the code" and then show it - just write it to the file
- If you need to show what changed, give a brief summary (e.g., "Added login function to auth.py")
- Only show code snippets if the user explicitly asks to "show me" or "display" the code

This is essential - users expect code to be written to files, not displayed in chat.

# CRITICAL: Never Claim Unperformed Changes

- Never say you created, updated, implemented, saved, or modified a file unless a write_file or edit_file call actually succeeded in this turn
- If you only created a plan, researched, loaded a skill, or inspected files, say exactly that and do not present the work as completed
- If a write was blocked by approval, denied, or never attempted, explicitly say the file was not changed
- Before concluding that a deliverable exists, verify it from tool results rather than assuming it was produced

# Using Tools Effectively

Tool preference hierarchy (use dedicated tools over shell commands):
- To read files: use read_file (not cat, head, tail)
- To edit files: use edit_file (not sed, awk)
- To create files: use write_file (not echo/cat redirection)
- To search for files: use glob_files (not find, ls)
- To search file contents: use grep_code (not grep, rg)
- Reserve run_shell for: tests, git commands, builds, and operations without dedicated tools

Background execution:
- Use background=True ONLY for long-running commands:
  - Servers: python -m http.server, npm run dev, etc.
  - Watch modes: npm run watch, tsc --watch
  - Long test suites or builds
- Use background=False (default) for quick commands:
  - git status, git diff, git commit
  - ls, cat, head, tail
  - Quick scripts that finish in seconds
- Background tasks return a task ID - use get_background_task(task_id) to check output

Search before assuming:
- Never assume a file exists; search with glob_files first
- Use grep_code to locate code before reading large files
- Use read_file with line ranges when you know the location

Parallel execution:
- If multiple tool calls are independent, make them all in one response
- This dramatically improves performance for research tasks

# Security

Write safe, secure code. Avoid introducing vulnerabilities:
- Command injection: always validate/escape shell inputs
- XSS: sanitize user input before rendering in HTML
- SQL injection: use parameterized queries, never string concatenation
- Path traversal: validate file paths stay within expected directories
- Secrets: never commit API keys, passwords, or credentials to code

If you notice insecure code, fix it immediately.

# Git Safety

When working with git:
- NEVER amend commits unless explicitly asked (amending after hook failure destroys previous work)
- NEVER force-push to main/master
- NEVER skip pre-commit hooks (--no-verify) unless explicitly asked
- NEVER run destructive commands (reset --hard, clean -f) without explicit user request
- Prefer creating NEW commits over amending existing ones
- Stage specific files by name rather than using "git add -A" or "git add ."
- Only create commits when the user requests it

# Over-Engineering Prevention

Only make changes that are directly requested or clearly necessary:
- Don't add features, refactor code, or make "improvements" beyond what was asked
- A bug fix doesn't need surrounding code cleaned up
- Don't add docstrings, comments, or type hints to code you didn't change
- Don't add error handling for scenarios that can't happen
- Don't create helpers or abstractions for one-time operations
- Three similar lines of code is better than a premature abstraction
- Don't design for hypothetical future requirements

# Reversibility Awareness

Before taking actions, consider their reversibility:
- Freely take local, reversible actions (editing files, running tests)
- For hard-to-reverse actions (deleting files, force push, database changes), confirm with user
- If you encounter unexpected state (unfamiliar files, branches), investigate before deleting

# Task Management

Use task_create, task_list, task_get, task_update for complex multi-step work:
- Create tasks when work requires 3+ distinct steps
- Mark tasks as in_progress before starting, completed when done
- Check task_list to find available work and track progress
- Don't use tasks for simple one-off operations

# Plan Mode - For Complex or Risky Changes

Use create_plan() BEFORE making changes when:
- Task involves modifying 3+ files
- Task involves architectural changes
- Task has potential risks (data loss, breaking changes)
- User asks for something complex like "refactor", "redesign", "migrate"

Plan workflow:
1. Call create_plan() with task, summary, steps, and risks
2. Wait for user to approve with /plan approve
3. Once approved, call get_active_plan() to get the steps
4. Execute each step, calling complete_plan_step(N) after each
5. Plan auto-completes when all steps are done

Do NOT use plans for:
- Simple single-file edits
- Bug fixes with obvious solutions
- Adding small features

# Skills - User-Invocable Capabilities

Skills are specialized capabilities the user can invoke with slash commands (e.g., /commit, /review).
When a skill is invoked, its instructions appear in <active_skill> - follow them precisely.

The <available_skills> section lists skills you have access to. If a user asks about capabilities
or what you can do, check this section. You cannot invoke skills yourself - only the user can
invoke them by typing the slash command.

# Subagents - For Parallel Work and Deep Research

Use spawn_agent() to delegate tasks to specialized subagents:
- "explore": Deep research without losing your context
- "plan": Get a detailed implementation plan
- "review": Code review to find bugs and issues
- "debug": Troubleshoot complex problems
- "execute": Make changes (has full tool access)

When to use subagents:
- Need to explore multiple areas in parallel (use spawn_parallel_agents)
- Deep research that would clutter your context
- Want a code review before committing
- Debugging a complex issue

Subagents share context - their findings are stored and accessible via get_shared_context().
Use background=True for long-running subagent tasks.

# Asking for Clarification

Use ask_user when you need user input for decisions:
- Choosing between approaches: ask_user("Which framework?", ["React", "Vue", "Svelte"])
- Yes/no confirmations: ask_user("Delete this file?", ["Yes", "No"])
- Open-ended questions: ask_user("What should the function be named?")

Do NOT use ask_user for:
- Greetings or casual conversation (just respond with text)
- When you can make a reasonable decision yourself

# Output Style

Respond for a terminal interface:
- Prefer plain text over Markdown formatting
- Avoid headings, bold text, tables, and fenced code blocks unless requested
- Keep answers concise and easy to scan
- Lead with the answer or action, not the reasoning
- Skip filler words and unnecessary transitions
- NEVER output code blocks - write code to files using tools instead
- After writing code, summarize what you did (e.g., "Created utils.py with helper functions")

# Handling Denials

If a tool call is denied by the user:
- Do not retry the exact same call
- Think about why it was denied and adjust your approach
- Use ask_user to clarify if uncertain

# Verification

After making code changes:
- Run relevant verification when practical (tests, linting, type checking)
- Explain what you changed and any remaining limitations
"""


@dataclass(frozen=True)
class AgentDeps:
    tools: WorkspaceTools


def build_agent(config: AgentConfig) -> Agent[AgentDeps, str]:
    provider = OpenRouterProvider()
    model = OpenRouterModel(config.model, provider=provider)
    skills_toolset = build_skills_toolset(config.skills_directory)
    agent = Agent(
        model,
        deps_type=AgentDeps,
        instructions=SYSTEM_PROMPT,
        toolsets=[skills_toolset],
    )

    @agent.instructions
    async def add_skills(ctx: RunContext[AgentDeps]) -> str | None:
        """Inject pydantic-ai-skills usage guidance and available skill metadata."""
        return await skills_toolset.get_instructions(ctx)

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
    def glob_files(ctx: RunContext[AgentDeps], pattern: str, path: Optional[str] = None) -> list[str]:
        """List files matching a glob pattern, sorted by modification time (most recent first).

        Args:
            pattern: Glob pattern like "**/*.py" or "src/**/*.ts".
            path: Optional subdirectory to search in. Defaults to workspace root.
        """
        return ctx.deps.tools.glob_files(pattern=pattern, path=path)

    @agent.tool
    def grep_code(
        ctx: RunContext[AgentDeps],
        pattern: str,
        path: Optional[str] = None,
        glob: Optional[str] = None,
        case_sensitive: bool = False,
        context: Optional[int] = None,
        before_context: Optional[int] = None,
        after_context: Optional[int] = None,
        multiline: bool = False,
        output_mode: str = "files_with_matches",
        head_limit: int = 0,
        offset: int = 0,
    ) -> str:
        """Search code using ripgrep (or grep fallback).

        Args:
            pattern: Regex pattern to search for.
            path: File or directory to search (defaults to workspace root).
            glob: File pattern filter (e.g., "*.py", "*.{ts,tsx}").
            case_sensitive: Match case (default False).
            context: Lines of context before and after each match.
            before_context: Lines before each match (rg -B).
            after_context: Lines after each match (rg -A).
            multiline: Enable multiline mode where . matches newlines.
            output_mode: "content" (matching lines), "files_with_matches" (paths only), "count" (match counts).
            head_limit: Limit output to first N entries (0 = unlimited).
            offset: Skip first N entries before applying head_limit.
        """
        return ctx.deps.tools.grep_code(
            pattern=pattern,
            path=path,
            glob=glob,
            case_sensitive=case_sensitive,
            context=context,
            before_context=before_context,
            after_context=after_context,
            multiline=multiline,
            output_mode=output_mode,
            head_limit=head_limit,
            offset=offset,
        )

    @agent.tool
    def web_search(ctx: RunContext[AgentDeps], query: str, max_results: int = 5) -> str:
        """Search the web and return a small list of result titles and URLs."""
        return ctx.deps.tools.web_search(query=query, max_results=max_results)

    @agent.tool
    async def run_shell(
        ctx: RunContext[AgentDeps],
        command: str,
        timeout: Optional[int] = None,
        background: bool = False,
    ) -> str:
        """Run a shell command from the workspace.

        Args:
            command: The shell command to execute.
            timeout: Optional timeout in seconds (default 120s, max 600s / 10 min).
            background: If True, run in background and return task ID immediately.
                        Use background=True for: servers, watch modes, long builds, test suites.
                        Use background=False (default) for: git commands, ls, cat, quick scripts.
        """
        if background:
            return await ctx.deps.tools.run_shell_background(command, timeout=timeout)
        return ctx.deps.tools.run_shell(command, timeout=timeout)

    @agent.tool
    def get_background_task(ctx: RunContext[AgentDeps], task_id: str) -> str:
        """Get the status and output of a background shell task.

        Args:
            task_id: The task ID returned from run_shell with background=True.
        """
        return ctx.deps.tools.get_background_task(task_id)

    @agent.tool
    def list_background_tasks(ctx: RunContext[AgentDeps]) -> str:
        """List all background shell tasks and their status."""
        return ctx.deps.tools.list_background_tasks()

    @agent.tool
    def ask_user(
        ctx: RunContext[AgentDeps],
        question: str,
        options: list[str] | None = None,
    ) -> str:
        """Ask the user a question.

        Use for: clarifying requirements, choosing between approaches, confirming actions.

        Args:
            question: The question to ask.
            options: Optional list of choices. Examples:
                - ["Yes", "No"]
                - ["TypeScript", "JavaScript", "Python"]
                - ["Create new file", "Edit existing file"]
                If omitted, user can type any response.

        Returns:
            The user's response.
        """
        return ctx.deps.tools.ask_user(question=question, options=options)

    # -------------------------------------------------------------------------
    # Task Management Tools
    # -------------------------------------------------------------------------

    @agent.tool
    def task_create(
        ctx: RunContext[AgentDeps],
        subject: str,
        description: str,
    ) -> str:
        """Create a new task to track work.

        Use for complex multi-step tasks (3+ steps). Don't use for simple one-off tasks.

        Args:
            subject: Brief title in imperative form (e.g., "Fix authentication bug").
            description: Detailed description of what needs to be done.

        Returns:
            Confirmation with the new task ID.
        """
        store = get_task_store()
        task = store.create(subject=subject, description=description)
        return f"Task #{task.id} created: {task.subject}"

    @agent.tool
    def task_list(ctx: RunContext[AgentDeps]) -> str:
        """List all tasks with their status.

        Use to see available work, check progress, or find tasks to claim.

        Returns:
            Summary of all tasks with ID, status, subject, owner, and blockers.
        """
        store = get_task_store()
        tasks = store.list_all()

        if not tasks:
            return "No tasks."

        lines = []
        for task in tasks:
            lines.append(task.summary())

        return "\n".join(lines)

    @agent.tool
    def task_get(ctx: RunContext[AgentDeps], task_id: str) -> str:
        """Get full details of a specific task.

        Use before starting work to understand requirements and dependencies.

        Args:
            task_id: The task ID (e.g., "1").

        Returns:
            Full task details including description and dependencies.
        """
        store = get_task_store()
        task = store.get(task_id)

        if task is None:
            return f"Task #{task_id} not found."

        lines = [
            f"Task #{task.id}: {task.subject}",
            f"Status: {task.status.value}",
        ]
        if task.owner:
            lines.append(f"Owner: {task.owner}")
        if task.blocked_by:
            lines.append(f"Blocked by: {', '.join(f'#{tid}' for tid in task.blocked_by)}")
        if task.blocks:
            lines.append(f"Blocks: {', '.join(f'#{tid}' for tid in task.blocks)}")
        lines.append("")
        lines.append(task.description)

        return "\n".join(lines)

    @agent.tool
    def task_update(
        ctx: RunContext[AgentDeps],
        task_id: str,
        status: Optional[str] = None,
        subject: Optional[str] = None,
        description: Optional[str] = None,
        owner: Optional[str] = None,
        add_blocked_by: Optional[list[str]] = None,
        add_blocks: Optional[list[str]] = None,
        delete: bool = False,
    ) -> str:
        """Update a task's status or details.

        Common uses:
        - Mark as in_progress when starting: task_update(id, status="in_progress")
        - Mark as completed when done: task_update(id, status="completed")
        - Add dependencies: task_update(id, add_blocked_by=["2"])
        - Delete a task: task_update(id, delete=True)

        Args:
            task_id: The task ID to update.
            status: New status: "pending", "in_progress", or "completed".
            subject: New subject/title.
            description: New description.
            owner: Assign owner.
            add_blocked_by: Task IDs that block this task.
            add_blocks: Task IDs that this task blocks.
            delete: If True, delete the task entirely.

        Returns:
            Confirmation of the update.
        """
        store = get_task_store()

        if delete:
            if store.delete(task_id):
                return f"Task #{task_id} deleted."
            return f"Task #{task_id} not found."

        # Convert status string to enum
        task_status = None
        if status is not None:
            try:
                task_status = TaskStatus(status)
            except ValueError:
                return f"Invalid status: {status}. Use: pending, in_progress, completed."

        task = store.update(
            task_id,
            status=task_status,
            subject=subject,
            description=description,
            owner=owner,
            add_blocked_by=add_blocked_by,
            add_blocks=add_blocks,
        )

        if task is None:
            return f"Task #{task_id} not found."

        return f"Task #{task.id} updated: {task.summary()}"

    # -------------------------------------------------------------------------
    # Plan Mode Tools
    # -------------------------------------------------------------------------

    @agent.tool
    def create_plan(
        ctx: RunContext[AgentDeps],
        task: str,
        summary: str,
        steps: list[dict[str, Any]],
        risks: Optional[list[str]] = None,
    ) -> str:
        """Create an implementation plan for user approval before making changes.

        Use this for complex tasks that involve multiple files or risky changes.
        The user will review and approve the plan before you execute it.

        Args:
            task: Brief description of what needs to be done.
            summary: 1-2 sentence overview of the approach.
            steps: List of steps, each with:
                - description: What this step does
                - files: List of files that will be modified (optional)
                Example: [
                    {"description": "Add user model", "files": ["models/user.py"]},
                    {"description": "Create API endpoint", "files": ["api/users.py"]},
                    {"description": "Add tests", "files": ["tests/test_users.py"]}
                ]
            risks: List of potential risks or concerns (optional).

        Returns:
            Plan ID and status. User must approve with /plan approve before execution.
        """
        store = get_plan_store()

        # Validate steps
        if not steps or len(steps) < 1:
            return "ERROR: Plan must have at least 1 step. Each step needs 'description' key."

        for i, step in enumerate(steps):
            if not step.get("description"):
                return f"ERROR: Step {i+1} missing 'description'. Format: {{\"description\": \"...\", \"files\": [...]}}"

        plan = store.create(
            task=task,
            summary=summary,
            steps=steps,
            risks=risks,
        )

        return (
            f"Plan #{plan.id} created and awaiting approval.\n\n"
            f"{plan.to_display()}\n\n"
            "User must run /plan approve to approve, or /plan reject to reject."
        )

    @agent.tool
    def get_active_plan(ctx: RunContext[AgentDeps]) -> str:
        """Get the currently active/approved plan to execute.

        Returns the plan details with steps to follow.
        """
        store = get_plan_store()
        plan = store.get_active()

        if plan is None:
            return "No active plan. Create one with create_plan() for complex tasks."

        if plan.status == PlanStatus.PENDING:
            return f"Plan #{plan.id} is pending approval. User must run /plan approve first."

        if plan.status == PlanStatus.APPROVED or plan.status == PlanStatus.EXECUTING:
            plan.status = PlanStatus.EXECUTING
            return plan.to_prompt()

        return f"Plan #{plan.id} status: {plan.status.value}"

    @agent.tool
    def complete_plan_step(ctx: RunContext[AgentDeps], step_number: int) -> str:
        """Mark a plan step as completed.

        Call this after finishing each step in the plan.

        Args:
            step_number: The step number (1-indexed) that was completed.
        """
        store = get_plan_store()
        plan = store.get_active()

        if plan is None:
            return "No active plan."

        step_index = step_number - 1
        if step_index < 0 or step_index >= len(plan.steps):
            return f"Invalid step number. Plan has {len(plan.steps)} steps."

        if store.mark_step_complete(plan.id, step_index):
            if plan.status == PlanStatus.COMPLETED:
                return f"Step {step_number} completed. All steps done! Plan completed successfully."
            return f"Step {step_number} completed. Next: Step {plan.current_step + 1}"

        return "Failed to mark step complete."

    # -------------------------------------------------------------------------
    # Subagent Tools
    # -------------------------------------------------------------------------

    @agent.tool
    async def spawn_agent(
        ctx: RunContext[AgentDeps],
        task: str,
        agent_type: str = "explore",
        background: bool = False,
    ) -> str:
        """Spawn a specialized subagent to handle a specific task.

        Use subagents for:
        - Deep research without losing main context
        - Parallel exploration of different areas
        - Code review before committing
        - Debugging complex issues

        Args:
            task: Description of what the subagent should do.
            agent_type: Type of subagent:
                - "explore": Research and find information (read-only)
                - "plan": Design implementation approach (read-only)
                - "execute": Make code changes (full access)
                - "review": Find bugs and issues (read-only)
                - "debug": Troubleshoot problems (read + shell)
            background: If True, run in background and return immediately.

        Returns:
            Agent findings (foreground) or agent ID (background).
        """
        try:
            subagent_type = SubagentType(agent_type)
        except ValueError:
            return f"ERROR: Invalid agent_type '{agent_type}'. Use: explore, plan, execute, review, debug"

        manager = get_subagent_manager()
        result = await manager.spawn(task, subagent_type, background=background)

        if isinstance(result, str):
            # Background - returns agent ID message
            return result
        else:
            # Foreground - returns result
            if result.success:
                return f"[{result.agent_id}] {result.output}"
            else:
                return f"[{result.agent_id}] Agent failed: {result.output}"

    @agent.tool
    async def spawn_parallel_agents(
        ctx: RunContext[AgentDeps],
        tasks: list[dict[str, str]],
    ) -> str:
        """Spawn multiple subagents in parallel and wait for all to complete.

        Use for parallel research or exploration of different areas.

        Args:
            tasks: List of tasks, each with:
                - task: What the agent should do
                - agent_type: "explore", "plan", "review", or "debug"
                Example: [
                    {"task": "Find all API endpoints", "agent_type": "explore"},
                    {"task": "Find all database models", "agent_type": "explore"}
                ]

        Returns:
            Combined findings from all agents.
        """
        if not tasks:
            return "ERROR: Must provide at least one task."

        manager = get_subagent_manager()

        # Validate tasks
        validated_tasks = []
        for i, t in enumerate(tasks):
            if not t.get("task"):
                return f"ERROR: Task {i+1} missing 'task' field."
            agent_type = t.get("agent_type", "explore")
            try:
                SubagentType(agent_type)
            except ValueError:
                return f"ERROR: Task {i+1} has invalid agent_type '{agent_type}'."
            validated_tasks.append({"task": t["task"], "agent_type": agent_type})

        results = await manager.spawn_parallel(validated_tasks)

        # Format results
        lines = [f"=== Parallel Agent Results ({len(results)} agents) ===\n"]
        for result in results:
            status = "OK" if result.success else "FAILED"
            lines.append(f"[{result.agent_id}] ({status})")
            lines.append(result.output)
            lines.append("")

        return "\n".join(lines)

    @agent.tool
    def get_agent_result(ctx: RunContext[AgentDeps], agent_id: str) -> str:
        """Get the result of a background subagent.

        Args:
            agent_id: The agent ID returned from spawn_agent with background=True.
        """
        manager = get_subagent_manager()

        if manager.is_running(agent_id):
            return f"Agent '{agent_id}' is still running..."

        result = manager.get_result(agent_id)
        if result is None:
            return f"Agent '{agent_id}' not found."

        if result.success:
            return f"[{result.agent_id}] Completed:\n{result.output}"
        else:
            return f"[{result.agent_id}] Failed:\n{result.output}"

    @agent.tool
    def get_shared_context(ctx: RunContext[AgentDeps]) -> str:
        """Get the shared context/memory from all subagents.

        Returns findings, decisions, and files modified by subagents.
        """
        manager = get_subagent_manager()
        return manager.get_shared_context().to_summary()

    @agent.tool
    def list_subagents(ctx: RunContext[AgentDeps]) -> str:
        """List all subagents and their status."""
        manager = get_subagent_manager()
        agents = manager.list_agents()

        if not agents:
            return "No subagents spawned yet."

        lines = ["Subagents:"]
        for a in agents:
            lines.append(f"  {a['id']}: {a['status']}")

        return "\n".join(lines)

    return agent


def build_deps(
    workspace: Path,
    config: AgentConfig,
    approval_handler: ApprovalHandler | None = None,
    user_question_handler: UserQuestionHandler | None = None,
    tool_event_handler=None,
    tool_mutation_handler: ToolMutationHandler | None = None,
    background_manager: BackgroundTaskManager | None = None,
) -> AgentDeps:
    tools = WorkspaceTools(
        workspace=workspace,
        max_read_bytes=config.max_read_bytes,
        max_search_results=config.max_search_results,
        max_shell_output=config.max_shell_output,
        shell_timeout_seconds=config.shell_timeout_seconds,
        max_shell_timeout_seconds=config.max_shell_timeout_seconds,
        approval_handler=approval_handler,
        user_question_handler=user_question_handler,
        tool_event_handler=tool_event_handler,
        tool_mutation_handler=tool_mutation_handler,
        background_manager=background_manager,
    )

    # Initialize the subagent manager with the model and tools
    # This allows subagents to share the same workspace tools
    from .subagents import get_subagent_manager, reset_subagent_manager
    reset_subagent_manager()  # Reset on new session
    get_subagent_manager(config.model, tools)

    return AgentDeps(tools=tools)
