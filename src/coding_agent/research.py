from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from .agent import AgentDeps
from .config import AgentConfig
from .conversation import TurnOutcome
from .streaming import run_streaming_turn
from .terminal import TerminalUI
from .tools import WorkspaceTools


RESEARCH_TRIGGER_WORDS = (
    "research",
    "compare",
    "comparison",
    "investigate",
    "evaluate",
    "survey",
    "analyze",
    "analysis",
    "tradeoff",
    "trade-off",
    "pros and cons",
    "alternatives",
    "options",
)

NON_RESEARCH_TRIGGER_WORDS = (
    "fix",
    "implement",
    "edit",
    "change",
    "patch",
    "refactor",
    "write code",
    "update file",
    "modify",
)

PLANNER_PROMPT = """You are a research task planner for a coding CLI.

Decide whether the user's request should be split into independent research tasks that can be handled in parallel.

Only parallelize when:
- the request is primarily about research, comparison, evaluation, investigation, or surveying options
- the subtasks are independent enough that each subagent can investigate one slice without needing the others

Do not parallelize when:
- the request is mainly about editing code, implementing a feature, or making one coupled change
- the subtasks depend on each other in sequence

Return JSON only, with no prose before or after it, using exactly this shape:
{
  "should_parallelize": true,
  "reason": "short reason",
  "tasks": [
    {"title": "short label", "prompt": "specific research task"},
    {"title": "short label", "prompt": "specific research task"}
  ]
}

Rules:
- if you are unsure, set should_parallelize to false
- never return more than 4 tasks
- task prompts should be concrete and self-contained
"""

RESEARCH_WORKER_PROMPT = """You are a read-only research subagent inside a local repository.

Rules:
- research only; do not edit files
- do not run shell commands
- use read_file, glob_files, grep_code, and web_search when helpful
- return concise findings for your assigned task
- focus on facts, tradeoffs, file paths, and concrete evidence
- do not mention being a subagent
"""


@dataclass(frozen=True)
class ResearchTask:
    title: str
    prompt: str


@dataclass(frozen=True)
class ResearchPlan:
    should_parallelize: bool
    reason: str
    tasks: list[ResearchTask]


def looks_like_research_query(prompt: str) -> bool:
    text = prompt.lower()
    has_research_signal = any(word in text for word in RESEARCH_TRIGGER_WORDS)
    has_edit_signal = any(word in text for word in NON_RESEARCH_TRIGGER_WORDS)
    if has_research_signal:
        return True
    if has_edit_signal:
        return False
    return False


def build_research_worker_agent(config: AgentConfig) -> Agent[AgentDeps, str]:
    provider = OpenRouterProvider()
    model = OpenRouterModel(config.model, provider=provider)
    agent = Agent(
        model,
        deps_type=AgentDeps,
        instructions=RESEARCH_WORKER_PROMPT,
    )

    @agent.tool
    def read_file(
        ctx: RunContext[AgentDeps],
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> str:
        return ctx.deps.tools.read_file(path=path, start_line=start_line, end_line=end_line)

    @agent.tool
    def glob_files(ctx: RunContext[AgentDeps], pattern: str) -> list[str]:
        return ctx.deps.tools.glob_files(pattern=pattern)

    @agent.tool
    def grep_code(
        ctx: RunContext[AgentDeps],
        pattern: str,
        path_glob: str | None = None,
        case_sensitive: bool = False,
    ) -> str:
        return ctx.deps.tools.grep_code(pattern=pattern, path_glob=path_glob, case_sensitive=case_sensitive)

    @agent.tool
    def web_search(ctx: RunContext[AgentDeps], query: str, max_results: int = 5) -> str:
        return ctx.deps.tools.web_search(query=query, max_results=max_results)

    return agent


def build_research_deps(workspace: Path, config: AgentConfig) -> AgentDeps:
    tools = WorkspaceTools(
        workspace=workspace,
        max_read_bytes=config.max_read_bytes,
        max_search_results=config.max_search_results,
        max_shell_output=config.max_shell_output,
        shell_timeout_seconds=config.shell_timeout_seconds,
    )
    return AgentDeps(tools=tools)


def build_planner_agent(config: AgentConfig) -> Agent[None, str]:
    provider = OpenRouterProvider()
    model = OpenRouterModel(config.model, provider=provider)
    return Agent(model, instructions=PLANNER_PROMPT)


async def run_user_turn(
    prompt: str,
    config: AgentConfig,
    agent: Agent[AgentDeps, str],
    deps: AgentDeps,
    history=None,
    ui: TerminalUI | None = None,
    research_subject: str | None = None,
) -> TurnOutcome:
    subject = research_subject or prompt
    effective_prompt = await maybe_build_parallel_research_prompt(subject, config, ui)
    return await run_streaming_turn(effective_prompt or prompt, agent, deps, history=history, ui=ui)


async def maybe_build_parallel_research_prompt(
    prompt: str,
    config: AgentConfig,
    ui: TerminalUI | None = None,
) -> str | None:
    if not looks_like_research_query(prompt):
        return None

    plan = await create_research_plan(prompt, config)
    if plan is None or not plan.should_parallelize or len(plan.tasks) < 2:
        return None

    tasks = plan.tasks[:4]
    if ui is not None:
        ui.system(f"Research planner spawned {len(tasks)} subagents.")
        for index, task in enumerate(tasks, start=1):
            ui.system(f"  [{index}] {task.title}")

    findings = await run_research_tasks(tasks, config)

    if ui is not None:
        ui.system("Subagent research complete. Synthesizing answer...")

    return build_synthesis_prompt(prompt, plan.reason, findings)


async def create_research_plan(prompt: str, config: AgentConfig) -> ResearchPlan | None:
    planner = build_planner_agent(config)
    try:
        result = await asyncio.to_thread(planner.run_sync, prompt)
    except Exception:
        return None

    payload = extract_json_object(result.output)
    if payload is None:
        return None

    try:
        raw = json.loads(payload)
    except json.JSONDecodeError:
        return None

    if not isinstance(raw, dict):
        return None

    should_parallelize = bool(raw.get("should_parallelize"))
    reason = str(raw.get("reason", "")).strip()
    raw_tasks = raw.get("tasks", [])
    if not isinstance(raw_tasks, list):
        raw_tasks = []

    tasks: list[ResearchTask] = []
    for item in raw_tasks[:4]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        task_prompt = str(item.get("prompt", "")).strip()
        if title and task_prompt:
            tasks.append(ResearchTask(title=title, prompt=task_prompt))

    return ResearchPlan(
        should_parallelize=should_parallelize and len(tasks) >= 2,
        reason=reason,
        tasks=tasks,
    )


async def run_research_tasks(tasks: list[ResearchTask], config: AgentConfig) -> list[tuple[ResearchTask, str]]:
    worker = build_research_worker_agent(config)
    deps = build_research_deps(config.workspace, config)

    async def run_task(task: ResearchTask) -> tuple[ResearchTask, str]:
        task_prompt = (
            f"Research task: {task.title}\n\n"
            f"{task.prompt}\n\n"
            "Return concise notes with concrete evidence."
        )
        result = await asyncio.to_thread(worker.run_sync, task_prompt, deps=deps)
        return task, result.output

    return await asyncio.gather(*(run_task(task) for task in tasks))


def build_synthesis_prompt(
    user_prompt: str,
    planner_reason: str,
    findings: list[tuple[ResearchTask, str]],
) -> str:
    sections: list[str] = [
        "The user asked a research-oriented question.",
        "",
        "Original user request:",
        user_prompt,
        "",
        "Independent research tasks were completed in parallel.",
    ]

    if planner_reason:
        sections.extend(["Planner note:", planner_reason, ""])

    sections.append("Subagent findings:")
    for index, (task, output) in enumerate(findings, start=1):
        sections.extend(
            [
                f"{index}. {task.title}",
                output.strip(),
                "",
            ]
        )

    sections.extend(
        [
            "Using the findings above, answer the user's original request directly.",
            "Do not mention internal planning or subagents unless it helps explain uncertainty.",
        ]
    )
    return "\n".join(sections).strip()


def extract_json_object(text: str) -> str | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return text[start : end + 1]
