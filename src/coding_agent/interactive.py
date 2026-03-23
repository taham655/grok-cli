from __future__ import annotations

from .approval import ApprovalManager
from .agent import build_agent, build_deps
from .checkpoints import CheckpointManager
from .commands import build_command_help
from .background import get_background_manager
from .config import AgentConfig, AVAILABLE_MODELS
from .conversation import ContextManager, SessionState
from .planning import get_plan_store
from .research import run_user_turn
from .skills import SkillRegistry
from .streaming import run_streaming_turn
from .subagents import get_subagent_manager
from .terminal import TerminalUI, build_prompt_session


def build_checkpoint_label(prefix: str, detail: str = "") -> str:
    normalized = " ".join(detail.split()).strip()
    if not normalized:
        return prefix
    if len(normalized) > 60:
        normalized = normalized[:57].rstrip() + "..."
    return f"{prefix}: {normalized}"


def build_active_plan_context() -> str:
    plan = get_plan_store().get_active()
    if plan is None:
        return ""
    if plan.status.value in {"approved", "executing"}:
        return plan.to_prompt()
    if plan.status.value == "pending":
        return plan.to_display()
    return ""


def build_shared_context_text() -> str:
    try:
        manager = get_subagent_manager()
    except ValueError:
        return ""
    return manager.get_shared_context().to_prompt_context()


def format_token_report(state: SessionState, snapshot) -> str:
    lines = [
        f"Estimated tokens used: {snapshot.total_tokens}",
        f"Configured context window: {snapshot.max_context_tokens}",
        f"Reserved for output: {snapshot.output_reserve_tokens}",
        f"Available input budget: {snapshot.available_input_tokens}",
        f"Remaining input budget: {snapshot.remaining_input_tokens}",
        "",
        "Section breakdown:",
    ]

    section_order = [
        "summary",
        "plan",
        "active_skill",
        "available_skills",
        "working_state",
        "shared_context",
        "retrieved_context",
        "recent_messages",
        "user_message",
    ]
    section_labels = {
        "summary": "conversation_summary",
        "plan": "active_plan",
        "active_skill": "active_skill",
        "available_skills": "available_skills",
        "working_state": "working_state",
        "shared_context": "shared_findings",
        "retrieved_context": "retrieved_code_context",
        "recent_messages": "recent_messages",
        "user_message": "user_message",
    }
    for section in section_order:
        tokens = snapshot.section_tokens.get(section, 0)
        lines.append(f"  {section_labels[section]}: {tokens}")

    if state.last_context_usage is not None:
        lines.extend(
            [
                "",
                f"Last turn context used: {state.last_context_usage.total_tokens}",
            ]
        )

    return "\n".join(lines)


def refresh_command_help(ui: TerminalUI, skill_registry: SkillRegistry) -> None:
    skill_registry.reload()
    ui.set_command_help(build_command_help(skill_registry.list_skills()))


async def refresh_context_summary(
    agent,
    deps,
    context_manager: ContextManager,
    state: SessionState,
    ui: TerminalUI,
    *,
    announce: bool,
) -> None:
    if not state.conversation_log and not state.summary:
        return

    if announce:
        ui.system("Refreshing conversation context...")

    outcome = await run_streaming_turn(
        context_manager.build_compaction_prompt(state),
        agent,
        deps,
        history=[],
        ui=None,
    )

    if not outcome.succeeded or not outcome.output:
        if announce:
            ui.error("Context refresh failed. Existing history was left unchanged.")
        return

    state.apply_compaction(
        outcome.output,
        keep_recent_messages=context_manager.max_recent_messages,
    )
    if announce:
        ui.system("Conversation context refreshed.")


async def repl(config: AgentConfig) -> None:
    ui = TerminalUI.build()
    state = SessionState()
    checkpoints = CheckpointManager(config.workspace)
    skill_registry = SkillRegistry(config.skills_directory)
    refresh_command_help(ui, skill_registry)
    context_manager = ContextManager(
        config.workspace,
        max_context_tokens=config.max_context_tokens,
        output_reserve_tokens=config.context_output_reserve_tokens,
        auto_compact_threshold_tokens=config.auto_compact_threshold_tokens,
        max_recent_messages=config.max_recent_messages,
        retrieval_max_files=config.retrieval_max_files,
        retrieval_max_file_chars=config.retrieval_max_file_chars,
        retrieval_snippet_lines=config.retrieval_snippet_lines,
    )
    agent = build_agent(config)
    approvals = ApprovalManager(config.workspace, ui=ui)
    bg_manager = get_background_manager()

    def tool_event_handler(tool_name: str, payload: dict) -> None:
        state.record_tool_event(tool_name, payload)
        # Show diffs for file operations
        if tool_name == "edit_file" and "old_string" in payload:
            ui.show_diff(payload.get("path", ""), payload["old_string"], payload["new_string"])
        elif tool_name == "write_file" and "new_content" in payload:
            old = payload.get("old_content", "")
            new = payload.get("new_content", "")
            if old:
                ui.show_diff(payload.get("path", ""), old, new)
            else:
                ui.show_new_file(payload.get("path", ""), new)

    def tool_mutation_handler(tool_name: str, payload: dict) -> None:
        if tool_name in {"write_file", "edit_file"}:
            path = str(payload.get("path", "")).strip()
            if path:
                checkpoints.track_file_change(path)
        elif tool_name == "run_shell":
            command = str(payload.get("command", "")).strip()
            if command:
                checkpoints.record_shell_mutation(command)

    deps = build_deps(
        config.workspace,
        config,
        approval_handler=approvals.request,
        user_question_handler=ui.prompt_user_question,
        tool_event_handler=tool_event_handler,
        tool_mutation_handler=tool_mutation_handler,
        background_manager=bg_manager,
    )
    prompt_session = build_prompt_session(ui)

    ui.render_header(str(config.workspace), config.model)

    while True:
        try:
            if prompt_session is not None:
                prompt = (await prompt_session.prompt_async()).strip()
            else:
                prompt = input(ui.prompt_plain()).strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            break

        if not prompt:
            continue
        refresh_command_help(ui, skill_registry)
        if prompt in {"/", "/help"}:
            ui.show_commands()
            continue
        if prompt == "/exit":
            break
        if prompt == "/reset":
            checkpoint = checkpoints.create_checkpoint(state, "before /reset")
            state.clear()
            ui.system(f"History cleared. Saved {checkpoint.summary()}.")
            continue
        if prompt == "/compact":
            checkpoint = checkpoints.create_checkpoint(state, "before /compact")
            await refresh_context_summary(agent, deps, context_manager, state, ui, announce=True)
            ui.system(f"Checkpoint available: {checkpoint.summary()}")
            continue
        if prompt == "/checkpoints":
            saved = checkpoints.list_checkpoints()
            if not saved:
                ui.system("No checkpoints saved yet.")
            else:
                ui.system("Checkpoints:")
                for checkpoint in saved:
                    ui.system(f"  {checkpoint.summary()}")
            continue
        if prompt == "/revert":
            restored = checkpoints.revert_last(state)
            if restored is None:
                ui.error("No checkpoint available to revert.")
                continue
            ui.system(
                f"Reverted to {restored.checkpoint.summary()}. "
                f"Restored {restored.restored_files} file(s) and deleted {restored.deleted_files} file(s)."
            )
            for warning in restored.warnings:
                ui.system(f"Warning: {warning}")
            continue
        if prompt == "/checkpoint" or prompt.startswith("/checkpoint "):
            _, _, remainder = prompt.partition(" ")
            label = build_checkpoint_label("manual", remainder)
            checkpoint = checkpoints.create_checkpoint(state, label)
            ui.system(f"Saved {checkpoint.summary()}.")
            continue
        if prompt == "/skills":
            ui.system(skill_registry.render_list())
            continue
        if prompt == "/tokens":
            active_plan_context = build_active_plan_context()
            state.note_plan_context(active_plan_context)
            snapshot = context_manager.inspect_context(
                state,
                "",
                active_plan=active_plan_context,
                shared_context=build_shared_context_text(),
                active_skill="",
                available_skills=skill_registry.to_prompt_summary(),
            )
            ui.system(format_token_report(state, snapshot))
            continue
        if prompt == "/model":
            ui.system(f"Current model: {config.model}")
            ui.system("Suggested models:")
            for m in AVAILABLE_MODELS:
                marker = " *" if m == config.model else ""
                ui.system(f"  {m}{marker}")
            ui.system("Use '/model <name>' to switch (any OpenRouter model works)")
            continue
        if prompt.startswith("/model "):
            new_model = prompt[7:].strip()
            if new_model == config.model:
                ui.system(f"Already using {new_model}")
                continue
            config = config.with_model(new_model)
            agent = build_agent(config)
            deps = build_deps(
                config.workspace,
                config,
                approval_handler=approvals.request,
                user_question_handler=ui.prompt_user_question,
                tool_event_handler=tool_event_handler,
                tool_mutation_handler=tool_mutation_handler,
                background_manager=bg_manager,
            )
            ui.system(f"Switched to model: {new_model}")
            continue
        if prompt == "/bg":
            tasks = bg_manager.list_all()
            if not tasks:
                ui.system("No background tasks.")
            else:
                ui.system("Background tasks:")
                for task in tasks:
                    ui.system(f"  {task.summary()}")
            continue
        if prompt.startswith("/bg "):
            task_id = prompt[4:].strip()
            task = bg_manager.get(task_id)
            if task is None:
                ui.error(f"Task #{task_id} not found.")
            else:
                ui.system(task.summary())
                if task.status.value != "running":
                    ui.system(f"exit_code={task.exit_code}")
                    output = task.output.strip() if task.output else "(no output)"
                    if len(output) > 2000:
                        output = output[:2000] + "\n... [truncated]"
                    ui.system(output)
            continue

        # Plan commands
        plan_store = get_plan_store()
        if prompt == "/plan":
            plan = plan_store.get_active()
            if plan is None:
                plans = plan_store.list_all()
                if not plans:
                    ui.system("No plans. The agent can create one with create_plan() for complex tasks.")
                else:
                    ui.system("Plans:")
                    for p in plans:
                        ui.system(f"  #{p.id} [{p.status.value}] {p.task}")
            else:
                ui.system(plan.to_display())
            continue
        if prompt == "/plan approve":
            plan = plan_store.get_active()
            if plan is None:
                ui.error("No pending plan to approve.")
            elif plan.status.value != "pending":
                ui.error(f"Plan #{plan.id} is not pending (status: {plan.status.value}).")
            else:
                plan_store.approve(plan.id)
                ui.system(f"Plan #{plan.id} approved! The agent can now execute it.")
            continue
        if prompt == "/plan reject":
            plan = plan_store.get_active()
            if plan is None:
                ui.error("No pending plan to reject.")
            elif plan.status.value != "pending":
                ui.error(f"Plan #{plan.id} is not pending (status: {plan.status.value}).")
            else:
                plan_store.reject(plan.id)
                ui.system(f"Plan #{plan.id} rejected.")
            continue
        if prompt.startswith("/plan "):
            plan_id = prompt[6:].strip()
            plan = plan_store.get(plan_id)
            if plan is None:
                ui.error(f"Plan #{plan_id} not found.")
            else:
                ui.system(plan.to_display())
            continue

        # Subagent commands
        if prompt == "/agents":
            try:
                manager = get_subagent_manager()
                agents = manager.list_agents()
                if not agents:
                    ui.system("No subagents spawned yet.")
                else:
                    ui.system("Subagents:")
                    for a in agents:
                        ui.system(f"  {a['id']}: {a['status']}")
            except ValueError:
                ui.system("No subagents spawned yet.")
            continue
        if prompt == "/context":
            try:
                manager = get_subagent_manager()
                ui.system(manager.get_shared_context().to_summary())
            except ValueError:
                ui.system("No shared context yet.")
            continue

        skill_context = ""
        user_prompt = prompt
        if prompt.startswith("/"):
            command, _, remainder = prompt.partition(" ")
            skill = skill_registry.get_command(command)
            if skill is not None:
                if not remainder.strip():
                    ui.system(f"{skill.slash_command} {skill.description}\nPath: {skill.path}")
                    continue
                skill_context = skill.to_prompt_context()
                user_prompt = remainder.strip()
            else:
                ui.error("Unknown command. Enter / to see available commands.")
                continue
        else:
            # Auto-load matching skill if query matches
            find_matching_skill = getattr(skill_registry, "find_matching_skill", None)
            matched_skill = find_matching_skill(prompt) if callable(find_matching_skill) else None
            if matched_skill:
                skill_context = matched_skill.to_prompt_context()
                ui.system(f"Using skill: {matched_skill.slash_command}")

        checkpoints.create_checkpoint(state, build_checkpoint_label("turn", user_prompt))
        active_plan_context = build_active_plan_context()
        state.note_plan_context(active_plan_context)
        if context_manager.should_refresh_summary(state):
            await refresh_context_summary(agent, deps, context_manager, state, ui, announce=False)

        snapshot = context_manager.inspect_context(
            state,
            user_prompt,
            active_plan=active_plan_context,
            shared_context=build_shared_context_text(),
            active_skill=skill_context,
            available_skills=skill_registry.to_prompt_summary(),
        )
        actual_prompt = snapshot.prompt
        state.last_context_usage = snapshot
        outcome = await run_user_turn(
            actual_prompt,
            config,
            agent,
            deps,
            history=[],
            ui=ui,
            research_subject=user_prompt,
        )

        if not outcome.succeeded or outcome.output is None:
            continue

        state.history = []
        state.record_turn(prompt, outcome.output)
