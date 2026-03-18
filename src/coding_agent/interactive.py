from __future__ import annotations

from .approval import ApprovalManager
from .agent import build_agent, build_deps
from .config import AgentConfig
from .conversation import SessionState, build_compaction_prompt, build_seeded_prompt
from .research import run_user_turn
from .streaming import run_streaming_turn
from .terminal import TerminalUI, build_prompt_session


async def compact_conversation(agent, deps, state: SessionState, ui: TerminalUI) -> None:
    if not state.conversation_log and not state.summary:
        ui.system("Nothing to compact yet.")
        return

    ui.system("Compacting conversation...")
    outcome = await run_streaming_turn(build_compaction_prompt(state), agent, deps, history=[], ui=None)

    if not outcome.succeeded or not outcome.output:
        ui.error("Compaction failed. Conversation history was left unchanged.")
        return

    state.apply_compaction(outcome.output)
    ui.system("Conversation compacted. Kept the summary plus the last 4 messages.")


async def repl(config: AgentConfig) -> None:
    ui = TerminalUI.build()
    state = SessionState()
    agent = build_agent(config)
    approvals = ApprovalManager(config.workspace, ui=ui)
    deps = build_deps(config.workspace, config, approval_handler=approvals.request)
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
        if prompt in {"/", "/help"}:
            ui.show_commands()
            continue
        if prompt == "/exit":
            break
        if prompt == "/reset":
            state.clear()
            ui.system("History cleared.")
            continue
        if prompt == "/compact":
            await compact_conversation(agent, deps, state, ui)
            continue
        if prompt.startswith("/"):
            ui.error("Unknown command. Enter / to see available commands.")
            continue

        actual_prompt = build_seeded_prompt(state, prompt) if state.needs_context_seed else prompt
        outcome = await run_user_turn(
            actual_prompt,
            config,
            agent,
            deps,
            history=state.history,
            ui=ui,
            research_subject=prompt,
        )

        if not outcome.succeeded or outcome.output is None:
            continue

        state.history = outcome.history
        state.record_turn(prompt, outcome.output)
        state.needs_context_seed = False
