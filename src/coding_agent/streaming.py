from __future__ import annotations

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    FinalResultEvent,
    FunctionToolCallEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPartDelta,
    UsageLimits,
)

from .agent import AgentDeps
from .conversation import TurnOutcome
from .terminal import TerminalUI


def extract_tool_params(tool_part) -> object | None:
    for attr_name in ("args", "arguments", "tool_args"):
        if hasattr(tool_part, attr_name):
            return getattr(tool_part, attr_name)
    return None


async def run_streaming_turn(
    prompt: str,
    agent: Agent[AgentDeps, str],
    deps: AgentDeps,
    history=None,
    ui: TerminalUI | None = None,
) -> TurnOutcome:
    result = None
    thinking_active = False

    if ui is not None:
        ui.start_thinking()
        thinking_active = True

    try:
        async for event in agent.run_stream_events(
            prompt,
            deps=deps,
            message_history=history or [],
            usage_limits=UsageLimits(request_limit=25),
        ):
            if isinstance(event, FunctionToolCallEvent):
                if ui is not None:
                    if thinking_active:
                        await ui.stop_thinking()
                        thinking_active = False
                    ui.show_tool_call(event.part.tool_name, extract_tool_params(event.part))
                continue

            if isinstance(event, PartStartEvent):
                if ui is not None:
                    if thinking_active:
                        await ui.stop_thinking()
                        thinking_active = False
                    content = getattr(event.part, "content", "")
                    if isinstance(content, str):
                        ui.add_text_part(event.index, content)
                continue

            if isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                if ui is not None:
                    if thinking_active:
                        await ui.stop_thinking()
                        thinking_active = False
                    ui.add_text_delta(event.index, event.delta.content_delta)
                continue

            if isinstance(event, FinalResultEvent):
                if ui is not None:
                    if thinking_active:
                        await ui.stop_thinking()
                        thinking_active = False
                    ui.mark_final_output()
                continue

            if isinstance(event, AgentRunResultEvent):
                if ui is not None and thinking_active:
                    await ui.stop_thinking()
                    thinking_active = False
                result = event.result
    except Exception as exc:  # pragma: no cover - runtime guard
        if ui is not None:
            if thinking_active:
                await ui.stop_thinking()
            ui.error(f"agent error: {exc}")
            ui.finish_turn()
        return TurnOutcome(history=list(history or []), output=None, succeeded=False)

    if ui is not None:
        if thinking_active:
            await ui.stop_thinking()
        ui.finish_turn()

    if result is None:
        if ui is not None:
            ui.system("No result returned.")
        return TurnOutcome(history=list(history or []), output=None, succeeded=False)

    updated_history = list(history or [])
    updated_history.extend(result.new_messages())
    return TurnOutcome(history=updated_history, output=result.output, succeeded=True)
