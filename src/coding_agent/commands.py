from __future__ import annotations

from .skills import SkillDefinition


BASE_COMMAND_HELP = {
    "/": "Show all slash commands.",
    "/help": "Show available commands.",
    "/bg": "List background tasks. Use '/bg <id>' to see task output.",
    "/model": "Show current model. Use '/model <name>' to switch (any model name works).",
    "/plan": "Show current plan. Use '/plan approve' or '/plan reject'.",
    "/agents": "List all spawned subagents and their status.",
    "/context": "Show shared context/findings from subagents.",
    "/checkpoint": "Save a manual checkpoint. Use '/checkpoint <label>' to name it.",
    "/checkpoints": "List saved checkpoints for this session.",
    "/compact": "Summarize older context and keep only the summary plus the last 4 messages.",
    "/revert": "Restore the most recent checkpoint and roll back tracked file edits.",
    "/skills": "List locally discovered skills and their slash commands.",
    "/tokens": "Show estimated current context-token usage and window size.",
    "/reset": "Clear the conversation history.",
    "/exit": "Quit GROK CLI.",
}


def build_command_help(skills: list[SkillDefinition] | None = None) -> dict[str, str]:
    command_help = dict(BASE_COMMAND_HELP)
    for skill in skills or []:
        command_help[skill.slash_command] = skill.help_text()
    return command_help
