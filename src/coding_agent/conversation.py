from __future__ import annotations

from dataclasses import dataclass, field

from pydantic_ai import ModelMessage


@dataclass
class ConversationEntry:
    role: str
    content: str


@dataclass
class TurnOutcome:
    history: list[ModelMessage]
    output: str | None
    succeeded: bool


@dataclass
class SessionState:
    history: list[ModelMessage] = field(default_factory=list)
    summary: str = ""
    conversation_log: list[ConversationEntry] = field(default_factory=list)
    needs_context_seed: bool = False

    def record_turn(self, user_prompt: str, assistant_output: str) -> None:
        self.conversation_log.append(ConversationEntry(role="user", content=user_prompt))
        self.conversation_log.append(ConversationEntry(role="assistant", content=assistant_output))

    def clear(self) -> None:
        self.history = []
        self.summary = ""
        self.conversation_log = []
        self.needs_context_seed = False

    def apply_compaction(self, summary: str) -> None:
        self.summary = summary.strip()
        self.conversation_log = self.conversation_log[-4:]
        self.history = []
        self.needs_context_seed = True


def build_compaction_prompt(state: SessionState) -> str:
    transcript_lines: list[str] = []
    if state.summary:
        transcript_lines.append("Existing summary:")
        transcript_lines.append(state.summary.strip())
        transcript_lines.append("")

    transcript_lines.append("Conversation transcript:")
    for entry in state.conversation_log:
        transcript_lines.append(f"{entry.role.upper()}: {entry.content.strip()}")

    transcript = "\n".join(transcript_lines).strip()
    return (
        "Summarize this coding-agent conversation for future context.\n\n"
        "Return a compact summary with these headings:\n"
        "- Goal\n"
        "- Decisions\n"
        "- Code/Files\n"
        "- Open Items\n\n"
        "Keep concrete facts, file names, commands, errors, and unresolved work.\n"
        "Avoid filler.\n\n"
        f"{transcript}"
    )


def build_seeded_prompt(state: SessionState, prompt: str) -> str:
    context_lines: list[str] = [
        "Use this compacted conversation context when answering the next user message.",
        "",
        "Summary:",
        state.summary or "(none)",
        "",
        "Most recent messages:",
    ]

    if state.conversation_log:
        for entry in state.conversation_log:
            context_lines.append(f"{entry.role.upper()}: {entry.content.strip()}")
    else:
        context_lines.append("(none)")

    context_lines.extend(
        [
            "",
            "Respond normally to the new user message below.",
            f"USER: {prompt}",
        ]
    )
    return "\n".join(context_lines)
