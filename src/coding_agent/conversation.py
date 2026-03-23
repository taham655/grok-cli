from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from pydantic_ai import ModelMessage


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "make",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "we",
    "what",
    "with",
}

SKIP_DIRS = {".git", ".venv", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
TEXT_FILE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".css",
    ".go",
    ".html",
    ".java",
    ".js",
    ".json",
    ".jsx",
    ".md",
    ".mjs",
    ".py",
    ".rb",
    ".rs",
    ".sh",
    ".sql",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".yaml",
    ".yml",
}


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def _trim_text_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not text:
        return ""

    if estimate_tokens(text) <= max_tokens:
        return text

    max_chars = max_tokens * 4
    clipped = text[: max(0, max_chars - 64)].rstrip()
    return f"{clipped}\n[TRUNCATED: section budget {max_tokens} tokens]"


def _iso_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _tokenize_query(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9_./-]+", text.lower())
    seen: list[str] = []
    for token in tokens:
        normalized = token.strip("._/-")
        if len(normalized) < 3 or normalized in STOPWORDS:
            continue
        if normalized not in seen:
            seen.append(normalized)
    return seen[:12]


@dataclass
class ConversationEntry:
    role: str
    content: str


@dataclass
class ToolEvent:
    tool_name: str
    summary: str
    details: dict[str, str] = field(default_factory=dict)
    created_at: str = field(default_factory=_iso_now)


@dataclass(frozen=True)
class ContextUsageSnapshot:
    prompt: str
    section_tokens: dict[str, int]
    total_tokens: int
    max_context_tokens: int
    output_reserve_tokens: int
    available_input_tokens: int
    remaining_input_tokens: int


@dataclass
class TurnOutcome:
    history: list[ModelMessage]
    output: str | None
    succeeded: bool


@dataclass
class SessionState:
    history: list[ModelMessage] = field(default_factory=list)
    summary: str = ""
    summary_updated_at: str | None = None
    summary_stale: bool = False
    stale_reasons: list[str] = field(default_factory=list)
    conversation_log: list[ConversationEntry] = field(default_factory=list)
    recent_tool_events: list[ToolEvent] = field(default_factory=list)
    modified_files: set[str] = field(default_factory=set)
    files_read: set[str] = field(default_factory=set)
    last_shell_summary: str = ""
    last_web_summary: str = ""
    last_plan_context: str = ""
    last_context_usage: ContextUsageSnapshot | None = None

    def clone(self) -> SessionState:
        return deepcopy(self)

    def restore_from(self, snapshot: SessionState) -> None:
        restored = snapshot.clone()
        self.history = restored.history
        self.summary = restored.summary
        self.summary_updated_at = restored.summary_updated_at
        self.summary_stale = restored.summary_stale
        self.stale_reasons = restored.stale_reasons
        self.conversation_log = restored.conversation_log
        self.recent_tool_events = restored.recent_tool_events
        self.modified_files = restored.modified_files
        self.files_read = restored.files_read
        self.last_shell_summary = restored.last_shell_summary
        self.last_web_summary = restored.last_web_summary
        self.last_plan_context = restored.last_plan_context
        self.last_context_usage = restored.last_context_usage

    def record_turn(self, user_prompt: str, assistant_output: str) -> None:
        self.conversation_log.append(ConversationEntry(role="user", content=user_prompt))
        self.conversation_log.append(ConversationEntry(role="assistant", content=assistant_output))

    def record_tool_event(self, tool_name: str, payload: dict[str, str]) -> None:
        summary = payload.get("summary", tool_name)
        details = {str(key): str(value) for key, value in payload.items()}
        self.recent_tool_events.append(ToolEvent(tool_name=tool_name, summary=summary, details=details))
        self.recent_tool_events = self.recent_tool_events[-12:]

        path = payload.get("path")
        if tool_name == "read_file" and path:
            self.files_read.add(path)
        if tool_name in {"write_file", "edit_file"} and path:
            self.modified_files.add(path)
            self.mark_summary_stale(f"{tool_name} modified {path}")
        if tool_name == "run_shell":
            self.last_shell_summary = summary
            self.mark_summary_stale(f"shell state changed via `{payload.get('command', 'command')}`")
        if tool_name == "web_search":
            self.last_web_summary = summary

    def mark_summary_stale(self, reason: str) -> None:
        cleaned = reason.strip()
        if not cleaned:
            return
        self.summary_stale = True
        if cleaned not in self.stale_reasons:
            self.stale_reasons.append(cleaned)
        self.stale_reasons = self.stale_reasons[-6:]

    def note_plan_context(self, plan_context: str) -> None:
        normalized = plan_context.strip()
        if normalized != self.last_plan_context:
            if self.last_plan_context and normalized:
                self.mark_summary_stale("active plan changed")
            elif self.last_plan_context != normalized:
                self.mark_summary_stale("plan state changed")
            self.last_plan_context = normalized

    def clear(self) -> None:
        self.history = []
        self.summary = ""
        self.summary_updated_at = None
        self.summary_stale = False
        self.stale_reasons = []
        self.conversation_log = []
        self.recent_tool_events = []
        self.modified_files = set()
        self.files_read = set()
        self.last_shell_summary = ""
        self.last_web_summary = ""
        self.last_plan_context = ""
        self.last_context_usage = None

    def apply_compaction(
        self,
        summary: str,
        keep_recent_messages: int = 6,
        keep_recent_events: int = 8,
    ) -> None:
        self.summary = summary.strip()
        self.summary_updated_at = _iso_now()
        self.summary_stale = False
        self.stale_reasons = []
        if keep_recent_messages > 0:
            self.conversation_log = self.conversation_log[-keep_recent_messages:]
        if keep_recent_events > 0:
            self.recent_tool_events = self.recent_tool_events[-keep_recent_events:]
        self.history = []


class ContextManager:
    def __init__(
        self,
        workspace: Path,
        *,
        max_context_tokens: int,
        output_reserve_tokens: int,
        auto_compact_threshold_tokens: int,
        max_recent_messages: int,
        retrieval_max_files: int,
        retrieval_max_file_chars: int,
        retrieval_snippet_lines: int,
    ) -> None:
        self.workspace = workspace
        self.max_context_tokens = max_context_tokens
        self.output_reserve_tokens = output_reserve_tokens
        self.auto_compact_threshold_tokens = auto_compact_threshold_tokens
        self.max_recent_messages = max_recent_messages
        self.retrieval_max_files = retrieval_max_files
        self.retrieval_max_file_chars = retrieval_max_file_chars
        self.retrieval_snippet_lines = retrieval_snippet_lines

    def should_refresh_summary(self, state: SessionState) -> bool:
        conversation_tokens = sum(estimate_tokens(entry.content) for entry in state.conversation_log)
        if state.summary_stale and (state.summary or state.recent_tool_events):
            return True
        if len(state.conversation_log) > self.max_recent_messages:
            return True
        return conversation_tokens >= self.auto_compact_threshold_tokens

    def build_compaction_prompt(self, state: SessionState) -> str:
        transcript_lines: list[str] = []
        if state.summary:
            transcript_lines.append("Existing summary:")
            transcript_lines.append(state.summary.strip())
            transcript_lines.append("")

        if state.stale_reasons:
            transcript_lines.append("Summary refresh reasons:")
            for reason in state.stale_reasons:
                transcript_lines.append(f"- {reason}")
            transcript_lines.append("")

        if state.recent_tool_events:
            transcript_lines.append("Recent tool activity:")
            for event in state.recent_tool_events[-8:]:
                transcript_lines.append(f"- {event.tool_name}: {event.summary}")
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
            "- Working State\n"
            "- Open Items\n\n"
            "Keep concrete facts, file names, commands, errors, and unresolved work.\n"
            "If the previous summary may be stale, refresh it using the newer evidence.\n"
            "Avoid filler.\n\n"
            f"{transcript}"
        )

    def build_prompt(
        self,
        state: SessionState,
        prompt: str,
        *,
        active_plan: str = "",
        shared_context: str = "",
        active_skill: str = "",
        available_skills: str = "",
    ) -> str:
        snapshot = self.inspect_context(
            state,
            prompt,
            active_plan=active_plan,
            shared_context=shared_context,
            active_skill=active_skill,
            available_skills=available_skills,
        )
        return snapshot.prompt

    def inspect_context(
        self,
        state: SessionState,
        prompt: str,
        *,
        active_plan: str = "",
        shared_context: str = "",
        active_skill: str = "",
        available_skills: str = "",
    ) -> ContextUsageSnapshot:
        available_tokens = max(2_000, self.max_context_tokens - self.output_reserve_tokens)
        section_budgets = {
            "summary": int(available_tokens * 0.16),
            "plan": int(available_tokens * 0.10),
            "active_skill": int(available_tokens * 0.14),
            "available_skills": int(available_tokens * 0.08),
            "working_state": int(available_tokens * 0.14),
            "shared_context": int(available_tokens * 0.10),
            "retrieved_context": int(available_tokens * 0.16),
            "recent_messages": int(available_tokens * 0.14),
        }

        summary_text = state.summary or "(none)"
        if state.summary_stale and state.stale_reasons:
            stale_block = "; ".join(state.stale_reasons)
            summary_text = f"[POTENTIALLY STALE: {stale_block}]\n{summary_text}"

        working_lines = [
            f"summary_updated_at: {state.summary_updated_at or 'never'}",
            (
                "modified_files: "
                + (", ".join(sorted(state.modified_files)[-8:]) if state.modified_files else "(none)")
            ),
            "last_shell: " + (state.last_shell_summary or "(none)"),
            "last_web_search: " + (state.last_web_summary or "(none)"),
        ]
        if state.recent_tool_events:
            working_lines.append("recent_tool_activity:")
            for event in state.recent_tool_events[-6:]:
                working_lines.append(f"- {event.tool_name}: {event.summary}")

        recent_messages_lines = []
        recent_entries = state.conversation_log[-self.max_recent_messages :]
        for entry in recent_entries:
            recent_messages_lines.append(f"{entry.role.upper()}: {entry.content.strip()}")
        if not recent_messages_lines:
            recent_messages_lines.append("(none)")

        retrieved_context = self.retrieve_code_context(prompt, preferred_paths=state.modified_files | state.files_read)

        rendered_sections = {
            "summary": _trim_text_to_tokens(summary_text, section_budgets["summary"]),
            "plan": _trim_text_to_tokens(active_plan or "(none)", section_budgets["plan"]),
            "active_skill": _trim_text_to_tokens(active_skill or "(none)", section_budgets["active_skill"]),
            "available_skills": _trim_text_to_tokens(available_skills or "(none)", section_budgets["available_skills"]),
            "working_state": _trim_text_to_tokens("\n".join(working_lines), section_budgets["working_state"]),
            "shared_context": _trim_text_to_tokens(shared_context or "(none)", section_budgets["shared_context"]),
            "retrieved_context": _trim_text_to_tokens(retrieved_context or "(none)", section_budgets["retrieved_context"]),
            "recent_messages": _trim_text_to_tokens("\n".join(recent_messages_lines), section_budgets["recent_messages"]),
            "user_message": prompt,
        }

        sections = [
            "<context>",
            "<conversation_summary>",
            rendered_sections["summary"],
            "</conversation_summary>",
            "<active_plan>",
            rendered_sections["plan"],
            "</active_plan>",
            "<active_skill>",
            rendered_sections["active_skill"],
            "</active_skill>",
            "<available_skills>",
            rendered_sections["available_skills"],
            "</available_skills>",
            "<working_state>",
            rendered_sections["working_state"],
            "</working_state>",
            "<shared_findings>",
            rendered_sections["shared_context"],
            "</shared_findings>",
            "<retrieved_code_context>",
            rendered_sections["retrieved_context"],
            "</retrieved_code_context>",
            "<recent_messages>",
            rendered_sections["recent_messages"],
            "</recent_messages>",
            "</context>",
            "",
            "Use the structured context above when answering the next user message.",
            "<user_message>",
            rendered_sections["user_message"],
            "</user_message>",
        ]
        prompt_text = "\n".join(sections)
        section_tokens = {
            key: estimate_tokens(value)
            for key, value in rendered_sections.items()
        }
        total_tokens = estimate_tokens(prompt_text)
        remaining_input_tokens = max(0, available_tokens - total_tokens)
        return ContextUsageSnapshot(
            prompt=prompt_text,
            section_tokens=section_tokens,
            total_tokens=total_tokens,
            max_context_tokens=self.max_context_tokens,
            output_reserve_tokens=self.output_reserve_tokens,
            available_input_tokens=available_tokens,
            remaining_input_tokens=remaining_input_tokens,
        )

    def retrieve_code_context(self, query: str, *, preferred_paths: set[str] | None = None) -> str:
        terms = _tokenize_query(query)
        if not terms:
            return ""

        preferred_paths = preferred_paths or set()
        candidates: list[tuple[int, Path]] = []
        for path in self.workspace.rglob("*"):
            if not path.is_file():
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.suffix.lower() not in TEXT_FILE_SUFFIXES:
                continue

            relative = str(path.relative_to(self.workspace))
            lowered_path = relative.lower()
            path_score = sum(4 for term in terms if term in lowered_path)
            if relative in preferred_paths:
                path_score += 6
            if path_score == 0 and path.suffix.lower() not in {".py", ".md", ".toml", ".json"}:
                continue
            candidates.append((path_score, path))

        candidates.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
        top_candidates = [path for _, path in candidates[:25]]

        ranked: list[tuple[int, Path, str]] = []
        for path in top_candidates:
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            clipped = text[: self.retrieval_max_file_chars]
            lowered = clipped.lower()
            content_score = sum(lowered.count(term) for term in terms)
            relative = str(path.relative_to(self.workspace))
            total_score = content_score * 2 + sum(4 for term in terms if term in relative.lower())
            if relative in preferred_paths:
                total_score += 6
            if total_score <= 0:
                continue
            ranked.append((total_score, path, clipped))

        ranked.sort(key=lambda item: (item[0], str(item[1])), reverse=True)

        sections: list[str] = []
        for _, path, text in ranked[: self.retrieval_max_files]:
            excerpt = self._extract_relevant_excerpt(text, terms)
            if not excerpt:
                continue
            sections.append(f"File: {path.relative_to(self.workspace)}")
            sections.append(excerpt)
            sections.append("")

        return "\n".join(sections).strip()

    def _extract_relevant_excerpt(self, text: str, terms: list[str]) -> str:
        lines = text.splitlines()
        if not lines:
            return ""

        match_indexes = [
            index for index, line in enumerate(lines) if any(term in line.lower() for term in terms)
        ]

        if not match_indexes:
            snippet = lines[: self.retrieval_snippet_lines]
            return "\n".join(f"{idx + 1}: {line}" for idx, line in enumerate(snippet))

        windows: list[tuple[int, int]] = []
        for index in match_indexes[:4]:
            start = max(0, index - 3)
            end = min(len(lines), index + 4)
            windows.append((start, end))

        merged: list[tuple[int, int]] = []
        for start, end in windows:
            if not merged or start > merged[-1][1]:
                merged.append((start, end))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))

        excerpt_lines: list[str] = []
        rendered_lines = 0
        for start, end in merged:
            if rendered_lines >= self.retrieval_snippet_lines:
                break
            for line_no in range(start, end):
                excerpt_lines.append(f"{line_no + 1}: {lines[line_no]}")
                rendered_lines += 1
                if rendered_lines >= self.retrieval_snippet_lines:
                    break
            if rendered_lines < self.retrieval_snippet_lines:
                excerpt_lines.append("...")

        return "\n".join(excerpt_lines).rstrip()
