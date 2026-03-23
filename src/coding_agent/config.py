from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


DEFAULT_MODEL = "x-ai/grok-4.20-beta"

AVAILABLE_MODELS = [
    "x-ai/grok-4.20-beta",
    "x-ai/grok-3-beta",
    "x-ai/grok-3-fast-beta",
    "x-ai/grok-3-mini-beta",
    "x-ai/grok-2-1212",
]


@dataclass(frozen=True)
class AgentConfig:
    workspace: Path
    model: str
    skills_directory: Path
    max_read_bytes: int = 60_000
    max_search_results: int = 200
    max_shell_output: int = 20_000
    shell_timeout_seconds: int = 120  # 2 minutes default
    max_shell_timeout_seconds: int = 600  # 10 minutes max
    max_context_tokens: int = 32_000
    context_output_reserve_tokens: int = 4_000
    auto_compact_threshold_tokens: int = 12_000
    max_recent_messages: int = 6
    retrieval_max_files: int = 3
    retrieval_max_file_chars: int = 12_000
    retrieval_snippet_lines: int = 60

    @classmethod
    def from_env(cls, workspace: Optional[Path] = None, model: Optional[str] = None) -> "AgentConfig":
        chosen_workspace = (workspace or Path.cwd()).resolve()
        chosen_model = model or os.getenv("CODING_AGENT_MODEL", DEFAULT_MODEL)
        return cls(
            workspace=chosen_workspace,
            model=chosen_model,
            skills_directory=Path(os.getenv("CODING_AGENT_SKILLS_DIR", str(Path.home() / ".agents" / "skills"))).expanduser(),
            max_context_tokens=int(os.getenv("CODING_AGENT_MAX_CONTEXT_TOKENS", "32000")),
            context_output_reserve_tokens=int(os.getenv("CODING_AGENT_OUTPUT_RESERVE_TOKENS", "4000")),
            auto_compact_threshold_tokens=int(os.getenv("CODING_AGENT_AUTO_COMPACT_TOKENS", "12000")),
            max_recent_messages=int(os.getenv("CODING_AGENT_MAX_RECENT_MESSAGES", "6")),
            retrieval_max_files=int(os.getenv("CODING_AGENT_RETRIEVAL_MAX_FILES", "3")),
            retrieval_max_file_chars=int(os.getenv("CODING_AGENT_RETRIEVAL_MAX_FILE_CHARS", "12000")),
            retrieval_snippet_lines=int(os.getenv("CODING_AGENT_RETRIEVAL_SNIPPET_LINES", "60")),
        )

    def with_model(self, model: str) -> "AgentConfig":
        """Return a new config with the specified model."""
        from dataclasses import replace
        return replace(self, model=model)
