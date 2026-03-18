from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


DEFAULT_MODEL = "anthropic/claude-sonnet-4-5"


@dataclass(frozen=True)
class AgentConfig:
    workspace: Path
    model: str
    max_read_bytes: int = 60_000
    max_search_results: int = 200
    max_shell_output: int = 20_000
    shell_timeout_seconds: int = 60

    @classmethod
    def from_env(cls, workspace: Optional[Path] = None, model: Optional[str] = None) -> "AgentConfig":
        chosen_workspace = (workspace or Path.cwd()).resolve()
        chosen_model = model or os.getenv("CODING_AGENT_MODEL", DEFAULT_MODEL)
        return cls(workspace=chosen_workspace, model=chosen_model)
