from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .conversation import SessionState, _iso_now


def _truncate_label(text: str, limit: int = 48) -> str:
    normalized = " ".join(text.split()).strip()
    if not normalized:
        return "checkpoint"
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."


@dataclass
class SessionCheckpoint:
    id: int
    label: str
    state: SessionState
    created_at: str = field(default_factory=_iso_now)
    file_snapshots: dict[str, str | None] = field(default_factory=dict)
    shell_commands: list[str] = field(default_factory=list)

    def summary(self) -> str:
        shell_note = " [shell side effects]" if self.shell_commands else ""
        file_count = len(self.file_snapshots)
        return (
            f"#{self.id} {self.label} "
            f"({file_count} tracked file{'s' if file_count != 1 else ''}){shell_note}"
        )


@dataclass(frozen=True)
class CheckpointRestoreResult:
    checkpoint: SessionCheckpoint
    restored_files: int
    deleted_files: int
    warnings: list[str]


class CheckpointManager:
    """In-memory checkpoint stack for the current interactive session."""

    def __init__(self, workspace: Path, *, max_checkpoints: int = 20) -> None:
        self.workspace = workspace.resolve()
        self.max_checkpoints = max_checkpoints
        self._next_id = 1
        self._checkpoints: list[SessionCheckpoint] = []

    def create_checkpoint(self, state: SessionState, label: str) -> SessionCheckpoint:
        checkpoint = SessionCheckpoint(
            id=self._next_id,
            label=_truncate_label(label),
            state=state.clone(),
        )
        self._next_id += 1
        self._checkpoints.append(checkpoint)
        if len(self._checkpoints) > self.max_checkpoints:
            self._checkpoints.pop(0)
        return checkpoint

    def list_checkpoints(self) -> list[SessionCheckpoint]:
        return list(self._checkpoints)

    def track_file_change(self, path: str) -> None:
        resolved = self._resolve_workspace_path(path)
        if resolved is None:
            return

        relative_path = str(resolved.relative_to(self.workspace))
        existing_content: str | None
        if resolved.exists():
            try:
                existing_content = resolved.read_text(encoding="utf-8")
            except Exception:
                return
        else:
            existing_content = None

        for checkpoint in self._checkpoints:
            checkpoint.file_snapshots.setdefault(relative_path, existing_content)

    def record_shell_mutation(self, command: str) -> None:
        summary = _truncate_label(command, limit=80)
        for checkpoint in self._checkpoints:
            if summary not in checkpoint.shell_commands:
                checkpoint.shell_commands.append(summary)
                checkpoint.shell_commands = checkpoint.shell_commands[-5:]

    def revert_last(self, state: SessionState) -> CheckpointRestoreResult | None:
        if not self._checkpoints:
            return None

        checkpoint = self._checkpoints.pop()
        restored_files = 0
        deleted_files = 0
        warnings: list[str] = []

        for relative_path, content in checkpoint.file_snapshots.items():
            resolved = self.workspace / relative_path
            try:
                if content is None:
                    if resolved.exists():
                        resolved.unlink()
                        deleted_files += 1
                    continue

                resolved.parent.mkdir(parents=True, exist_ok=True)
                current = resolved.read_text(encoding="utf-8") if resolved.exists() else None
                if current != content:
                    resolved.write_text(content, encoding="utf-8")
                    restored_files += 1
            except Exception as exc:
                warnings.append(f"{relative_path}: {exc}")

        if checkpoint.shell_commands:
            warnings.append(
                "Shell commands ran after this checkpoint, so non-file side effects may still remain."
            )

        state.restore_from(checkpoint.state)
        return CheckpointRestoreResult(
            checkpoint=checkpoint,
            restored_files=restored_files,
            deleted_files=deleted_files,
            warnings=warnings,
        )

    def _resolve_workspace_path(self, path: str) -> Path | None:
        try:
            candidate = Path(path)
            resolved = (candidate if candidate.is_absolute() else self.workspace / candidate).resolve()
        except Exception:
            return None

        if resolved != self.workspace and self.workspace not in resolved.parents:
            return None
        return resolved
