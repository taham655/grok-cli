"""Task management system for tracking multi-step work."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


@dataclass
class Task:
    id: str
    subject: str
    description: str
    status: TaskStatus = TaskStatus.PENDING
    owner: str | None = None
    blocked_by: list[str] = field(default_factory=list)
    blocks: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "subject": self.subject,
            "description": self.description,
            "status": self.status.value,
            "owner": self.owner,
            "blocked_by": self.blocked_by,
            "blocks": self.blocks,
            "metadata": self.metadata,
        }

    def summary(self) -> str:
        """Return a brief summary for task list display."""
        status_icon = {
            TaskStatus.PENDING: "[ ]",
            TaskStatus.IN_PROGRESS: "[~]",
            TaskStatus.COMPLETED: "[x]",
        }[self.status]
        blocked = f" (blocked by: {', '.join(self.blocked_by)})" if self.blocked_by else ""
        owner = f" @{self.owner}" if self.owner else ""
        return f"#{self.id} {status_icon} {self.subject}{owner}{blocked}"


class TaskStore:
    """In-memory task store for the current session."""

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._next_id: int = 1

    def create(
        self,
        subject: str,
        description: str,
        owner: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Task:
        """Create a new task and return it."""
        task_id = str(self._next_id)
        self._next_id += 1

        task = Task(
            id=task_id,
            subject=subject,
            description=description,
            owner=owner,
            metadata=metadata or {},
        )
        self._tasks[task_id] = task
        return task

    def get(self, task_id: str) -> Task | None:
        """Get a task by ID."""
        return self._tasks.get(task_id)

    def list_all(self) -> list[Task]:
        """List all tasks sorted by ID."""
        return sorted(self._tasks.values(), key=lambda t: int(t.id))

    def update(
        self,
        task_id: str,
        status: TaskStatus | None = None,
        subject: str | None = None,
        description: str | None = None,
        owner: str | None = None,
        add_blocked_by: list[str] | None = None,
        add_blocks: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Task | None:
        """Update a task. Returns the updated task or None if not found."""
        task = self._tasks.get(task_id)
        if task is None:
            return None

        if status is not None:
            task.status = status
        if subject is not None:
            task.subject = subject
        if description is not None:
            task.description = description
        if owner is not None:
            task.owner = owner
        if add_blocked_by:
            for dep_id in add_blocked_by:
                if dep_id not in task.blocked_by:
                    task.blocked_by.append(dep_id)
        if add_blocks:
            for dep_id in add_blocks:
                if dep_id not in task.blocks:
                    task.blocks.append(dep_id)
        if metadata:
            for key, value in metadata.items():
                if value is None:
                    task.metadata.pop(key, None)
                else:
                    task.metadata[key] = value

        return task

    def delete(self, task_id: str) -> bool:
        """Delete a task. Returns True if deleted, False if not found."""
        if task_id in self._tasks:
            # Remove from other tasks' blocked_by and blocks lists
            for task in self._tasks.values():
                if task_id in task.blocked_by:
                    task.blocked_by.remove(task_id)
                if task_id in task.blocks:
                    task.blocks.remove(task_id)

            del self._tasks[task_id]
            return True
        return False

    def clear(self) -> None:
        """Clear all tasks."""
        self._tasks.clear()
        self._next_id = 1


# Global task store for the session
_task_store: TaskStore | None = None


def get_task_store() -> TaskStore:
    """Get or create the global task store."""
    global _task_store
    if _task_store is None:
        _task_store = TaskStore()
    return _task_store


def reset_task_store() -> None:
    """Reset the global task store."""
    global _task_store
    _task_store = None
