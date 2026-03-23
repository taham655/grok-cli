"""Background task management for long-running shell commands."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class BackgroundTaskStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class BackgroundTask:
    id: str
    command: str
    started_at: datetime
    status: BackgroundTaskStatus = BackgroundTaskStatus.RUNNING
    output: str = ""
    exit_code: int | None = None
    completed_at: datetime | None = None

    def summary(self) -> str:
        """Return a brief summary for display."""
        status_icon = {
            BackgroundTaskStatus.RUNNING: "[~]",
            BackgroundTaskStatus.COMPLETED: "[x]",
            BackgroundTaskStatus.FAILED: "[!]",
        }[self.status]

        duration = ""
        if self.status == BackgroundTaskStatus.RUNNING:
            elapsed = datetime.now() - self.started_at
            duration = f" ({elapsed.seconds}s)"
        elif self.completed_at:
            elapsed = self.completed_at - self.started_at
            duration = f" ({elapsed.seconds}s)"

        cmd_preview = self.command[:50] + "..." if len(self.command) > 50 else self.command
        return f"#{self.id} {status_icon} {cmd_preview}{duration}"


class BackgroundTaskManager:
    """Manages background shell tasks."""

    def __init__(self) -> None:
        self._tasks: dict[str, BackgroundTask] = {}
        self._next_id: int = 1
        self._processes: dict[str, asyncio.subprocess.Process] = {}

    async def run_background(
        self,
        command: str,
        cwd: str,
        timeout: int = 600,
    ) -> BackgroundTask:
        """Start a command in the background and return immediately."""
        task_id = str(self._next_id)
        self._next_id += 1

        task = BackgroundTask(
            id=task_id,
            command=command,
            started_at=datetime.now(),
        )
        self._tasks[task_id] = task

        # Start the process
        asyncio.create_task(self._run_process(task, cwd, timeout))

        return task

    async def _run_process(self, task: BackgroundTask, cwd: str, timeout: int) -> None:
        """Run the process and update task when complete."""
        try:
            process = await asyncio.create_subprocess_shell(
                f"bash -lc {repr(task.command)}",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=cwd,
            )
            self._processes[task.id] = process

            try:
                stdout, _ = await asyncio.wait_for(
                    process.communicate(),
                    timeout=timeout,
                )
                task.output = stdout.decode("utf-8", errors="replace") if stdout else ""
                task.exit_code = process.returncode
                task.status = (
                    BackgroundTaskStatus.COMPLETED
                    if process.returncode == 0
                    else BackgroundTaskStatus.FAILED
                )
            except asyncio.TimeoutError:
                process.kill()
                task.output = "[timed out]"
                task.exit_code = -1
                task.status = BackgroundTaskStatus.FAILED

        except Exception as e:
            task.output = f"[error: {e}]"
            task.exit_code = -1
            task.status = BackgroundTaskStatus.FAILED

        finally:
            task.completed_at = datetime.now()
            self._processes.pop(task.id, None)

    def get(self, task_id: str) -> BackgroundTask | None:
        """Get a task by ID."""
        return self._tasks.get(task_id)

    def list_all(self) -> list[BackgroundTask]:
        """List all tasks, most recent first."""
        return sorted(self._tasks.values(), key=lambda t: t.started_at, reverse=True)

    def list_running(self) -> list[BackgroundTask]:
        """List only running tasks."""
        return [t for t in self._tasks.values() if t.status == BackgroundTaskStatus.RUNNING]

    def get_output(self, task_id: str) -> str | None:
        """Get output of a completed task."""
        task = self._tasks.get(task_id)
        if task is None:
            return None
        if task.status == BackgroundTaskStatus.RUNNING:
            return "[still running]"
        return task.output

    def clear_completed(self) -> int:
        """Remove completed tasks. Returns count removed."""
        to_remove = [
            tid for tid, t in self._tasks.items()
            if t.status != BackgroundTaskStatus.RUNNING
        ]
        for tid in to_remove:
            del self._tasks[tid]
        return len(to_remove)


# Global instance
_manager: BackgroundTaskManager | None = None


def get_background_manager() -> BackgroundTaskManager:
    """Get or create the global background task manager."""
    global _manager
    if _manager is None:
        _manager = BackgroundTaskManager()
    return _manager
