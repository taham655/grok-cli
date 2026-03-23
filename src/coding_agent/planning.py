"""Plan mode for complex task execution with user approval."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class PlanStatus(str, Enum):
    DRAFT = "draft"           # Being created
    PENDING = "pending"       # Awaiting user approval
    APPROVED = "approved"     # User approved, ready to execute
    EXECUTING = "executing"   # Currently being executed
    COMPLETED = "completed"   # Successfully completed
    REJECTED = "rejected"     # User rejected


@dataclass
class PlanStep:
    description: str
    files: list[str] = field(default_factory=list)
    completed: bool = False


@dataclass
class Plan:
    id: str
    task: str
    summary: str
    steps: list[PlanStep]
    status: PlanStatus = PlanStatus.DRAFT
    created_at: datetime = field(default_factory=datetime.now)
    risks: list[str] = field(default_factory=list)
    current_step: int = 0

    def to_display(self) -> str:
        """Format plan for terminal display."""
        lines = [
            f"Plan #{self.id}: {self.task}",
            f"Status: {self.status.value}",
            "",
            "Summary:",
            f"  {self.summary}",
            "",
            "Steps:",
        ]

        for i, step in enumerate(self.steps, 1):
            status = "[x]" if step.completed else f"[{i}]"
            lines.append(f"  {status} {step.description}")
            if step.files:
                for f in step.files:
                    lines.append(f"      - {f}")

        if self.risks:
            lines.append("")
            lines.append("Risks:")
            for risk in self.risks:
                lines.append(f"  ! {risk}")

        return "\n".join(lines)

    def to_prompt(self) -> str:
        """Format plan as context for the agent."""
        lines = [
            f"APPROVED PLAN - Execute these steps:",
            f"Task: {self.task}",
            "",
        ]

        for i, step in enumerate(self.steps, 1):
            status = "DONE" if step.completed else "TODO"
            lines.append(f"Step {i} [{status}]: {step.description}")
            if step.files:
                lines.append(f"  Files: {', '.join(step.files)}")

        lines.append("")
        lines.append(f"Currently on step {self.current_step + 1}. Execute each step in order.")

        return "\n".join(lines)


class PlanStore:
    """Manages plans for the current session."""

    def __init__(self) -> None:
        self._plans: dict[str, Plan] = {}
        self._next_id: int = 1
        self._active_plan: str | None = None

    def create(
        self,
        task: str,
        summary: str,
        steps: list[dict[str, Any]],
        risks: list[str] | None = None,
    ) -> Plan:
        """Create a new plan."""
        plan_id = str(self._next_id)
        self._next_id += 1

        plan_steps = [
            PlanStep(
                description=s.get("description", ""),
                files=s.get("files", []),
            )
            for s in steps
        ]

        plan = Plan(
            id=plan_id,
            task=task,
            summary=summary,
            steps=plan_steps,
            risks=risks or [],
            status=PlanStatus.PENDING,
        )

        self._plans[plan_id] = plan
        self._active_plan = plan_id

        return plan

    def get(self, plan_id: str) -> Plan | None:
        """Get a plan by ID."""
        return self._plans.get(plan_id)

    def get_active(self) -> Plan | None:
        """Get the currently active plan."""
        if self._active_plan:
            return self._plans.get(self._active_plan)
        return None

    def approve(self, plan_id: str) -> bool:
        """Approve a plan for execution."""
        plan = self._plans.get(plan_id)
        if plan and plan.status == PlanStatus.PENDING:
            plan.status = PlanStatus.APPROVED
            self._active_plan = plan_id
            return True
        return False

    def reject(self, plan_id: str) -> bool:
        """Reject a plan."""
        plan = self._plans.get(plan_id)
        if plan and plan.status == PlanStatus.PENDING:
            plan.status = PlanStatus.REJECTED
            if self._active_plan == plan_id:
                self._active_plan = None
            return True
        return False

    def mark_step_complete(self, plan_id: str, step_index: int) -> bool:
        """Mark a step as completed."""
        plan = self._plans.get(plan_id)
        if plan and 0 <= step_index < len(plan.steps):
            plan.steps[step_index].completed = True
            plan.current_step = step_index + 1

            # Check if all steps done
            if all(s.completed for s in plan.steps):
                plan.status = PlanStatus.COMPLETED
                self._active_plan = None

            return True
        return False

    def list_all(self) -> list[Plan]:
        """List all plans."""
        return list(self._plans.values())

    def clear(self) -> None:
        """Clear all plans."""
        self._plans.clear()
        self._active_plan = None
        self._next_id = 1


# Global instance
_plan_store: PlanStore | None = None


def get_plan_store() -> PlanStore:
    """Get or create the global plan store."""
    global _plan_store
    if _plan_store is None:
        _plan_store = PlanStore()
    return _plan_store
