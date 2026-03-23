from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic_ai_skills import SkillsToolset
from pydantic_ai_skills.types import Skill


@dataclass(frozen=True)
class SkillDefinition:
    name: str
    description: str
    path: Path
    instructions: str

    @property
    def slash_command(self) -> str:
        return f"/{self.name}"

    def help_text(self) -> str:
        summary = self.description.strip() or f"Run the {self.name} skill."
        return summary if len(summary) <= 90 else summary[:87] + "..."

    def to_prompt_context(self) -> str:
        description = self.description.strip() or "(no description)"
        return "\n".join(
            [
                f'<skill name="{self.name}" path="{self.path}">',
                f"<description>{description}</description>",
                "<instructions>",
                self.instructions.strip(),
                "</instructions>",
                "</skill>",
            ]
        )


def build_skills_toolset(root: Path) -> SkillsToolset:
    return SkillsToolset(directories=[root.expanduser()])


class SkillRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root.expanduser()
        self.toolset = build_skills_toolset(self.root)
        self._skills: dict[str, SkillDefinition] = {}
        self.reload()

    def reload(self) -> None:
        self.toolset = build_skills_toolset(self.root)
        self._skills = {
            name: self._skill_to_definition(skill)
            for name, skill in sorted(self.toolset.skills.items())
        }

    def list_skills(self) -> list[SkillDefinition]:
        return [self._skills[name] for name in sorted(self._skills)]

    def get(self, name: str) -> SkillDefinition | None:
        return self._skills.get(name)

    def get_command(self, command: str) -> SkillDefinition | None:
        return self.get(command.lstrip("/"))

    def render_list(self) -> str:
        skills = self.list_skills()
        if not skills:
            return f"No skills found in {self.root}."

        lines = [f"Skills loaded from {self.root}:"]
        for skill in skills:
            lines.append(f"  {skill.slash_command:<24} {skill.description or '(no description)'}")
        return "\n".join(lines)

    def _skill_to_definition(self, skill: Skill) -> SkillDefinition:
        path = Path(skill.uri).expanduser() if skill.uri else (self.root / skill.name)
        return SkillDefinition(
            name=skill.name,
            description=skill.description or "",
            path=path,
            instructions=skill.content or "",
        )

    def to_prompt_summary(self) -> str:
        """Return a compact summary of available skills for the system prompt."""
        skills = self.list_skills()
        if not skills:
            return ""

        lines = ["Available skills (user can invoke with /<name> <args>):"]
        for skill in skills:
            desc = skill.description[:60] + "..." if len(skill.description) > 60 else skill.description
            lines.append(f"  {skill.slash_command}: {desc or 'No description'}")
        lines.append("")
        lines.append("When a skill is invoked, its instructions will appear in <active_skill>.")
        return "\n".join(lines)

    def find_matching_skill(self, query: str) -> SkillDefinition | None:
        """Find a skill that matches the query based on name or description keywords."""
        if not query:
            return None

        query_lower = query.lower()
        query_words = set(query_lower.split())

        best_match: SkillDefinition | None = None
        best_score = 0

        for skill in self.list_skills():
            score = 0

            # Exact name match in query
            if skill.name.lower() in query_lower:
                score += 10

            # Check if query mentions skill by name
            if skill.name.lower() in query_words:
                score += 8

            # Check description keywords
            desc_words = set(skill.description.lower().split())
            common_words = query_words & desc_words
            score += len(common_words) * 2

            if score > best_score and score >= 3:
                best_score = score
                best_match = skill

        return best_match
