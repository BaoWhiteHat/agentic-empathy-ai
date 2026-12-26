"""Local progressive-disclosure skills for the Dialogue agent."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SkillMetadata:
    name: str
    description: str
    path: Path


class DialogueSkillRegistry:
    """Allowlisted local Markdown skills; metadata is cheap, bodies load on demand."""

    ROOT = Path(__file__).resolve().parents[1] / "skills" / "dialogue"

    def __init__(self, root: Path | None = None):
        self.root = Path(root or self.ROOT).resolve()
        self._skills = {
            "active_listening": SkillMetadata(
                "active_listening", "For emotional disclosure without a clear request for advice.",
                self.root / "active_listening" / "SKILL.md"),
            "supportive_planning": SkillMetadata(
                "supportive_planning", "For an explicit request to choose or plan a next step.",
                self.root / "supportive_planning" / "SKILL.md"),
        }

    def metadata(self) -> tuple[SkillMetadata, ...]:
        return tuple(self._skills.values())

    def all_bodies(self) -> str:
        return "\n\n".join(f"[{item.name}]\n{self.load(item.name)}" for item in self.metadata())

    def load(self, name: str) -> str:
        skill = self._skills.get(name)
        if skill is None:
            raise PermissionError("Dialogue skill is not allowlisted")
        path = skill.path.resolve()
        if not path.is_relative_to(self.root):
            raise PermissionError("Dialogue skill path escaped the registry")
        body = path.read_text(encoding="utf-8").strip()
        if body.startswith("---\n"):
            _, _, body = body.partition("---\n")
            _, _, body = body.partition("\n---\n")
            body = body.strip()
        if not body:
            raise ValueError("Dialogue skill is empty")
        return body


class SelectiveDialogueSkills:
    """Deterministically load at most one agent-specific skill when cues are clear."""

    PLAN_CUES = ("help me plan", "can you plan", "what should i do", "what can i do",
                 "how should i", "next step", "make a plan", "suggest a routine",
                 "help me decide", "give me steps", "first step", "suggest a gentle step",
                 "suggest one small", "suggest one step", "supportive step",
                 "supportive way to restart", "restart a routine", "weekly activity",
                 "recall my routine")
    DISCLOSURE_CUES = ("i feel", "i felt", "i'm feeling", "i am feeling", "i had a",
                       "i've been", "i have been", "it was hard", "that hurt", "i'm sad",
                       "i am sad", "i'm worried", "i am worried", "i'm overwhelmed")
    NO_ADVICE_CUES = ("don't give advice", "dont give advice", "no advice", "just listen",
                      "i don't need solutions", "i dont need solutions")

    def __init__(self, registry: DialogueSkillRegistry | None = None):
        self.registry = registry or DialogueSkillRegistry()

    def select(self, message: str) -> str | None:
        text = (message or "").casefold()
        if any(cue in text for cue in self.PLAN_CUES):
            return "supportive_planning"
        if any(cue in text for cue in self.NO_ADVICE_CUES):
            return "active_listening"
        if (any(cue in text for cue in self.DISCLOSURE_CUES)
                and not any(word in text for word in ("what should", "what can i do", "how do i", "help me plan"))):
            return "active_listening"
        return None

    def apply(self, prompt: str, message: str) -> tuple[str, str | None]:
        selected = self.select(message)
        if selected is None:
            return prompt, None
        body = self.registry.load(selected)
        marker = "\nCurrent message: "
        boundary = prompt.rfind(marker)
        section = "\n\nRelevant Dialogue skill (follow only when compatible with safety policy and the user's current request):\n" + body + "\n"
        if boundary < 0:
            return prompt + section, selected
        return prompt[:boundary] + section + prompt[boundary:], selected

    def all_bodies(self) -> str:
        return self.registry.all_bodies()
