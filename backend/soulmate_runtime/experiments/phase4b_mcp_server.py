"""Isolated MCP stdio prototype. Exposes only the two reviewed local Dialogue skills."""
from typing import Literal

from mcp.server import MCPServer

from soulmate_runtime.harnesses.skills import DialogueSkillRegistry

mcp = MCPServer("soulmate-dialogue-skills-probe")
registry = DialogueSkillRegistry()


@mcp.tool()
def load_dialogue_skill(skill_id: Literal["active_listening", "supportive_planning"]) -> str:
    """Load one allowlisted local Dialogue skill body by identifier."""
    return registry.load(skill_id)


if __name__ == "__main__":
    mcp.run(transport="stdio")
