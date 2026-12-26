"""Disabled-by-default seams for later agent research phases.

These contracts are intentionally not wired into a turn unless a caller adds
an allowlisted implementation. They keep future work out of orchestration code.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class LocalTool:
    name: str
    description: str
    invoke: Callable[[dict[str, Any]], dict[str, Any]]


class ToolRegistry:
    """Explicitly registered tools; each invocation needs an agent grant."""

    def __init__(self) -> None:
        self._tools: dict[str, LocalTool] = {}

    def register(self, tool: LocalTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def invoke(self, name: str, arguments: dict[str, Any], *, grants: tuple[str, ...]) -> dict[str, Any]:
        if name not in grants:
            raise PermissionError(f"Agent has no grant for tool: {name}")
        return self._tools[name].invoke(arguments)


class PromptRegistry:
    """Named prompt/skill text registry; no remote loading or execution."""

    def __init__(self) -> None:
        self._entries: dict[str, str] = {}

    def register(self, name: str, text: str) -> None:
        if not name or not text.strip():
            raise ValueError("Prompt and skill entries need a name and non-empty text")
        self._entries[name] = text

    def get(self, name: str) -> str:
        return self._entries[name]


class Middleware(Protocol):
    def before(self, agent: str, request: dict[str, Any]) -> dict[str, Any]: ...
    def after(self, agent: str, output: dict[str, Any]) -> dict[str, Any]: ...


class MCPClientLike(Protocol):
    def list_tools(self) -> list[dict[str, Any]]: ...
    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...
    def list_resources(self) -> list[dict[str, Any]]: ...
    def read_resource(self, uri: str) -> dict[str, Any]: ...


class MCPToolBridge:
    """Allowlisted adapter seam; the canonical runtime has no MCP client by default."""

    def __init__(self, client: MCPClientLike, allowed_names: set[str]):
        self.client, self.allowed_names = client, frozenset(allowed_names)

    def discover_allowed(self) -> list[dict[str, Any]]:
        return [item for item in self.client.list_tools() if item.get("name") in self.allowed_names]

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in self.allowed_names:
            raise PermissionError(f"MCP tool is not allowlisted: {name}")
        return self.client.call_tool(name, arguments)


class MCPResourceBridge:
    """Allowlisted resource adapter; the canonical runtime does not read remote resources."""

    def __init__(self, client: MCPClientLike, allowed_uris: set[str]):
        self.client, self.allowed_uris = client, frozenset(allowed_uris)

    def discover_allowed(self) -> list[dict[str, Any]]:
        return [item for item in self.client.list_resources() if item.get("uri") in self.allowed_uris]

    def read(self, uri: str) -> dict[str, Any]:
        if uri not in self.allowed_uris:
            raise PermissionError(f"MCP resource is not allowlisted: {uri}")
        return self.client.read_resource(uri)


class RuntimeEvaluationAgent(Protocol):
    capability: Any

    def review(self, request: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class BoundedRefinementPolicy:
    """Disabled default; future experiments may permit at most one revision."""

    enabled: bool = False
    maximum_revisions: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.maximum_revisions <= 1:
            raise ValueError("At most one future response refinement is supported")
        if not self.enabled and self.maximum_revisions != 0:
            raise ValueError("A disabled refinement policy cannot authorize revisions")
