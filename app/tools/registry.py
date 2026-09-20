"""The tool registry - the menu the model chooses from."""

from __future__ import annotations

from collections.abc import Iterable

from app.models.base import ToolSpec
from app.tools.base import Permission, Tool


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or ():
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError(f"{type(tool).__name__} has no name")
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def require(self, name: str) -> Tool:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"unknown tool: {name}")
        return tool

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return sorted(self._tools)

    def by_category(self) -> dict[str, list[Tool]]:
        grouped: dict[str, list[Tool]] = {}
        for tool in self._tools.values():
            grouped.setdefault(tool.category, []).append(tool)
        return grouped

    # ------------------------------------------------------------------
    def exposed(self, policy: object | None = None) -> list[Tool]:
        """Tools the model is allowed to see.

        BLOCKED tools are withheld from the menu entirely. Advertising a tool
        the system will always refuse just invites the model to plan around a
        capability it does not have.
        """
        out = []
        for tool in self._tools.values():
            permission = _effective(tool, policy)
            if permission is not Permission.BLOCKED:
                out.append(tool)
        return out

    def specs(self, policy: object | None = None) -> list[ToolSpec]:
        return [
            tool.spec(effective_permission=_effective(tool, policy))
            for tool in self.exposed(policy)
        ]

    def menu(self, policy: object | None = None) -> str:
        """Human/LLM readable capability listing, used by the planner prompt."""
        lines: list[str] = []
        grouped: dict[str, list[Tool]] = {}
        for tool in self.exposed(policy):
            grouped.setdefault(tool.category, []).append(tool)

        for category in sorted(grouped):
            lines.append(f"## {category}")
            for tool in sorted(grouped[category], key=lambda t: t.name):
                permission = _effective(tool, policy)
                marker = " (requires human approval)" if permission is Permission.APPROVAL else ""
                first_line = tool.description.strip().split("\n")[0]
                lines.append(f"- {tool.name}{marker}: {first_line}")
            lines.append("")
        return "\n".join(lines).strip()


def _effective(tool: Tool, policy: object | None) -> Permission:
    if policy is None:
        return tool.permission
    getter = getattr(policy, "permission_for", None)
    if getter is None:
        return tool.permission
    return getter(tool.name, default=tool.permission)


def build_default_registry() -> ToolRegistry:
    """Every tool AgentOS ships with.

    Tools are registered even when an optional dependency is missing (e.g.
    Playwright): the tool then fails at call time with a `dependency_missing`
    error the agent can plan around, which is far more debuggable than a
    capability silently vanishing from the menu.
    """
    from app.tools.browser import BROWSER_TOOLS
    from app.tools.database import DATABASE_TOOLS
    from app.tools.email import EMAIL_TOOLS
    from app.tools.files import FILE_TOOLS
    from app.tools.python_exec import PYTHON_TOOLS
    from app.tools.rag import RAG_TOOLS
    from app.tools.web import WEB_TOOLS

    return ToolRegistry(
        [
            *WEB_TOOLS,
            *RAG_TOOLS,
            *FILE_TOOLS,
            *PYTHON_TOOLS,
            *BROWSER_TOOLS,
            *EMAIL_TOOLS,
            *DATABASE_TOOLS,
        ]
    )


_default_registry: ToolRegistry | None = None


def get_registry() -> ToolRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = build_default_registry()
    return _default_registry
