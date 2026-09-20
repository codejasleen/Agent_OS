"""Permission and guardrail enforcement.

The rule this module exists to enforce: **the model does not decide what it is
allowed to do.** Tool descriptions tell the model that `send_email` needs
approval, but that is a courtesy so it can plan sensibly. The actual decision is
made here, in application code, on every single call - before the tool runs, and
regardless of what the model said or believed.

Three layers:

1. **The permission table** - a static mapping of tool -> AUTO / APPROVAL /
   BLOCKED, overridable per deployment via `PERMISSION_OVERRIDES`.
2. **Structural rules** - anything with `side_effect=True` that has not been
   explicitly marked AUTO is escalated to APPROVAL, so a newly added
   side-effecting tool is safe by default rather than dangerous by omission.
3. **Call-site checks** - unknown tools are refused, and repeated identical
   side-effecting calls are flagged as probable duplicates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.config.settings import Settings
from app.tools.base import Permission, RiskLevel, Tool

#: The shipped policy. Deployments override entries via PERMISSION_OVERRIDES.
DEFAULT_PERMISSIONS: dict[str, Permission] = {
    # --- research and reading: no external consequence -------------------
    "web_search": Permission.AUTO,
    "browse_webpage": Permission.AUTO,
    "extract_webpage_content": Permission.AUTO,
    "search_knowledge_base": Permission.AUTO,
    "retrieve_document": Permission.AUTO,
    "list_documents": Permission.AUTO,
    # --- workspace-local writes: reversible, visible to the user ---------
    "list_files": Permission.AUTO,
    "read_file": Permission.AUTO,
    "create_file": Permission.AUTO,
    "write_file": Permission.AUTO,
    "create_csv": Permission.AUTO,
    "create_report": Permission.AUTO,
    "python_analysis": Permission.AUTO,
    "store_result": Permission.AUTO,
    "query_database": Permission.AUTO,
    # --- browsing: navigation and reading are free, submission is not ----
    "open_browser": Permission.AUTO,
    "navigate_to_url": Permission.AUTO,
    "browser_observe": Permission.AUTO,
    "take_screenshot": Permission.AUTO,
    "find_element": Permission.AUTO,
    "browser_click": Permission.AUTO,
    "click_on_screen": Permission.AUTO,
    "browser_type": Permission.AUTO,
    "send_keys": Permission.AUTO,
    "press_key": Permission.AUTO,
    "scroll": Permission.AUTO,
    "extract_page_text": Permission.AUTO,
    "close_browser": Permission.AUTO,
    "submit_form": Permission.APPROVAL,
    # --- communication ---------------------------------------------------
    "draft_email": Permission.AUTO,
    "send_email": Permission.APPROVAL,
    # --- never ------------------------------------------------------------
    "delete_file": Permission.BLOCKED,
    "execute_shell_command": Permission.BLOCKED,
}


@dataclass
class PolicyDecision:
    allowed: bool
    permission: Permission
    requires_approval: bool
    reason: str = ""
    risk: RiskLevel = RiskLevel.LOW
    #: Populated when the call looks like an unintended repeat.
    duplicate_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "permission": self.permission.value,
            "requires_approval": self.requires_approval,
            "reason": self.reason,
            "risk": self.risk.value,
            "duplicate_of": self.duplicate_of,
        }


class PolicyEngine:
    def __init__(self, settings: Settings, registry: Any | None = None) -> None:
        self.settings = settings
        self.registry = registry
        self.table: dict[str, Permission] = dict(DEFAULT_PERMISSIONS)

        for name, value in (settings.permission_overrides or {}).items():
            try:
                self.table[name] = Permission(value.upper())
            except ValueError as exc:
                raise ValueError(
                    f"PERMISSION_OVERRIDES: {value!r} is not a valid permission for "
                    f"'{name}' (use AUTO, APPROVAL or BLOCKED)"
                ) from exc

    # ------------------------------------------------------------------
    def permission_for(
        self, tool_name: str, *, default: Permission = Permission.APPROVAL
    ) -> Permission:
        """Effective permission for a tool.

        Unknown tools default to APPROVAL rather than AUTO: if a capability was
        added without a policy entry, the safe failure is "ask a human", not
        "run it".
        """
        if tool_name in self.table:
            return self.table[tool_name]

        tool = self.registry.get(tool_name) if self.registry is not None else None
        if tool is not None:
            # Structural rule: undeclared side effects are never automatic.
            if tool.side_effect and tool.permission is Permission.AUTO:
                return Permission.APPROVAL
            return tool.permission
        return default

    # ------------------------------------------------------------------
    def check(
        self,
        tool: Tool | None,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        previous_calls: list[dict[str, Any]] | None = None,
    ) -> PolicyDecision:
        if tool is None:
            return PolicyDecision(
                allowed=False,
                permission=Permission.BLOCKED,
                requires_approval=False,
                reason=(
                    f"'{tool_name}' is not a registered tool. "
                    "Choose one from the available tool list."
                ),
                risk=RiskLevel.LOW,
            )

        permission = self.permission_for(tool_name, default=tool.permission)

        if permission is Permission.BLOCKED:
            return PolicyDecision(
                allowed=False,
                permission=permission,
                requires_approval=False,
                reason=(
                    f"'{tool_name}' is blocked by policy and will never run. "
                    "Achieve the goal another way or report that it is not possible."
                ),
                risk=tool.risk,
            )

        duplicate = self._find_duplicate(tool, tool_name, arguments, previous_calls or [])

        if permission is Permission.APPROVAL:
            return PolicyDecision(
                allowed=True,
                permission=permission,
                requires_approval=True,
                reason=self._approval_reason(tool, tool_name),
                risk=tool.risk,
                duplicate_of=duplicate,
            )

        return PolicyDecision(
            allowed=True,
            permission=permission,
            requires_approval=False,
            reason="low-impact action; executed automatically",
            risk=tool.risk,
            duplicate_of=duplicate,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _approval_reason(tool: Tool, tool_name: str) -> str:
        if tool_name == "send_email":
            return "Sending email leaves AgentOS and cannot be recalled."
        if tool_name == "submit_form":
            return "Submitting a form sends data to a third party and is usually irreversible."
        if tool.side_effect:
            return f"'{tool_name}' changes state outside AgentOS."
        return f"'{tool_name}' is configured to require human approval."

    @staticmethod
    def _find_duplicate(
        tool: Tool,
        tool_name: str,
        arguments: dict[str, Any],
        previous_calls: list[dict[str, Any]],
    ) -> str | None:
        """Flag an identical earlier side-effecting call.

        Complements the tool-level idempotency store: that one prevents the
        duplicate from happening, this one lets the approval UI say *why* the
        agent is asking again.
        """
        if not tool.side_effect:
            return None
        for record in reversed(previous_calls):
            if record.get("tool_name") != tool_name:
                continue
            if record.get("arguments") == arguments and record.get("status") == "ok":
                return str(record.get("id", "previous call"))
        return None

    # ------------------------------------------------------------------
    def summary(self) -> list[dict[str, Any]]:
        """The permission table, for the API and the UI."""
        rows: list[dict[str, Any]] = []
        tools = self.registry.all() if self.registry is not None else []
        for tool in sorted(tools, key=lambda t: (t.category, t.name)):
            permission = self.permission_for(tool.name, default=tool.permission)
            rows.append(
                {
                    "tool": tool.name,
                    "category": tool.category,
                    "permission": permission.value,
                    "risk": tool.risk.value,
                    "side_effect": tool.side_effect,
                    "overridden": tool.name in (self.settings.permission_overrides or {}),
                    "description": tool.description.strip().split("\n")[0],
                }
            )
        return rows
