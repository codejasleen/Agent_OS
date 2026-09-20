"""Permission model tests.

The property under test throughout: the *application* decides what may run.
Nothing here depends on the model cooperating.
"""

from __future__ import annotations

import pytest

from app.agent.policies import DEFAULT_PERMISSIONS, PolicyEngine
from app.tools.base import Permission


def test_every_registered_tool_has_an_explicit_policy(registry):
    """A capability with no policy entry is a hole in the guardrail."""
    missing = [t.name for t in registry.all() if t.name not in DEFAULT_PERMISSIONS]
    assert not missing, f"tools without a permission entry: {missing}"


def test_side_effecting_tools_are_never_automatic(registry, policy):
    for tool in registry.all():
        if not tool.side_effect:
            continue
        permission = policy.permission_for(tool.name, default=tool.permission)
        assert permission is not Permission.AUTO, (
            f"{tool.name} has side effects but would run without approval"
        )


def test_unknown_tools_default_to_requiring_approval(policy):
    """Fail safe: an unregistered capability asks a human, it does not just run."""
    assert policy.permission_for("some_future_tool") is Permission.APPROVAL


def test_unregistered_tool_call_is_refused(policy):
    decision = policy.check(None, "not_a_tool", {})
    assert not decision.allowed
    assert "not a registered tool" in decision.reason


def test_blocked_tools_are_refused_with_a_reason(registry, policy):
    for name in ("delete_file", "execute_shell_command"):
        decision = policy.check(registry.get(name), name, {})
        assert not decision.allowed
        assert decision.permission is Permission.BLOCKED
        assert decision.reason


def test_approval_tools_carry_a_human_readable_reason(registry, policy):
    decision = policy.check(registry.get("send_email"), "send_email", {})
    assert decision.requires_approval
    assert "cannot be recalled" in decision.reason

    decision = policy.check(registry.get("submit_form"), "submit_form", {})
    assert decision.requires_approval
    assert "irreversible" in decision.reason


def test_duplicate_side_effecting_call_is_flagged(registry, policy):
    args = {"to": ["a@b.com"], "subject": "S", "body": "B"}
    history = [
        {"id": "call_1", "tool_name": "send_email", "arguments": args, "status": "ok"}
    ]
    decision = policy.check(
        registry.get("send_email"), "send_email", args, previous_calls=history
    )
    assert decision.duplicate_of == "call_1"


def test_identical_read_only_call_is_not_flagged(registry, policy):
    args = {"query": "x"}
    history = [
        {"id": "call_1", "tool_name": "web_search", "arguments": args, "status": "ok"}
    ]
    decision = policy.check(
        registry.get("web_search"), "web_search", args, previous_calls=history
    )
    assert decision.duplicate_of is None


def test_overrides_are_applied(settings, registry):
    settings.permission_overrides = {"web_search": "APPROVAL", "delete_file": "AUTO"}
    engine = PolicyEngine(settings, registry)
    assert engine.permission_for("web_search") is Permission.APPROVAL
    assert engine.permission_for("delete_file") is Permission.AUTO


def test_invalid_override_is_rejected_at_startup(settings, registry):
    settings.permission_overrides = {"web_search": "MAYBE"}
    with pytest.raises(ValueError, match="not a valid permission"):
        PolicyEngine(settings, registry)


def test_summary_reports_every_tool(registry, policy):
    rows = policy.summary()
    assert len(rows) == len(registry.all())
    assert {r["permission"] for r in rows} <= {"AUTO", "APPROVAL", "BLOCKED"}
    blocked = {r["tool"] for r in rows if r["permission"] == "BLOCKED"}
    assert blocked == {"delete_file", "execute_shell_command"}
