"""System endpoints: health, the tool catalogue, and the permission table.

Exposing the permission table over the API is deliberate. A guardrail nobody can
inspect is a guardrail nobody can trust, and the UI renders this directly.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import text

from app import __version__
from app.api.deps import Container, get_container
from app.api.schemas import HealthResponse, ToolInfo

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
async def health(container: Container = Depends(get_container)) -> HealthResponse:
    database = "ok"
    try:
        async with container.session_factory() as session:
            await session.execute(text("SELECT 1"))
    except Exception as exc:  # pragma: no cover - reported, not raised
        database = f"error: {type(exc).__name__}"

    return HealthResponse(
        status="ok" if database == "ok" else "degraded",
        version=__version__,
        provider=container.settings.llm_provider,
        model=container.settings.llm_model,
        embedding_provider=container.settings.embedding_provider,
        database=database,
        checkpointer=type(container.checkpointer).__name__,
        tools=len(container.registry.all()),
        active_tasks=len(container.runner.active_tasks),
        browser_sessions=container.browser.active_count,
    )


@router.get("/tools", response_model=list[ToolInfo])
async def list_tools(container: Container = Depends(get_container)) -> list[ToolInfo]:
    """Every registered tool with its schema and effective permission."""
    out: list[ToolInfo] = []
    for tool in sorted(container.registry.all(), key=lambda t: (t.category, t.name)):
        permission = container.policy.permission_for(tool.name, default=tool.permission)
        spec = tool.spec(effective_permission=permission)
        out.append(
            ToolInfo(
                name=tool.name,
                category=tool.category,
                description=tool.description.strip(),
                permission=permission.value,
                risk=tool.risk.value,
                side_effect=tool.side_effect,
                parameters=spec.parameters,
            )
        )
    return out


@router.get("/permissions")
async def permission_table(container: Container = Depends(get_container)) -> dict[str, Any]:
    """The enforced permission table, including any deployment overrides."""
    rows = container.policy.summary()
    return {
        "rows": rows,
        "counts": {
            "auto": sum(1 for r in rows if r["permission"] == "AUTO"),
            "approval": sum(1 for r in rows if r["permission"] == "APPROVAL"),
            "blocked": sum(1 for r in rows if r["permission"] == "BLOCKED"),
        },
        "overrides": container.settings.permission_overrides,
        "note": (
            "Enforced in application code by PolicyEngine on every tool call, "
            "before execution. Tool descriptions mention approval only so the "
            "model can plan; they are not the enforcement mechanism."
        ),
    }


@router.get("/config")
async def public_config(container: Container = Depends(get_container)) -> dict[str, Any]:
    """Non-secret configuration, for the UI to display."""
    settings = container.settings
    return {
        "environment": settings.environment,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "embedding_provider": settings.embedding_provider,
        "web_search_provider": settings.web_search_provider,
        "agent_max_steps": settings.agent_max_steps,
        "agent_max_replans": settings.agent_max_replans,
        "browser_headless": settings.browser_headless,
        "email_dry_run": settings.email_dry_run,
    }
