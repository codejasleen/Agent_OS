"""Application container and FastAPI dependencies.

Everything long-lived (the tool registry, the policy engine, the browser
manager, the LangGraph checkpointer, the task runner) is constructed once at
startup and hung off `app.state.container`. Handlers ask for what they need
through dependencies rather than importing globals, which keeps the API layer
testable with a substituted container.
"""

from __future__ import annotations

import logging
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.agent.policies import PolicyEngine
from app.agent.runner import TaskRunner
from app.config.settings import Settings, get_settings
from app.db.session import get_session_factory, init_db
from app.models.registry import get_embeddings
from app.rag.pipeline import IngestionPipeline
from app.rag.store import VectorStore
from app.services.browser import BrowserSessionManager
from app.tools.registry import ToolRegistry, build_default_registry

logger = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    session_factory: async_sessionmaker[Any]
    registry: ToolRegistry
    policy: PolicyEngine
    browser: BrowserSessionManager
    runner: TaskRunner
    pipeline: IngestionPipeline
    checkpointer: Any
    _stack: AsyncExitStack

    async def aclose(self) -> None:
        await self.runner.shutdown()
        await self.browser.shutdown()
        await self._stack.aclose()


async def build_container(settings: Settings | None = None) -> Container:
    settings = settings or get_settings()
    settings.ensure_directories()

    await init_db(settings)
    session_factory = get_session_factory(settings)

    registry = build_default_registry()
    policy = PolicyEngine(settings, registry)
    browser = BrowserSessionManager(settings)

    stack = AsyncExitStack()
    checkpointer = await _build_checkpointer(settings, stack)

    runner = TaskRunner(
        settings=settings,
        session_factory=session_factory,
        registry=registry,
        policy=policy,
        browser_manager=browser,
        checkpointer=checkpointer,
    )

    pipeline = IngestionPipeline(session_factory, VectorStore(get_embeddings(settings)))

    return Container(
        settings=settings,
        session_factory=session_factory,
        registry=registry,
        policy=policy,
        browser=browser,
        runner=runner,
        pipeline=pipeline,
        checkpointer=checkpointer,
        _stack=stack,
    )


async def _build_checkpointer(settings: Settings, stack: AsyncExitStack) -> Any:
    """Postgres checkpointer, falling back to in-memory.

    The fallback is explicit and loud: without a durable checkpointer, a
    process restart loses paused tasks, and approvals stop surviving a
    deployment. That is acceptable for local development and never in
    production, so it is logged as a warning either way.
    """
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        conn_string = settings.database_url.replace("+asyncpg", "")
        saver = await stack.enter_async_context(
            AsyncPostgresSaver.from_conn_string(conn_string)
        )
        await saver.setup()
        logger.info("using Postgres checkpointer (tasks survive restarts)")
        return saver
    except Exception as exc:
        from langgraph.checkpoint.memory import MemorySaver

        logger.warning(
            "Postgres checkpointer unavailable (%s); falling back to in-memory. "
            "Paused tasks will NOT survive a restart.",
            exc,
        )
        return MemorySaver()


# ------------------------------------------------------------ dependencies


def get_container(request: Request) -> Container:
    container = getattr(request.app.state, "container", None)
    if container is None:  # pragma: no cover - startup ordering bug
        raise RuntimeError("application container is not initialised")
    return container


def get_runner(container: Container = Depends(get_container)) -> TaskRunner:
    return container.runner


def get_registry_dep(container: Container = Depends(get_container)) -> ToolRegistry:
    return container.registry


def get_policy(container: Container = Depends(get_container)) -> PolicyEngine:
    return container.policy


def get_pipeline(container: Container = Depends(get_container)) -> IngestionPipeline:
    return container.pipeline


def get_settings_dep(container: Container = Depends(get_container)) -> Settings:
    return container.settings
