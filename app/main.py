"""FastAPI application entrypoint."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api import api_router
from app.api.deps import build_container
from app.config.settings import get_settings
from app.db.session import dispose_engine
from app.models.registry import close_all
from app.observability.logging_config import configure_logging

logger = logging.getLogger(__name__)

DESCRIPTION = """
**AgentOS** is a general-purpose autonomous task agent.

Give it a high-level objective. It works out what needs doing, plans, selects
tools, executes, observes the results, adapts when something fails, pauses for
human approval on consequential actions, and reports what it did with a full
execution trace.

* `POST /tasks` - give the agent an objective
* `GET  /tasks/{id}/stream` - watch it work (server-sent events)
* `GET  /tasks/{id}/trace` - every decision, tool call and result
* `POST /tasks/{id}/approve` - release a paused action
* `POST /documents` - add files to the knowledge base
* `GET  /permissions` - the enforced tool permission table
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings)

    logger.info(
        "starting %s v%s (%s) using %s/%s",
        settings.app_name,
        __version__,
        settings.environment,
        settings.llm_provider,
        settings.llm_model,
    )

    container = await build_container(settings)
    app.state.container = container
    logger.info(
        "ready: %d tools registered, checkpointer=%s",
        len(container.registry.all()),
        type(container.checkpointer).__name__,
    )

    try:
        yield
    finally:
        logger.info("shutting down")
        await container.aclose()
        await close_all()
        await dispose_engine()


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="AgentOS",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    @app.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        """Never leak a stack trace to a client; always leave one in the logs."""
        logger.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_error",
                "detail": str(exc) if settings.debug else "An internal error occurred.",
            },
        )

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "name": "AgentOS",
            "version": __version__,
            "description": "Multi-Tool Autonomous Task Agent",
            "docs": "/docs",
            "health": "/health",
        }

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )
