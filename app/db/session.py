"""Async database engine, session factory, and schema bootstrap."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config.settings import Settings, get_settings
from app.db.models import Base

logger = logging.getLogger(__name__)

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine(settings: Settings | None = None) -> AsyncEngine:
    global _engine
    if _engine is None:
        settings = settings or get_settings()
        _engine = create_async_engine(
            settings.database_url,
            echo=False,
            pool_pre_ping=True,
            pool_size=10,
            max_overflow=20,
        )
    return _engine


def get_session_factory(settings: Settings | None = None) -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            get_engine(settings), expire_on_commit=False, class_=AsyncSession
        )
    return _session_factory


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Transactional scope. Commits on success, rolls back on exception."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency."""
    async with session_scope() as session:
        yield session


async def init_db(settings: Settings | None = None) -> None:
    """Create the pgvector extension, tables, and the vector index.

    `create_all` is intentional rather than Alembic-on-startup: it makes a fresh
    clone runnable with one command. Alembic is wired up for real migrations
    once the schema stops moving (see `docs/` and `alembic/`).
    """
    settings = settings or get_settings()
    engine = get_engine(settings)

    try:
        await _create_schema(engine)
    except (OSError, ConnectionError) as exc:
        # The single most common first-run failure. A raw asyncpg traceback
        # here tells the operator nothing they can act on.
        raise RuntimeError(
            "cannot reach PostgreSQL at "
            f"{_safe_dsn(settings.database_url)} ({type(exc).__name__}: {exc}).\n"
            "Start a database with pgvector, e.g.:\n"
            "  docker run -d --name agentos-db -p 5432:5432 "
            "-e POSTGRES_USER=agentos -e POSTGRES_PASSWORD=agentos "
            "-e POSTGRES_DB=agentos pgvector/pgvector:pg16\n"
            "then set DATABASE_URL in your .env to match."
        ) from exc

    logger.info("database schema ready")


async def _create_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)

        # IVFFlat needs data to train on, so it is created lazily and tolerated
        # as a no-op failure on an empty table.
        try:
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_chunk_embedding_cosine "
                    "ON document_chunks USING ivfflat (embedding vector_cosine_ops) "
                    "WITH (lists = 100)"
                )
            )
        except Exception as exc:  # pragma: no cover - index is an optimisation
            logger.warning("vector index not created (will fall back to seq scan): %s", exc)

        # Full-text index backing the keyword half of hybrid retrieval.
        await conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_chunk_content_fts "
                "ON document_chunks USING gin (to_tsvector('english', content))"
            )
        )


def _safe_dsn(url: str) -> str:
    """Database URL with the password removed, for logs and error messages."""
    if "@" not in url:
        return url
    scheme, _, rest = url.partition("://")
    credentials, _, host = rest.rpartition("@")
    user = credentials.split(":", 1)[0] if credentials else ""
    return f"{scheme}://{user}:***@{host}" if user else f"{scheme}://{host}"


async def dispose_engine() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None
