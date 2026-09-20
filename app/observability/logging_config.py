"""Structured logging setup.

Console renderer in development (readable), JSON in production (ingestable).
Both carry the same keys, so a log line looks the same to a human and a parser.
"""

from __future__ import annotations

import logging
import sys

import structlog

from app.config.settings import Settings


def configure_logging(settings: Settings) -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
        force=True,
    )
    # These libraries are chatty at INFO and drown out the agent's own trace.
    # `google_genai` in particular logs an "AFC is enabled..." line per request;
    # automatic function calling is explicitly disabled in the adapter, so the
    # line is noise either way.
    for noisy in (
        "httpx",
        "httpcore",
        "urllib3",
        "asyncio",
        "playwright",
        "sqlalchemy.engine",
        "google_genai",
        "google.genai",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    processors: list = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    if settings.log_format == "json":
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty()))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
