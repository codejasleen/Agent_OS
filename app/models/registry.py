"""Construction of LLM and embedding clients from configuration.

This is the only module that knows which concrete provider classes exist. Every
other module depends on the `LLMClient` / `EmbeddingClient` abstractions, so
adding a provider means adding an adapter and one line here.
"""

from __future__ import annotations

from typing import Literal

from app.config.settings import ProviderName, Settings, get_settings
from app.models.base import LLMClient, LLMError, LLMErrorKind
from app.models.embeddings import (
    EmbeddingClient,
    GeminiEmbeddings,
    HashEmbeddings,
    OpenAIEmbeddings,
)

Role = Literal["planner", "executor", "judge"]

_LLM_CACHE: dict[tuple[str, str], LLMClient] = {}
_EMBEDDING_CACHE: dict[tuple[str, str, int], EmbeddingClient] = {}


def build_llm(
    *,
    provider: ProviderName,
    model: str,
    settings: Settings,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> LLMClient:
    api_key = settings.api_key_for(provider)
    if not api_key and provider != "gemini":
        # Anthropic and OpenAI SDKs can also read their own env vars / auth
        # profiles, so a missing settings key is a warning, not a hard failure.
        api_key = None

    kwargs = {
        "model": model,
        "api_key": api_key,
        "temperature": settings.llm_temperature if temperature is None else temperature,
        "max_tokens": settings.llm_max_tokens if max_tokens is None else max_tokens,
        "timeout_s": settings.llm_timeout_s,
    }

    if provider == "anthropic":
        from app.models.anthropic_provider import AnthropicProvider

        return AnthropicProvider(**kwargs)
    if provider == "openai":
        from app.models.openai_provider import OpenAIProvider

        return OpenAIProvider(**kwargs)
    if provider == "gemini":
        from app.models.gemini_provider import GeminiProvider

        return GeminiProvider(**kwargs)

    raise LLMError(
        f"unknown LLM provider {provider!r}",
        kind=LLMErrorKind.BAD_REQUEST,
        provider=str(provider),
    )


def get_llm(role: Role = "executor", settings: Settings | None = None) -> LLMClient:
    """Cached client for an agent role (planner / executor / judge)."""
    settings = settings or get_settings()
    model = settings.model_for(role)
    key = (settings.llm_provider, model)
    if key not in _LLM_CACHE:
        _LLM_CACHE[key] = build_llm(
            provider=settings.llm_provider, model=model, settings=settings
        )
    return _LLM_CACHE[key]


def get_embeddings(settings: Settings | None = None) -> EmbeddingClient:
    settings = settings or get_settings()
    key = (settings.embedding_provider, settings.embedding_model, settings.embedding_dim)
    if key in _EMBEDDING_CACHE:
        return _EMBEDDING_CACHE[key]

    provider = settings.embedding_provider
    kwargs = {
        "model": settings.embedding_model,
        "dim": settings.embedding_dim,
        "api_key": settings.api_key_for("openai" if provider == "openai" else "gemini")
        if provider != "hash"
        else None,
    }

    client: EmbeddingClient
    if provider == "openai":
        client = OpenAIEmbeddings(**kwargs)
    elif provider == "gemini":
        client = GeminiEmbeddings(**kwargs)
    else:
        client = HashEmbeddings(**kwargs)

    _EMBEDDING_CACHE[key] = client
    return client


async def close_all() -> None:
    """Release provider HTTP clients on shutdown."""
    for client in list(_LLM_CACHE.values()):
        try:
            await client.close()
        except Exception:  # pragma: no cover - best effort
            pass
    _LLM_CACHE.clear()
    _EMBEDDING_CACHE.clear()


def reset_caches() -> None:
    """Drop cached clients (used by tests that swap settings)."""
    _LLM_CACHE.clear()
    _EMBEDDING_CACHE.clear()
