"""Embedding providers behind one interface.

Includes a dependency-free `HashEmbeddings` fallback so the RAG pipeline, its
tests, and the offline evaluation suite all run without an embedding API key.
It uses the hashing trick over character n-grams, which gives genuine (if
shallow) lexical similarity - enough to exercise the retrieval path honestly,
and clearly labelled as unsuitable for production.
"""

from __future__ import annotations

import abc
import hashlib
import math
import re
from typing import Any

from app.models.base import LLMError, LLMErrorKind

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingClient(abc.ABC):
    provider: str = "unknown"

    def __init__(self, *, model: str, dim: int, api_key: str | None = None) -> None:
        self.model = model
        self.dim = dim
        self.api_key = api_key

    @abc.abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch. Returned vectors must all have length `self.dim`."""

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        return vectors[0]


class OpenAIEmbeddings(EmbeddingClient):
    provider = "openai"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        try:
            import openai
        except ImportError as exc:  # pragma: no cover
            raise LLMError(
                "openai SDK not installed", kind=LLMErrorKind.BAD_REQUEST, provider=self.provider
            ) from exc
        self._client = openai.AsyncOpenAI(api_key=self.api_key or None)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = await self._client.embeddings.create(
                model=self.model,
                input=texts,
                dimensions=self.dim,
            )
        except Exception as exc:
            raise LLMError(
                f"embedding request failed: {exc}",
                kind=LLMErrorKind.UNKNOWN,
                provider=self.provider,
            ) from exc
        return [item.embedding for item in response.data]


class GeminiEmbeddings(EmbeddingClient):
    provider = "gemini"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise LLMError(
                "google-genai SDK not installed",
                kind=LLMErrorKind.BAD_REQUEST,
                provider=self.provider,
            ) from exc
        self._client = genai.Client(api_key=self.api_key or None)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = await self._client.aio.models.embed_content(
                model=self.model, contents=texts
            )
        except Exception as exc:
            raise LLMError(
                f"embedding request failed: {exc}",
                kind=LLMErrorKind.UNKNOWN,
                provider=self.provider,
            ) from exc
        vectors = [list(item.values) for item in response.embeddings]
        return [_fit_dimension(v, self.dim) for v in vectors]


class HashEmbeddings(EmbeddingClient):
    """Deterministic offline embeddings. Development and testing only."""

    provider = "hash"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        # Unigrams plus bigrams: bigrams add a little word-order sensitivity.
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return vector
        return [v / norm for v in vector]


def _fit_dimension(vector: list[float], dim: int) -> list[float]:
    """Pad or truncate so stored vectors always match the pgvector column."""
    if len(vector) == dim:
        return vector
    if len(vector) > dim:
        return vector[:dim]
    return vector + [0.0] * (dim - len(vector))
