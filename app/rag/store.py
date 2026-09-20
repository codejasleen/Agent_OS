"""Vector store over pgvector, with hybrid retrieval.

Retrieval runs two independent searches and fuses them with Reciprocal Rank
Fusion:

    * **dense** - cosine distance over embeddings, good at paraphrase
    * **lexical** - Postgres full-text ranking, good at exact names, IDs,
      product names and acronyms that embeddings routinely blur together

RRF is used rather than a weighted score blend because the two scores are not
on comparable scales, and rank fusion needs no tuning constant per corpus.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import bindparam, delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentChunk
from app.models.embeddings import EmbeddingClient

#: RRF damping constant. 60 is the value from the original paper and behaves
#: well without corpus-specific tuning.
RRF_K = 60


@dataclass
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    ordinal: int
    content: str
    score: float
    metadata: dict[str, Any]
    dense_rank: int | None = None
    lexical_rank: int | None = None

    def citation(self) -> str:
        page = self.metadata.get("page")
        suffix = f", p.{page}" if page else ""
        return f"{self.document_name}{suffix} #chunk{self.ordinal}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": str(self.chunk_id),
            "document_id": str(self.document_id),
            "document_name": self.document_name,
            "citation": self.citation(),
            "ordinal": self.ordinal,
            "content": self.content,
            "score": round(self.score, 5),
            "metadata": self.metadata,
        }


class VectorStore:
    def __init__(self, embeddings: EmbeddingClient) -> None:
        self.embeddings = embeddings

    # ------------------------------------------------------------- write
    async def replace_chunks(
        self,
        session: AsyncSession,
        document: Document,
        chunks: list[Any],
    ) -> int:
        """Embed and store chunks, replacing any previous ones for the document."""
        await session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document.id)
        )

        if not chunks:
            return 0

        # Batch to keep individual embedding requests a sane size.
        vectors: list[list[float]] = []
        batch_size = 64
        contents = [chunk.content for chunk in chunks]
        for start in range(0, len(contents), batch_size):
            vectors.extend(await self.embeddings.embed(contents[start : start + batch_size]))

        for chunk, vector in zip(chunks, vectors, strict=True):
            session.add(
                DocumentChunk(
                    document_id=document.id,
                    collection=document.collection,
                    ordinal=chunk.ordinal,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    meta=chunk.metadata,
                    embedding=vector,
                )
            )

        await session.flush()
        return len(chunks)

    # -------------------------------------------------------------- read
    async def search(
        self,
        session: AsyncSession,
        query: str,
        *,
        top_k: int = 6,
        collection: str | None = None,
        document_ids: list[uuid.UUID] | None = None,
        candidate_multiplier: int = 4,
    ) -> list[RetrievedChunk]:
        """Hybrid dense + lexical retrieval, fused by reciprocal rank."""
        if not query.strip():
            return []

        candidates = max(top_k * candidate_multiplier, 20)
        dense = await self._dense_search(session, query, candidates, collection, document_ids)
        lexical = await self._lexical_search(session, query, candidates, collection, document_ids)

        fused: dict[uuid.UUID, RetrievedChunk] = {}

        for rank, item in enumerate(dense, start=1):
            item.score = 1.0 / (RRF_K + rank)
            item.dense_rank = rank
            fused[item.chunk_id] = item

        for rank, item in enumerate(lexical, start=1):
            contribution = 1.0 / (RRF_K + rank)
            existing = fused.get(item.chunk_id)
            if existing is not None:
                existing.score += contribution
                existing.lexical_rank = rank
            else:
                item.score = contribution
                item.lexical_rank = rank
                fused[item.chunk_id] = item

        ranked = sorted(fused.values(), key=lambda c: c.score, reverse=True)
        return ranked[:top_k]

    async def _dense_search(
        self,
        session: AsyncSession,
        query: str,
        limit: int,
        collection: str | None,
        document_ids: list[uuid.UUID] | None,
    ) -> list[RetrievedChunk]:
        vector = await self.embeddings.embed_query(query)

        stmt = (
            select(
                DocumentChunk,
                Document.filename,
                DocumentChunk.embedding.cosine_distance(vector).label("distance"),
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(DocumentChunk.embedding.is_not(None))
            .order_by(text("distance"))
            .limit(limit)
        )
        stmt = _apply_filters(stmt, collection, document_ids)

        rows = (await session.execute(stmt)).all()
        return [
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                document_name=filename,
                ordinal=chunk.ordinal,
                content=chunk.content,
                score=float(1.0 - distance),
                metadata=dict(chunk.meta or {}),
            )
            for chunk, filename, distance in rows
        ]

    async def _lexical_search(
        self,
        session: AsyncSession,
        query: str,
        limit: int,
        collection: str | None,
        document_ids: list[uuid.UUID] | None,
    ) -> list[RetrievedChunk]:
        # `websearch_to_tsquery` tolerates natural language and quoted phrases,
        # where `to_tsquery` would raise on a bare user string.
        ts_query = func.websearch_to_tsquery("english", bindparam("q", query))
        ts_vector = func.to_tsvector("english", DocumentChunk.content)

        stmt = (
            select(
                DocumentChunk,
                Document.filename,
                func.ts_rank(ts_vector, ts_query).label("rank"),
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(ts_vector.op("@@")(ts_query))
            .order_by(text("rank DESC"))
            .limit(limit)
        )
        stmt = _apply_filters(stmt, collection, document_ids)

        try:
            rows = (await session.execute(stmt)).all()
        except Exception:
            # A malformed query string should degrade to dense-only retrieval,
            # not fail the whole search.
            await session.rollback()
            return []

        return [
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                document_name=filename,
                ordinal=chunk.ordinal,
                content=chunk.content,
                score=float(rank),
                metadata=dict(chunk.meta or {}),
            )
            for chunk, filename, rank in rows
        ]

    # ------------------------------------------------------------ delete
    async def delete_document(self, session: AsyncSession, document_id: uuid.UUID) -> None:
        await session.execute(delete(Document).where(Document.id == document_id))


def _apply_filters(stmt: Any, collection: str | None, document_ids: list[uuid.UUID] | None) -> Any:
    if collection:
        stmt = stmt.where(DocumentChunk.collection == collection)
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
    return stmt
