"""Document ingestion pipeline.

    upload -> parse -> chunk -> embed -> pgvector

Ingestion runs in the background after upload so a 200-page PDF does not block
the HTTP response. Failures are recorded on the document row (`status='failed'`
plus the error) rather than swallowed, so the UI can show why a document never
became searchable.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.db.models import Document, DocumentChunk
from app.rag.chunking import DEFAULT_CHUNK_TOKENS, DEFAULT_OVERLAP_TOKENS, chunk_text
from app.rag.parsers import ParseError, parse_document
from app.rag.store import VectorStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        session_factory: async_sessionmaker[Any],
        store: VectorStore,
        *,
        chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
        overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    ) -> None:
        self.session_factory = session_factory
        self.store = store
        self.chunk_tokens = chunk_tokens
        self.overlap_tokens = overlap_tokens

    async def ingest(self, document_id: uuid.UUID) -> dict[str, Any]:
        """Parse, chunk, embed and index one already-uploaded document."""
        async with self.session_factory() as session:
            document = await session.get(Document, document_id)
            if document is None:
                raise ValueError(f"document {document_id} not found")
            document.status = "processing"
            document.error = None
            await session.commit()
            storage_path = document.storage_path
            filename = document.filename

        try:
            if not storage_path or not Path(storage_path).exists():
                raise ParseError(f"stored file is missing for {filename}")

            parsed = parse_document(Path(storage_path))
            chunks = chunk_text(
                parsed.text,
                chunk_tokens=self.chunk_tokens,
                overlap_tokens=self.overlap_tokens,
                document_metadata={"source": filename, **parsed.metadata},
            )
            if not chunks:
                raise ParseError("document produced no indexable content")

            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                count = await self.store.replace_chunks(session, document, chunks)

                document.status = "ready"
                document.num_chunks = count
                document.char_count = parsed.char_count
                document.meta = {**(document.meta or {}), **parsed.metadata}
                if not document.title:
                    document.title = str(parsed.metadata.get("title") or filename)
                await session.commit()

            logger.info("indexed %s into %d chunks", filename, count)
            return {"document_id": str(document_id), "status": "ready", "chunks": count}

        except Exception as exc:
            logger.exception("ingestion failed for %s", filename)
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                if document is not None:
                    document.status = "failed"
                    document.error = f"{type(exc).__name__}: {exc}"
                    await session.commit()
            return {"document_id": str(document_id), "status": "failed", "error": str(exc)}

    async def stats(self) -> dict[str, Any]:
        async with self.session_factory() as session:
            documents = await session.scalar(select(func.count()).select_from(Document))
            chunks = await session.scalar(select(func.count()).select_from(DocumentChunk))
            ready = await session.scalar(
                select(func.count()).select_from(Document).where(Document.status == "ready")
            )
        return {
            "documents": int(documents or 0),
            "documents_ready": int(ready or 0),
            "chunks": int(chunks or 0),
        }
