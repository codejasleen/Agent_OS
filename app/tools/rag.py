"""Knowledge base tools.

RAG is one capability among many here, not the shape of the system. The agent
decides when retrieval is worth a step - "research this company" is a web task,
"compare this company against our strategy doc" needs both - and these tools
describe themselves accordingly so that decision is informed.

Results always carry a citation string, because an answer the agent cannot
attribute is an answer we cannot evaluate for groundedness.
"""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select

from app.db.models import Document, DocumentChunk
from app.rag.store import VectorStore
from app.tools.base import (
    Permission,
    Tool,
    ToolContext,
    ToolErrorCode,
    ToolFailure,
    ToolResult,
)


class SearchKnowledgeBaseTool(Tool):
    name = "search_knowledge_base"
    category = "knowledge"
    description = (
        "Search documents the user has uploaded to the knowledge base (contracts, "
        "strategy docs, reports, notes). Returns the most relevant passages with "
        "citations.\n\n"
        "Use this when the task refers to 'our', 'my', 'internal', 'the attached' "
        "or 'the uploaded' information, or when you need facts that would not be "
        "on the public web. Use web_search instead for public information. Many "
        "tasks need both - retrieve internal context, then research externally."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 45.0
    max_attempts = 2
    observation_limit = 12_000

    class Input(BaseModel):
        query: str = Field(description="What you are looking for, in natural language.")
        top_k: int = Field(default=6, ge=1, le=20, description="Number of passages.")
        collection: str | None = Field(
            default=None, description="Restrict to one collection. Optional."
        )
        document_ids: list[str] | None = Field(
            default=None, description="Restrict to specific document IDs. Optional."
        )

    class Output(BaseModel):
        query: str
        passages: list[dict[str, Any]]
        documents_searched: int

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        if ctx.session_factory is None or ctx.embeddings is None:
            raise ToolFailure(
                "knowledge base is not configured",
                code=ToolErrorCode.DEPENDENCY_MISSING,
                retryable=False,
            )

        store = VectorStore(ctx.embeddings)
        document_ids = _parse_uuids(args.document_ids)

        async with ctx.session_factory() as session:
            ready = await session.execute(
                select(Document.id).where(Document.status == "ready")
            )
            ready_ids = list(ready.scalars())
            if not ready_ids:
                return ToolResult(
                    status="ok",
                    summary="The knowledge base is empty - no documents have been uploaded.",
                    output=self.Output(
                        query=args.query, passages=[], documents_searched=0
                    ).model_dump(),
                    metadata={"empty": True},
                )

            hits = await store.search(
                session,
                args.query,
                top_k=args.top_k,
                collection=args.collection,
                document_ids=document_ids,
            )

        if not hits:
            return ToolResult(
                status="ok",
                summary=(
                    f"No passages in the knowledge base matched '{args.query}'. "
                    "The information may only be available on the web."
                ),
                output=self.Output(
                    query=args.query, passages=[], documents_searched=len(ready_ids)
                ).model_dump(),
                metadata={"no_match": True},
            )

        passages = [hit.to_dict() for hit in hits]
        sources = sorted({hit.document_name for hit in hits})
        return ToolResult(
            status="ok",
            summary=(
                f"Retrieved {len(passages)} passages for '{args.query}' "
                f"from: {', '.join(sources)}"
            ),
            output=self.Output(
                query=args.query, passages=passages, documents_searched=len(ready_ids)
            ).model_dump(),
            metadata={"sources": sources},
        )


class RetrieveDocumentTool(Tool):
    name = "retrieve_document"
    category = "knowledge"
    description = (
        "Retrieve the full text of one knowledge base document by ID. Use this "
        "after search_knowledge_base when passages are not enough and you need "
        "to read a document end to end."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 30.0
    observation_limit = 20_000

    class Input(BaseModel):
        document_id: str = Field(description="Document UUID from list_documents.")
        max_chars: int = Field(default=25_000, ge=500, le=120_000)

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        try:
            document_id = uuid.UUID(args.document_id)
        except ValueError as exc:
            raise ToolFailure(
                f"'{args.document_id}' is not a valid document ID",
                code=ToolErrorCode.INVALID_ARGUMENTS,
                recovery_hint="Call list_documents to get valid IDs.",
            ) from exc

        async with ctx.session_factory() as session:
            document = await session.get(Document, document_id)
            if document is None:
                raise ToolFailure(
                    f"no document with ID {args.document_id}",
                    code=ToolErrorCode.NOT_FOUND,
                    recovery_hint="Call list_documents to see what is available.",
                )
            rows = await session.execute(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.ordinal)
            )
            chunks = list(rows.scalars())

        if not chunks:
            raise ToolFailure(
                f"document '{document.filename}' has no indexed content "
                f"(status: {document.status})",
                code=ToolErrorCode.NOT_FOUND,
                retryable=False,
            )

        content = "\n\n".join(chunk.content for chunk in chunks)
        truncated = len(content) > args.max_chars
        if truncated:
            content = content[: args.max_chars] + "\n... [truncated]"

        return ToolResult(
            status="ok",
            summary=f"Retrieved '{document.filename}' ({len(chunks)} chunks)",
            output={
                "document_id": str(document.id),
                "filename": document.filename,
                "title": document.title,
                "content": content,
                "truncated": truncated,
                "metadata": document.meta,
            },
        )


class ListDocumentsTool(Tool):
    name = "list_documents"
    category = "knowledge"
    description = (
        "List the documents in the knowledge base with their IDs, names and "
        "indexing status. Call this first if you are unsure whether relevant "
        "internal documents exist."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 20.0

    class Input(BaseModel):
        collection: str | None = Field(default=None)

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        async with ctx.session_factory() as session:
            stmt = select(Document).order_by(Document.created_at.desc()).limit(200)
            if args.collection:
                stmt = stmt.where(Document.collection == args.collection)
            documents = list((await session.execute(stmt)).scalars())

        listing = [
            {
                "document_id": str(doc.id),
                "filename": doc.filename,
                "title": doc.title,
                "collection": doc.collection,
                "status": doc.status,
                "chunks": doc.num_chunks,
                "size_bytes": doc.size_bytes,
            }
            for doc in documents
        ]
        ready = sum(1 for d in listing if d["status"] == "ready")
        return ToolResult(
            status="ok",
            summary=f"{len(listing)} document(s) in the knowledge base, {ready} searchable",
            output={"documents": listing},
        )


def _parse_uuids(values: list[str] | None) -> list[uuid.UUID] | None:
    if not values:
        return None
    parsed: list[uuid.UUID] = []
    for value in values:
        try:
            parsed.append(uuid.UUID(value))
        except ValueError:
            continue
    return parsed or None


RAG_TOOLS: list[Tool] = [
    SearchKnowledgeBaseTool(),
    RetrieveDocumentTool(),
    ListDocumentsTool(),
]
