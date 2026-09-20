"""Knowledge base endpoints: upload, list, inspect, delete, search.

Upload returns as soon as the file is stored; parsing, chunking and embedding
run in the background. A 40 MB PDF should not hold an HTTP connection open, and
the document's `status` field makes the asynchronous work visible rather than
hidden.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy import select

from app.api.deps import Container, get_container
from app.api.schemas import DocumentResponse
from app.db.models import Document
from app.rag.parsers import SUPPORTED_EXTENSIONS
from app.rag.store import VectorStore

router = APIRouter(prefix="/documents", tags=["knowledge base"])

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    collection: str = Form(default="default"),
    title: str = Form(default=""),
    container: Container = Depends(get_container),
) -> DocumentResponse:
    filename = Path(file.filename or "upload").name
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"unsupported file type '{suffix}'. Supported: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    document_id = uuid.uuid4()
    upload_dir = Path(container.settings.upload_root) / str(document_id)
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / filename

    size = 0
    try:
        with stored_path.open("wb") as target:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        f"file exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
                    )
                target.write(chunk)
    except HTTPException:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise

    document = Document(
        id=document_id,
        filename=filename,
        title=title or filename,
        collection=collection or "default",
        mime_type=file.content_type,
        size_bytes=size,
        storage_path=str(stored_path),
        status="pending",
    )
    async with container.session_factory() as session:
        session.add(document)
        await session.commit()
        await session.refresh(document)

    background.add_task(container.pipeline.ingest, document_id)
    return DocumentResponse.model_validate(document)


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    container: Container = Depends(get_container),
    collection: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[DocumentResponse]:
    async with container.session_factory() as session:
        stmt = select(Document).order_by(Document.created_at.desc()).limit(limit)
        if collection:
            stmt = stmt.where(Document.collection == collection)
        documents = list((await session.execute(stmt)).scalars())
    return [DocumentResponse.model_validate(d) for d in documents]


@router.get("/stats")
async def document_stats(container: Container = Depends(get_container)) -> dict[str, Any]:
    stats = await container.pipeline.stats()
    stats["embedding_provider"] = container.settings.embedding_provider
    stats["embedding_model"] = container.settings.embedding_model
    stats["embedding_dim"] = container.settings.embedding_dim
    return stats


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: uuid.UUID, container: Container = Depends(get_container)
) -> DocumentResponse:
    async with container.session_factory() as session:
        document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
    return DocumentResponse.model_validate(document)


@router.post("/{document_id}/reindex", response_model=DocumentResponse)
async def reindex_document(
    document_id: uuid.UUID,
    background: BackgroundTasks,
    container: Container = Depends(get_container),
) -> DocumentResponse:
    """Re-run ingestion, e.g. after changing the embedding model."""
    async with container.session_factory() as session:
        document = await session.get(Document, document_id)
        if document is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
        document.status = "pending"
        document.error = None
        await session.commit()
        await session.refresh(document)

    background.add_task(container.pipeline.ingest, document_id)
    return DocumentResponse.model_validate(document)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID, container: Container = Depends(get_container)
) -> None:
    async with container.session_factory() as session:
        document = await session.get(Document, document_id)
        if document is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
        storage_path = document.storage_path
        await session.delete(document)  # cascades to chunks
        await session.commit()

    if storage_path:
        shutil.rmtree(Path(storage_path).parent, ignore_errors=True)


@router.post("/search")
async def search_documents(
    query: str = Form(...),
    top_k: int = Form(default=6),
    collection: str | None = Form(default=None),
    container: Container = Depends(get_container),
) -> dict[str, Any]:
    """Direct retrieval endpoint - useful for inspecting RAG quality by hand."""
    from app.models.registry import get_embeddings

    store = VectorStore(get_embeddings(container.settings))
    async with container.session_factory() as session:
        hits = await store.search(
            session, query, top_k=min(top_k, 25), collection=collection
        )
    return {"query": query, "results": [hit.to_dict() for hit in hits]}
