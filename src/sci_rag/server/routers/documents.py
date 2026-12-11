"""GET /v1/documents: the corpus catalog, with provenance.

Trust starts with being able to see what is in the knowledge base. The
catalog lists every document with its source, license class, and citation
metadata; the detail view previews its chunks.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request, Response

from sci_rag.db.models import Chunk, Document
from sci_rag.server.auth import AuthContext, require_scopes
from sci_rag.server.schemas import (
    ChunkPreview,
    DocumentDetail,
    DocumentListResponse,
    DocumentSummary,
)
from sci_rag.server.service import RagService

router = APIRouter(tags=["corpus"])


def _summary(document: Document) -> DocumentSummary:
    return DocumentSummary(
        id=document.id,
        title=document.title,
        source=document.source,
        theme=document.theme,
        license_class=document.license_class,
        authors=document.authors or [],
        publication_year=document.publication_year,
        doi=document.doi,
        chunk_count=document.chunk_count,
        ingested_at=document.ingested_at.isoformat(),
    )


@router.get("/v1/documents", response_model=DocumentListResponse)
async def list_documents(
    request: Request,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    search: str | None = Query(None, description="Case-insensitive title substring."),
    source: str | None = Query(None),
    theme: str | None = Query(None),
    license_class: str | None = Query(None),
    auth: AuthContext = require_scopes("corpus:read"),
) -> DocumentListResponse:
    service: RagService = request.app.state.service
    normalized_theme = theme.strip() or None if theme is not None else None
    documents, total = await service.list_documents(
        page=page,
        page_size=page_size,
        search=search,
        source=source,
        theme=normalized_theme,
        license_class=license_class,
        visibilities=auth.resolve_visibilities(),
    )
    return DocumentListResponse(
        documents=[_summary(d) for d in documents],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/v1/documents/{document_id}", response_model=DocumentDetail)
async def get_document(
    document_id: str,
    request: Request,
    license_classes: Annotated[
        list[str] | None,
        Query(
            description="Optional license allowlist; chunk previews are withheld when outside it.",
        ),
    ] = None,
    auth: AuthContext = require_scopes("corpus:read"),
) -> DocumentDetail:
    service: RagService = request.app.state.service
    allowed: list[str] | None = None
    if license_classes is not None:
        allowed = [
            part.strip().lower()
            for item in license_classes
            for part in item.split(",")
            if part.strip()
        ]
    effective_licenses = auth.resolve_license_classes(allowed)
    document, chunks = await service.get_document(
        document_id,
        license_classes=effective_licenses,
        visibilities=auth.resolve_visibilities(),
    )
    previews_restricted = (
        effective_licenses is not None
        and document.license_class.strip().lower() not in set(effective_licenses)
    )
    return DocumentDetail(
        **_summary(document).model_dump(),
        source_ref=document.source_ref,
        formatted_citation=document.formatted_citation,
        page_count=document.page_count,
        chunks=[_preview(chunk) for chunk in chunks],
        previews_restricted=previews_restricted,
    )


@router.get("/v1/figures/{figure_id}/image")
async def get_figure_image(
    figure_id: str,
    request: Request,
    license_classes: Annotated[list[str] | None, Query()] = None,
    auth: AuthContext = require_scopes("corpus:read"),
) -> Response:
    service: RagService = request.app.state.service
    allowed: list[str] | None = None
    if license_classes is not None:
        allowed = [
            part.strip().lower()
            for item in license_classes
            for part in item.split(",")
            if part.strip()
        ]
    effective_licenses = auth.resolve_license_classes(allowed)
    png_bytes = await service.get_figure_image(
        figure_id,
        license_classes=effective_licenses,
        visibilities=auth.resolve_visibilities(),
    )
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _preview(chunk: Chunk, chars: int = 240) -> ChunkPreview:
    text = chunk.content.replace("\n", " ")
    return ChunkPreview(
        id=chunk.id,
        chunk_index=chunk.chunk_index,
        section_path=chunk.section_path,
        is_table=bool(getattr(chunk, "is_table", False)),
        is_figure=bool(getattr(chunk, "is_figure", False)),
        preview=text[:chars] + ("..." if len(text) > chars else ""),
    )
