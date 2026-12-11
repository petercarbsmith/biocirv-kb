"""One service facade behind both front doors.

The REST routers and the MCP tools call the same :class:`RagService`
instance, so the two surfaces can never drift apart: same retrieval, same
scoping, same citations, same stats.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
from sqlalchemy import ColumnElement, case, func, or_, select, text
from sqlalchemy.orm import aliased

import sci_rag
from sci_rag.answer import AnswerEngine, AnswerEvent, ConversationTurn
from sci_rag.config import Settings, get_settings
from sci_rag.db.engine import get_session_factory
from sci_rag.db.models import (
    Chunk,
    Document,
    DocumentCitation,
    DocumentFigure,
    KgCommunity,
    KgEntity,
    KgRelationship,
)
from sci_rag.domain import AnswerMode, AudienceLevel
from sci_rag.ingest.image_store import ImageStore, get_image_store
from sci_rag.retrieve import RetrievalResult, RetrievalScope, Retriever
from sci_rag.retrieve.types import scope_conditions
from sci_rag.server.errors import ApiError


def _escape_like(value: str) -> str:
    """Escape SQL LIKE/ILIKE wildcards so caller input cannot trigger full-table scans."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class RagService:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        retriever: Retriever | None = None,
        answer_engine: AnswerEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or Retriever(settings=self.settings)
        self.engine = answer_engine or AnswerEngine(
            settings=self.settings, retriever=self.retriever
        )
        self.session_factory = self.retriever.session_factory or get_session_factory()
        self.domain = self.retriever.domain

    @staticmethod
    def scope_from(
        license_classes: list[str] | None = None,
        sources: list[str] | None = None,
        *,
        visibilities: list[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        authors: list[str] | None = None,
        journals: list[str] | None = None,
        exclude_dois: list[str] | None = None,
        exclude_retracted: bool = False,
    ) -> RetrievalScope | None:
        """Build a scope, or None when the caller restricted nothing.

        Returning None rather than an empty scope keeps the community
        layer eligible for unfiltered requests: the retriever treats an
        unrestricted scope and no scope identically, but a caller reading
        traces should not see a scope object appear out of nowhere.
        """
        if not any(
            (
                license_classes is not None,
                visibilities is not None,
                sources is not None,
                year_min is not None,
                year_max is not None,
                authors,
                journals,
                exclude_dois,
                exclude_retracted,
            )
        ):
            return None
        return RetrievalScope(
            license_classes=tuple(license_classes) if license_classes is not None else None,
            visibilities=tuple(visibilities) if visibilities is not None else None,
            sources=tuple(sources) if sources is not None else None,
            year_min=year_min,
            year_max=year_max,
            authors=tuple(authors or ()),
            journals=tuple(journals or ()),
            exclude_dois=tuple(exclude_dois or ()),
            exclude_retracted=exclude_retracted,
        )

    def figures_allowed_for(self, visibilities: list[str] | None) -> bool:
        """Whether raw figure PNGs and ``image_url`` links may be served to this caller."""
        if self.settings.allow_external_figures or visibilities is None:
            return True
        return "internal" in {v.strip().lower() for v in visibilities if v.strip()}

    async def retrieve(
        self,
        query: str,
        *,
        profile: str = "interactive",
        top_k: int = 8,
        license_classes: list[str] | None = None,
        visibilities: list[str] | None = None,
        sources: list[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        authors: list[str] | None = None,
        journals: list[str] | None = None,
        exclude_dois: list[str] | None = None,
        include_graph: bool | None = None,
        include_community: bool | None = None,
        include_hyde: bool | None = None,
        include_rerank: bool | None = None,
        max_per_document: int | None = None,
    ) -> RetrievalResult:
        result = await self.retriever.retrieve(
            query,
            profile=profile,
            limit=top_k,
            scope=self.scope_from(
                license_classes,
                sources,
                visibilities=visibilities,
                year_min=year_min,
                year_max=year_max,
                authors=authors,
                journals=journals,
                exclude_dois=exclude_dois,
            ),
            include_graph=include_graph,
            include_community=include_community,
            include_hyde=include_hyde,
            include_rerank=include_rerank,
            max_per_document=max_per_document,
        )
        if not self.figures_allowed_for(visibilities):
            for item in result.items:
                item.image_uri = None
        return result

    def answer_stream(
        self,
        query: str,
        *,
        profile: str = "deep",
        top_k: int | None = None,
        mode: AnswerMode | None = None,
        audience: AudienceLevel | None = None,
        max_per_document: int | None = None,
        history: Sequence[ConversationTurn] | None = None,
        max_tokens: int = 8192,
        license_classes: list[str] | None = None,
        visibilities: list[str] | None = None,
        sources: list[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        authors: list[str] | None = None,
        journals: list[str] | None = None,
        exclude_dois: list[str] | None = None,
        api_key_override: str | None = None,
        include_compression: bool | None = None,
    ) -> AsyncIterator[AnswerEvent]:
        stream = self.engine.answer_stream(
            query,
            profile=profile,
            limit=top_k,
            mode=mode,
            audience=audience,
            max_per_document=max_per_document,
            history=history,
            max_tokens=max_tokens,
            scope=self.scope_from(
                license_classes,
                sources,
                visibilities=visibilities,
                year_min=year_min,
                year_max=year_max,
                authors=authors,
                journals=journals,
                exclude_dois=exclude_dois,
                exclude_retracted=True,
            ),
            api_key_override=api_key_override,
            include_compression=include_compression,
        )
        if self.figures_allowed_for(visibilities):
            return stream

        async def _strip_external_figure_urls() -> AsyncIterator[AnswerEvent]:
            async for event in stream:
                if event.type == "citations":
                    for citation in event.data.get("citations", []):
                        if isinstance(citation, dict) and "image_url" in citation:
                            citation["image_url"] = None
                    for src in event.data.get("_sources", []):
                        if hasattr(src, "image_uri"):
                            src.image_uri = None
                yield event

        return _strip_external_figure_urls()

    async def list_documents(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        search: str | None = None,
        source: str | None = None,
        theme: str | None = None,
        license_class: str | None = None,
        visibilities: list[str] | None = None,
    ) -> tuple[list[Document], int]:
        if visibilities is not None and not visibilities:
            return [], 0
        conditions: list[ColumnElement[bool]] = []
        if visibilities is not None:
            conditions.append(Document.visibility.in_(visibilities))
        if search:
            conditions.append(Document.title.ilike(f"%{_escape_like(search)}%", escape="\\"))
        if source:
            conditions.append(Document.source == source)
        if theme:
            conditions.append(Document.theme == theme)
        if license_class:
            conditions.append(Document.license_class == license_class)
        async with self.session_factory() as session:
            total = await session.scalar(select(func.count(Document.id)).where(*conditions))
            rows = (
                (
                    await session.execute(
                        select(Document)
                        .where(*conditions)
                        .order_by(Document.ingested_at.desc(), Document.id)
                        .offset((page - 1) * page_size)
                        .limit(page_size)
                    )
                )
                .scalars()
                .all()
            )
        return list(rows), int(total or 0)

    async def get_document(
        self,
        document_id: str,
        *,
        preview_chunks: int = 8,
        preview_chars: int = 240,
        license_classes: list[str] | None = None,
        visibilities: list[str] | None = None,
    ) -> tuple[Document, list[Chunk]]:
        async with self.session_factory() as session:
            document = await session.get(Document, document_id)
            if document is None:
                raise ApiError(404, "document_not_found", "No such document", document_id)
            if visibilities is not None:
                allowed_vis = {v.strip().lower() for v in visibilities if v.strip()}
                if document.visibility.strip().lower() not in allowed_vis:
                    raise ApiError(404, "document_not_found", "No such document", document_id)
            if license_classes is not None:
                allowed = {lc.strip().lower() for lc in license_classes if lc.strip()}
                if document.license_class.strip().lower() not in allowed:
                    return document, []
            chunks = (
                (
                    await session.execute(
                        select(Chunk)
                        .where(Chunk.document_id == document_id)
                        .order_by(Chunk.chunk_index)
                        .limit(preview_chunks)
                    )
                )
                .scalars()
                .all()
            )
        return document, list(chunks)

    async def get_figure_image(
        self,
        figure_id: str,
        *,
        license_classes: list[str] | None = None,
        visibilities: list[str] | None = None,
    ) -> bytes:
        """Fetch raw PNG bytes for a figure, enforcing license and visibility scope first."""
        if not self.figures_allowed_for(visibilities):
            raise ApiError(404, "figure_not_found", "No such figure", figure_id)
        scope = self.scope_from(license_classes, visibilities=visibilities)
        if scope is not None and scope.denies_all():
            raise ApiError(404, "figure_not_found", "No such figure", figure_id)
        conditions: list[ColumnElement[bool]] = [DocumentFigure.id == figure_id]
        if scope is not None:
            conditions.extend(scope_conditions(scope))
        async with self.session_factory() as session:
            row = (
                await session.execute(
                    select(DocumentFigure)
                    .join(Document, Document.id == DocumentFigure.document_id)
                    .where(*conditions)
                )
            ).scalar_one_or_none()
        if row is None or not row.image_uri:
            raise ApiError(404, "figure_not_found", "No such figure", figure_id)
        store: ImageStore = getattr(self, "_image_store", None) or get_image_store(self.settings)
        self._image_store = store
        try:
            return await store.get_figure_bytes(row.image_uri)
        except (FileNotFoundError, ValueError) as exc:
            raise ApiError(404, "figure_not_found", "No such figure", figure_id) from exc
        except httpx.HTTPError as exc:
            raise ApiError(
                502, "figure_storage_error", "Failed to fetch figure image", figure_id
            ) from exc

    async def get_citations(
        self, document_id: str, *, visibilities: list[str] | None = None
    ) -> dict[str, Any]:
        """Return resolved and unresolved references in both directions."""
        cited = aliased(Document)
        citing = aliased(Document)
        allowed_vis = (
            {v.strip().lower() for v in visibilities if v.strip()}
            if visibilities is not None
            else None
        )
        async with self.session_factory() as session:
            document = await session.get(Document, document_id)
            if document is None:
                raise ApiError(404, "document_not_found", "No such document", document_id)
            if allowed_vis is not None and document.visibility.strip().lower() not in allowed_vis:
                raise ApiError(404, "document_not_found", "No such document", document_id)
            references = (
                await session.execute(
                    select(DocumentCitation, cited)
                    .outerjoin(cited, cited.id == DocumentCitation.cited_document_id)
                    .where(DocumentCitation.citing_document_id == document_id)
                    .order_by(DocumentCitation.cited_doi, DocumentCitation.id)
                )
            ).all()
            cited_by_conditions: list[ColumnElement[bool]] = [
                DocumentCitation.cited_document_id == document_id
            ]
            cited_by: Sequence[Any]
            if allowed_vis is not None:
                if not allowed_vis:
                    cited_by = ()
                else:
                    cited_by_conditions.append(citing.visibility.in_(sorted(allowed_vis)))
                    cited_by = (
                        await session.execute(
                            select(DocumentCitation, citing)
                            .join(citing, citing.id == DocumentCitation.citing_document_id)
                            .where(*cited_by_conditions)
                            .order_by(citing.title, citing.id)
                        )
                    ).all()
            else:
                cited_by = (
                    await session.execute(
                        select(DocumentCitation, citing)
                        .join(citing, citing.id == DocumentCitation.citing_document_id)
                        .where(*cited_by_conditions)
                        .order_by(citing.title, citing.id)
                    )
                ).all()
        formatted_refs = []
        for row, target in references:
            target_hidden = (
                target is not None
                and allowed_vis is not None
                and target.visibility.strip().lower() not in allowed_vis
            )
            if target_hidden:
                # Omit resolved references pointing at visibility-hidden corpus
                # targets completely: returning resolved=False with doi=None
                # would distinguish them from genuine unresolved references and
                # leak the existence of internal documents.
                continue
            formatted_refs.append(
                {
                    "document_id": target.id if target else None,
                    "title": target.title if target else None,
                    "doi": row.cited_doi,
                    "source": row.source,
                    "resolved": target is not None,
                }
            )
        return {
            "document_id": document.id,
            "title": document.title,
            "doi": document.doi,
            "references": formatted_refs,
            "cited_by": [
                {
                    "document_id": source.id,
                    "title": source.title,
                    "doi": source.doi,
                    "source": row.source,
                }
                for row, source in cited_by
            ],
        }

    async def search_entities(
        self,
        name_contains: str,
        *,
        entity_type: str | None = None,
        limit: int = 20,
        visibilities: list[str] | None = None,
        license_classes: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Look up canonical knowledge-graph entities with visibility & license scoping.

        When scoped (``visibilities`` or ``license_classes`` is not None):
        - Entities must be backed by at least one chunk whose document matches ``visibilities``
          (and ``license_classes`` if set), failing closed on empty allowlists.
        - ``evidence_chunk_count`` counts only chunks in allowed documents.
        - ``description`` is redacted (``None``) whenever *any* backing chunk or document of
          the entity falls outside the caller's allowed ``(visibility, license_class)`` set,
          closing mixed-tier provenance leakage from overwritten entity descriptions.
        """
        limit = max(1, min(limit, 100))
        scoped = visibilities is not None or license_classes is not None
        if (visibilities is not None and not visibilities) or (
            license_classes is not None and not license_classes
        ):
            return []
        escaped_pattern = f"%{_escape_like(name_contains)}%"
        if not scoped:
            conditions: list[ColumnElement[bool]] = [
                KgEntity.canonical_entity_id.is_(None),
                or_(
                    KgEntity.name.ilike(escaped_pattern, escape="\\"),
                    func.array_to_string(KgEntity.aliases, " ").ilike(escaped_pattern, escape="\\"),
                ),
            ]
            if entity_type:
                conditions.append(KgEntity.entity_type == entity_type)
            async with self.session_factory() as session:
                rows = (
                    (
                        await session.execute(
                            select(KgEntity).where(*conditions).order_by(KgEntity.name).limit(limit)
                        )
                    )
                    .scalars()
                    .all()
                )
            return [
                {
                    "name": entity.name,
                    "type": entity.entity_type,
                    "description": entity.description,
                    "evidence_chunk_count": len(entity.chunk_ids or []),
                }
                for entity in rows
            ]

        allowed_vis = (
            sorted({v.strip().lower() for v in visibilities if v.strip()})
            if visibilities is not None
            else None
        )
        allowed_lic = (
            sorted({c.strip().lower() for c in license_classes if c.strip()})
            if license_classes is not None
            else None
        )
        # B1-2: For scoped callers, match canonical name only (never aliases, which may
        # originate exclusively from internal documents and act as an existence oracle).
        # B1-3: Push visibility/license backing check into SQL via EXISTS + LIMIT so a
        # broad query never loads the full graph into Python.
        doc_clauses: list[str] = []
        bind_params: dict[str, Any] = {}
        if allowed_vis is not None:
            doc_clauses.append("lower(d.visibility) = ANY(:vis)")
            bind_params["vis"] = allowed_vis
        if allowed_lic is not None:
            doc_clauses.append("lower(d.license_class) = ANY(:lic)")
            bind_params["lic"] = allowed_lic
        doc_pred = " AND ".join(doc_clauses) if doc_clauses else "TRUE"
        exists_sql = text(
            f"(EXISTS (SELECT 1 FROM chunks c JOIN documents d ON d.id = c.document_id "
            f"WHERE c.id = ANY(kg_entities.chunk_ids) AND {doc_pred}) "
            f"OR EXISTS (SELECT 1 FROM documents d "
            f"WHERE d.id = ANY(kg_entities.document_ids) AND {doc_pred}))"
        ).bindparams(**bind_params)

        scoped_conditions: list[Any] = [
            KgEntity.canonical_entity_id.is_(None),
            KgEntity.name.ilike(escaped_pattern, escape="\\"),
            exists_sql,
        ]
        if entity_type:
            scoped_conditions.append(KgEntity.entity_type == entity_type)

        async with self.session_factory() as session:
            candidates = (
                (
                    await session.execute(
                        select(KgEntity)
                        .where(*scoped_conditions)
                        .order_by(KgEntity.name)
                        .limit(limit)
                    )
                )
                .scalars()
                .all()
            )
            if not candidates:
                return []

            all_chunk_ids = {cid for entity in candidates for cid in (entity.chunk_ids or [])}
            all_doc_ids = {did for entity in candidates for did in (entity.document_ids or [])}
            chunk_meta: dict[str, tuple[str, str]] = {}
            if all_chunk_ids:
                chunk_rows = (
                    await session.execute(
                        select(Chunk.id, Document.visibility, Document.license_class)
                        .join(Document, Document.id == Chunk.document_id)
                        .where(Chunk.id.in_(all_chunk_ids))
                    )
                ).all()
                chunk_meta = {
                    cid: (vis.strip().lower(), lic.strip().lower()) for cid, vis, lic in chunk_rows
                }
            doc_meta: dict[str, tuple[str, str]] = {}
            if all_doc_ids:
                doc_rows = (
                    await session.execute(
                        select(Document.id, Document.visibility, Document.license_class).where(
                            Document.id.in_(all_doc_ids)
                        )
                    )
                ).all()
                doc_meta = {
                    did: (vis.strip().lower(), lic.strip().lower()) for did, vis, lic in doc_rows
                }

            allowed_vis_set = set(allowed_vis) if allowed_vis is not None else None
            allowed_lic_set = set(allowed_lic) if allowed_lic is not None else None

            def _permits(vis: str, lic: str) -> bool:
                if allowed_vis_set is not None and vis not in allowed_vis_set:
                    return False
                return not (allowed_lic_set is not None and lic not in allowed_lic_set)

            results: list[dict[str, Any]] = []
            for entity in candidates:
                cids = list(entity.chunk_ids or [])
                dids = list(entity.document_ids or [])
                allowed_chunk_count = 0
                has_disallowed_backing = False
                for cid in cids:
                    meta = chunk_meta.get(cid)
                    if meta is None or not _permits(*meta):
                        has_disallowed_backing = True
                    else:
                        allowed_chunk_count += 1
                allowed_doc_count = 0
                for did in dids:
                    meta = doc_meta.get(did)
                    if meta is None or not _permits(*meta):
                        has_disallowed_backing = True
                    else:
                        allowed_doc_count += 1
                if allowed_chunk_count == 0 and allowed_doc_count == 0:
                    continue
                results.append(
                    {
                        "name": entity.name,
                        "type": entity.entity_type,
                        "description": None if has_disallowed_backing else entity.description,
                        "evidence_chunk_count": allowed_chunk_count,
                    }
                )
            return results

    async def get_entity_relationships(
        self,
        entity_name: str,
        *,
        visibilities: list[str] | None = None,
        license_classes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return relationships for one entity, strictly scoped when caller is restricted."""
        scoped = visibilities is not None or license_classes is not None
        if (visibilities is not None and not visibilities) or (
            license_classes is not None and not license_classes
        ):
            return {
                "entity": entity_name,
                "found": False,
                "hint": "Try search_entities to find the canonical name.",
            }
        async with self.session_factory() as session:
            if scoped:
                # B1-2: For scoped callers, match canonical active entity name only
                # (never internal-contributed aliases or tombstoned rows).
                entity = (
                    await session.execute(
                        select(KgEntity)
                        .where(
                            KgEntity.canonical_entity_id.is_(None),
                            func.lower(KgEntity.name) == entity_name.lower(),
                        )
                        .limit(1)
                    )
                ).scalar_one_or_none()
            else:
                entity = (
                    await session.execute(
                        select(KgEntity)
                        .where(
                            or_(
                                func.lower(KgEntity.name) == entity_name.lower(),
                                text(
                                    "EXISTS (SELECT 1 FROM unnest(kg_entities.aliases) alias "
                                    "WHERE lower(alias) = lower(:entity_name))"
                                ).bindparams(entity_name=entity_name),
                            )
                        )
                        .order_by(
                            case(
                                (func.lower(KgEntity.name) == entity_name.lower(), 0),
                                else_=1,
                            ),
                            KgEntity.canonical_entity_id.is_not(None),
                            KgEntity.id,
                        )
                        .limit(1)
                    )
                ).scalar_one_or_none()
            if entity is None:
                return {
                    "entity": entity_name,
                    "found": False,
                    "hint": "Try search_entities to find the canonical name.",
                }
            seen_ids: set[str] = set()
            while entity.canonical_entity_id is not None:
                if entity.id in seen_ids:
                    return {
                        "entity": entity_name,
                        "found": False,
                        "hint": "Entity canonicalization cycle detected; run sci-rag doctor.",
                    }
                seen_ids.add(entity.id)
                canonical = await session.get(KgEntity, entity.canonical_entity_id)
                if canonical is None:
                    return {
                        "entity": entity_name,
                        "found": False,
                        "hint": "Canonical entity is missing; run sci-rag doctor.",
                    }
                entity = canonical

            if scoped:
                allowed_vis = (
                    {v.strip().lower() for v in visibilities if v.strip()}
                    if visibilities is not None
                    else None
                )
                allowed_lic = (
                    {c.strip().lower() for c in license_classes if c.strip()}
                    if license_classes is not None
                    else None
                )
                doc_conditions: list[ColumnElement[bool]] = []
                if allowed_vis is not None:
                    doc_conditions.append(Document.visibility.in_(sorted(allowed_vis)))
                if allowed_lic is not None:
                    doc_conditions.append(Document.license_class.in_(sorted(allowed_lic)))

                # Verify the entity itself is backed by at least one allowed chunk/document.
                entity_allowed = False
                if entity.chunk_ids:
                    allowed_chunk_hit = await session.scalar(
                        select(Chunk.id)
                        .join(Document, Document.id == Chunk.document_id)
                        .where(Chunk.id.in_(entity.chunk_ids), *doc_conditions)
                        .limit(1)
                    )
                    entity_allowed = allowed_chunk_hit is not None
                if not entity_allowed and entity.document_ids:
                    allowed_doc_hit = await session.scalar(
                        select(Document.id)
                        .where(Document.id.in_(entity.document_ids), *doc_conditions)
                        .limit(1)
                    )
                    entity_allowed = allowed_doc_hit is not None
                if not entity_allowed:
                    return {
                        "entity": entity_name,
                        "found": False,
                        "hint": "Try search_entities to find the canonical name.",
                    }

                edges = (
                    (
                        await session.execute(
                            select(KgRelationship)
                            .join(Chunk, Chunk.id == KgRelationship.chunk_id)
                            .join(Document, Document.id == Chunk.document_id)
                            .where(
                                or_(
                                    KgRelationship.source_entity_id == entity.id,
                                    KgRelationship.target_entity_id == entity.id,
                                ),
                                *doc_conditions,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
            else:
                edges = (
                    (
                        await session.execute(
                            select(KgRelationship).where(
                                or_(
                                    KgRelationship.source_entity_id == entity.id,
                                    KgRelationship.target_entity_id == entity.id,
                                )
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
            ids = {e.source_entity_id for e in edges} | {e.target_entity_id for e in edges}
            names = (
                {
                    row.id: row.name
                    for row in (
                        await session.execute(select(KgEntity).where(KgEntity.id.in_(ids)))
                    ).scalars()
                }
                if ids
                else {}
            )
        return {
            "entity": entity.name,
            "found": True,
            "type": entity.entity_type,
            "relationships": [
                {
                    "statement": (
                        f"{names.get(edge.source_entity_id, '?')} {edge.relation_type} "
                        f"{names.get(edge.target_entity_id, '?')}"
                    ),
                    "evidence": edge.evidence,
                    "chunk_id": edge.chunk_id,
                }
                for edge in edges
            ],
        }

    async def stats(self, *, visibilities: list[str] | None = None) -> dict[str, Any]:
        if visibilities is not None and not visibilities:
            return {
                "documents": 0,
                "chunks": 0,
                "citations": 0,
                "entities": 0,
                "relationships": 0,
                "communities": 0,
                "license_classes": {},
                "sources": {},
                "embedding_versions": {},
            }
        async with self.session_factory() as session:
            if visibilities is None:
                counts: dict[str, Any] = {}
                for label, model in (
                    ("documents", Document),
                    ("chunks", Chunk),
                    ("citations", DocumentCitation),
                    ("entities", KgEntity),
                    ("relationships", KgRelationship),
                    ("communities", KgCommunity),
                ):
                    counts[label] = int(await session.scalar(select(func.count(model.id))) or 0)
                counts["license_classes"] = {
                    license_class: count
                    for license_class, count in await session.execute(
                        select(Document.license_class, func.count(Document.id)).group_by(
                            Document.license_class
                        )
                    )
                }
                counts["sources"] = {
                    source: count
                    for source, count in await session.execute(
                        select(Document.source, func.count(Document.id)).group_by(Document.source)
                    )
                }
                counts["embedding_versions"] = {
                    version or "none": count
                    for version, count in (
                        await session.execute(
                            select(Chunk.embedding_version, func.count(Chunk.id)).group_by(
                                Chunk.embedding_version
                            )
                        )
                    ).all()
                }
                return counts

            vis_filter = Document.visibility.in_(visibilities)
            counts = {
                "documents": int(
                    await session.scalar(select(func.count(Document.id)).where(vis_filter)) or 0
                ),
                "chunks": int(
                    await session.scalar(
                        select(func.count(Chunk.id))
                        .join(Document, Document.id == Chunk.document_id)
                        .where(vis_filter)
                    )
                    or 0
                ),
                "citations": int(
                    await session.scalar(
                        select(func.count(DocumentCitation.id))
                        .join(Document, Document.id == DocumentCitation.citing_document_id)
                        .where(vis_filter)
                    )
                    or 0
                ),
                "entities": int(
                    await session.scalar(
                        select(func.count(func.distinct(KgEntity.id))).where(
                            KgEntity.canonical_entity_id.is_(None),
                            text(
                                "EXISTS (SELECT 1 FROM documents d "
                                "WHERE d.id = ANY(kg_entities.document_ids) "
                                "AND d.visibility = ANY(:vis))"
                            ).bindparams(vis=list(visibilities)),
                        )
                    )
                    or 0
                ),
                "relationships": int(
                    await session.scalar(
                        select(func.count(KgRelationship.id))
                        .join(Chunk, Chunk.id == KgRelationship.chunk_id)
                        .join(Document, Document.id == Chunk.document_id)
                        .where(vis_filter)
                    )
                    or 0
                ),
                # Unpartitioned community summaries are disabled for scoped callers.
                "communities": 0,
                "license_classes": {
                    license_class: count
                    for license_class, count in await session.execute(
                        select(Document.license_class, func.count(Document.id))
                        .where(vis_filter)
                        .group_by(Document.license_class)
                    )
                },
                "sources": {
                    source: count
                    for source, count in await session.execute(
                        select(Document.source, func.count(Document.id))
                        .where(vis_filter)
                        .group_by(Document.source)
                    )
                },
                "embedding_versions": {
                    version or "none": count
                    for version, count in (
                        await session.execute(
                            select(Chunk.embedding_version, func.count(Chunk.id))
                            .join(Document, Document.id == Chunk.document_id)
                            .where(vis_filter)
                            .group_by(Chunk.embedding_version)
                        )
                    ).all()
                },
            }
        return counts

    async def corpus_manifest(self, *, base_url: str = "") -> dict[str, Any]:
        # Unauthenticated public manifest: count visibility="external" only so internal
        # corpus size, sources, and entities never leak.
        stats = await self.stats(visibilities=["external"])
        tuning = self.domain.config.retrieval
        return {
            "name": self.domain.name,
            "description": self.domain.config.description,
            "domain": self.domain.name,
            "kit": "sci-rag-kit",
            "kit_version": sci_rag.__version__,
            "stats": {
                "documents": stats["documents"],
                "chunks": stats["chunks"],
                "entities": stats["entities"],
                "communities": stats["communities"],
            },
            "embedding": {
                "model": self.settings.embedding_model,
                "provider": self.settings.embedding_provider,
                "dimension": self.settings.embedding_dim,
            },
            "retrieval": {
                "layers": ["vector", "keyword", "graph", "community", "hyde"],
                "fusion": "weighted_rrf",
                "rrf_k": tuning.rrf_k,
                "weights": tuning.weights,
            },
            "endpoints": {
                "rest": f"{base_url}/v1",
                "mcp": f"{base_url}/mcp",
                "openapi": f"{base_url}/openapi.json",
            },
            "features": {
                "byo_llm_key": True,
                "streaming": True,
                "license_scoping": True,
            },
        }

    async def database_healthy(self) -> bool:
        try:
            async with self.session_factory() as session:
                await session.execute(select(1))
            return True
        except Exception:
            return False
