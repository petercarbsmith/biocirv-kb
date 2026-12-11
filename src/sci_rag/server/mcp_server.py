"""The MCP server: this knowledge base as a set of agent tools.

Agents are first-class citizens of a sci-rag deployment, not an
afterthought: Claude Code, other MCP-capable assistants, and future
multi-RAG routers all connect here. Two transports, one tool set:

* **stdio** for local agent use: ``sci-rag mcp``
* **streamable HTTP** mounted at ``/mcp`` inside the same FastAPI process,
  sharing the exact service instance the REST API uses.

Tool descriptions below are written for the agent reading them: what the
tool is for, when to reach for it, and what comes back. The eight tools
follow an inspect-then-drill pattern (search or ask first; documents,
entities, and relationships for follow-up).
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

import sci_rag
from sci_rag.server.auth import AuthContext, current_auth_context
from sci_rag.server.service import RagService


def _require_mcp_auth(scope: str, *, require_context: bool = False) -> AuthContext | None:
    """Return active AuthContext (if running behind HTTP/OAuth auth) and verify scope.

    When ``require_context`` is True (set by ``create_app`` for HTTP-mounted MCP),
    a missing ``AuthContext`` fails closed instead of falling back to unrestricted.
    """
    ctx = current_auth_context.get()
    if ctx is None:
        if require_context:
            raise ToolError("Authentication required: missing caller context.")
        return None
    if not ctx.has_scope(scope):
        raise ToolError(f"Insufficient scope: this tool requires {scope!r}.")
    return ctx


def _effective_ceilings(
    auth: AuthContext | None, requested_licenses: list[str] | None = None
) -> tuple[list[str] | None, list[str] | None]:
    if auth is None:
        return requested_licenses, None
    return auth.resolve_license_classes(requested_licenses), auth.resolve_visibilities()


def build_mcp_server(
    service: RagService,
    *,
    require_auth_context: bool = False,
) -> tuple[MCPServer, dict[str, Callable[..., Awaitable[Any]]]]:
    """Build the MCP server plus a plain dict of the tool callables.

    The dict is what tests (and any embedding host) call directly; the
    MCPServer wraps the same functions for the protocol.
    """
    mcp = MCPServer(
        "sci-rag",
        version=sci_rag.__version__,
        instructions=(
            f"A retrieval and question-answering server for this knowledge base: "
            f"{service.domain.name}. Start with answer_question for a cited answer, "
            "or search_corpus when you want raw evidence to reason over yourself. "
            "Use corpus_stats or list_sources first if you need to know whether this "
            "knowledge base covers a topic at all."
        ),
    )

    async def search_corpus(
        query: str,
        top_k: int = 5,
        deep: bool = False,
        license_classes: list[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        journals: list[str] | None = None,
        max_per_document: int | None = None,
    ) -> dict[str, Any]:
        """Search the knowledge base and get back ranked evidence chunks.

        Use this when you want the underlying source text to reason over
        yourself. Each result carries its document title, section path,
        citation, license class, and which retrieval layers found it.
        Set deep=true for hard or multi-hop questions (slower: adds graph
        traversal, community summaries, and HyDE to the vector+keyword
        default). Restrict license_classes (e.g. ["public",
        "open_commercial"]) when you plan to redistribute what you quote.
        Narrow by publication year with year_min/year_max, or to particular
        journals, when recency or venue matters; those filters apply inside
        every layer, before ranking, and they disable the cross-document
        community summaries because a summary cannot be filtered after the
        fact. Set max_per_document (1..20) to cap repeats from any single
        document before overflow backfill, or 0/omit for no cap.
        """
        auth = _require_mcp_auth("retrieval:query", require_context=require_auth_context)
        effective_licenses, effective_visibilities = _effective_ceilings(auth, license_classes)
        bounded_cap = max(0, min(max_per_document, 20)) if max_per_document is not None else None
        result = await service.retrieve(
            query,
            profile="deep" if deep else "interactive",
            top_k=max(1, min(top_k, 50)),
            license_classes=effective_licenses,
            visibilities=effective_visibilities,
            year_min=year_min,
            year_max=year_max,
            journals=journals,
            max_per_document=bounded_cap,
        )
        return {
            "query": query,
            "results": [
                {
                    "kind": item.kind,
                    "chunk_id": item.id if item.kind == "chunk" else None,
                    "document_id": item.document_id,
                    "title": item.title,
                    "section": item.section_path,
                    "text": item.content,
                    "citation": item.citation,
                    "license_class": item.license_class,
                    "score": round(item.score, 4),
                    "found_by_layers": item.layers,
                    "is_table": item.is_table,
                    "is_figure": item.is_figure,
                    "figure_id": item.figure_id,
                    "figure_label": item.figure_label,
                    "page_number": item.page_number,
                    "image_url": (
                        f"/v1/figures/{item.figure_id}/image"
                        if item.figure_id and item.image_uri
                        else None
                    ),
                }
                for item in result.items
            ],
            "degraded_stages": result.degraded_stages,
        }

    async def answer_question(
        query: str,
        top_k: int | None = None,
        mode: Literal["strict", "synthesis"] | None = None,
        audience: Literal["plain", "practitioner", "technical"] | None = None,
        max_per_document: int | None = None,
        license_classes: list[str] | None = None,
        include_compression: bool | None = None,
    ) -> dict[str, Any]:
        """Ask the knowledge base a question and get a grounded, cited answer.

        The answer cites numbered sources inline like [1]; the citations
        list maps each number to its document. If the corpus does not
        contain the answer, the response says so rather than guessing.
        Pass ``mode="strict"`` for a concise extractive summary, or
        ``mode="synthesis"`` for cross-source comparisons and transparent
        unit calculations anchored to numbered citations (omit to use the
        domain default). Pass ``audience`` as ``"plain"``, ``"practitioner"``,
        or ``"technical"`` to tune vocabulary and framing for the reader
        without relaxing citation rules (omit to use the domain default).
        Pass ``max_per_document`` (1..20) to cap repeats from one document,
        or ``0`` to disable any domain cap. Multi-turn chat history is
        REST-only; MCP agents hold multi-turn state directly. This spends LLM
        tokens; for raw evidence without generation, use search_corpus instead.
        Set include_compression only to override the domain default; the
        response reports measured prompt-token counts and any full-text
        fallbacks.
        """
        auth = _require_mcp_auth("retrieval:answer", require_context=require_auth_context)
        effective_licenses, effective_visibilities = _effective_ceilings(auth, license_classes)
        text_parts: list[str] = []
        citations: list[dict[str, Any]] = []
        degraded_stages: list[str] = []
        error: dict[str, Any] | None = None
        compression: dict[str, Any] | None = None
        resolved_mode: str = mode or "strict"
        resolved_audience: str = audience or "technical"
        bounded_top_k = max(1, min(top_k, 20)) if top_k is not None else None
        bounded_cap = max(0, min(max_per_document, 20)) if max_per_document is not None else None
        async for event in service.answer_stream(
            query,
            top_k=bounded_top_k,
            mode=mode,
            audience=audience,
            max_per_document=bounded_cap,
            license_classes=effective_licenses,
            visibilities=effective_visibilities,
            api_key_override=auth.llm_api_key if auth is not None else None,
            include_compression=include_compression,
        ):
            if event.type == "delta":
                text_parts.append(event.data["text"])
            elif event.type == "retrieval_started":
                if event.data.get("mode"):
                    resolved_mode = str(event.data["mode"])
                if event.data.get("audience"):
                    resolved_audience = str(event.data["audience"])
            elif event.type == "retrieval_done":
                degraded_stages = list(event.data.get("degraded_stages", []))
            elif event.type == "generation_started":
                if event.data.get("mode"):
                    resolved_mode = str(event.data["mode"])
                if event.data.get("audience"):
                    resolved_audience = str(event.data["audience"])
            elif event.type == "citations":
                citations = event.data["citations"]
            elif event.type == "error":
                error = {k: v for k, v in event.data.items() if not k.startswith("_")}
            elif event.type == "compression_done":
                compression = {k: v for k, v in event.data.items() if not k.startswith("_")}
        if error:
            return {
                "error": error,
                "query": query,
                "mode": resolved_mode,
                "audience": resolved_audience,
                "degraded_stages": degraded_stages,
            }
        return {
            "query": query,
            "mode": resolved_mode,
            "audience": resolved_audience,
            "answer": "".join(text_parts),
            "citations": [c for c in citations if c["cited"]],
            "all_sources": citations,
            "degraded_stages": degraded_stages,
            "compression": compression,
        }

    async def get_document(
        document_id: str,
        license_classes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fetch one document's full metadata and a preview of its chunks.

        Use after search_corpus or answer_question to inspect a cited
        source: authors, year, DOI, license class, where it came from, and
        the first chunks of its text. Pass ``license_classes`` to withhold
        chunk previews for documents outside that allowlist.
        """
        auth = _require_mcp_auth("corpus:read", require_context=require_auth_context)
        effective_licenses, effective_visibilities = _effective_ceilings(auth, license_classes)
        document, chunks = await service.get_document(
            document_id,
            license_classes=effective_licenses,
            visibilities=effective_visibilities,
        )
        allowed_set = (
            {lc.strip().lower() for lc in effective_licenses if lc.strip()}
            if effective_licenses is not None
            else None
        )
        previews_restricted = (
            allowed_set is not None and document.license_class.strip().lower() not in allowed_set
        )
        return {
            "id": document.id,
            "title": document.title,
            "authors": document.authors or [],
            "year": document.publication_year,
            "doi": document.doi,
            "citation": document.formatted_citation,
            "source": document.source,
            "theme": document.theme,
            "source_ref": document.source_ref,
            "license_class": document.license_class,
            "chunk_count": document.chunk_count,
            "previews_restricted": previews_restricted,
            "chunks": [
                {
                    "chunk_id": chunk.id,
                    "index": chunk.chunk_index,
                    "section": chunk.section_path,
                    "is_table": bool(getattr(chunk, "is_table", False)),
                    "is_figure": bool(getattr(chunk, "is_figure", False)),
                    "preview": chunk.content[:300],
                }
                for chunk in chunks
            ],
        }

    async def search_entities(
        name_contains: str, entity_type: str | None = None, limit: int = 20
    ) -> dict[str, Any]:
        """Look up knowledge-graph entities by name substring.

        Use this to check what the graph knows about a concept before
        traversing it ("rice" finds "rice straw"). Optionally filter by
        entity type; corpus_stats does not list types, but the domain's
        ontology does and unknown types simply return nothing.
        """
        auth = _require_mcp_auth("retrieval:query", require_context=require_auth_context)
        effective_licenses, effective_visibilities = _effective_ceilings(auth)
        entities = await service.search_entities(
            name_contains,
            entity_type=entity_type,
            limit=limit,
            visibilities=effective_visibilities,
            license_classes=effective_licenses,
        )
        return {"entities": entities}

    async def get_citations(document_id: str) -> dict[str, Any]:
        """Inspect a document's references and the corpus documents that cite it.

        Use after get_document when following scientific provenance in either
        direction. Resolved references include corpus document titles and ids;
        unresolved Crossref DOI pointers remain visible with resolved=false.
        """
        auth = _require_mcp_auth("corpus:read", require_context=require_auth_context)
        _, effective_visibilities = _effective_ceilings(auth)
        return await service.get_citations(document_id, visibilities=effective_visibilities)

    async def get_entity_relationships(entity_name: str) -> dict[str, Any]:
        """Show every stated relationship of one entity, with evidence quotes.

        Use for multi-hop reasoning: 'what converts rice straw?' becomes
        one call showing rice straw CONVERTED_BY anaerobic digestion, with
        the sentence that says so. Names are matched case-insensitively.
        """
        auth = _require_mcp_auth("retrieval:query", require_context=require_auth_context)
        effective_licenses, effective_visibilities = _effective_ceilings(auth)
        return await service.get_entity_relationships(
            entity_name,
            visibilities=effective_visibilities,
            license_classes=effective_licenses,
        )

    async def list_sources() -> dict[str, Any]:
        """List the corpus's document sources with counts and license classes.

        Use this to learn how the operator organized their corpus (for
        example "county_reports" vs "extension_notes") before filtering a
        search by source or license.
        """
        auth = _require_mcp_auth("corpus:read", require_context=require_auth_context)
        _, effective_visibilities = _effective_ceilings(auth)
        stats = await service.stats(visibilities=effective_visibilities)
        return {
            "sources": stats["sources"],
            "license_classes": stats["license_classes"],
            "note": "Pass these values to search_corpus filters.",
        }

    async def corpus_stats() -> dict[str, Any]:
        """Size and shape of this knowledge base: documents, chunks, graph
        entities, relationships, communities, and embedding versions.

        A fast first call to judge whether this knowledge base is worth
        querying for a given topic, and to detect an empty or stale corpus.
        """
        auth = _require_mcp_auth("corpus:read", require_context=require_auth_context)
        _, effective_visibilities = _effective_ceilings(auth)
        stats = await service.stats(visibilities=effective_visibilities)
        return {"domain": service.domain.name, **stats}

    tools: dict[str, Callable[..., Awaitable[Any]]] = {
        "search_corpus": search_corpus,
        "answer_question": answer_question,
        "get_document": get_document,
        "get_citations": get_citations,
        "search_entities": search_entities,
        "get_entity_relationships": get_entity_relationships,
        "list_sources": list_sources,
        "corpus_stats": corpus_stats,
    }
    for tool in tools.values():
        mcp.tool()(tool)

    @mcp.resource("corpus://manifest")
    async def manifest_resource() -> str:
        """The machine-readable corpus descriptor (same as GET /v1/corpus-manifest)."""
        return json.dumps(await service.corpus_manifest(), indent=2)

    @mcp.resource("corpus://methodology")
    async def methodology_resource() -> str:
        """How retrieval works here, in one page."""
        tuning = service.domain.config.retrieval
        return (
            f"# How {service.domain.name} retrieval works\n\n"
            "Five layers run in parallel and their ranked candidates fuse by weighted "
            f"reciprocal rank (k={tuning.rrf_k}):\n\n"
            f"- vector (weight {tuning.weights.get('vector')}): dense embedding similarity\n"
            f"- keyword (weight {tuning.weights.get('keyword')}): Postgres full-text search\n"
            f"- graph (weight {tuning.weights.get('graph')}): query entities walked up to two "
            "hops through the knowledge graph, returning their evidence chunks\n"
            f"- community (weight {tuning.weights.get('community')}): summaries of graph "
            "clusters, for big-picture questions\n"
            f"- hyde (weight {tuning.weights.get('hyde')}): a hypothetical answer passage is "
            "embedded and searched for\n\n"
            "License scoping is applied inside every layer before ranking, and an empty "
            "allowlist returns nothing (fail closed). Answers cite numbered sources and "
            "refuse rather than guess when the corpus lacks the answer.\n"
        )

    return mcp, tools
