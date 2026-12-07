"""Adversarial access-scoping tests across REST and MCP (PR 1).

Covers:
- B1: Identity-bound `allowed_license_classes` & `allowed_visibilities` act as strict
  ceilings (callers can narrow via request parameters, never widen).
- B2: Mixed-tier `KgEntity.description` provenance leak: an entity backed by both an
  `internal` and an `external` document has `description` redacted (`None`) for external
  callers while keeping its external-only `evidence_chunk_count`.
- B3: Every sub-dict key of `stats()`, `list_sources()`, `corpus_stats()`, and
  unauthenticated `/v1/corpus-manifest` excludes `visibility="internal"` documents.
- Existence hiding for `visibility="internal"` (`404` on `get_document`, absent from
  `list_documents`, `get_citations`, `search_entities`, `get_entity_relationships`,
  `retrieve`, `answer`).
- Bibliographic-only discovery for `visibility="external"` + `license_class="restricted"`
  (visible in catalog/detail with `previews_restricted=True`, chunks/answers/quotes withheld).
- Per-tool MCP scope enforcement via `current_auth_context`.
"""

from __future__ import annotations

import json
import uuid

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from sci_rag.config import Settings
from sci_rag.db import Chunk, Document, DocumentCitation, KgEntity, KgRelationship, session_scope
from sci_rag.server import build_mcp_server, create_app
from sci_rag.server.auth import AuthContext, current_auth_context

pytestmark = pytest.mark.integration


def _mcp_payload(result) -> dict:  # type: ignore[no-untyped-def]
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


async def _seed_tiered_corpus(embedder) -> dict[str, str]:  # type: ignore[no-untyped-def]
    """Plant three synthetic documents spanning all three access tiers plus mixed-tier KG."""
    vec = (await embedder.embed(["almond shell gasification kinetics"], task="document"))[0]
    async with session_scope() as db:
        ext_open = Document(
            title="Public Almond Shell Gasification Report",
            source="public_reports",
            license_class="public",
            visibility="external",
            doi="10.1000/ext-open",
            content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
            chunk_count=1,
        )
        ext_restricted = Document(
            title="Paywalled Almond Shell Kinetics Journal Article",
            source="journal_restricted",
            license_class="restricted",
            visibility="external",
            doi="10.1000/ext-restricted",
            content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
            chunk_count=1,
        )
        internal_memo = Document(
            title="CONFIDENTIAL Internal Pilot Memo",
            source="internal_memos",
            license_class="restricted",
            visibility="internal",
            doi="10.1000/internal-memo",
            content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
            chunk_count=1,
        )
        db.add_all([ext_open, ext_restricted, internal_memo])
        await db.flush()

        c_open = Chunk(
            document_id=ext_open.id,
            chunk_index=0,
            content="Public almond shell gasification achieves 78% cold gas efficiency.",
            token_count=12,
            embedding=vec,
            embedding_version="test-v1",
        )
        c_restricted = Chunk(
            document_id=ext_restricted.id,
            chunk_index=0,
            content="PAYWALLED_SECRET_TEXT: almond shell char reactivity is 4.2 s-1.",
            token_count=12,
            embedding=vec,
            embedding_version="test-v1",
        )
        c_internal = Chunk(
            document_id=internal_memo.id,
            chunk_index=0,
            content="INTERNAL_SECRET_MEMO: unpublished LBL reactor cost is $1.23M.",
            token_count=12,
            embedding=vec,
            embedding_version="internal-v1",
        )
        db.add_all([c_open, c_restricted, c_internal])
        await db.flush()

        # Citations: ext_open cites internal_memo and an unresolved external DOI;
        # internal_memo cites ext_open.
        db.add_all(
            [
                DocumentCitation(
                    citing_document_id=ext_open.id,
                    cited_document_id=internal_memo.id,
                    cited_doi="10.1000/internal-memo",
                ),
                DocumentCitation(
                    citing_document_id=ext_open.id,
                    cited_document_id=None,
                    cited_doi="10.1000/external-unresolved",
                ),
                DocumentCitation(
                    citing_document_id=internal_memo.id,
                    cited_document_id=ext_open.id,
                    cited_doi="10.1000/ext-open",
                ),
            ]
        )

        # B2 & B1-2: mixed-tier entity (backed by BOTH ext_open and internal_memo) whose
        # description was overwritten by the internal memo and carries an internal-only alias.
        mixed_entity = KgEntity(
            name="almond shell",
            entity_type="Feedstock",
            description="INTERNAL_MEMO_LEAK: unpublished reactor feedstock spec",
            aliases=["PROJECT_PHOENIX_CODENAME"],
            document_ids=[ext_open.id, internal_memo.id],
            chunk_ids=[c_open.id, c_internal.id],
        )
        # Pure external-open entity: description must remain visible externally.
        pure_open_entity = KgEntity(
            name="cold gas efficiency",
            entity_type="Metric",
            description="Public thermodynamic efficiency metric",
            document_ids=[ext_open.id],
            chunk_ids=[c_open.id],
        )
        # Pure internal entity: completely existence-hidden externally.
        internal_only_entity = KgEntity(
            name="secret pilot reactor",
            entity_type="Technology",
            description="Unpublished LBL reactor design",
            document_ids=[internal_memo.id],
            chunk_ids=[c_internal.id],
        )
        db.add_all([mixed_entity, pure_open_entity, internal_only_entity])
        await db.flush()

        # Relationships across all three tiers.
        db.add_all(
            [
                KgRelationship(
                    source_entity_id=mixed_entity.id,
                    target_entity_id=pure_open_entity.id,
                    relation_type="ACHIEVES",
                    evidence="Public almond shell gasification achieves 78% efficiency.",
                    document_id=ext_open.id,
                    chunk_id=c_open.id,
                ),
                KgRelationship(
                    source_entity_id=mixed_entity.id,
                    target_entity_id=pure_open_entity.id,
                    relation_type="MEASURED_IN",
                    evidence="PAYWALLED_SECRET_QUOTE from Elsevier paper.",
                    document_id=ext_restricted.id,
                    chunk_id=c_restricted.id,
                ),
                KgRelationship(
                    source_entity_id=mixed_entity.id,
                    target_entity_id=internal_only_entity.id,
                    relation_type="TESTED_IN",
                    evidence="INTERNAL_SECRET_QUOTE from LBL memo.",
                    document_id=internal_memo.id,
                    chunk_id=c_internal.id,
                ),
            ]
        )

        return {
            "ext_open_id": ext_open.id,
            "ext_restricted_id": ext_restricted.id,
            "internal_id": internal_memo.id,
        }


def _make_scoped_app(service):  # type: ignore[no-untyped-def]
    keys = {
        "internal-key": {
            "scopes": ["retrieval:query", "retrieval:answer", "corpus:read"],
            "allowed_visibilities": None,
            "allowed_license_classes": None,
        },
        "external-key": {
            "scopes": ["retrieval:query", "retrieval:answer", "corpus:read"],
            "allowed_visibilities": ["external"],
            "allowed_license_classes": ["public", "open_commercial", "open_noncommercial"],
        },
        "readonly-query-key": {
            "scopes": ["retrieval:query"],
            "allowed_visibilities": ["external"],
            "allowed_license_classes": ["public"],
        },
    }
    return create_app(settings=Settings(api_keys=json.dumps(keys)), service=service)


async def test_rest_ceiling_enforcement_and_internal_existence_hiding(service, local_embedder):  # type: ignore[no-untyped-def]
    ids = await _seed_tiered_corpus(local_embedder)
    app = _make_scoped_app(service)
    transport = httpx.ASGITransport(app=app)
    ext_headers = {"Authorization": "Bearer external-key"}
    int_headers = {"Authorization": "Bearer internal-key"}

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        # B1: External caller tries to widen access by requesting license_classes=["restricted"].
        q_widen = await c.post(
            "/v1/query",
            headers=ext_headers,
            json={"query": "almond shell gasification", "license_classes": ["restricted"]},
        )
        assert q_widen.status_code == 200
        assert q_widen.json()["items"] == []

        # External caller omitting license_classes gets ONLY public/open external chunks.
        q_default = await c.post(
            "/v1/query",
            headers=ext_headers,
            json={"query": "almond shell gasification", "top_k": 20},
        )
        assert q_default.status_code == 200
        doc_ids = {item["document_id"] for item in q_default.json()["items"]}
        assert ids["ext_restricted_id"] not in doc_ids
        assert ids["internal_id"] not in doc_ids

        # Internal document is existence-hidden (404) on GET /v1/documents/{id}.
        r_internal_404 = await c.get(f"/v1/documents/{ids['internal_id']}", headers=ext_headers)
        assert r_internal_404.status_code == 404

        # Internal caller CAN see the internal document and its chunks.
        r_internal_ok = await c.get(f"/v1/documents/{ids['internal_id']}", headers=int_headers)
        assert r_internal_ok.status_code == 200
        assert len(r_internal_ok.json()["chunks"]) == 1

        # External restricted paper: bibliographic metadata visible, chunks withheld even if
        # caller tries to pass ?license_classes=restricted (B1).
        r_restr = await c.get(
            f"/v1/documents/{ids['ext_restricted_id']}?license_classes=restricted",
            headers=ext_headers,
        )
        assert r_restr.status_code == 200
        body = r_restr.json()
        assert body["title"] == "Paywalled Almond Shell Kinetics Journal Article"
        assert body["previews_restricted"] is True
        assert body["chunks"] == []

        # Catalog listing excludes internal doc for external caller, includes it for internal.
        r_list_ext = await c.get("/v1/documents?page_size=100", headers=ext_headers)
        ext_listed_ids = {d["id"] for d in r_list_ext.json()["documents"]}
        assert ids["ext_open_id"] in ext_listed_ids
        assert ids["ext_restricted_id"] in ext_listed_ids
        assert ids["internal_id"] not in ext_listed_ids

        r_list_int = await c.get("/v1/documents?page_size=100", headers=int_headers)
        int_listed_ids = {d["id"] for d in r_list_int.json()["documents"]}
        assert ids["internal_id"] in int_listed_ids

        # B3: Every sub-dict key in /v1/status and unauthenticated /v1/corpus-manifest
        # must exclude internal documents.
        r_status_ext = await c.get("/v1/status", headers=ext_headers)
        assert r_status_ext.status_code == 200
        status_ext = r_status_ext.json()
        assert "internal_memos" not in status_ext["sources"]
        assert "internal-v1" not in status_ext["embedding_versions"]
        assert status_ext["communities"] == 0

        r_status_int = await c.get("/v1/status", headers=int_headers)
        status_int = r_status_int.json()
        assert status_int["sources"].get("internal_memos") == 1
        assert status_int["documents"] == status_ext["documents"] + 1

        r_manifest = await c.get("/v1/corpus-manifest")
        assert r_manifest.status_code == 200
        assert r_manifest.json()["stats"]["documents"] == status_ext["documents"]


async def test_mcp_entity_description_redaction_and_scope_enforcement(service, local_embedder):  # type: ignore[no-untyped-def]
    ids = await _seed_tiered_corpus(local_embedder)
    mcp, _tools = build_mcp_server(service)

    ext_ctx = AuthContext(
        key_id="ext-user",
        scopes=("retrieval:query", "retrieval:answer", "corpus:read"),
        allowed_visibilities=("external",),
        allowed_license_classes=("public", "open_commercial", "open_noncommercial"),
    )
    int_ctx = AuthContext(
        key_id="int-user",
        scopes=("retrieval:query", "retrieval:answer", "corpus:read"),
        allowed_visibilities=None,
        allowed_license_classes=None,
    )

    # --- External caller ---
    tok = current_auth_context.set(ext_ctx)
    try:
        # B2: Mixed-tier entity appears with external-only count AND description redacted (None).
        res_mixed = _mcp_payload(
            await mcp.call_tool("search_entities", {"name_contains": "almond"})
        )
        assert len(res_mixed["entities"]) == 1
        ent = res_mixed["entities"][0]
        assert ent["name"] == "almond shell"
        assert ent["description"] is None
        assert ent["evidence_chunk_count"] == 1

        # Pure external-open entity retains its description.
        res_open = _mcp_payload(
            await mcp.call_tool("search_entities", {"name_contains": "cold gas"})
        )
        assert len(res_open["entities"]) == 1
        assert res_open["entities"][0]["description"] == "Public thermodynamic efficiency metric"

        # Pure internal entity is completely hidden.
        res_int_only = _mcp_payload(
            await mcp.call_tool("search_entities", {"name_contains": "secret pilot"})
        )
        assert res_int_only["entities"] == []

        # Relationships: only public external edge returned; restricted & internal quotes absent.
        rels = _mcp_payload(
            await mcp.call_tool("get_entity_relationships", {"entity_name": "almond shell"})
        )
        assert rels["found"] is True
        assert len(rels["relationships"]) == 1
        assert "Public almond shell" in rels["relationships"][0]["evidence"]

        # Internal-only entity lookup returns found=False.
        rels_hidden = _mcp_payload(
            await mcp.call_tool("get_entity_relationships", {"entity_name": "secret pilot reactor"})
        )
        assert rels_hidden["found"] is False

        # Citations on ext_open must completely omit internal_memo (no resolved=False,
        # doi=None existence oracle) while preserving genuinely unresolved references.
        cites = _mcp_payload(
            await mcp.call_tool("get_citations", {"document_id": ids["ext_open_id"]})
        )
        assert cites["cited_by"] == []
        assert len(cites["references"]) == 1
        assert cites["references"][0]["resolved"] is False
        assert cites["references"][0]["document_id"] is None
        assert cites["references"][0]["title"] is None
        assert cites["references"][0]["doi"] == "10.1000/external-unresolved"

        # B1-2: Internal-only alias on mixed-tier entity must NOT be discoverable externally.
        res_alias = _mcp_payload(
            await mcp.call_tool("search_entities", {"name_contains": "PHOENIX"})
        )
        assert res_alias["entities"] == []
        rels_alias = _mcp_payload(
            await mcp.call_tool(
                "get_entity_relationships", {"entity_name": "PROJECT_PHOENIX_CODENAME"}
            )
        )
        assert rels_alias["found"] is False

        # B1-3: Wildcard "%" in search_entities is escaped and does not dump the whole graph.
        res_wildcard = _mcp_payload(await mcp.call_tool("search_entities", {"name_contains": "%"}))
        assert res_wildcard["entities"] == []

        # B3: list_sources and corpus_stats hide internal source.
        sources = _mcp_payload(await mcp.call_tool("list_sources", {}))
        assert "internal_memos" not in sources["sources"]
    finally:
        current_auth_context.reset(tok)

    # --- Internal caller sees full description, aliases, and all edges ---
    tok_int = current_auth_context.set(int_ctx)
    try:
        res_mixed_int = _mcp_payload(
            await mcp.call_tool("search_entities", {"name_contains": "PHOENIX"})
        )
        assert res_mixed_int["entities"][0]["name"] == "almond shell"
        assert res_mixed_int["entities"][0]["description"].startswith("INTERNAL_MEMO_LEAK")
        rels_int = _mcp_payload(
            await mcp.call_tool("get_entity_relationships", {"entity_name": "almond shell"})
        )
        assert len(rels_int["relationships"]) == 3
        cites_int = _mcp_payload(
            await mcp.call_tool("get_citations", {"document_id": ids["ext_open_id"]})
        )
        assert len(cites_int["references"]) == 2
        assert any(
            r["document_id"] == ids["internal_id"] and r["resolved"]
            for r in cites_int["references"]
        )
    finally:
        current_auth_context.reset(tok_int)

    # --- Fail-closed when require_auth_context=True and no AuthContext is set ---
    strict_mcp, _strict_tools = build_mcp_server(service, require_auth_context=True)
    with pytest.raises(ToolError, match="Authentication required"):
        await strict_mcp.call_tool("search_corpus", {"query": "almond shell"})

    # --- Empty ceilings ([]) fail closed ---
    empty_ctx = AuthContext(
        key_id="empty-ceiling",
        scopes=("retrieval:query", "corpus:read"),
        allowed_visibilities=(),
        allowed_license_classes=(),
    )
    tok_empty = current_auth_context.set(empty_ctx)
    try:
        res_empty = _mcp_payload(
            await strict_mcp.call_tool("search_corpus", {"query": "almond shell"})
        )
        assert res_empty["results"] == []
        stats_empty = _mcp_payload(await strict_mcp.call_tool("corpus_stats", {}))
        assert stats_empty["documents"] == 0
    finally:
        current_auth_context.reset(tok_empty)

    # --- Per-tool scope enforcement: query-only caller cannot call answer_question or corpus_stats ---
    query_only_ctx = AuthContext(
        key_id="query-only",
        scopes=("retrieval:query",),
        allowed_visibilities=("external",),
        allowed_license_classes=("public",),
    )
    tok_q = current_auth_context.set(query_only_ctx)
    try:
        with pytest.raises(ToolError, match="Insufficient scope"):
            await mcp.call_tool("answer_question", {"query": "almond shell"})
        with pytest.raises(ToolError, match="Insufficient scope"):
            await mcp.call_tool("corpus_stats", {})
    finally:
        current_auth_context.reset(tok_q)


async def test_reingest_restricts_visibility_but_never_widens(
    database, clean_tables, local_embedder, tmp_path
) -> None:  # type: ignore[no-untyped-def]
    """B1-1: Re-ingesting a duplicate with visibility='internal' restricts it; widening is refused."""
    from sci_rag.ingest import CorpusEntry, ingest_entries

    doc_path = tmp_path / "draft_memo.md"
    doc_path.write_text(
        "# Pilot Memo\n\nConfidential reactor yield measurements.\n", encoding="utf-8"
    )

    # 1. Initial ingest as external.
    r1 = await ingest_entries(
        [
            CorpusEntry(
                path=doc_path, title="Pilot Memo", license_class="restricted", visibility="external"
            )
        ],
        embedder=local_embedder,
    )
    assert r1.ingested == 1
    doc_id = r1.outcomes[0].document_id
    assert doc_id is not None

    # 2. Re-ingest same file marked internal -> visibility MUST tighten to 'internal'.
    r2 = await ingest_entries(
        [
            CorpusEntry(
                path=doc_path, title="Pilot Memo", license_class="restricted", visibility="internal"
            )
        ],
        embedder=local_embedder,
    )
    assert r2.skipped == 1
    async with session_scope() as db:
        doc = await db.get(Document, doc_id)
        assert doc is not None and doc.visibility == "internal"

    # 3. Re-ingest same file marked external -> fail closed, MUST remain 'internal'.
    r3 = await ingest_entries(
        [
            CorpusEntry(
                path=doc_path, title="Pilot Memo", license_class="restricted", visibility="external"
            )
        ],
        embedder=local_embedder,
    )
    assert r3.skipped == 1
    async with session_scope() as db:
        doc = await db.get(Document, doc_id)
        assert doc is not None and doc.visibility == "internal"


def _parse_mcp_http_json(resp: httpx.Response) -> dict:  # type: ignore[type-arg]
    """Extract the JSON-RPC payload from either JSON or SSE streamable HTTP responses."""
    ctype = resp.headers.get("content-type", "")
    if "text/event-stream" in ctype:
        for line in resp.text.splitlines():
            if line.startswith("data: "):
                return json.loads(line[len("data: ") :])
        raise AssertionError(f"No SSE data line in response: {resp.text!r}")
    return resp.json()


async def test_mcp_http_isolates_auth_context_across_callers(
    database, clean_tables, local_embedder
) -> None:  # type: ignore[no-untyped-def]
    """Each /mcp/ HTTP request runs under its own AuthContext (no cross-caller session bleed)."""
    await _seed_tiered_corpus(local_embedder)
    settings = Settings(
        api_keys=json.dumps(
            {
                "internal-key": {
                    "scopes": ["retrieval:query", "retrieval:answer", "corpus:read"],
                    "allowed_visibilities": ["external", "internal"],
                    "allowed_license_classes": ["public", "open_oa", "restricted", "unknown"],
                },
                "external-key": {
                    "scopes": ["retrieval:query", "retrieval:answer", "corpus:read"],
                    "allowed_visibilities": ["external"],
                    "allowed_license_classes": ["public", "open_oa"],
                },
            }
        )
    )
    app = create_app(settings=settings)
    mcp_headers = {"Accept": "application/json, text/event-stream"}
    call_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "list_sources", "arguments": {}},
    }

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Internal caller invokes list_sources over real /mcp/ HTTP and sees internal_memos.
            r_int = await client.post(
                "/mcp/",
                headers={**mcp_headers, "X-API-Key": "internal-key"},
                json=call_payload,
            )
            assert r_int.status_code == 200, r_int.text
            int_rpc = _parse_mcp_http_json(r_int)
            int_data = json.loads(int_rpc["result"]["content"][0]["text"])
            assert "internal_memos" in int_data["sources"]

            # 2. External caller invokes list_sources (even replaying any session header)
            #    and MUST NOT inherit the internal caller's AuthContext.
            ext_headers = {**mcp_headers, "X-API-Key": "external-key"}
            if "mcp-session-id" in r_int.headers:
                ext_headers["mcp-session-id"] = r_int.headers["mcp-session-id"]
            r_ext = await client.post("/mcp/", headers=ext_headers, json=call_payload)
            assert r_ext.status_code == 200, r_ext.text
            ext_rpc = _parse_mcp_http_json(r_ext)
            ext_data = json.loads(ext_rpc["result"]["content"][0]["text"])
            assert "internal_memos" not in ext_data["sources"]
