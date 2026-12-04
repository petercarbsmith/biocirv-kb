from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sci_rag.server.app import create_app
from sci_rag.server.mcp_server import build_mcp_server
from sci_rag.server.service import RagService


class _FakeResult:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def scalars(self) -> _FakeResult:
        return self

    def all(self) -> list[Any]:
        return self._rows


class _FakeSession:
    def __init__(self, docs: dict[str, Any], chunks: dict[str, list[Any]]) -> None:
        self._docs = docs
        self._chunks = chunks
        self._last_doc_id: str | None = None
        self.chunk_queries = 0

    async def get(self, _model: Any, doc_id: str) -> Any:
        self._last_doc_id = doc_id
        return self._docs.get(doc_id)

    async def execute(self, _stmt: Any) -> _FakeResult:
        self.chunk_queries += 1
        return _FakeResult(self._chunks.get(self._last_doc_id or "", []))


def _make_doc(doc_id: str, license_class: str) -> Any:
    return SimpleNamespace(
        id=doc_id,
        title=f"Doc {doc_id}",
        source="campaign:test",
        theme=None,
        source_ref=f"https://doi.org/10.1000/{doc_id}",
        license_class=license_class,
        authors=["Author A"],
        publication_year=2025,
        doi=f"10.1000/{doc_id}",
        formatted_citation=f"Author A (2025). Doc {doc_id}.",
        page_count=10,
        chunk_count=1,
        ingested_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _make_chunk(doc_id: str) -> Any:
    return SimpleNamespace(
        id=f"c-{doc_id}-0",
        document_id=doc_id,
        chunk_index=0,
        section_path="1. Introduction",
        is_table=False,
        content="Confidential or public excerpt text from the document body.",
    )


def _build_service() -> tuple[RagService, _FakeSession]:
    docs = {
        "pub-1": _make_doc("pub-1", "public"),
        "res-1": _make_doc("res-1", "restricted"),
        "unk-1": _make_doc("unk-1", "unknown"),
    }
    chunks = {k: [_make_chunk(k)] for k in docs}
    fake_session = _FakeSession(docs, chunks)

    @asynccontextmanager
    async def session_factory() -> Any:
        yield fake_session

    fake_retriever = SimpleNamespace(
        session_factory=session_factory,
        domain=SimpleNamespace(name="test", description="test"),
    )
    service = RagService(
        settings=SimpleNamespace(api_keys=None, cors_origins="*"),  # type: ignore[arg-type]
        retriever=fake_retriever,  # type: ignore[arg-type]
        answer_engine=SimpleNamespace(),  # type: ignore[arg-type]
    )
    return service, fake_session


@pytest.mark.asyncio
async def test_service_get_document_gates_previews_by_license_class() -> None:
    service, fake_session = _build_service()

    doc, chunks = await service.get_document("res-1", license_classes=["public", "open_commercial"])
    assert doc.id == "res-1"
    assert chunks == []
    assert fake_session.chunk_queries == 0

    doc_pub, chunks_pub = await service.get_document(
        "pub-1", license_classes=["public", "open_commercial"]
    )
    assert doc_pub.id == "pub-1"
    assert len(chunks_pub) == 1
    assert fake_session.chunk_queries == 1

    # Explicitly empty allowlist fails closed.
    _, chunks_empty = await service.get_document("pub-1", license_classes=[])
    assert chunks_empty == []


@pytest.mark.asyncio
async def test_rest_and_mcp_get_document_enforce_preview_gating_parity() -> None:
    service, _ = _build_service()
    app = create_app(service=service)
    client = TestClient(app)

    # REST: comma-separated allowlist withholds restricted preview and flags previews_restricted
    r_res = client.get("/v1/documents/res-1?license_classes=public,open_commercial")
    assert r_res.status_code == 200
    body_res = r_res.json()
    assert body_res["chunks"] == []
    assert body_res["previews_restricted"] is True

    # REST: public document within allowlist returns preview (case-insensitive)
    r_pub = client.get("/v1/documents/pub-1?license_classes=Public,open_commercial")
    assert r_pub.status_code == 200
    body_pub = r_pub.json()
    assert len(body_pub["chunks"]) == 1
    assert body_pub["previews_restricted"] is False

    # REST: empty license_classes fails closed (withholds even public previews)
    r_empty = client.get("/v1/documents/pub-1?license_classes=")
    assert r_empty.status_code == 200
    assert r_empty.json()["chunks"] == []
    assert r_empty.json()["previews_restricted"] is True

    # REST: omitted license_classes preserves backward-compatible open default
    r_open = client.get("/v1/documents/res-1")
    assert r_open.status_code == 200
    assert len(r_open.json()["chunks"]) == 1
    assert r_open.json()["previews_restricted"] is False

    # MCP parity
    _mcp, tools = build_mcp_server(service)
    mcp_res = await tools["get_document"]("res-1", license_classes=["public", "open_commercial"])
    assert mcp_res["chunks"] == []
    assert mcp_res["previews_restricted"] is True

    mcp_pub = await tools["get_document"]("pub-1", license_classes=["Public", "open_commercial"])
    assert len(mcp_pub["chunks"]) == 1
    assert mcp_pub["previews_restricted"] is False
