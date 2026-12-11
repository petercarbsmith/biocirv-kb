"""Offline contract tests for MCP answer_question parity with REST /v1/answer."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace

from sci_rag.answer import AnswerEvent
from sci_rag.server.mcp_server import build_mcp_server


class _StubService:
    def __init__(self, events: list[AnswerEvent]) -> None:
        self._events = events
        self.domain = SimpleNamespace(name="test-domain")

    async def answer_stream(self, query: str, **kwargs) -> AsyncIterator[AnswerEvent]:  # type: ignore[no-untyped-def]
        for event in self._events:
            yield event


async def test_mcp_answer_question_reports_degraded_stages() -> None:
    events = [
        AnswerEvent(
            type="retrieval_done",
            data={
                "item_count": 0,
                "degraded_stages": ["vector", "community", "hyde"],
                "traces": [],
            },
        ),
        AnswerEvent(type="delta", data={"text": "Not found in the corpus."}),
        AnswerEvent(type="citations", data={"citations": []}),
        AnswerEvent(type="done", data={"finish_reason": "no_sources"}),
    ]
    mcp, _tools = build_mcp_server(_StubService(events))  # type: ignore[arg-type]

    result = await mcp.call_tool("answer_question", {"query": "test semantic query"})
    assert not result.is_error, result.content
    payload = json.loads(result.content[0].text)

    assert payload["answer"] == "Not found in the corpus."
    assert payload["degraded_stages"] == ["vector", "community", "hyde"]


async def test_mcp_answer_question_forwards_mode_and_reports_resolved_mode() -> None:
    captured: dict[str, object] = {}

    class _CapturingService:
        domain = SimpleNamespace(name="test-domain")

        async def answer_stream(self, query: str, **kwargs: object) -> AsyncIterator[AnswerEvent]:
            captured["query"] = query
            captured.update(kwargs)
            yield AnswerEvent(
                type="retrieval_started",
                data={"profile": "deep", "mode": kwargs.get("mode") or "synthesis"},
            )
            yield AnswerEvent(
                type="retrieval_done",
                data={"item_count": 1, "degraded_stages": [], "traces": []},
            )
            yield AnswerEvent(
                type="generation_started",
                data={"model": "mock", "mode": kwargs.get("mode") or "synthesis"},
            )
            yield AnswerEvent(type="delta", data={"text": "Synthesized claim [1]."})
            yield AnswerEvent(
                type="citations",
                data={
                    "citations": [
                        {
                            "index": 1,
                            "kind": "chunk",
                            "title": "Doc A",
                            "citation": "Author (2024)",
                            "license_class": "public",
                            "document_id": "d1",
                            "chunk_id": "c1",
                            "section_path": "Results",
                            "cited": True,
                        }
                    ]
                },
            )
            yield AnswerEvent(type="done", data={"finish_reason": "stop"})

    mcp, _tools = build_mcp_server(_CapturingService())  # type: ignore[arg-type]
    result = await mcp.call_tool(
        "answer_question",
        {
            "query": "compare pathways",
            "mode": "synthesis",
            "audience": "plain",
            "top_k": 12,
        },
    )
    assert not result.is_error, result.content
    payload = json.loads(result.content[0].text)
    assert payload["mode"] == "synthesis"
    assert payload["audience"] == "plain"
    assert captured["mode"] == "synthesis"
    assert captured["audience"] == "plain"
    assert captured["top_k"] == 12


async def test_mcp_answer_question_preserves_degraded_stages_on_error() -> None:
    events = [
        AnswerEvent(
            type="retrieval_done",
            data={"item_count": 1, "degraded_stages": ["vector"], "traces": []},
        ),
        AnswerEvent(
            type="error",
            data={"code": "generation_failed", "message": "upstream failure"},
        ),
    ]
    mcp, _tools = build_mcp_server(_StubService(events))  # type: ignore[arg-type]

    result = await mcp.call_tool("answer_question", {"query": "test semantic query"})
    assert not result.is_error, result.content
    payload = json.loads(result.content[0].text)

    assert payload["error"] == {"code": "generation_failed", "message": "upstream failure"}
    assert payload["degraded_stages"] == ["vector"]
    assert payload["mode"] == "strict"


async def test_citation_excerpt_and_metadata_survive_rest_and_mcp_serialization() -> None:
    """REST CitationModel and MCP answer_question preserve excerpt/doi/source_ref parity."""
    from sci_rag.server.routers.answer import _collect

    citations_payload = [
        {
            "index": 1,
            "kind": "chunk",
            "title": "Open Biomass Study",
            "citation": "Smith (2024). Open Biomass Study.",
            "license_class": "public",
            "document_id": "doc-open",
            "chunk_id": "c1",
            "section_path": "Results",
            "cited": True,
            "excerpt": "Almond shells contain 28% lignin.",
            "doi": "10.1000/open.1",
            "source_ref": "https://example.org/open",
        },
        {
            "index": 2,
            "kind": "chunk",
            "title": "Restricted Study",
            "citation": "Doe (2025). Restricted Study.",
            "license_class": "restricted",
            "document_id": "doc-rest",
            "chunk_id": "c2",
            "section_path": "Table 1",
            "cited": True,
            "excerpt": None,
            "doi": "10.1000/rest.2",
            "source_ref": "https://publisher.example/rest",
        },
    ]
    events = [
        AnswerEvent(
            type="retrieval_started",
            data={"profile": "deep", "mode": "synthesis", "audience": "practitioner"},
        ),
        AnswerEvent(
            type="generation_started",
            data={"model": "mock", "mode": "synthesis", "audience": "practitioner"},
        ),
        AnswerEvent(type="delta", data={"text": "Fact A [1] and Fact B [2]."}),
        AnswerEvent(type="citations", data={"citations": citations_payload}),
        AnswerEvent(type="done", data={"finish_reason": "stop"}),
    ]

    # MCP surface
    mcp, _tools = build_mcp_server(_StubService(events))  # type: ignore[arg-type]
    mcp_res = await mcp.call_tool("answer_question", {"query": "lignin"})
    assert not mcp_res.is_error, mcp_res.content
    mcp_payload = json.loads(mcp_res.content[0].text)
    assert mcp_payload["audience"] == "practitioner"
    assert mcp_payload["citations"][0]["excerpt"] == "Almond shells contain 28% lignin."
    assert mcp_payload["citations"][0]["doi"] == "10.1000/open.1"
    assert mcp_payload["citations"][0]["source_ref"] == "https://example.org/open"
    assert mcp_payload["citations"][1]["excerpt"] is None
    assert mcp_payload["citations"][1]["doi"] == "10.1000/rest.2"

    # REST non-streaming surface (_collect -> AnswerResponse -> CitationModel)
    async def _aiter() -> AsyncIterator[AnswerEvent]:
        for ev in events:
            yield ev

    rest_res = await _collect(_aiter(), request_id="req-1")
    assert rest_res.audience == "practitioner"
    assert len(rest_res.citations) == 2
    assert rest_res.citations[0].excerpt == "Almond shells contain 28% lignin."
    assert rest_res.citations[0].doi == "10.1000/open.1"
    assert rest_res.citations[0].source_ref == "https://example.org/open"
    assert rest_res.citations[1].excerpt is None
    assert rest_res.citations[1].doi == "10.1000/rest.2"
