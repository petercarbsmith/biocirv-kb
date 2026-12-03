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
        {"query": "compare pathways", "mode": "synthesis", "top_k": 12},
    )
    assert not result.is_error, result.content
    payload = json.loads(result.content[0].text)
    assert payload["mode"] == "synthesis"
    assert captured["mode"] == "synthesis"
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
