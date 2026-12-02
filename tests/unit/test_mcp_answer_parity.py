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
