from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

APP_DIR = Path(__file__).resolve().parents[2] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from api_client import (  # noqa: E402
    StreamResult,
    build_answer_payload,
    citation_url,
    parse_sse_lines,
    render_citation_line,
    stream_answer_deltas,
    trace_hit_count,
)
from kg_explorer import load_kg_snapshot, render_kg_explorer_html  # noqa: E402


def test_parse_sse_lines_handles_events_and_comments() -> None:
    lines = [
        ": keepalive",
        "event: retrieval_started",
        'data: {"profile": "deep"}',
        "",
        "event: delta",
        'data: {"text": "Hello "}',
        "",
        "event: done",
        'data: {"finish_reason": "stop"}',
        "",
    ]
    events = list(parse_sse_lines(lines))
    assert events == [
        ("retrieval_started", {"profile": "deep"}),
        ("delta", {"text": "Hello "}),
        ("done", {"finish_reason": "stop"}),
    ]


class _FakeStreamResponse:
    def __init__(self, lines: list[str], status_code: int = 200) -> None:
        self._lines = lines
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            req = httpx.Request("POST", "https://example.test/v1/answer")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError("err", request=req, response=resp)

    def iter_lines(self) -> Any:
        yield from self._lines


def test_stream_answer_deltas_happy_path(monkeypatch: Any) -> None:
    sse_lines = [
        "event: retrieval_started",
        'data: {"profile": "auto"}',
        "",
        "event: retrieval_done",
        'data: {"item_count": 4, "degraded_stages": [], "traces": [{"stage": "dense", "status": "ok", "candidates": 4, "duration_ms": 120}]}',
        "",
        "event: generation_started",
        'data: {"model": "gemini-3.6-flash"}',
        "",
        "event: delta",
        'data: {"text": "Almond shells "}',
        "",
        "event: delta",
        'data: {"text": "contain lignin [1]."}',
        "",
        "event: citations",
        'data: {"citations": [{"title": "Almond Study", "doi": "10.1000/abc", "license_class": "public"}]}',
        "",
        "event: done",
        'data: {"finish_reason": "stop"}',
        "",
    ]

    @contextmanager
    def _fake_stream(*_args: Any, **_kwargs: Any) -> Any:
        yield _FakeStreamResponse(sse_lines)

    monkeypatch.setattr(httpx, "stream", _fake_stream)

    result = StreamResult()
    statuses: list[str] = []
    payload = build_answer_payload(query="test", profile="auto", stream=True)
    chunks = list(
        stream_answer_deltas(
            api_url="https://example.test",
            api_key="k",
            payload=payload,
            result=result,
            on_status=statuses.append,
        )
    )

    assert "".join(chunks) == "Almond shells contain lignin [1]."
    assert result.full_text == "Almond shells contain lignin [1]."
    assert result.completed is True
    assert result.interrupted is False
    assert len(result.citations) == 1
    assert len(result.traces) == 1
    assert trace_hit_count(result.traces[0]) == 4
    assert trace_hit_count({"stage": "bm25", "candidate_count": 7}) == 7
    assert result.model == "gemini-3.6-flash"
    assert len(statuses) == 3


def test_stream_answer_deltas_prestream_http_retryability(monkeypatch: Any) -> None:
    for status_code, expected_retryable in [(401, False), (429, False), (500, True)]:

        @contextmanager
        def _fake_stream(*_args: Any, code: int = status_code, **_kwargs: Any) -> Any:
            yield _FakeStreamResponse([], status_code=code)

        monkeypatch.setattr(httpx, "stream", _fake_stream)
        result = StreamResult()
        chunks = list(
            stream_answer_deltas(
                api_url="https://example.test",
                api_key="k",
                payload=build_answer_payload(query="test", profile="auto", stream=True),
                result=result,
            )
        )
        assert chunks == []
        assert result.interrupted is True
        assert result.retryable is expected_retryable
        assert result.error_message


def test_stream_answer_deltas_handles_midstream_error_without_done_or_citations(
    monkeypatch: Any,
) -> None:
    sse_lines = [
        "event: delta",
        'data: {"text": "Partial answer before failure"}',
        "",
        "event: error",
        'data: {"code": "generation_failed", "message": "upstream timeout"}',
        "",
    ]

    @contextmanager
    def _fake_stream(*_args: Any, **_kwargs: Any) -> Any:
        yield _FakeStreamResponse(sse_lines)

    monkeypatch.setattr(httpx, "stream", _fake_stream)

    result = StreamResult()
    chunks = list(
        stream_answer_deltas(
            api_url="https://example.test",
            api_key="k",
            payload=build_answer_payload(query="test", profile="deep", stream=True),
            result=result,
        )
    )

    assert "".join(chunks) == "Partial answer before failure"
    assert result.full_text == "Partial answer before failure"
    assert result.interrupted is True
    assert result.completed is False
    assert result.citations == []
    assert result.error_message == "upstream timeout"


def test_citation_formatting_and_url_resolution() -> None:
    cit = {
        "title": "Whole Orchard Recycling",
        "authors": ["Culumber, M.", "Holtz, B."],
        "publication_year": 2026,
        "doi": "10.1002/jeq2.70221",
        "license_class": "restricted",
    }
    assert citation_url(cit) == "https://doi.org/10.1002/jeq2.70221"
    line = render_citation_line(1, cit)
    assert "**[1]**" in line
    assert "Institutional / Restricted" in line
    assert "https://doi.org/10.1002/jeq2.70221" in line


def test_kg_snapshot_and_html_have_no_external_cdn_scripts() -> None:
    snap = load_kg_snapshot()
    assert len(snap["nodes"]) > 0
    assert len(snap["edges"]) > 0
    assert len(snap["comms"]) > 0
    html = render_kg_explorer_html(snap)
    assert "<canvas" in html
    assert "tailwindcss" not in html
    assert "<script src=" not in html
    # Embedded JSON must remain valid
    assert json.dumps(snap["stats"], separators=(",", ":")) in html
