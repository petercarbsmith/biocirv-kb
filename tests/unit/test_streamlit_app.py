from __future__ import annotations

import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

APP_DIR = Path(__file__).resolve().parents[2] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from api_client import (  # noqa: E402
    ALL_DEMO_LICENSE_CLASSES,
    OPEN_LICENSE_CLASSES,
    StreamResult,
    build_answer_payload,
    build_history_payload,
    citation_url,
    parse_sse_lines,
    render_citation_line,
    stream_answer_deltas,
    trace_hit_count,
)
from explore_state import (  # noqa: E402
    MAX_QUERY_CHARS,
    PRIMARY_VIEW,
    bug_report_url,
    consume_pending_prompt,
    doc_ask_allowed,
    doc_ask_state,
    finalize_assistant_message,
    normalize_prompt,
    on_theme_question,
    queue_ask,
    view_labels,
)
from kg_explorer import load_kg_snapshot, render_kg_explorer_html  # noqa: E402
from landing_content import landing_stats, load_landing_content  # noqa: E402
from styles import about_footer_html, hero_header_html  # noqa: E402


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
        'data: {"profile": "auto", "mode": "synthesis"}',
        "",
        "event: retrieval_done",
        'data: {"item_count": 4, "standalone_query": "almond shell lignin composition", "degraded_stages": [], "traces": [{"stage": "dense", "status": "ok", "candidates": 4, "duration_ms": 120}]}',
        "",
        "event: generation_started",
        'data: {"model": "gemini-3.6-flash", "mode": "synthesis"}',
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
    payload = build_answer_payload(query="test", profile="deep", stream=True)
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
    assert result.mode == "synthesis"
    assert result.standalone_query == "almond shell lignin composition"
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
                payload=build_answer_payload(query="test", profile="deep", stream=True),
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


def test_hero_header_and_about_footer_links_and_portal_disabled() -> None:
    hero = hero_header_html({"documents": 12, "chunks": 340, "entities": 56, "communities": 7})
    hero_hrefs = re.findall(r'href="([^"]+)"', hero)
    assert all(urlparse(h).hostname != "biocirv.beamcircular.org" for h in hero_hrefs)
    assert 'aria-disabled="true"' in hero
    assert "Coming soon" in hero
    assert any(urlparse(h).hostname == "calbioscape.org" for h in hero_hrefs)
    assert any(
        urlparse(h).netloc == "github.com"
        and urlparse(h).path == "/petercarbsmith/biocirv-kb/issues/new"
        for h in hero_hrefs
    )
    assert 'rel="noopener noreferrer"' in hero

    assert "kpi-chip" not in hero_header_html(None)
    assert "kpi-chip" not in hero_header_html({"documents": 0, "chunks": 0})
    escaped_hero = hero_header_html(None, bug_url='x" onmouseover="y')
    assert "&quot; onmouseover=&quot;" in escaped_hero

    footer = about_footer_html()
    footer_hrefs = set(re.findall(r'href="([^"]+)"', footer))
    assert footer_hrefs == {
        "https://biocirv.org",
        "https://www.youtube.com/watch?v=Da__T61Y8lU",
        "https://www.schmidtsciences.org/viff/",
        "https://www.schmidtsciences.org",
    }
    assert footer.count('rel="noopener noreferrer"') >= 4


class _TabLockedDict(dict[str, Any]):
    def __setitem__(self, key: str, value: Any) -> None:
        if key == "active_tab":
            raise RuntimeError("StreamlitWidgetAlreadyInstantiatedError")
        super().__setitem__(key, value)


def test_explore_state_queue_tab_safety_and_prompt_edges() -> None:
    state: dict[str, Any] = {}
    assert normalize_prompt("   ") is None
    assert queue_ask(state, "") is None
    assert state == {}

    queued = queue_ask(state, "  What is almond shell lignin?  ")
    assert queued == "What is almond shell lignin?"
    assert state["pending_prompt"] == "What is almond shell lignin?"
    assert state["active_tab"] == PRIMARY_VIEW
    assert PRIMARY_VIEW in view_labels(demo_safe=True)
    assert PRIMARY_VIEW in view_labels(demo_safe=False)
    assert consume_pending_prompt(state) == "What is almond shell lignin?"
    assert consume_pending_prompt(state) is None

    # P0: writing active_tab inside queue_ask must fail before queuing pending_prompt
    locked = _TabLockedDict()
    with pytest.raises(RuntimeError, match="StreamlitWidgetAlreadyInstantiatedError"):
        queue_ask(locked, "Will fail", tab=PRIMARY_VIEW)
    assert "pending_prompt" not in locked

    # on_theme_question never writes active_tab
    assert on_theme_question(locked, "Theme question") == "Theme question"
    assert locked["pending_prompt"] == "Theme question"
    assert "active_tab" not in locked

    padded = ("a" * 1995) + "     extra"
    trimmed = normalize_prompt(padded)
    assert trimmed is not None
    assert len(trimmed) <= MAX_QUERY_CHARS
    assert not trimmed.endswith(" ")


def test_doc_ask_state_and_bug_url_privacy() -> None:
    assert doc_ask_allowed({"license_class": "public"}, OPEN_LICENSE_CLASSES) is True
    assert doc_ask_allowed({"license_class": "restricted"}, OPEN_LICENSE_CLASSES) is False
    assert doc_ask_allowed({"license_class": "unknown"}, OPEN_LICENSE_CLASSES) is False

    ok_pub, _ = doc_ask_state({"license_class": "public"}, OPEN_LICENSE_CLASSES)
    assert ok_pub is True

    ok_rest, msg_rest = doc_ask_state({"license_class": "restricted"}, OPEN_LICENSE_CLASSES)
    assert ok_rest is False
    assert "Institutional Scope" in msg_rest

    ok_unk, msg_unk = doc_ask_state({"license_class": "unknown"}, ALL_DEMO_LICENSE_CLASSES)
    assert ok_unk is False
    assert "Institutional Scope" not in msg_unk

    for empty_doc in [{}, {"license_class": None}]:
        ok_e, msg_e = doc_ask_state(empty_doc, ALL_DEMO_LICENSE_CLASSES)
        assert ok_e is False
        assert "Institutional Scope" not in msg_e

    ok_ws, _ = doc_ask_state({"license_class": " Restricted "}, OPEN_LICENSE_CLASSES)
    assert ok_ws is False

    url = bug_report_url(mode="standard")
    assert url.startswith("https://github.com/petercarbsmith/biocirv-kb/issues/new?")
    parsed = parse_qs(urlparse(url).query)
    assert parsed["labels"] == ["bug"]
    body = parsed["body"][0]
    for forbidden in ["query", "api_key", "Bearer", "almond shell"]:
        assert forbidden not in body


def test_finalize_assistant_message_states() -> None:
    empty_int = finalize_assistant_message(full_text="", profile="deep", interrupted=True)
    assert empty_int["interrupted"] is True
    assert empty_int["content"] != ""

    err_int = finalize_assistant_message(
        full_text="Partial",
        profile="deep",
        interrupted=True,
        error_message="upstream timeout",
    )
    assert err_int["content"] == "Partial"
    assert err_int["error_message"] == "upstream timeout"
    assert err_int["profile"] == "deep"


def test_landing_content_yaml_and_live_stats() -> None:
    content = load_landing_content()
    themes = content["themes"]
    assert len(themes) == 7
    theme_ids = {t["id"] for t in themes}
    all_questions: list[str] = []
    for theme in themes:
        questions = theme["questions"]
        assert len(questions) == 2
        all_questions.extend(questions)

    snap = load_kg_snapshot()
    node_labels = {n[0] for n in snap["nodes"]}
    tour = content["tour"]
    assert len(tour) == 5
    for step in tour:
        assert step["target_entity"] in node_labels
        assert step["theme_id"] in theme_ids
        all_questions.append(step["question"])

    for sq in content["starter_questions"]:
        all_questions.append(sq["question"])

    assert len(all_questions) == 23
    assert all(0 < len(q) <= MAX_QUERY_CHARS for q in all_questions)
    assert "\N{EM DASH}" not in (APP_DIR / "landing_content.yaml").read_text(encoding="utf-8")

    assert landing_stats(None, None) == []
    assert landing_stats(None, snap) == [
        ("Knowledge Graph Entities", 3774),
        ("Graph Relationships", 4110),
        ("Thematic Communities", 133),
    ]
    live = landing_stats(
        {"documents": 120, "chunks": 4500, "entities": 3800, "communities": 133}, snap
    )
    assert ("Documents", 120) in live
    assert ("Thematic Communities", 133) in live


def test_kg_explorer_open_scope_suppression_tour_and_xss_safety() -> None:
    snap = load_kg_snapshot()
    tour = load_landing_content()["tour"]
    first_desc = snap["nodes"][0][5]
    first_comm_desc = snap["comms"][0][2]
    assert first_desc and first_comm_desc

    suppressed_html = render_kg_explorer_html(snap, suppress_descriptions=True, tour_steps=tour)
    assert first_desc not in suppressed_html
    assert first_comm_desc not in suppressed_html
    assert "public scope" in suppressed_html
    assert "Theme (by entity type, approx.)" in suppressed_html
    assert "Bridges (by entity type)" in suppressed_html
    assert "Select all" in suppressed_html
    assert "Deselect all" in suppressed_html
    assert "Invert" in suppressed_html
    assert "Almond feedstock composition" in suppressed_html

    evil_snap = {
        "stats": [1, 0, 1],
        "comms": [["evil", 1, "summary"]],
        "nodes": [["</script><img onerror=x>", "Feedstock", 10, 1, 0, "desc"]],
        "edges": [],
    }
    evil_html = render_kg_explorer_html(evil_snap)
    assert "</script><img" not in evil_html
    assert "\\u003c/script>" in evil_html


def test_stream_answer_deltas_eof_without_done_marks_interrupted(monkeypatch: Any) -> None:
    sse_lines = [
        "event: delta",
        'data: {"text": "Partial text"}',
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
    assert "".join(chunks) == "Partial text"
    assert result.full_text == "Partial text"
    assert result.interrupted is True
    assert result.completed is False


def test_no_hardcoded_mockup_placeholders_in_app_python() -> None:
    for py_file in APP_DIR.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "DOC_ENTS" not in text, f"Mockup placeholder DOC_ENTS found in {py_file.name}"
        assert "Sample passage" not in text, f"Mockup text found in {py_file.name}"


def test_build_history_payload_filters_interrupted_scope_and_bounds_turns() -> None:
    open_scope = {
        "license_classes": ["open_commercial", "open_noncommercial", "public"],
        "year_min": None,
        "year_max": None,
    }
    restricted_scope = {
        "license_classes": ["open_commercial", "open_noncommercial", "public", "restricted"],
        "year_min": None,
        "year_max": None,
    }
    messages = [
        {"role": "user", "content": f"Question {i}", "scope": open_scope, "interrupted": False}
        if i % 2 == 0
        else {
            "role": "assistant",
            "content": f"Answer {i}",
            "scope": open_scope,
            "interrupted": i == 3,
        }
        for i in range(10)
    ]
    turns = build_history_payload(
        messages,
        max_turns=6,
        current_license_classes=["public", "open_commercial", "open_noncommercial"],
    )
    assert len(turns) == 6
    assert all(t["content"] != "Answer 3" for t in turns)
    assert turns[-1] == {"role": "assistant", "content": "Answer 9"}

    # B1: narrowing from restricted to public/open must exclude restricted-scope turns.
    mixed = [
        {
            "role": "user",
            "content": "Restricted question",
            "scope": restricted_scope,
            "interrupted": False,
        },
        {
            "role": "assistant",
            "content": "Confidential figure 999",
            "scope": restricted_scope,
            "interrupted": False,
        },
        {
            "role": "user",
            "content": "Public question",
            "scope": open_scope,
            "interrupted": False,
        },
    ]
    filtered = build_history_payload(
        mixed,
        current_license_classes=["public", "open_commercial", "open_noncommercial"],
    )
    assert filtered == [{"role": "user", "content": "Public question"}]

    # Narrowing year window must also drop turns answered under an unbounded window.
    year_filtered = build_history_payload(
        mixed,
        current_license_classes=["public", "open_commercial", "open_noncommercial"],
        current_year_min=2023,
    )
    assert year_filtered == []

    payload = build_answer_payload(
        query="Follow-up?",
        profile="deep",
        mode="synthesis",
        history=filtered,
    )
    assert payload["mode"] == "synthesis"
    assert "top_k" not in payload
    assert "max_per_document" not in payload
    assert payload["history"] == filtered

    uncited_line = render_citation_line(
        2, {"title": "Extra Report", "license_class": "public", "cited": False}
    )
    assert "Retrieved context" in uncited_line

    finalized = finalize_assistant_message(
        full_text="Synthesized answer [1].",
        profile="deep",
        mode="synthesis",
        standalone_query="almond shell lignin",
        scope=open_scope,
    )
    assert finalized["mode"] == "synthesis"
    assert finalized["standalone_query"] == "almond shell lignin"
    assert finalized["scope"] == open_scope
