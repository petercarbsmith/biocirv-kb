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
    fetch_figure_image,
    parse_sse_lines,
    render_citation_line,
    resolve_figure_image_url,
    stream_answer_deltas,
    trace_hit_count,
)
from citations_ui import (  # noqa: E402
    condense_citations,
    format_answer_with_tooltips,
    plan_inline_figure_blocks,
    render_evidence_rail_html,
)
from explore_state import (  # noqa: E402
    ASK_INPUT_KEY,
    MAX_QUERY_CHARS,
    PRIMARY_VIEW,
    bug_report_url,
    consume_pending_prompt,
    consume_prefill_notice,
    consume_scroll_to_ask,
    doc_ask_allowed,
    doc_ask_state,
    entity_starter_prompt,
    filter_corpus_documents,
    finalize_assistant_message,
    normalize_prompt,
    on_theme_question,
    parse_bool_flag,
    queue_ask,
    queue_prefill,
    resolve_default_include_restricted,
    view_labels,
)
from kg_explorer import load_kg_snapshot, render_kg_explorer_html  # noqa: E402
from landing_content import landing_stats, load_landing_content  # noqa: E402
from styles import APP_CSS, about_footer_html, hero_header_html, theme_pill_html  # noqa: E402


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


def test_corpus_theme_filter_and_theme_pill_html() -> None:
    docs = [
        {
            "id": "1",
            "title": "Almond Supply",
            "license_class": "public",
            "theme": "feedstock_supply",
            "publication_year": 2025,
        },
        {
            "id": "2",
            "title": "Rule 4103",
            "license_class": "public",
            "theme": "policy_markets_infra",
            "publication_year": 2024,
        },
        {
            "id": "3",
            "title": "Untagged Report",
            "license_class": "public",
            "theme": None,
            "publication_year": 2023,
        },
    ]
    labels = {
        "feedstock_supply": "Feedstock supply",
        "policy_markets_infra": "Policy, markets & infrastructure",
    }
    by_theme = filter_corpus_documents(docs, theme_filter="feedstock_supply", theme_labels=labels)
    assert [d["id"] for d in by_theme] == ["1"]

    untagged = filter_corpus_documents(docs, theme_filter="__untagged__", theme_labels=labels)
    assert [d["id"] for d in untagged] == ["3"]

    by_label = filter_corpus_documents(docs, query="infrastructure", theme_labels=labels)
    assert [d["id"] for d in by_label] == ["2"]

    assert theme_pill_html(None) == ""
    pill = theme_pill_html("feedstock_supply", label="Feedstock <supply>", color="#669f2a")
    assert "Feedstock &lt;supply&gt;" in pill
    assert "#669f2a" in pill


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


def test_condense_citations_tooltips_and_evidence_rail() -> None:
    citations = [
        {
            "index": 1,
            "kind": "chunk",
            "title": "California Biomass Atlas",
            "citation": "CEC (2024). California Biomass Atlas.",
            "license_class": "public",
            "document_id": "doc-atlas",
            "chunk_id": "c1",
            "section_path": "Section 2 > Almond Residues",
            "excerpt": "Almond shells yield roughly 0.48 dry tons per acre.",
            "doi": "10.1000/atlas.1",
            "cited": True,
        },
        {
            "index": 2,
            "kind": "chunk",
            "title": "Paywalled Pyrolysis Study",
            "citation": "Doe et al. (2025). Paywalled Pyrolysis Study.",
            "license_class": "restricted",
            "document_id": "doc-pyro",
            "chunk_id": "c2",
            "section_path": "Results > Biochar Yield",
            "excerpt": None,
            "doi": "10.1000/pyro.2",
            "cited": True,
        },
        {
            "index": 3,
            "kind": "chunk",
            "title": "California Biomass Atlas",
            "citation": "CEC (2024). California Biomass Atlas.",
            "license_class": "public",
            "document_id": "doc-atlas",
            "chunk_id": "c3",
            "section_path": "Section 5 > Transport Costs",
            "excerpt": "Hauling distance averages 32 km in the San Joaquin Valley.",
            "doi": "10.1000/atlas.1",
            "cited": True,
        },
        {
            "index": 4,
            "kind": "chunk",
            "title": "Uncited Background Report",
            "license_class": "open_commercial",
            "document_id": "doc-bg",
            "chunk_id": "c4",
            "excerpt": "Not directly cited in the final answer.",
            "cited": False,
        },
    ]
    answer = (
        "Pyrolysis studies report higher char yields [2]. "
        "Almond shells yield 0.48 dry tons/acre [1] and travel 32 km [3], "
        "combining both atlas passages [1][3]. Keep code `[1]` and unknown [99].\n"
        "```\nraw [1] inside code fence\n```"
    )

    condensed = condense_citations(answer, citations)
    # Ordered by first appearance: doc-pyro -> 1, doc-atlas -> 2.
    assert [g.document_id for g in condensed.cited_groups] == ["doc-pyro", "doc-atlas"]
    assert [g.display_index for g in condensed.cited_groups] == [1, 2]
    assert len(condensed.cited_groups[1].cited_passages) == 2
    assert [g.document_id for g in condensed.uncited_groups] == ["doc-bg"]

    rendered = format_answer_with_tooltips(answer, condensed, message_key="m1")
    # [2] -> superscript 1 (restricted notice); [1] and [3] -> superscript 2 with distinct chunk excerpts.
    assert 'href="#src-m1-1"' in rendered
    assert 'href="#src-m1-2"' in rendered
    assert "Almond shells yield roughly 0.48 dry tons per acre." in rendered
    assert "Hauling distance averages 32 km in the San Joaquin Valley." in rendered
    assert "withheld for restricted source" in rendered
    # Adjacent [1][3] from the same doc collapses to a single pill, not two consecutive pills.
    combined_part = rendered.split("combining both atlas passages ")[1].split(". Keep code")[0]
    assert combined_part.count('class="cit-badge"') == 1
    assert "(+1 more passage)" in combined_part
    # Inline code `[1]`, unknown [99], and fenced code block remain untouched.
    assert "Keep code `[1]`" in rendered
    assert "[99]" in rendered
    assert "raw [1] inside code fence" in rendered

    # Evidence rail groups doc-atlas once with both passages and tucks uncited doc away.
    rail = render_evidence_rail_html(condensed, message_key="m1")
    assert 'id="src-m1-1"' in rail
    assert 'id="src-m1-2"' in rail
    assert "2 cited sources" in rail
    assert "3 passages" in rail
    assert "Section 2 &gt; Almond Residues" in rail
    assert "Section 5 &gt; Transport Costs" in rail
    assert "https://doi.org/10.1000/atlas.1" in rail
    assert "Additional retrieved context (1)" in rail
    assert "Uncited Background Report" in rail


def test_citation_tooltips_xss_escaping_and_single_line_html() -> None:
    evil_cits = [
        {
            "index": 1,
            "kind": "chunk",
            "title": 'Bad <script>alert(1)</script> "Title"',
            "license_class": "public",
            "document_id": "doc-x",
            "section_path": "Sec <img onerror=x>",
            "excerpt": "Line one\n\nLine two <b>bold</b>",
            "cited": True,
        }
    ]
    answer = (
        "Injected <img src=x onerror=alert(1)> and <script>steal()</script> [1].\n"
        "> Quoted synthesis line [1]\n"
        "Array [1, 99] and [12, 18, 24] kg/ha.\n"
        "[1]: https://example.org/ref"
    )
    condensed = condense_citations(answer, evil_cits)
    rendered = format_answer_with_tooltips(answer, condensed, message_key='m"0')
    assert "<script>" not in rendered
    assert "<img" not in rendered
    assert "<b>bold</b>" not in rendered
    assert "&lt;img src=x onerror=alert(1)&gt;" in rendered
    assert "&lt;script&gt;steal()&lt;/script&gt;" in rendered
    # Markdown blockquote preserved, numeric arrays and reference links untouched.
    assert "\n> Quoted synthesis line " in rendered
    assert "Array [1, 99] and [12, 18, 24] kg/ha." in rendered
    assert "[1]: https://example.org/ref" in rendered
    # Every injected tooltip span stays single-line.
    for span in re.findall(r'<span class="cit-ref">.*?</span></span>', rendered, flags=re.DOTALL):
        assert "\n" not in span


def test_client_rights_gate_strips_restricted_and_unknown_excerpts_and_labels_aggregate() -> None:
    citations = [
        {
            "index": 1,
            "kind": "chunk",
            "title": "Paywalled Source",
            "license_class": "restricted",
            "document_id": "doc-r",
            "excerpt": "SECRET PAYWALLED TEXT THAT MUST NEVER RENDER",
            "cited": True,
        },
        {
            "index": 2,
            "kind": "chunk",
            "title": "Unverified Source",
            "license_class": "unknown",
            "document_id": "doc-u",
            "excerpt": "UNVERIFIED TEXT THAT MUST NEVER RENDER",
            "cited": True,
        },
        {
            "index": 3,
            "kind": "community",
            "title": "Knowledge graph overview: Almond Shells",
            "license_class": "aggregate",
            "document_id": None,
            "excerpt": "Synthesized community overview.",
            "cited": True,
        },
    ]
    condensed = condense_citations("Claim [1][2][3].", citations)
    assert condensed.cited_groups[0].passages[0].excerpt is None
    assert condensed.cited_groups[1].passages[0].excerpt is None
    assert condensed.cited_groups[2].passages[0].excerpt == "Synthesized community overview."

    rendered = format_answer_with_tooltips("Claim [1][2][3].", condensed, message_key="m2")
    rail = render_evidence_rail_html(condensed, message_key="m2")
    for forbidden in ("SECRET PAYWALLED TEXT", "UNVERIFIED TEXT"):
        assert forbidden not in rendered
        assert forbidden not in rail
    card3 = rail.split('id="src-m2-3"')[1]
    assert "Knowledge Graph Summary" in card3
    assert "Rights Unverified" not in card3


def test_render_citation_line_accepts_backend_citation_and_section_path() -> None:
    line = render_citation_line(
        1,
        {
            "title": "Fallback Title",
            "citation": "Smith (2024). Full Citation.",
            "section_path": "Methods > Sampling",
            "license_class": "public",
        },
    )
    assert "Smith (2024). Full Citation." in line
    assert "`Methods > Sampling`" in line


def test_custom_plant_avatars_and_theme_typography() -> None:
    assistant_svg = (APP_DIR / "assets" / "avatar_assistant.svg").read_text(encoding="utf-8")
    user_svg = (APP_DIR / "assets" / "avatar_user.svg").read_text(encoding="utf-8")
    assert "<svg" in assistant_svg and "#2f6b3a" in assistant_svg and "#669f2a" in assistant_svg
    assert "<svg" in user_svg and "#3a556a" in user_svg
    assert '[data-testid="stChatMessageContent"] p' in APP_CSS
    assert '[class*="css"]' not in APP_CSS
    assert ".cit-tooltip" in APP_CSS
    assert ".ev-rail" in APP_CSS


def test_audience_payload_stream_and_finalized_message(monkeypatch: Any) -> None:
    payload = build_answer_payload(
        query="What is biochar?",
        profile="deep",
        mode="synthesis",
        audience="plain",
    )
    assert payload["audience"] == "plain"

    sse_lines = [
        "event: retrieval_started",
        'data: {"profile": "deep", "mode": "synthesis", "audience": "practitioner"}',
        "",
        "event: generation_started",
        'data: {"model": "mock", "mode": "synthesis", "audience": "practitioner"}',
        "",
        "event: delta",
        'data: {"text": "Biochar is charcoal from biomass [1]."}',
        "",
        "event: done",
        'data: {"finish_reason": "stop"}',
        "",
    ]

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def iter_lines(self) -> list[str]:
            return sse_lines

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    monkeypatch.setattr("api_client.httpx.stream", lambda *_a, **_kw: _FakeResp())
    result = StreamResult(profile="deep")
    chunks = list(
        stream_answer_deltas(
            api_url="http://test",
            api_key="k",
            payload=payload,
            result=result,
        )
    )
    assert chunks == ["Biochar is charcoal from biomass [1]."]
    assert result.audience == "practitioner"

    finalized = finalize_assistant_message(
        full_text=result.full_text,
        profile=result.profile,
        mode=result.mode,
        audience=result.audience,
    )
    assert finalized["audience"] == "practitioner"


def test_parse_bool_flag_fails_closed_by_default() -> None:
    assert parse_bool_flag(None) is False
    assert parse_bool_flag("") is False
    assert parse_bool_flag("   ") is False
    assert parse_bool_flag("0") is False
    assert parse_bool_flag("false") is False
    assert parse_bool_flag("no") is False
    assert parse_bool_flag("off") is False
    assert parse_bool_flag("unexpected") is False

    assert parse_bool_flag("1") is True
    assert parse_bool_flag("true") is True
    assert parse_bool_flag("TRUE") is True
    assert parse_bool_flag(" yes ") is True
    assert parse_bool_flag("On") is True

    assert parse_bool_flag(None, default=True) is True
    assert parse_bool_flag("", default=True) is True
    assert parse_bool_flag("0", default=True) is False

    assert resolve_default_include_restricted("true", demo_safe=False) is True
    assert resolve_default_include_restricted("true", demo_safe=True) is False
    assert resolve_default_include_restricted(None, demo_safe=False) is False


def test_kg_explorer_inspector_panel_has_bounded_scroll() -> None:
    snapshot = load_kg_snapshot()
    assert snapshot is not None
    html = render_kg_explorer_html(snapshot, suppress_descriptions=False)
    assert "min-height: 0; overflow-y: auto;" in html
    assert "overscroll-behavior: contain;" in html
    assert "inspectorBody.scrollTop = 0;" in html
    assert 'inspectorBody.addEventListener("wheel"' in html
    assert "height: 100%; max-height: 100%; overflow: hidden;" in html


def test_entity_prefill_does_not_auto_submit_and_sets_scroll_cue() -> None:
    assert entity_starter_prompt(None) is None
    assert entity_starter_prompt("   ") is None
    starter = entity_starter_prompt("  cracking  ")
    assert starter == "What does the knowledge base say about cracking?"

    state: dict[str, Any] = {}
    assert queue_prefill(state, "   ", entity="cracking") is None
    assert state == {}

    drafted = queue_prefill(state, starter, entity="cracking")
    assert drafted == starter
    assert state[ASK_INPUT_KEY] == starter
    assert "pending_prompt" not in state
    assert consume_scroll_to_ask(state) is True
    assert consume_scroll_to_ask(state) is False
    notice = consume_prefill_notice(state)
    assert notice is not None and "cracking" in notice
    assert consume_prefill_notice(state) is None

    # on_theme_question also sets scroll_to_ask so the user is cued to the answer
    theme_state: dict[str, Any] = {}
    assert on_theme_question(theme_state, "What is biochar?") == "What is biochar?"
    assert consume_scroll_to_ask(theme_state) is True

    # KG inspector also includes an inline Draft question button for clicked nodes
    snapshot = load_kg_snapshot()
    assert snapshot is not None
    html = render_kg_explorer_html(snapshot, suppress_descriptions=False)
    assert "btn-draft-entity" in html
    assert "Draft question in chat" in html
    assert 'textarea[aria-label="Ask the knowledge base"]' in html
    assert "Copy prompt manually:" in html


def test_evidence_rail_css_is_sticky_on_desktop() -> None:
    assert '[data-testid="stHorizontalBlock"]:has(.ev-rail)' in APP_CSS
    assert '[data-testid="stColumn"]:has(.ev-rail)' in APP_CSS
    assert "position: sticky;" in APP_CSS
    assert "max-height: calc(100vh - 2.5rem);" in APP_CSS
    assert "@media (max-width: 768px)" in APP_CSS


def test_resolve_and_fetch_figure_image_rejects_cross_origin(monkeypatch: Any) -> None:
    base = "https://api.biocirv.test"
    assert (
        resolve_figure_image_url(base, "/v1/figures/fig-1/image")
        == "https://api.biocirv.test/v1/figures/fig-1/image"
    )
    assert (
        resolve_figure_image_url(base, "https://api.biocirv.test/v1/figures/fig-1/image")
        == "https://api.biocirv.test/v1/figures/fig-1/image"
    )
    # Cross-origin, protocol-relative, non-figure paths, and traversal are rejected
    assert resolve_figure_image_url(base, "https://evil.example/v1/figures/fig-1/image") is None
    assert resolve_figure_image_url(base, "//evil.example/v1/figures/img.png") is None
    assert resolve_figure_image_url(base, "/v1/documents") is None
    assert resolve_figure_image_url(base, "https://api.biocirv.test/v1/documents") is None
    assert resolve_figure_image_url(base, "/v1/figures/../documents") is None
    assert resolve_figure_image_url(base, "   ") is None
    assert resolve_figure_image_url(base, None) is None

    seen_calls: list[tuple[dict[str, str], Any]] = []

    def _fake_get(
        url: str,
        *,
        headers: dict[str, str],
        params: Any = None,
        timeout: float = 15.0,
    ) -> Any:
        _ = timeout
        seen_calls.append((headers, params))
        req = httpx.Request("GET", url)
        if "missing" in url:
            return httpx.Response(404, request=req)
        if "json-payload" in url:
            return httpx.Response(
                200,
                content=b'{"not":"an image"}',
                headers={"content-type": "application/json"},
                request=req,
            )
        if "huge" in url:
            return httpx.Response(
                200,
                content=b"x" * 1024,
                headers={"content-type": "image/png"},
                request=req,
            )
        return httpx.Response(
            200,
            content=b"\x89PNG\r\n\x1a\n",
            headers={"content-type": "image/png"},
            request=req,
        )

    monkeypatch.setattr("api_client.httpx.get", _fake_get)
    data = fetch_figure_image(
        base,
        "secret-key",
        "/v1/figures/fig-1/image",
        license_classes=["public", "open_commercial"],
    )
    assert data == b"\x89PNG\r\n\x1a\n"
    assert seen_calls == [
        (
            {"X-API-Key": "secret-key"},
            [("license_classes", "public"), ("license_classes", "open_commercial")],
        )
    ]

    # Cross-origin or non-figure URL raises without making any HTTP request
    with pytest.raises(ValueError, match="Invalid or disallowed"):
        fetch_figure_image(base, "secret-key", "https://evil.example/v1/figures/x.png")
    with pytest.raises(ValueError, match="Invalid or disallowed"):
        fetch_figure_image(base, "secret-key", "/v1/documents")
    assert len(seen_calls) == 1

    # Failures raise so st.cache_data never caches transient errors or invalid payloads
    with pytest.raises(httpx.HTTPStatusError):
        fetch_figure_image(base, "secret-key", "/v1/figures/missing/image")
    with pytest.raises(ValueError, match="content-type"):
        fetch_figure_image(base, "secret-key", "/v1/figures/json-payload/image")
    with pytest.raises(ValueError, match="byte limit"):
        fetch_figure_image(base, "secret-key", "/v1/figures/huge/image", max_bytes=512)


def test_plan_inline_figure_blocks_interleaves_dedupes_and_falls_back() -> None:
    citations = [
        {
            "index": 1,
            "document_id": "doc-a",
            "title": "Almond Shell Study",
            "license_class": "public",
            "cited": True,
            "is_figure": False,
        },
        {
            "index": 2,
            "document_id": "doc-b",
            "title": "Pyrolysis Yield Curves",
            "license_class": "public",
            "cited": True,
            "is_figure": True,
            "figure_label": "Figure 3",
            "page_number": 7,
            "image_url": "/v1/figures/fig-3/image",
        },
        {
            "index": 3,
            "document_id": "doc-c",
            "title": "Uncited Diagram",
            "license_class": "public",
            "cited": False,
            "is_figure": True,
            "figure_label": "Figure 9",
            "page_number": 12,
            "image_url": "/v1/figures/fig-9/image",
        },
        {
            "index": 4,
            "document_id": "doc-d",
            "title": "Fallback Chart",
            "license_class": "public",
            "cited": True,
            "is_figure": True,
            "figure_label": "Figure 2A",
            "page_number": 4,
            "image_url": "/v1/figures/fig-2a/image",
        },
        {
            "index": 5,
            "document_id": "doc-e",
            "title": "Restricted Publisher Figure",
            "license_class": "restricted",
            "cited": True,
            "is_figure": True,
            "figure_label": "Figure 5",
            "page_number": 9,
            "image_url": "/v1/figures/fig-5/image",
        },
        {
            "index": 2,
            "document_id": "doc-dup",
            "title": "Duplicate Index Should Not Overwrite",
            "license_class": "public",
            "cited": True,
            "is_figure": True,
            "figure_label": "Figure 99",
            "page_number": 1,
            "image_url": "/v1/figures/fig-dup/image",
        },
        {
            "document_id": "doc-no-idx",
            "title": "Missing Index Skipped",
            "license_class": "public",
            "cited": True,
            "is_figure": True,
            "image_url": "/v1/figures/fig-noidx/image",
        },
    ]
    answer = (
        "Almond shells have high lignin [1] and restricted data [5].\n\n"
        "~~~\n[2] inside tilde fence\n\nstill in fence\n~~~\n\n"
        "Bio-oil yields peak near 500 C [2].\n\n"
        "Re-referencing the same curve [2] should not duplicate the image."
    )
    condensed = condense_citations(answer, citations)
    planned, fallback = plan_inline_figure_blocks(
        answer,
        citations,
        condensed=condensed,
        allowed_license_classes=["public", "open_commercial"],
    )

    assert len(planned) == 4
    # Restricted figure [5] is withheld (link out, never reproduce inline)
    assert planned[0][1] == []
    # Tilde code fence stayed intact as one block and did not trigger [2]
    assert "still in fence" in planned[1][0]
    assert len(planned[2][1]) == 1
    fig = planned[2][1][0]
    assert fig.original_index == 2
    assert fig.image_url == "/v1/figures/fig-3/image"
    assert fig.caption == f"[{fig.display_index}] Figure 3 (p. 7) - Pyrolysis Yield Curves"
    # Second mention of [2] does not duplicate the figure
    assert planned[3][1] == []
    # Uncited Figure 9, restricted Figure 5, duplicate index 2, and missing index are excluded;
    # cited-but-unmatched public Figure 2A lands in fallback with its condensed display index.
    assert [f.original_index for f in fallback] == [4]
    expected_fb_idx = condensed.by_original_index[4][0].display_index
    assert fallback[0].display_index == expected_fb_idx
    assert fallback[0].caption == f"[{expected_fb_idx}] Figure 2A (p. 4) - Fallback Chart"
