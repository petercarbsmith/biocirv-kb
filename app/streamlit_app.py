"""BioCirV Knowledge Base - Modernized Streamlit Demo Interface.

Features:
- Streaming grounded answers (POST /v1/answer with SSE) + Auto / Quick / Deep modes
- Live retrieval provenance traces and license-badged numbered citations
- Copyright-safe Corpus Browser (GET /v1/documents + server-gated detail previews)
- Embedded interactive HTML5 canvas Knowledge Graph Explorer (zero external CDNs)
- DEMO_SAFE_MODE kill switch (env/secret) to disable streaming & KG tab instantaneously

Deploy to Streamlit Community Cloud pointing at ``app/streamlit_app.py``.
Set ``BIOCIRV_API_URL`` and ``BIOCIRV_API_KEY`` in Streamlit Cloud secrets
(or in a gitignored ``app/.env`` file for local development).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

# Ensure sibling modules under app/ resolve regardless of CWD (e.g. Streamlit Cloud).
_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from api_client import (  # noqa: E402
    ALL_DEMO_LICENSE_CLASSES,
    DEGRADED_WARNING,
    INTERRUPTED_WARNING,
    OPEN_LICENSE_CLASSES,
    StreamResult,
    build_answer_payload,
    call_answer_sync,
    fetch_all_documents,
    fetch_status,
    render_citation_line,
    stream_answer_deltas,
    trace_hit_count,
    translate_error,
)
from corpus_browser import render_corpus_browser  # noqa: E402
from kg_explorer import load_kg_snapshot, render_kg_explorer_html  # noqa: E402
from styles import APP_CSS, hero_header_html  # noqa: E402

# ---------------------------------------------------------------------------
# Page config (must be the first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="BioCirV Knowledge Base",
    page_icon="B",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(APP_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Configuration - st.secrets with app/.env fallback
# ---------------------------------------------------------------------------


def _read_config(name: str, default: str = "") -> str:
    try:
        val = st.secrets[name]
        if val is not None:
            return str(val).strip()
    except (KeyError, FileNotFoundError):
        pass
    return os.environ.get(name, default).strip()


try:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=Path(__file__).with_name(".env"))
except ImportError:
    pass

API_URL: str = _read_config("BIOCIRV_API_URL")
API_KEY: str = _read_config("BIOCIRV_API_KEY")
DEMO_SAFE_MODE: bool = _read_config("DEMO_SAFE_MODE", "0").lower() in {"1", "true", "yes", "on"}

if not API_URL or not API_KEY:
    st.error("This app is not configured correctly. Please contact the BioCirV team for access.")
    st.stop()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROFILE_LABELS = ["Quick", "Deep"]
PROFILE_MAP = {"Quick": "interactive", "Deep": "deep"}

STARTER_QUESTIONS: list[tuple[str, str]] = [
    (
        "Orchard Removals & Rule 4103",
        "How does whole orchard recycling compare to gasification or pyrolysis for almond "
        "orchard removals in the San Joaquin Valley under SJVAPCD Rule 4103?",
    ),
    (
        "Almond Shell Composition",
        "What are the structural carbohydrate, lignin, and ash fractions of almond shells "
        "and how do they affect biochemical vs. thermochemical conversion?",
    ),
    (
        "CARB LCFS & GREET Modeling",
        "How do CARB LCFS and 45ZCF-GREET model greenhouse gas emissions and carbon intensity "
        "for California dairy manure biogas versus woody biomass pathways?",
    ),
    (
        "North San Joaquin Valley Supply",
        "What are the primary agricultural residue feedstocks and estimated tonnages available "
        "in the North San Joaquin Valley (Merced, Stanislaus, and San Joaquin counties)?",
    ),
]

# ---------------------------------------------------------------------------
# Cached API & snapshot loaders
# ---------------------------------------------------------------------------


@st.cache_data(ttl=300, show_spinner=False)
def _cached_status(api_url: str, api_key: str) -> dict[str, Any]:
    return fetch_status(api_url, api_key)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_documents(api_url: str, api_key: str) -> list[dict[str, Any]]:
    return fetch_all_documents(api_url, api_key)


@st.cache_data(show_spinner=False)
def _cached_kg_html() -> str:
    return render_kg_explorer_html(load_kg_snapshot())


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _render_trace_expander(
    traces: list[dict[str, Any]],
    *,
    profile: str | None = None,
    model: str | None = None,
) -> None:
    if not traces:
        return
    total_ms = sum(float(t.get("duration_ms") or 0.0) for t in traces)
    meta = " · ".join(
        p for p in [profile, f"{total_ms / 1000:.1f}s" if total_ms else None, model] if p
    )
    label = f"Retrieval Trace ({meta})" if meta else "Retrieval Trace"
    with st.expander(label, expanded=False):
        cols = st.columns(min(len(traces), 6))
        for i, stage in enumerate(traces):
            col = cols[i % len(cols)]
            name = stage.get("stage") or "stage"
            status = stage.get("status") or "ok"
            hits = trace_hit_count(stage)
            dur = float(stage.get("duration_ms") or 0.0)
            dot_color = (
                "#0f766e"
                if status in {"ok", "success"}
                else ("#94a3b8" if status in {"skipped", "disabled", "empty"} else "#d97706")
            )
            with col:
                st.markdown(
                    f'<div class="trace-card">'
                    f'<div class="trace-stage">'
                    f'<span style="color:{dot_color};margin-right:5px;">&#9679;</span>{name}</div>'
                    f'<div class="trace-meta">{status} &middot; {hits} hits &middot; {dur:.0f} ms</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )


def _render_assistant_extras(message: dict[str, Any]) -> None:
    if message.get("interrupted"):
        st.warning(INTERRUPTED_WARNING)
    if message.get("degraded"):
        st.warning(DEGRADED_WARNING)

    citations: list[dict[str, Any]] = message.get("citations") or []
    if citations:
        with st.expander(f"Sources ({len(citations)})", expanded=False):
            for i, citation in enumerate(citations, start=1):
                st.markdown(render_citation_line(i, citation))
                if i < len(citations):
                    st.divider()

    traces: list[dict[str, Any]] = message.get("traces") or []
    if traces:
        _render_trace_expander(
            traces,
            profile=message.get("profile"),
            model=message.get("model"),
        )


def _execute_query(
    *,
    prompt: str,
    api_profile: str,
    year_min: int | None,
    year_max: int | None,
    license_classes: list[str],
) -> None:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
            "citations": [],
            "degraded": [],
            "traces": [],
            "interrupted": False,
        }
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        payload = build_answer_payload(
            query=prompt,
            profile=api_profile,
            stream=not DEMO_SAFE_MODE,
            year_min=year_min,
            year_max=year_max,
            license_classes=license_classes,
        )

        if DEMO_SAFE_MODE:
            with st.spinner("Searching the knowledge base..."):
                try:
                    data = call_answer_sync(api_url=API_URL, api_key=API_KEY, payload=payload)
                    msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": data.get("answer") or "",
                        "citations": data.get("citations") or [],
                        "degraded": data.get("degraded_stages") or [],
                        "traces": data.get("traces") or [],
                        "profile": api_profile,
                        "model": data.get("model"),
                        "interrupted": False,
                    }
                    st.markdown(msg["content"])
                    _render_assistant_extras(msg)
                    st.session_state.messages.append(msg)
                except Exception as exc:
                    err = translate_error(exc)
                    st.error(err)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": f"*{err}*", "interrupted": True}
                    )
            return

        # Streaming SSE path with graceful fallback if transport fails before any token
        result = StreamResult(profile=api_profile)
        status_box = st.status("Searching the knowledge base...", expanded=False)

        def _update_status(label: str) -> None:
            status_box.update(label=label, state="running")

        stream_gen = stream_answer_deltas(
            api_url=API_URL,
            api_key=API_KEY,
            payload=payload,
            result=result,
            on_status=_update_status,
        )
        st.write_stream(stream_gen)

        if result.interrupted and not result.full_text:
            if not result.retryable:
                err = result.error_message or "Request failed."
                status_box.update(label="Request failed", state="error")
                st.error(err)
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"*{err}*", "interrupted": True}
                )
                return

            # No partial text was rendered yet and error is retryable; try sync fallback once.
            status_box.update(label="Retrying request...", state="running")
            try:
                data = call_answer_sync(api_url=API_URL, api_key=API_KEY, payload=payload)
                status_box.update(label="Answer ready", state="complete")
                msg = {
                    "role": "assistant",
                    "content": data.get("answer") or "",
                    "citations": data.get("citations") or [],
                    "degraded": data.get("degraded_stages") or [],
                    "traces": data.get("traces") or [],
                    "profile": api_profile,
                    "model": data.get("model"),
                    "interrupted": False,
                }
                st.markdown(msg["content"])
                _render_assistant_extras(msg)
                st.session_state.messages.append(msg)
                return
            except Exception as exc:
                err = translate_error(exc)
                status_box.update(label="Request failed", state="error")
                st.error(err)
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"*{err}*", "interrupted": True}
                )
                return

        if result.interrupted:
            status_box.update(label="Generation interrupted", state="error")
        else:
            status_box.update(label="Answer grounded and cited", state="complete")

        msg = {
            "role": "assistant",
            "content": result.full_text,
            "citations": result.citations,
            "degraded": result.degraded_stages,
            "traces": result.traces,
            "profile": result.profile or api_profile,
            "model": result.model,
            "interrupted": result.interrupted,
        }
        _render_assistant_extras(msg)
        st.session_state.messages.append(msg)


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

status_data: dict[str, Any] | None = None
try:
    status_data = _cached_status(API_URL, API_KEY)
except Exception:
    status_data = None

with st.sidebar:
    st.markdown('<div class="sidebar-brand">BioCirV Knowledge Base</div>', unsafe_allow_html=True)
    st.caption("Query controls and corpus rights scope")

    if DEMO_SAFE_MODE:
        st.info("Demo Safe Mode active (synchronous answers, KG tab hidden).")

    st.markdown('<div class="sidebar-section">Retrieval Mode</div>', unsafe_allow_html=True)
    profile_label: str = st.radio(
        "Answer mode",
        options=PROFILE_LABELS,
        index=1,
        horizontal=True,
        label_visibility="collapsed",
        help=(
            "**Deep** runs all 5 retrieval layers including the knowledge graph; "
            "**Quick** uses fast vector + keyword search."
        ),
    )

    st.markdown('<div class="sidebar-section">Rights Scope</div>', unsafe_allow_html=True)
    include_restricted: bool = st.checkbox(
        "Include institutional (restricted) sources",
        value=False,
        help=(
            "Default queries public agency reports and open-access papers only. "
            "Enable for internal LBNL / UC Berkeley sessions."
        ),
    )
    if include_restricted:
        st.markdown(
            '<div class="scope-pill scope-restricted">Institutional Scope (Internal Only)</div>',
            unsafe_allow_html=True,
        )
        active_licenses = list(ALL_DEMO_LICENSE_CLASSES)
    else:
        st.markdown(
            '<div class="scope-pill scope-open">Public &amp; Open Access Only</div>',
            unsafe_allow_html=True,
        )
        active_licenses = list(OPEN_LICENSE_CLASSES)

    st.markdown('<div class="sidebar-section">Publication Window</div>', unsafe_allow_html=True)
    y_col1, y_col2 = st.columns(2)
    with y_col1:
        year_min_input = st.number_input(
            "From", min_value=1990, max_value=2030, value=None, step=1, placeholder="Any"
        )
    with y_col2:
        year_max_input = st.number_input(
            "To", min_value=1990, max_value=2030, value=None, step=1, placeholder="Any"
        )

    st.divider()
    if st.button("New conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    with st.expander("About this platform", expanded=False):
        st.markdown(
            """
**BioCirV Knowledge Base** indexes peer-reviewed literature, national-lab protocols,
and California agency reports on circular bioeconomy and agricultural residue
valorization in the Central Valley / San Joaquin Valley.

Every answer is grounded in retrieved passages and a domain knowledge graph, with
numbered citations and explicit rights scoping.
            """
        )

# ---------------------------------------------------------------------------
# Editorial Header & Tabs
# ---------------------------------------------------------------------------

st.markdown(hero_header_html(status_data), unsafe_allow_html=True)

tab_names = ["Ask", "Corpus Browser"]
if not DEMO_SAFE_MODE:
    tab_names.append("Knowledge Graph")

tabs = st.tabs(tab_names)

# --- Tab 1: Chat ---
with tabs[0]:
    if not st.session_state.messages:
        st.markdown(
            '<div class="starter-heading">Suggested Research Questions</div>',
            unsafe_allow_html=True,
        )
        s_cols = st.columns(2)
        for idx, (short_label, full_q) in enumerate(STARTER_QUESTIONS):
            with s_cols[idx % 2]:
                if st.button(
                    f"{short_label}\n\n{full_q[:88]}...",
                    key=f"starter_{idx}",
                    use_container_width=True,
                ):
                    st.session_state.pending_prompt = full_q
                    st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_assistant_extras(message)

    typed_prompt: str | None = st.chat_input(
        "Ask a scientific question about the BioCirV corpus..."
    )
    queued_prompt: str | None = st.session_state.pop("pending_prompt", None)
    active_prompt = typed_prompt or queued_prompt

    if active_prompt:
        _execute_query(
            prompt=active_prompt,
            api_profile=PROFILE_MAP[profile_label],
            year_min=int(year_min_input) if year_min_input is not None else None,
            year_max=int(year_max_input) if year_max_input is not None else None,
            license_classes=active_licenses,
        )

# --- Tab 2: Corpus Browser ---
with tabs[1]:
    try:
        docs_catalog = _cached_documents(API_URL, API_KEY)
    except Exception as exc:
        st.error(translate_error(exc))
        docs_catalog = []

    if docs_catalog:

        def _queue_doc_question(q: str) -> None:
            st.session_state.pending_prompt = q
            st.toast("Question queued - switch to the Ask tab to view the answer.")

        render_corpus_browser(
            documents=docs_catalog,
            api_url=API_URL,
            api_key=API_KEY,
            allowed_license_classes=active_licenses,
            on_ask_document=_queue_doc_question,
        )

# --- Tab 3: Knowledge Graph Explorer (isolated in @st.fragment) ---
if not DEMO_SAFE_MODE:
    with tabs[2]:

        @st.fragment
        def _kg_fragment() -> None:
            st.caption(
                "Interactive force-directed view of the top 180 canonical entities, 900 typed "
                "relationships, and 40 communities. Click any node or filter by community to inspect."
            )
            st.markdown('<div class="kg-frame">', unsafe_allow_html=True)
            components.html(_cached_kg_html(), height=690, scrolling=False)
            st.markdown("</div>", unsafe_allow_html=True)

        _kg_fragment()
