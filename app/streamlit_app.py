"""BioCirV Knowledge Base - Modernized Streamlit Demo Interface.

Features:
- Streaming grounded answers (POST /v1/answer with SSE) + Quick / Deep modes
- Live retrieval provenance traces and license-badged numbered citations
- Copyright-safe Corpus Browser (GET /v1/documents + server-gated detail previews)
- Embedded interactive HTML5 canvas Knowledge Graph Explorer (zero external CDNs)
- DEMO_SAFE_MODE kill switch (env/secret) to disable streaming & KG instantaneously

Deploy to Streamlit Community Cloud pointing at ``app/streamlit_app.py``.
Set ``BIOCIRV_API_URL`` and ``BIOCIRV_API_KEY`` in Streamlit Cloud secrets
(or in a gitignored ``app/.env`` file for local development). Optionally set
``BIOCIRV_DEFAULT_INCLUDE_RESTRICTED=true`` for local/internal dev sessions
(defaults to ``false`` so public deployments fail closed to open-access sources).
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
    build_history_payload,
    call_answer_sync,
    fetch_all_documents,
    fetch_figure_image,
    fetch_status,
    stream_answer_deltas,
    trace_hit_count,
    translate_error,
)
from citations_ui import (  # noqa: E402
    CondensedCitations,
    condense_citations,
    format_answer_with_tooltips,
    plan_inline_figure_blocks,
    render_evidence_rail_html,
)
from corpus_browser import render_corpus_browser  # noqa: E402
from explore_state import (  # noqa: E402
    ASK_INPUT_KEY,
    MAX_QUERY_CHARS,
    PRIMARY_VIEW,
    bug_report_url,
    consume_pending_prompt,
    consume_prefill_notice,
    consume_scroll_to_ask,
    entity_starter_prompt,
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
from styles import APP_CSS, about_footer_html, hero_header_html  # noqa: E402

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
USER_AVATAR = str(_ASSETS_DIR / "avatar_user.svg")
ASSISTANT_AVATAR = str(_ASSETS_DIR / "avatar_assistant.svg")

# ---------------------------------------------------------------------------
# Page config (must be the first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="BioCirV Knowledge Base",
    page_icon=ASSISTANT_AVATAR,
    layout="wide",
    initial_sidebar_state="collapsed",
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
DEMO_SAFE_MODE: bool = parse_bool_flag(_read_config("DEMO_SAFE_MODE", "0"))
# Dev/internal override for initial restricted-paper scope (fails closed to False when unset).
# Coordinate with the upcoming auth PR so restricted access is gated before public deployment.
DEFAULT_INCLUDE_RESTRICTED: bool = resolve_default_include_restricted(
    _read_config("BIOCIRV_DEFAULT_INCLUDE_RESTRICTED", "0"),
    demo_safe=DEMO_SAFE_MODE,
)

if not API_URL or not API_KEY:
    st.error("This app is not configured correctly. Please contact the BioCirV team for access.")
    st.stop()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROFILE_LABELS = ["Quick", "Deep"]
PROFILE_MAP = {"Quick": "interactive", "Deep": "deep"}
ANSWER_MODE_LABELS = ["Synthesis", "Strict"]
ANSWER_MODE_MAP = {"Synthesis": "synthesis", "Strict": "strict"}
AUDIENCE_LABELS = ["Plain", "Practitioner", "Technical"]
AUDIENCE_MAP = {
    "Plain": "plain",
    "Practitioner": "practitioner",
    "Technical": "technical",
}
_LANDING_CONTENT = load_landing_content()
THEMES: list[dict[str, Any]] = list(_LANDING_CONTENT.get("themes") or [])
TOUR_STEPS: list[dict[str, Any]] = list(_LANDING_CONTENT.get("tour") or [])

# ---------------------------------------------------------------------------
# Cached API & snapshot loaders
# ---------------------------------------------------------------------------


@st.cache_data(ttl=300, show_spinner=False)
def _cached_status(api_url: str, api_key: str) -> dict[str, Any]:
    return fetch_status(api_url, api_key)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_documents(api_url: str, api_key: str) -> list[dict[str, Any]]:
    return fetch_all_documents(api_url, api_key)


@st.cache_data(ttl=300, max_entries=64, show_spinner=False)
def _cached_figure_image(
    api_url: str,
    api_key: str,
    image_url: str,
    license_classes: tuple[str, ...],
) -> bytes:
    return fetch_figure_image(api_url, api_key, image_url, license_classes=license_classes)


def _safe_fetch_figure_image(image_url: str, *, license_classes: tuple[str, ...]) -> bytes | None:
    """Fetch a cached figure image, catching transient failures so they are never cached."""
    try:
        return _cached_figure_image(API_URL, API_KEY, image_url, license_classes)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def _cached_snapshot() -> dict[str, Any]:
    return load_kg_snapshot()


@st.cache_data(show_spinner=False)
def _cached_kg_html(*, suppress_descriptions: bool) -> str:
    return render_kg_explorer_html(
        _cached_snapshot(),
        suppress_descriptions=suppress_descriptions,
        tour_steps=TOUR_STEPS,
    )


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _render_trace_expander(
    traces: list[dict[str, Any]],
    *,
    profile: str | None = None,
    mode: str | None = None,
    audience: str | None = None,
    model: str | None = None,
) -> None:
    if not traces:
        return
    total_ms = sum(float(t.get("duration_ms") or 0.0) for t in traces)
    mode_label = mode or "server default"
    meta = " · ".join(
        p
        for p in [
            profile,
            mode_label,
            audience,
            f"{total_ms / 1000:.1f}s" if total_ms else None,
            model,
        ]
        if p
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
                "#669f2a"
                if status in {"ok", "success"}
                else ("#717680" if status in {"skipped", "disabled", "empty"} else "#f38744")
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
    standalone = message.get("standalone_query")
    if isinstance(standalone, str) and standalone.strip():
        st.caption(f"Interpreted follow-up as: {standalone.strip()}")
    if message.get("interrupted"):
        err_detail = message.get("error_message")
        st.warning(f"{INTERRUPTED_WARNING} ({err_detail})" if err_detail else INTERRUPTED_WARNING)
    if message.get("degraded"):
        st.warning(DEGRADED_WARNING)

    traces: list[dict[str, Any]] = message.get("traces") or []
    if traces:
        _render_trace_expander(
            traces,
            profile=message.get("profile"),
            mode=message.get("mode"),
            audience=message.get("audience"),
            model=message.get("model"),
        )


def _render_answer_with_inline_figures(
    content: str,
    citations: list[dict[str, Any]],
    condensed: CondensedCitations,
    *,
    message_key: str,
    license_classes: list[str] | tuple[str, ...],
    slot: Any | None = None,
) -> None:
    """Render formatted answer prose, interleaving cited figure images right after their paragraph."""
    scope_tuple = tuple(sorted({str(x).strip().lower() for x in license_classes if str(x).strip()}))
    planned, fallback = plan_inline_figure_blocks(
        content,
        citations,
        condensed=condensed,
        allowed_license_classes=scope_tuple,
    )
    has_inline = any(figs for _para, figs in planned) or bool(fallback)

    def _draw() -> None:
        if not has_inline:
            formatted = format_answer_with_tooltips(content, condensed, message_key=message_key)
            st.markdown(formatted, unsafe_allow_html=True)
            return
        for para, figs in planned:
            formatted = format_answer_with_tooltips(para, condensed, message_key=message_key)
            st.markdown(formatted, unsafe_allow_html=True)
            for fig in figs:
                img_bytes = _safe_fetch_figure_image(fig.image_url, license_classes=scope_tuple)
                if img_bytes:
                    st.image(img_bytes, caption=fig.caption, width="stretch")
        for fig in fallback:
            img_bytes = _safe_fetch_figure_image(fig.image_url, license_classes=scope_tuple)
            if img_bytes:
                st.image(img_bytes, caption=fig.caption, width="stretch")

    if slot is not None:
        with slot.container():
            _draw()
    else:
        _draw()


def _render_assistant_turn(
    message: dict[str, Any],
    *,
    message_key: str,
    active_licenses: list[str],
) -> None:
    """Render a completed assistant answer with superscript tooltips and side evidence rail."""
    citations: list[dict[str, Any]] = message.get("citations") or []
    content = str(message.get("content") or "")
    condensed = condense_citations(content, citations)
    has_evidence = bool(condensed.cited_groups or condensed.uncited_groups)

    if has_evidence:
        ans_col, rail_col = st.columns([1.95, 1.05], gap="medium")
        with ans_col, st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            _render_answer_with_inline_figures(
                content,
                citations,
                condensed,
                message_key=message_key,
                license_classes=active_licenses,
            )
            _render_assistant_extras(message)
        with rail_col:
            st.markdown(
                render_evidence_rail_html(condensed, message_key=message_key),
                unsafe_allow_html=True,
            )
    else:
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            st.markdown(content)
            _render_assistant_extras(message)


def _execute_query(
    *,
    prompt: str,
    api_profile: str,
    answer_mode: str,
    audience: str,
    year_min: int | None,
    year_max: int | None,
    license_classes: list[str],
) -> None:
    current_scope = {
        "license_classes": sorted(license_classes),
        "year_min": year_min,
        "year_max": year_max,
    }
    # Capture completed prior turns whose scope is no broader than the current
    # scope before appending the new user message.
    prior_history = build_history_payload(
        st.session_state.messages,
        current_license_classes=license_classes,
        current_year_min=year_min,
        current_year_max=year_max,
    )

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
            "scope": current_scope,
            "citations": [],
            "degraded": [],
            "traces": [],
            "interrupted": False,
        }
    )
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)

    # Leave top_k and max_per_document unset so the server's per-mode
    # domain defaults (answer.strict / answer.synthesis) remain the single
    # source of truth.
    payload = build_answer_payload(
        query=prompt,
        profile=api_profile,
        mode=answer_mode,
        audience=audience,
        history=prior_history,
        stream=not DEMO_SAFE_MODE,
        year_min=year_min,
        year_max=year_max,
        license_classes=license_classes,
    )

    placeholder_msg = finalize_assistant_message(
        full_text="",
        profile=api_profile,
        scope=current_scope,
        interrupted=True,
    )
    st.session_state.messages.append(placeholder_msg)
    msg_idx = len(st.session_state.messages) - 1
    msg_key = f"m{msg_idx}"

    ans_col, rail_col = st.columns([1.95, 1.05], gap="medium")
    with rail_col:
        rail_slot = st.empty()
        rail_slot.markdown(
            '<div class="ev-rail"><div class="ev-rail-head">'
            '<span class="ev-rail-title">Sources &amp; Evidence</span>'
            "</div>"
            '<div class="ev-rail-placeholder">Gathering cited sources...</div>'
            "</div>",
            unsafe_allow_html=True,
        )

    def _populate_rail(msg: dict[str, Any]) -> Any:
        condensed = condense_citations(str(msg.get("content") or ""), msg.get("citations") or [])
        rail_html = render_evidence_rail_html(condensed, message_key=msg_key)
        if rail_html:
            rail_slot.markdown(rail_html, unsafe_allow_html=True)
        else:
            rail_slot.empty()
        return condensed

    with ans_col, st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        if DEMO_SAFE_MODE:
            with st.spinner("Searching the knowledge base..."):
                try:
                    data = call_answer_sync(api_url=API_URL, api_key=API_KEY, payload=payload)
                    msg = finalize_assistant_message(
                        full_text=data.get("answer") or "",
                        citations=data.get("citations") or [],
                        degraded_stages=data.get("degraded_stages") or [],
                        traces=data.get("traces") or [],
                        profile=api_profile,
                        mode=data.get("mode"),
                        audience=data.get("audience"),
                        standalone_query=data.get("standalone_query"),
                        scope=current_scope,
                        model=data.get("model"),
                        interrupted=False,
                    )
                    condensed = _populate_rail(msg)
                    formatted = format_answer_with_tooltips(
                        msg["content"], condensed, message_key=msg_key
                    )
                    st.markdown(formatted, unsafe_allow_html=True)
                    _render_assistant_extras(msg)
                    st.session_state.messages[msg_idx] = msg
                except Exception as exc:
                    rail_slot.empty()
                    err = translate_error(exc)
                    st.error(err)
                    st.session_state.messages[msg_idx] = finalize_assistant_message(
                        full_text="",
                        profile=api_profile,
                        scope=current_scope,
                        interrupted=True,
                        error_message=err,
                    )
            return

        # Streaming SSE path with graceful fallback if transport fails before any token.
        # Keep result.mode as None until echoed by the server so an older backend
        # that ignores `mode` is never mislabeled in the trace header.
        result = StreamResult(profile=api_profile)
        status_box = st.status("Searching the knowledge base...", expanded=False)

        def _update_status(label: str) -> None:
            status_box.update(label=label, state="running")

        def _tracked_stream() -> Any:
            for chunk in stream_answer_deltas(
                api_url=API_URL,
                api_key=API_KEY,
                payload=payload,
                result=result,
                on_status=_update_status,
            ):
                st.session_state.messages[msg_idx]["content"] = result.full_text
                yield chunk

        body_slot = st.empty()
        with body_slot:
            st.write_stream(_tracked_stream())

        if result.interrupted and not result.full_text:
            if not result.retryable:
                rail_slot.empty()
                err = result.error_message or "Request failed."
                status_box.update(label="Request failed", state="error")
                st.error(err)
                st.session_state.messages[msg_idx] = finalize_assistant_message(
                    full_text="",
                    profile=api_profile,
                    scope=current_scope,
                    interrupted=True,
                    error_message=err,
                )
                return

            # No partial text was rendered yet and error is retryable; try sync fallback once.
            status_box.update(label="Retrying request...", state="running")
            try:
                data = call_answer_sync(api_url=API_URL, api_key=API_KEY, payload=payload)
                status_box.update(label="Answer ready", state="complete")
                msg = finalize_assistant_message(
                    full_text=data.get("answer") or "",
                    citations=data.get("citations") or [],
                    degraded_stages=data.get("degraded_stages") or [],
                    traces=data.get("traces") or [],
                    profile=api_profile,
                    mode=data.get("mode"),
                    audience=data.get("audience"),
                    standalone_query=data.get("standalone_query"),
                    scope=current_scope,
                    model=data.get("model"),
                    interrupted=False,
                )
                condensed = _populate_rail(msg)
                _render_answer_with_inline_figures(
                    msg["content"],
                    msg["citations"],
                    condensed,
                    message_key=msg_key,
                    license_classes=license_classes,
                    slot=body_slot,
                )
                _render_assistant_extras(msg)
                st.session_state.messages[msg_idx] = msg
                return
            except Exception as exc:
                rail_slot.empty()
                err = translate_error(exc)
                status_box.update(label="Request failed", state="error")
                st.error(err)
                st.session_state.messages[msg_idx] = finalize_assistant_message(
                    full_text="",
                    profile=api_profile,
                    scope=current_scope,
                    interrupted=True,
                    error_message=err,
                )
                return

        if result.interrupted:
            status_box.update(label="Generation interrupted", state="error")
        else:
            status_box.update(label="Answer grounded and cited", state="complete")

        msg = finalize_assistant_message(
            full_text=result.full_text,
            citations=result.citations,
            degraded_stages=result.degraded_stages,
            traces=result.traces,
            profile=result.profile or api_profile,
            mode=result.mode,
            audience=result.audience,
            standalone_query=result.standalone_query,
            scope=current_scope,
            model=result.model,
            interrupted=result.interrupted,
            error_message=result.error_message,
        )
        condensed = _populate_rail(msg)
        if condensed.by_original_index:
            _render_answer_with_inline_figures(
                msg["content"],
                msg["citations"],
                condensed,
                message_key=msg_key,
                license_classes=license_classes,
                slot=body_slot,
            )
        _render_assistant_extras(msg)
        st.session_state.messages[msg_idx] = msg


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "selected_theme" not in st.session_state:
    st.session_state.selected_theme = None
if ASK_INPUT_KEY not in st.session_state:
    st.session_state[ASK_INPUT_KEY] = ""

# ---------------------------------------------------------------------------
# Status fetch & default scope/filter state
# ---------------------------------------------------------------------------

status_data: dict[str, Any] | None = None
try:
    status_data = _cached_status(API_URL, API_KEY)
except Exception:
    status_data = None

if "profile_label" not in st.session_state:
    st.session_state.profile_label = "Deep"
if "answer_mode_label" not in st.session_state:
    st.session_state.answer_mode_label = "Synthesis"
if "audience_label" not in st.session_state:
    st.session_state.audience_label = "Plain"
if "include_restricted" not in st.session_state:
    st.session_state.include_restricted = DEFAULT_INCLUDE_RESTRICTED
if "year_min_input" not in st.session_state:
    st.session_state.year_min_input = None
if "year_max_input" not in st.session_state:
    st.session_state.year_max_input = None

# ---------------------------------------------------------------------------
# Editorial Header & Tabs
# ---------------------------------------------------------------------------

snapshot_data = _cached_snapshot() if not DEMO_SAFE_MODE else None
header_stats = landing_stats(status_data, snapshot_data)
st.markdown(
    hero_header_html(
        stats=header_stats,
        bug_url=bug_report_url(mode="safe-mode" if DEMO_SAFE_MODE else "standard"),
    ),
    unsafe_allow_html=True,
)

if DEMO_SAFE_MODE:
    st.info("Demo Safe Mode active (synchronous answers, knowledge graph hidden).")
elif DEFAULT_INCLUDE_RESTRICTED:
    st.warning(
        "Institutional (restricted) sources are enabled by default via "
        "`BIOCIRV_DEFAULT_INCLUDE_RESTRICTED`. Unset this flag before public deployment."
    )

tabs = st.tabs(
    view_labels(demo_safe=DEMO_SAFE_MODE),
    key="active_tab",
    default=PRIMARY_VIEW,
    on_change="rerun",
)

# --- Tab 1: Explore & Ask (single scrolling page) ---
with tabs[0]:
    st.markdown('<div id="ask-form-anchor"></div>', unsafe_allow_html=True)
    _prefill_notice = consume_prefill_notice(st.session_state)
    if _prefill_notice:
        st.toast(_prefill_notice)
    if consume_scroll_to_ask(st.session_state):
        components.html(
            """<script>
            setTimeout(() => {
              try {
                const doc = window.parent.document;
                const anchor = doc.getElementById("ask-form-anchor");
                if (anchor) anchor.scrollIntoView({ behavior: "smooth", block: "start" });
                const ta =
                  doc.querySelector('textarea[aria-label="Ask the knowledge base"]') ||
                  doc.querySelector('[data-testid="stForm"] textarea');
                if (ta) {
                  ta.focus({ preventScroll: true });
                  const end = ta.value.length;
                  ta.setSelectionRange(end, end);
                }
              } catch (_) {}
            }, 120);
            </script>""",
            height=0,
        )

    with st.form("ask_form", clear_on_submit=True, border=True):
        typed_prompt = st.text_area(
            "Ask the knowledge base",
            height=96,
            max_chars=MAX_QUERY_CHARS,
            key=ASK_INPUT_KEY,
            placeholder=(
                "e.g. What are the structural carbohydrate, lignin, and ash fractions of almond "
                "shells, and how do they affect conversion?"
            ),
        )
        form_col1, form_col2 = st.columns([4, 1])
        with form_col1:
            _cur_scope = (
                "Institutional Scope"
                if st.session_state.include_restricted
                else "Public & Open Access"
            )
            st.caption(
                f"Mode: **{st.session_state.profile_label}** · "
                f"Style: **{st.session_state.answer_mode_label}** · "
                f"Audience: **{st.session_state.audience_label}** · "
                f"Scope: **{_cur_scope}**"
            )
        with form_col2:
            submitted = st.form_submit_button("Ask →", type="primary", use_container_width=True)

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, ctrl_col5, ctrl_col6 = st.columns(
        [1.0, 1.3, 1.5, 1.35, 1.2, 1.1]
    )
    with ctrl_col1:
        profile_label: str = st.radio(
            "Retrieval mode",
            options=PROFILE_LABELS,
            horizontal=True,
            label_visibility="collapsed",
            key="profile_label",
            help=(
                "**Deep** runs all retrieval layers including the knowledge graph; "
                "**Quick** uses fast vector + keyword search."
            ),
        )
    with ctrl_col2:
        answer_mode_label: str = st.radio(
            "Answer style",
            options=ANSWER_MODE_LABELS,
            horizontal=True,
            label_visibility="collapsed",
            key="answer_mode_label",
            help=(
                "**Synthesis** uses the domain profile's synthesis budget and per-document "
                "diversity cap to compare pathways, trade-offs, and exact unit conversions "
                "with [n] citations; **Strict** returns a concise extractive summary using "
                "the strict budget."
            ),
        )
    with ctrl_col3:
        audience_label: str = st.selectbox(
            "Audience level",
            options=AUDIENCE_LABELS,
            format_func=lambda lvl: f"Audience: {lvl}",
            label_visibility="collapsed",
            key="audience_label",
            help=(
                "Controls vocabulary and framing without relaxing citations: **Plain** defines "
                "jargon for general readers; **Practitioner** focuses on applied trade-offs and "
                "policy; **Technical** preserves full scientific precision."
            ),
        )
    with ctrl_col4, st.popover("Scope & year filters", use_container_width=True):
        include_restricted: bool = st.checkbox(
            "Include institutional (restricted) sources",
            key="include_restricted",
            help=(
                "Default queries public agency reports and open-access papers only. "
                "Enable for internal LBNL / UC Berkeley sessions."
            ),
        )
        y_col1, y_col2 = st.columns(2)
        with y_col1:
            year_min_input = st.number_input(
                "From year",
                min_value=1990,
                max_value=2030,
                step=1,
                placeholder="Any",
                key="year_min_input",
            )
        with y_col2:
            year_max_input = st.number_input(
                "To year",
                min_value=1990,
                max_value=2030,
                step=1,
                placeholder="Any",
                key="year_max_input",
            )
    with ctrl_col5:
        if include_restricted:
            st.markdown(
                '<div class="scope-pill scope-restricted">Institutional Scope</div>',
                unsafe_allow_html=True,
            )
            active_licenses = list(ALL_DEMO_LICENSE_CLASSES)
        else:
            st.markdown(
                '<div class="scope-pill scope-open">Public &amp; Open Access</div>',
                unsafe_allow_html=True,
            )
            active_licenses = list(OPEN_LICENSE_CLASSES)
    with ctrl_col6:
        if st.button("New conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    history_container = st.container()
    with history_container:
        for idx, message in enumerate(st.session_state.messages):
            if message["role"] == "assistant":
                _render_assistant_turn(
                    message,
                    message_key=f"m{idx}",
                    active_licenses=active_licenses,
                )
            else:
                with st.chat_message("user", avatar=USER_AVATAR):
                    st.markdown(message["content"])

        submitted_prompt = normalize_prompt(typed_prompt) if submitted else None
        active_prompt = submitted_prompt or consume_pending_prompt(st.session_state)
        if active_prompt:
            _execute_query(
                prompt=active_prompt,
                api_profile=PROFILE_MAP[profile_label],
                answer_mode=ANSWER_MODE_MAP[answer_mode_label],
                audience=AUDIENCE_MAP[audience_label],
                year_min=int(year_min_input) if year_min_input is not None else None,
                year_max=int(year_max_input) if year_max_input is not None else None,
                license_classes=active_licenses,
            )

    st.markdown('<div class="starter-heading">Explore by Theme</div>', unsafe_allow_html=True)

    @st.fragment
    def _themes_fragment() -> None:
        if THEMES:
            t_cols = st.columns(min(len(THEMES), 4))
            for idx, theme in enumerate(THEMES):
                tid = str(theme["id"])
                is_open = st.session_state.selected_theme == tid
                with t_cols[idx % len(t_cols)]:
                    if st.button(
                        str(theme["label"]),
                        key=f"theme_chip_{tid}",
                        type="primary" if is_open else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.selected_theme = None if is_open else tid
                        st.rerun(scope="fragment")

            active_tid = st.session_state.selected_theme
            active_theme = next((t for t in THEMES if str(t["id"]) == active_tid), None)
            if active_theme is not None:
                with st.container(border=True):
                    st.markdown(f"**{active_theme['label']}**: {active_theme['blurb']}")
                    q_cols = st.columns(2)
                    for q_idx, question in enumerate(active_theme.get("questions") or []):
                        with q_cols[q_idx % 2]:
                            if st.button(
                                str(question),
                                key=f"theme_q_{active_tid}_{q_idx}",
                                use_container_width=True,
                            ):
                                on_theme_question(st.session_state, str(question))
                                st.rerun(scope="app")

    _themes_fragment()

    if not DEMO_SAFE_MODE and snapshot_data is not None:

        @st.fragment
        def _kg_fragment() -> None:
            st.markdown('<div class="kg-frame">', unsafe_allow_html=True)
            components.html(
                _cached_kg_html(suppress_descriptions=not include_restricted),
                height=820,
                scrolling=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        _kg_fragment()

        entity_names = [str(n[0]) for n in snapshot_data.get("nodes", [])]
        if entity_names:
            ent_col1, ent_col2 = st.columns([4, 1])
            with ent_col1:
                picked_entity = st.selectbox(
                    "Ask about an entity from the graph",
                    options=entity_names,
                    index=None,
                    placeholder="Choose an entity to ask about...",
                    key="kg_entity_pick",
                )
            with ent_col2:
                st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
                st.button(
                    "Draft question ↑",
                    use_container_width=True,
                    disabled=not picked_entity,
                    help="Populate the chat box at the top with a starter question you can edit before sending.",
                    on_click=queue_prefill,
                    args=(
                        st.session_state,
                        entity_starter_prompt(picked_entity),
                    ),
                    kwargs={"entity": picked_entity},
                )

    st.markdown(about_footer_html(), unsafe_allow_html=True)

# --- Tab 2: Corpus Browser ---
with tabs[1]:
    if tabs[1].open:
        try:
            docs_catalog = _cached_documents(API_URL, API_KEY)
        except Exception as exc:
            st.error(translate_error(exc))
            docs_catalog = []

        if docs_catalog:

            def _queue_doc_question(q: str) -> None:
                queue_ask(st.session_state, q, tab=PRIMARY_VIEW)

            render_corpus_browser(
                documents=docs_catalog,
                api_url=API_URL,
                api_key=API_KEY,
                allowed_license_classes=active_licenses,
                on_ask_document=_queue_doc_question,
            )
