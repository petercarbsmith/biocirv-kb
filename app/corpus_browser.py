"""Copyright-safe Corpus Browser tab for the BioCirV Streamlit app.

Displays bibliographic metadata and official DOI/agency links from
``GET /v1/documents``. Excerpt previews from ``GET /v1/documents/{id}`` are
gated server-side via ``license_classes`` so restricted or unverified full text
is never sent over the wire for open-only viewers.
"""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

import streamlit as st
from api_client import (
    LICENSE_BADGES,
    citation_url,
    fetch_document_detail,
    translate_error,
)
from explore_state import doc_ask_state
from styles import license_pill_html


def _filter_documents(
    docs: list[dict[str, Any]],
    *,
    query: str,
    license_filter: str,
    year_min: int | None,
    year_max: int | None,
) -> list[dict[str, Any]]:
    q = query.strip().lower()
    out: list[dict[str, Any]] = []
    for doc in docs:
        if license_filter != "All" and doc.get("license_class") != license_filter:
            continue
        yr = doc.get("publication_year")
        if year_min is not None and (yr is None or yr < year_min):
            continue
        if year_max is not None and (yr is None or yr > year_max):
            continue
        if q:
            haystack = " ".join(
                [
                    str(doc.get("title") or ""),
                    " ".join(doc.get("authors") or []),
                    str(doc.get("doi") or ""),
                    str(doc.get("source") or ""),
                ]
            ).lower()
            if q not in haystack:
                continue
        out.append(doc)
    return out


def render_corpus_browser(
    *,
    documents: list[dict[str, Any]],
    api_url: str,
    api_key: str,
    allowed_license_classes: list[str],
    on_ask_document: Callable[[str], None],
) -> None:
    """Render the searchable Corpus Browser and right-hand document inspector."""
    st.markdown(
        "Browse every indexed document with its provenance and rights classification. "
        "Public and Open Access documents link directly to their official source and show "
        "indexed excerpts; institutional (`restricted`) documents display bibliographic metadata "
        "and DOI links only."
    )

    col_q, col_lic, col_ymin, col_ymax = st.columns([3, 1.5, 1, 1])
    with col_q:
        search_q = st.text_input(
            "Filter by title, author, DOI, or theme",
            placeholder="e.g. almond, GREET, Rule 4103, Culumber...",
            key="corpus_search_q",
        )
    with col_lic:
        present_licenses = sorted({str(d.get("license_class") or "unknown") for d in documents})
        lic_choice = st.selectbox(
            "License class",
            options=["All", *present_licenses],
            format_func=lambda k: (
                "All licenses" if k == "All" else LICENSE_BADGES.get(k, (k, "#888"))[0]
            ),
            key="corpus_lic_filter",
        )
    with col_ymin:
        y_min = st.number_input(
            "From year", min_value=1990, max_value=2030, value=None, step=1, key="corpus_ymin"
        )
    with col_ymax:
        y_max = st.number_input(
            "To year", min_value=1990, max_value=2030, value=None, step=1, key="corpus_ymax"
        )

    filtered = _filter_documents(
        documents,
        query=search_q,
        license_filter=lic_choice,
        year_min=int(y_min) if y_min is not None else None,
        year_max=int(y_max) if y_max is not None else None,
    )
    st.caption(f"Showing **{len(filtered)}** of **{len(documents)}** indexed documents")

    if not filtered:
        st.info("No documents match the current filters.")
        return

    left_col, right_col = st.columns([1.25, 1], gap="large")

    # Track selected document ID in session state
    filtered_ids = [str(d["id"]) for d in filtered]
    if st.session_state.get("selected_doc_id") not in filtered_ids:
        st.session_state.selected_doc_id = filtered_ids[0]

    with left_col:
        for doc in filtered:
            doc_id = str(doc["id"])
            title = doc.get("title") or "Untitled"
            year = doc.get("publication_year") or "n.d."
            pill = license_pill_html(doc.get("license_class"))
            chunks = doc.get("chunk_count") or 0
            selected = st.session_state.selected_doc_id == doc_id

            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown(f"**{title}** ({year})")
                    authors = doc.get("authors") or []
                    author_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
                    meta_bits = " &middot; ".join(
                        html.escape(b) for b in [author_str, f"{chunks} chunks"] if b
                    )
                    st.markdown(
                        f'{pill} <span style="color:#64748b;font-size:0.8rem;margin-left:6px;">'
                        f"{meta_bits}</span>",
                        unsafe_allow_html=True,
                    )
                with c2:
                    if st.button(
                        "Viewing" if selected else "Inspect",
                        key=f"inspect_{doc_id}",
                        type="primary" if selected else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.selected_doc_id = doc_id
                        st.rerun()

    with right_col:
        sel_id = st.session_state.selected_doc_id
        with st.container(border=True):
            try:
                detail = _cached_document_detail(
                    api_url, api_key, sel_id, tuple(sorted(allowed_license_classes))
                )
            except Exception as exc:
                st.error(translate_error(exc))
                return

            title = detail.get("title") or "Untitled"
            st.subheader(title)
            pill = license_pill_html(detail.get("license_class"))
            yr = detail.get("publication_year") or "n.d."
            pages = detail.get("page_count")
            chunks_n = detail.get("chunk_count") or 0
            page_str = f"{pages} pages &middot; " if pages else ""
            st.markdown(
                f'{pill} <span style="color:#475569;font-size:0.85rem;margin-left:6px;">'
                f"<strong>{yr}</strong> &middot; {page_str}{chunks_n} passages</span>",
                unsafe_allow_html=True,
            )

            if detail.get("formatted_citation"):
                st.caption(detail["formatted_citation"])

            url = citation_url(detail)
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if url:
                    st.link_button("Open official source ↗", url, use_container_width=True)
                else:
                    st.caption("No external URL recorded")
            with btn_col2:
                can_ask, ask_reason = doc_ask_state(detail, allowed_license_classes)
                ask_prompt = f"Summarize the key findings and methods in '{title}'."
                st.button(
                    "Ask about this doc →",
                    use_container_width=True,
                    key="ask_this_doc",
                    disabled=not can_ask,
                    on_click=on_ask_document,
                    args=(ask_prompt,),
                    help=ask_reason,
                )
            if not can_ask:
                st.caption(ask_reason)

            st.divider()
            if detail.get("previews_restricted"):
                st.info(
                    "Indexed text excerpts are withheld under the current license scope "
                    "(`restricted` / institutional or unverified rights). Use the official DOI "
                    "link above if you have institutional access."
                )
            else:
                previews = detail.get("chunks") or []
                if previews:
                    st.markdown("**Indexed Excerpt Previews**")
                    for ch in previews[:4]:
                        sec = ch.get("section_path") or f"Chunk {ch.get('chunk_index', 0) + 1}"
                        st.caption(f"*{sec}*")
                        st.markdown(f"> {ch.get('preview', '')}")
                else:
                    st.caption("No text excerpts available.")


@st.cache_data(ttl=300, show_spinner=False)
def _cached_document_detail(
    api_url: str,
    api_key: str,
    document_id: str,
    allowed_license_classes: tuple[str, ...],
) -> dict[str, Any]:
    return fetch_document_detail(
        api_url,
        api_key,
        document_id,
        license_classes=list(allowed_license_classes),
    )
