"""Visual design system and HTML helpers for the BioCirV Streamlit app.

Applies a clean, publication-grade scientific aesthetic (alabaster canvas,
elevated white cards, deep botanical teal accent, crisp typographic hierarchy)
with zero external font or CSS CDN dependencies.
"""

from __future__ import annotations

import html
from typing import Any

APP_CSS = """
<style>
  /* Tighten page chrome for presentation/demo screens */
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
  header[data-testid="stHeader"] {
    background: rgba(248, 250, 252, 0.85);
    backdrop-filter: blur(8px);
  }
  .block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1280px;
  }

  /* Sidebar refinement */
  section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
  }
  section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem !important;
  }
  .sidebar-brand {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0f766e;
    margin-bottom: 0.25rem;
  }
  .sidebar-section {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #64748b;
    margin: 0.85rem 0 0.35rem;
  }
  .scope-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    margin-top: 4px;
  }
  .scope-open {
    background: #ecfdf5;
    color: #047857;
    border: 1px solid #a7f3d0;
  }
  .scope-restricted {
    background: #fffbeb;
    color: #b45309;
    border: 1px solid #fde68a;
  }

  /* Editorial Hero Header */
  .biocirv-hero {
    background: linear-gradient(135deg, #ffffff 0%, #f0fdfa 100%);
    border: 1px solid #e2e8f0;
    border-left: 4px solid #0f766e;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  }
  .biocirv-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #0f766e;
    margin-bottom: 0.25rem;
  }
  .biocirv-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #0f172a;
    margin: 0 0 0.25rem 0;
    line-height: 1.2;
  }
  .biocirv-subtitle {
    font-size: 0.92rem;
    color: #475569;
    margin: 0 0 0.9rem 0;
  }
  .kpi-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem;
  }
  .kpi-chip {
    display: inline-flex;
    align-items: baseline;
    gap: 0.4rem;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.35rem 0.75rem;
    font-size: 0.8rem;
    color: #475569;
  }
  .kpi-chip strong {
    font-size: 0.95rem;
    font-weight: 700;
    color: #0f172a;
    font-variant-numeric: tabular-nums;
  }

  /* Clean Tab Bar */
  div[data-testid="stTabs"] button[role="tab"] {
    font-weight: 600;
    font-size: 0.9rem;
    padding: 0.55rem 1rem;
    color: #475569;
  }
  div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #0f766e;
  }

  /* Starter Prompt Buttons */
  .starter-heading {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #64748b;
    margin: 0.4rem 0 0.6rem;
  }
  div.stButton > button {
    border-radius: 10px;
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #0f172a;
    font-weight: 500;
    text-align: left;
    transition: border-color 0.15s ease, box-shadow 0.15s ease, transform 0.12s ease;
  }
  div.stButton > button:hover {
    border-color: #0f766e;
    color: #0f766e;
    box-shadow: 0 3px 10px rgba(15, 118, 110, 0.1);
  }
  div.stButton > button[kind="primary"] {
    background: #0f766e;
    border-color: #0f766e;
    color: #ffffff;
  }
  div.stButton > button[kind="primary"]:hover {
    background: #115e59;
    border-color: #115e59;
    color: #ffffff;
  }

  /* Chat Message Surfaces */
  div[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
  }

  /* License & Trace Pills */
  .lic-pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    vertical-align: middle;
  }
  .trace-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.55rem 0.75rem;
    margin-bottom: 0.35rem;
  }
  .trace-stage {
    font-weight: 700;
    font-size: 0.8rem;
    color: #0f172a;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .trace-meta {
    font-size: 0.75rem;
    color: #64748b;
    font-variant-numeric: tabular-nums;
  }
  .kg-frame {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #cbd5e1;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
  }
</style>
"""

_LICENSE_PILL_STYLES: dict[str, tuple[str, str, str]] = {
    "public": ("Public / Agency", "#ecfdf5", "#047857"),
    "open_commercial": ("Open Access (CC BY)", "#f0fdf4", "#15803d"),
    "open_noncommercial": ("Open Access (NC)", "#ecfeff", "#0e7490"),
    "restricted": ("Institutional / Restricted", "#fffbeb", "#b45309"),
    "unknown": ("Rights Unverified", "#f1f5f9", "#475569"),
}


def license_pill_html(license_class: str | None) -> str:
    """Render an HTML pill badge for a document license class."""
    key = (license_class or "unknown").strip().lower()
    label, bg, fg = _LICENSE_PILL_STYLES.get(key, ("Rights Unverified", "#f1f5f9", "#475569"))
    return (
        f'<span class="lic-pill" style="background:{bg};color:{fg};'
        f'border:1px solid {fg}33;">{html.escape(label)}</span>'
    )


def hero_header_html(status_data: dict[str, Any] | None) -> str:
    """Render the editorial top header with live corpus KPI chips."""
    kpis = ""
    if status_data:
        docs = int(status_data.get("documents") or 0)
        chunks = int(status_data.get("chunks") or 0)
        ents = int(status_data.get("entities") or 0)
        comms = int(status_data.get("communities") or 0)
        kpis = (
            '<div class="kpi-strip">'
            f'<div class="kpi-chip"><strong>{docs:,}</strong> Documents</div>'
            f'<div class="kpi-chip"><strong>{chunks:,}</strong> Indexed Passages</div>'
            f'<div class="kpi-chip"><strong>{ents:,}</strong> Knowledge Graph Entities</div>'
            f'<div class="kpi-chip"><strong>{comms:,}</strong> Thematic Communities</div>'
            "</div>"
        )
    return (
        '<div class="biocirv-hero">'
        '<div class="biocirv-eyebrow">BioCirV Scientific Knowledge Platform</div>'
        '<h1 class="biocirv-title">BioCirV Knowledge Base</h1>'
        '<p class="biocirv-subtitle">'
        "Grounded hybrid retrieval and knowledge-graph synthesis for the San Joaquin Valley "
        "circular bioeconomy, agricultural residues, conversion pathways, and policy."
        "</p>"
        f"{kpis}"
        "</div>"
    )
