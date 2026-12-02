"""Visual design system aligned with the BioCirV Data Portal (biocirv.beamcircular.org).

Uses the exact BioCirV palette:
- Primary brand slate-teal: #3a556a (hover #2e4254, dark #22303d, tint #f4f7f9)
- Secondary moss green: #669f2a (text #3f621a, fill #f5fbee)
- Surfaces: #ffffff primary, #fafafa secondary, #e9eaeb / #d5d7da hairline borders
- Typography: #181d27 primary, #414651 secondary, #535862 tertiary
Zero external CDN dependencies.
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
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid #e9eaeb;
  }
  html, body, [class*="css"] {
    font-family: "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    color: #181d27;
  }
  .block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1280px;
  }

  /* Sidebar refinement */
  section[data-testid="stSidebar"] {
    background: #fafafa;
    border-right: 1px solid #e9eaeb;
  }
  section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem !important;
  }
  .sidebar-brand {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #3a556a;
    margin-bottom: 0.2rem;
  }
  .sidebar-section {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #535862;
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
    background: #f5fbee;
    color: #3f621a;
    border: 1px solid #669f2a55;
  }
  .scope-restricted {
    background: #fef6ee;
    color: #b93815;
    border: 1px solid #f3874466;
  }

  /* Editorial Hero Header (matches biocirv.beamcircular.org) */
  .biocirv-hero {
    background:
      linear-gradient(135deg, #fafafa 0%, #f4f7f9 100%);
    border: 1px solid #e9eaeb;
    border-left: 4px solid #3a556a;
    border-radius: 16px;
    padding: 1.3rem 1.55rem;
    margin-bottom: 1.15rem;
  }
  .biocirv-hero-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 0.25rem;
  }
  .biocirv-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #3f621a;
  }
  .biocirv-portal-link {
    font-size: 0.78rem;
    font-weight: 600;
    color: #3a556a !important;
    text-decoration: none;
    padding: 3px 10px;
    border-radius: 999px;
    background: #ffffff;
    border: 1px solid #d5d7da;
  }
  .biocirv-portal-link:hover {
    background: #e8f0f4;
    border-color: #3a556a;
  }
  .biocirv-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #181d27;
    margin: 0 0 0.25rem 0;
    line-height: 1.2;
  }
  .biocirv-subtitle {
    font-size: 0.92rem;
    color: #535862;
    margin: 0 0 0.95rem 0;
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
    border: 1px solid #e9eaeb;
    border-radius: 10px;
    padding: 0.38rem 0.8rem;
    font-size: 0.8rem;
    color: #535862;
  }
  .kpi-chip strong {
    font-size: 0.96rem;
    font-weight: 700;
    color: #181d27;
    font-variant-numeric: tabular-nums;
  }

  /* Clean Tab Bar */
  div[data-testid="stTabs"] button[role="tab"] {
    font-weight: 600;
    font-size: 0.9rem;
    padding: 0.55rem 1rem;
    color: #535862;
  }
  div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #3a556a;
  }

  /* Starter Prompt & Action Buttons */
  .starter-heading {
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #535862;
    margin: 0.4rem 0 0.6rem;
  }
  div.stButton > button {
    border-radius: 10px;
    border: 1px solid #d5d7da;
    background: #ffffff;
    color: #414651;
    font-weight: 500;
    text-align: left;
    transition: border-color 0.15s ease, background-color 0.15s ease, box-shadow 0.15s ease;
  }
  div.stButton > button:hover {
    border-color: #3a556a;
    background: #f4f7f9;
    color: #181d27;
    box-shadow: 0 2px 8px rgba(58, 85, 106, 0.08);
  }
  div.stButton > button[kind="primary"] {
    background: #3a556a;
    border-color: #3a556a;
    color: #ffffff;
  }
  div.stButton > button[kind="primary"]:hover {
    background: #2e4254;
    border-color: #2e4254;
    color: #ffffff;
  }

  /* Chat Message Surfaces */
  div[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #e9eaeb;
    border-radius: 14px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.75rem;
  }

  /* License & Trace Pills */
  .lic-pill {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    vertical-align: middle;
  }
  .trace-card {
    background: #fafafa;
    border: 1px solid #e9eaeb;
    border-radius: 10px;
    padding: 0.55rem 0.75rem;
    margin-bottom: 0.35rem;
  }
  .trace-stage {
    font-weight: 700;
    font-size: 0.78rem;
    color: #181d27;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .trace-meta {
    font-size: 0.75rem;
    color: #535862;
    font-variant-numeric: tabular-nums;
  }
  .kg-frame {
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid #d5d7da;
    box-shadow: 0 4px 16px rgba(34, 48, 61, 0.08);
  }
</style>
"""

_LICENSE_PILL_STYLES: dict[str, tuple[str, str, str, str]] = {
    "public": ("Public / Agency", "#f5fbee", "#3f621a", "#669f2a"),
    "open_commercial": ("Open Access (CC BY)", "#edfcf2", "#087443", "#16b364"),
    "open_noncommercial": ("Open Access (NC)", "#f0f9ff", "#026aa2", "#36bffa"),
    "restricted": ("Institutional / Restricted", "#fef6ee", "#b93815", "#f38744"),
    "unknown": ("Rights Unverified", "#f5f5f5", "#535862", "#d5d7da"),
}


def license_pill_html(license_class: str | None) -> str:
    """Render an HTML pill badge for a document license class."""
    key = (license_class or "unknown").strip().lower()
    label, bg, fg, border = _LICENSE_PILL_STYLES.get(
        key, ("Rights Unverified", "#f5f5f5", "#535862", "#d5d7da")
    )
    return (
        f'<span class="lic-pill" style="background:{bg};color:{fg};'
        f'border:1px solid {border}66;">{html.escape(label)}</span>'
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
        '<div class="biocirv-hero-top">'
        '<span class="biocirv-eyebrow">BioCirV &middot; BioCircular Valley</span>'
        '<a class="biocirv-portal-link" href="https://biocirv.beamcircular.org" '
        'target="_blank" rel="noopener noreferrer">Data Portal &#8599;</a>'
        "</div>"
        '<h1 class="biocirv-title">BioCirV Knowledge Base</h1>'
        '<p class="biocirv-subtitle">'
        "Grounded hybrid retrieval and knowledge-graph synthesis for the San Joaquin Valley "
        "circular bioeconomy, agricultural residues, conversion pathways, and policy."
        "</p>"
        f"{kpis}"
        "</div>"
    )
