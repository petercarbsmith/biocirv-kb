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

from explore_state import bug_report_url

APP_CSS = """
<style>
  /* Tighten page chrome for presentation/demo screens */
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
  header[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: 0;
  }
  html,
  body,
  [data-testid="stAppViewContainer"],
  .stMarkdown p,
  .stMarkdown li,
  .stMarkdown h1,
  .stMarkdown h2,
  .stMarkdown h3,
  .stMarkdown h4,
  .stMarkdown td,
  .stMarkdown th,
  [data-testid="stChatMessageContent"] p,
  [data-testid="stChatMessageContent"] li,
  [data-testid="stChatMessageContent"] h1,
  [data-testid="stChatMessageContent"] h2,
  [data-testid="stChatMessageContent"] h3,
  [data-testid="stChatMessageContent"] h4,
  [data-testid="stStatusWidget"] p,
  [data-testid="stExpander"] summary p,
  button p,
  label,
  input,
  textarea {
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Text", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    color: #1c2b22;
  }
  code, pre, .stMarkdown code {
    font-family: ui-monospace, "SF Mono", Menlo, Monaco, Consolas, monospace !important;
  }
  [data-testid="stAppViewContainer"], .stApp {
    background-color: #f6f8f5 !important;
  }
  .block-container {
    padding-top: 1.1rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1240px;
  }

  /* Hide unused sidebar */
  section[data-testid="stSidebar"],
  [data-testid="stSidebarCollapsedControl"] {
    display: none !important;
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

  /* Editorial Hero Header (clean v4 look on off-white #f6f8f5) */
  .biocirv-hero {
    padding: 0.25rem 0 0.5rem 0;
    margin-bottom: 0.35rem;
  }
  .biocirv-hero-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 0.6rem;
  }
  .biocirv-brand {
    font-size: 1.02rem;
    font-weight: 700;
    color: #1c2b22;
    letter-spacing: -0.01em;
  }
  .biocirv-brand span {
    color: #2f6b3a;
  }
  .biocirv-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #3f621a;
  }
  .biocirv-hero-links {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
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
  .biocirv-portal-pill.disabled {
    font-size: 0.78rem;
    font-weight: 600;
    color: #717680;
    padding: 3px 10px;
    border-radius: 999px;
    background: #f2f4f7;
    border: 1px dashed #d5d7da;
    cursor: not-allowed;
  }
  .biocirv-about-grid {
    display: grid;
    grid-template-columns: 2fr 1fr;
    gap: 1rem;
    margin-top: 1.5rem;
  }
  @media (max-width: 900px) {
    .biocirv-about-grid {
      grid-template-columns: 1fr;
    }
  }
  .biocirv-about-card {
    background: #ffffff;
    border: 1px solid #e9eaeb;
    border-radius: 12px;
    padding: 1rem 1.2rem;
  }
  .biocirv-about-card h4 {
    margin: 0 0 0.45rem 0;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #3f621a;
  }
  .biocirv-about-card p {
    margin: 0 0 0.55rem 0;
    font-size: 0.88rem;
    color: #414651;
    line-height: 1.5;
  }
  .biocirv-about-card a {
    color: #3a556a;
    font-weight: 600;
    text-decoration: none;
  }
  .biocirv-about-card a:hover {
    text-decoration: underline;
  }

  /* Prominent BioCirV Ask Box */
  div[data-testid="stForm"] {
    background: #ffffff;
    border: 2px solid #2f6b3a !important;
    border-radius: 16px !important;
    padding: 0.9rem 1.1rem !important;
    box-shadow: 0 6px 24px rgba(47, 107, 58, 0.12);
  }
  div[data-testid="stForm"] button[kind="primaryFormSubmit"] {
    background: #2f6b3a !important;
    border-color: #2f6b3a !important;
  }
  div[data-testid="stForm"] textarea {
    font-size: 1.08rem !important;
    line-height: 1.45 !important;
    background: #ffffff !important;
  }

  /* Colored Theme Pill Chips */
  [class*="st-key-theme_chip_"] button {
    border-radius: 999px !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    padding: 0.42rem 0.9rem !important;
    border-width: 1.5px !important;
    justify-content: flex-start !important;
  }
  [class*="st-key-theme_chip_"] button p::before {
    content: "";
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 7px;
    vertical-align: middle;
  }
  .st-key-theme_chip_feedstock_supply button p::before { background: #669f2a; }
  .st-key-theme_chip_ag_logistics button p::before { background: #f38744; }
  .st-key-theme_chip_biomass_characterization button p::before { background: #16b364; }
  .st-key-theme_chip_conversion_bioprocessing button p::before { background: #36bffa; }
  .st-key-theme_chip_tea_lca_systems button p::before { background: #8b5cf6; }
  .st-key-theme_chip_policy_markets_infra button p::before { background: #ef4444; }
  .st-key-theme_chip_methods_reference button p::before { background: #14b8a6; }

  .st-key-theme_chip_feedstock_supply button[kind="primary"] { background: #669f2a !important; border-color: #669f2a !important; color: #fff !important; }
  .st-key-theme_chip_ag_logistics button[kind="primary"] { background: #f38744 !important; border-color: #f38744 !important; color: #fff !important; }
  .st-key-theme_chip_biomass_characterization button[kind="primary"] { background: #16b364 !important; border-color: #16b364 !important; color: #fff !important; }
  .st-key-theme_chip_conversion_bioprocessing button[kind="primary"] { background: #36bffa !important; border-color: #36bffa !important; color: #fff !important; }
  .st-key-theme_chip_tea_lca_systems button[kind="primary"] { background: #8b5cf6 !important; border-color: #8b5cf6 !important; color: #fff !important; }
  .st-key-theme_chip_policy_markets_infra button[kind="primary"] { background: #ef4444 !important; border-color: #ef4444 !important; color: #fff !important; }
  .st-key-theme_chip_methods_reference button[kind="primary"] { background: #14b8a6 !important; border-color: #14b8a6 !important; color: #fff !important; }
  [class*="st-key-theme_chip_"] button[kind="primary"] p::before { background: #ffffff !important; }
  .biocirv-hero h1.biocirv-title {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #1c2b22;
    margin: 0.35rem 0 0.4rem 0;
    padding: 0;
    line-height: 1.15;
  }
  .biocirv-hero p.biocirv-subtitle {
    font-size: 0.96rem;
    color: #5d6f64;
    max-width: 780px;
    margin: 0 0 0.95rem 0;
  }
  .kpi-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 1.75rem;
    margin-bottom: 0.65rem;
  }
  .kpi-chip {
    display: inline-flex;
    flex-direction: column;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #5d6f64;
  }
  .kpi-chip strong {
    font-size: 1.45rem;
    font-weight: 700;
    color: #1c2b22;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
  }

  /* Clean Tab Bar */
  div[data-testid="stTabs"] [data-testid="stTab"] {
    font-weight: 600;
    font-size: 0.9rem;
    padding: 0.55rem 1rem;
    color: #5d6f64;
  }
  div[data-testid="stTabs"] [data-testid="stTab"][data-selected] {
    color: #2f6b3a;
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
    border-color: #2f6b3a;
    background: #eef5ee;
    color: #181d27;
    box-shadow: 0 2px 8px rgba(58, 85, 106, 0.08);
  }
  div.stButton > button[kind="primary"] {
    background: #2f6b3a;
    border-color: #2f6b3a;
    color: #ffffff;
  }
  div.stButton > button[kind="primary"]:hover {
    background: #26592f;
    border-color: #26592f;
    color: #ffffff;
  }

  /* Chat Message Surfaces */
  div[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #e4eae5;
    border-radius: 14px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 1px 3px rgba(28, 43, 34, 0.04);
    overflow: visible !important;
  }
  div[data-testid="stChatMessage"] > div,
  div[data-testid="stChatMessageContent"],
  div[data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] {
    overflow: visible !important;
  }
  div[data-testid="stChatMessageContent"] p,
  div[data-testid="stChatMessageContent"] li {
    font-size: 0.95rem;
    line-height: 1.62;
    color: #1c2b22;
  }
  div[data-testid="stChatMessageContent"] h2,
  div[data-testid="stChatMessageContent"] h3,
  div[data-testid="stChatMessageContent"] h4 {
    color: #1c2b22;
    letter-spacing: -0.015em;
    margin-top: 0.9rem;
    margin-bottom: 0.35rem;
  }
  div[data-testid="stChatMessageAvatarCustom"] img {
    border-radius: 10px !important;
  }

  /* Inline Superscript Citations & CSS Hover Tooltips */
  .cit-ref {
    position: relative;
    display: inline-block;
    vertical-align: baseline;
    margin: 0 1px;
  }
  .cit-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 1.15rem;
    height: 1.15rem;
    padding: 0 0.28rem;
    border-radius: 999px;
    background: #eef5ee;
    color: #2f6b3a !important;
    border: 1px solid #b9d7bc;
    font-size: 0.68rem;
    font-weight: 700;
    line-height: 1;
    text-decoration: none !important;
    vertical-align: super;
    cursor: pointer;
    transition: background-color 0.14s ease, color 0.14s ease, border-color 0.14s ease;
  }
  .cit-ref:hover .cit-badge,
  .cit-badge:focus-visible {
    background: #2f6b3a;
    color: #ffffff !important;
    border-color: #2f6b3a;
    outline: none;
  }
  .cit-tooltip {
    visibility: hidden;
    opacity: 0;
    pointer-events: none;
    position: absolute;
    left: 0;
    bottom: calc(100% + 9px);
    transform: translateY(4px);
    width: min(320px, 72vw);
    background: #1c2b22;
    color: #f4f7f5;
    border: 1px solid #35503f;
    border-radius: 10px;
    padding: 0.6rem 0.72rem;
    box-shadow: 0 10px 28px rgba(16, 26, 20, 0.26);
    z-index: 9999;
    text-align: left;
    font-weight: 400;
    line-height: 1.42;
    transition: opacity 0.14s ease, transform 0.14s ease, visibility 0.14s ease;
  }
  .cit-tooltip::after {
    content: "";
    position: absolute;
    top: 100%;
    left: 10px;
    border-width: 6px 6px 0 6px;
    border-style: solid;
    border-color: #1c2b22 transparent transparent transparent;
  }
  .cit-ref:hover .cit-tooltip,
  .cit-ref:focus-within .cit-tooltip {
    visibility: visible;
    opacity: 1;
    transform: translateY(0);
  }
  .cit-tip-head {
    display: block;
    font-size: 0.78rem;
    font-weight: 600;
    color: #ffffff;
    margin-bottom: 0.22rem;
  }
  .cit-tip-num {
    color: #9be06a;
    font-weight: 700;
    margin-right: 3px;
  }
  .cit-tip-sec {
    display: block;
    font-size: 0.7rem;
    font-weight: 600;
    color: #b7d3be;
    margin-bottom: 0.25rem;
  }
  .cit-tip-body {
    display: block;
    font-size: 0.74rem;
    color: #e4ece6;
    font-style: normal;
  }

  /* Side-by-Side Sources & Evidence Rail */
  [data-testid="stHorizontalBlock"]:has(.ev-rail) {
    align-items: flex-start;
  }
  [data-testid="stColumn"]:has(.ev-rail) {
    position: sticky;
    top: 1rem;
    align-self: flex-start;
  }
  .ev-rail {
    background: #ffffff;
    border: 1px solid #e4eae5;
    border-radius: 14px;
    padding: 0.85rem 0.95rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 1px 3px rgba(28, 43, 34, 0.04);
    max-height: calc(100vh - 2.5rem);
    overflow-y: auto;
    overscroll-behavior: contain;
    scrollbar-width: thin;
  }
  @media (max-width: 768px) {
    [data-testid="stColumn"]:has(.ev-rail) {
      position: static;
    }
    .ev-rail {
      max-height: none;
      overflow-y: visible;
    }
  }
  .ev-rail-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 0.55rem;
    margin-bottom: 0.65rem;
    border-bottom: 1px solid #e9eee9;
  }
  .ev-rail-title {
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #2f6b3a;
  }
  .ev-rail-count {
    font-size: 0.74rem;
    color: #5d6f64;
    font-variant-numeric: tabular-nums;
  }
  .ev-card {
    background: #fafcfa;
    border: 1px solid #e6ece7;
    border-radius: 10px;
    padding: 0.65rem 0.75rem;
    margin-bottom: 0.55rem;
    scroll-margin-top: 1.5rem;
    transition: border-color 0.2s ease, box-shadow 0.2s ease, background-color 0.2s ease;
  }
  .ev-card:last-child {
    margin-bottom: 0;
  }
  .ev-card:target {
    border-color: #2f6b3a;
    background: #f3faf3;
    box-shadow: 0 0 0 3px rgba(47, 107, 58, 0.14);
  }
  .ev-card-head {
    display: flex;
    align-items: flex-start;
    gap: 0.48rem;
    margin-bottom: 0.28rem;
  }
  .ev-num {
    flex: 0 0 auto;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 1.35rem;
    height: 1.35rem;
    padding: 0 0.32rem;
    border-radius: 999px;
    background: #2f6b3a;
    color: #ffffff;
    font-size: 0.72rem;
    font-weight: 700;
    margin-top: 1px;
  }
  .ev-title {
    font-size: 0.84rem;
    font-weight: 600;
    color: #1c2b22;
    line-height: 1.35;
  }
  .ev-bib {
    font-size: 0.75rem;
    color: #4a5a50;
    line-height: 1.4;
    margin: 0.18rem 0 0.35rem 1.82rem;
  }
  .ev-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin: 0.22rem 0 0.42rem 1.82rem;
  }
  .ev-link {
    font-size: 0.74rem;
    font-weight: 600;
    color: #3a556a !important;
    text-decoration: none;
  }
  .ev-link:hover {
    text-decoration: underline;
    color: #2f6b3a !important;
  }
  .ev-passages {
    margin-left: 1.82rem;
    display: flex;
    flex-direction: column;
    gap: 0.32rem;
  }
  .ev-passage {
    background: #ffffff;
    border: 1px solid #e4eae5;
    border-radius: 8px;
    padding: 0.35rem 0.55rem;
  }
  .ev-passage summary {
    font-size: 0.74rem;
    font-weight: 600;
    color: #3a556a;
    cursor: pointer;
    list-style: none;
  }
  .ev-passage summary::-webkit-details-marker {
    display: none;
  }
  .ev-passage summary::before {
    content: "▸ ";
    color: #669f2a;
    font-size: 0.72rem;
  }
  .ev-passage[open] summary::before {
    content: "▾ ";
  }
  .ev-excerpt {
    font-size: 0.76rem;
    line-height: 1.48;
    color: #2f3d35;
    margin-top: 0.32rem;
    padding-top: 0.3rem;
    border-top: 1px solid #eef2ee;
  }
  .ev-excerpt-muted {
    color: #66756b;
    font-style: italic;
  }
  .ev-uncited {
    margin-top: 0.65rem;
    padding-top: 0.5rem;
    border-top: 1px dashed #dce4dd;
  }
  .ev-uncited summary {
    font-size: 0.75rem;
    font-weight: 600;
    color: #5d6f64;
    cursor: pointer;
  }
  .ev-uncited-list {
    margin-top: 0.45rem;
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
  }
  .ev-uncited-item {
    padding: 0.42rem 0.55rem;
    border-radius: 8px;
    background: #f8faf8;
    border: 1px solid #e9eee9;
  }
  .ev-uncited-title {
    font-size: 0.77rem;
    font-weight: 500;
    color: #394840;
    margin-bottom: 0.22rem;
  }
  .ev-uncited-item .ev-meta {
    margin: 0;
  }
  .ev-rail-placeholder {
    font-size: 0.78rem;
    color: #5d6f64;
    padding: 0.4rem 0;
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
    "aggregate": ("Knowledge Graph Summary", "#f0f5f8", "#3a556a", "#3a556a"),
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


def theme_pill_html(
    theme: str | None,
    *,
    label: str | None = None,
    color: str | None = None,
) -> str:
    """Render an HTML pill badge for a document theme, or empty string when untagged."""
    cleaned = (theme or "").strip()
    if not cleaned:
        return ""
    display = label or cleaned.replace("_", " ").title()
    accent = color if (color and color.startswith("#")) else "#2f6b3a"
    return (
        f'<span class="lic-pill" style="background:{accent}18;color:{accent};'
        f'border:1px solid {accent}55;margin-left:4px;">{html.escape(display)}</span>'
    )


def hero_header_html(
    status_data: dict[str, Any] | None = None,
    *,
    stats: list[tuple[str, int]] | None = None,
    bug_url: str | None = None,
) -> str:
    """Render the editorial top header with live corpus KPI chips and external links."""
    kpi_items = stats
    if kpi_items is None and status_data:
        kpi_items = [
            (label, int(status_data.get(key) or 0))
            for key, label in [
                ("documents", "Documents"),
                ("chunks", "Indexed Passages"),
                ("entities", "Knowledge Graph Entities"),
                ("communities", "Thematic Communities"),
            ]
            if int(status_data.get(key) or 0) > 0
        ]
    kpis = ""
    if kpi_items:
        chips = "".join(
            f'<div class="kpi-chip"><strong>{val:,}</strong> {html.escape(label)}</div>'
            for label, val in kpi_items
            if val > 0
        )
        if chips:
            kpis = f'<div class="kpi-strip">{chips}</div>'
    resolved_bug_url = html.escape(bug_url or bug_report_url(), quote=True)
    return (
        '<div class="biocirv-hero">'
        '<div class="biocirv-hero-top">'
        '<span class="biocirv-brand">BioCirV <span>Knowledge Base</span></span>'
        '<div class="biocirv-hero-links">'
        '<a class="biocirv-portal-link" href="https://calbioscape.org" '
        'target="_blank" rel="noopener noreferrer">Cal-Bioscape &#8599;</a>'
        f'<a class="biocirv-portal-link" href="{resolved_bug_url}" '
        'target="_blank" rel="noopener noreferrer">Report a bug &#8599;</a>'
        '<span class="biocirv-portal-pill disabled" aria-disabled="true" '
        'title="The data portal is not public yet">Data Portal &middot; Coming soon</span>'
        "</div>"
        "</div>"
        '<h1 class="biocirv-title">Search and explore California\'s circular bioeconomy.</h1>'
        '<p class="biocirv-subtitle">'
        "A cited, searchable knowledge base of peer-reviewed papers, national-lab protocols, "
        "and agency and county reports on agricultural residue valorization in the Central "
        "Valley. Every answer links back to numbered source passages."
        "</p>"
        f"{kpis}"
        "</div>"
    )


def about_footer_html() -> str:
    """Render the About BioCirV and Funded by Schmidt Sciences / VIFF footer cards."""
    return (
        '<div class="biocirv-about-grid">'
        '<div class="biocirv-about-card">'
        "<h4>About the BioCirV Project</h4>"
        "<p><strong>BioCircular Valley (BioCirV)</strong> is a regional effort to turn "
        "agricultural residues and food-processing byproducts in California's Northern San "
        "Joaquin Valley (San Joaquin, Stanislaus, and Merced counties) into biofuels, "
        "bio-based chemicals, and materials. It is co-led by BEAM Circular, Lawrence "
        "Berkeley National Laboratory, and UC Berkeley, with academic and industry partners.</p>"
        "<p>This knowledge base is the literature layer: the papers, protocols, and agency "
        "reports behind the project's work on feedstock supply, logistics, composition, "
        "conversion, and policy. "
        '<a href="https://biocirv.org" target="_blank" rel="noopener noreferrer">'
        "biocirv.org &#8599;</a> &middot; "
        '<a href="https://www.youtube.com/watch?v=Da__T61Y8lU" target="_blank" '
        'rel="noopener noreferrer">Watch project overview video &#8599;</a></p>'
        "</div>"
        '<div class="biocirv-about-card">'
        "<h4>Funded by</h4>"
        '<p style="font-size:1.05rem;font-weight:700;color:#181d27;margin-bottom:0.35rem;">'
        "Schmidt Sciences</p>"
        "<p>BioCirV is part of the <strong>Virtual Institute on Feedstocks of the Future "
        "(VIFF)</strong>, funded by Schmidt Sciences.</p>"
        '<p style="margin-bottom:0;">'
        '<a href="https://www.schmidtsciences.org/viff/" target="_blank" '
        'rel="noopener noreferrer">VIFF program &#8599;</a> &middot; '
        '<a href="https://www.schmidtsciences.org" target="_blank" '
        'rel="noopener noreferrer">schmidtsciences.org &#8599;</a></p>'
        "</div>"
        "</div>"
    )
