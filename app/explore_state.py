"""Framework-free UI state helpers for the BioCirV Explore & Ask app."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping
from typing import Any
from urllib.parse import urlencode

MAX_QUERY_CHARS = 2000
PRIMARY_VIEW = "Explore & Ask"
CORPUS_VIEW = "Corpus Browser"
DEFAULT_REPO_URL = "https://github.com/petercarbsmith/biocirv-kb"
ASK_INPUT_KEY = "ask_input"
SCROLL_TO_ASK_KEY = "scroll_to_ask"
PREFILL_NOTICE_KEY = "prefill_notice"
_TRUTHY_FLAGS = frozenset({"1", "true", "yes", "on"})


def parse_bool_flag(raw: str | None, *, default: bool = False) -> bool:
    """Parse an environment or secret boolean flag, failing closed on empty/unknown values."""
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    return cleaned in _TRUTHY_FLAGS


def resolve_default_include_restricted(
    raw: str | None,
    *,
    demo_safe: bool = False,
) -> bool:
    """Resolve the initial restricted-scope default, always failing closed in Demo Safe Mode."""
    if demo_safe:
        return False
    return parse_bool_flag(raw, default=False)


def view_labels(*, demo_safe: bool = False) -> list[str]:
    """Return the top-level view labels; both views remain available in safe mode."""
    _ = demo_safe
    return [PRIMARY_VIEW, CORPUS_VIEW]


def normalize_prompt(prompt: str | None, *, max_chars: int = MAX_QUERY_CHARS) -> str | None:
    """Trim whitespace and enforce the API's query length limit."""
    if not prompt:
        return None
    cleaned = prompt.strip()
    if not cleaned:
        return None
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned or None


def queue_ask(
    state: MutableMapping[str, Any],
    prompt: str | None,
    *,
    tab: str | None = PRIMARY_VIEW,
    tab_key: str = "active_tab",
    max_chars: int = MAX_QUERY_CHARS,
) -> str | None:
    """Store a normalized prompt and optionally switch the active view key.

    Writes ``tab_key`` before ``pending_prompt`` so a Streamlit widget-instantiation
    error never leaves an orphaned prompt queued for a later rerun.
    """
    cleaned = normalize_prompt(prompt, max_chars=max_chars)
    if not cleaned:
        return None
    if tab is not None:
        state[tab_key] = tab
    state["pending_prompt"] = cleaned
    return cleaned


def on_theme_question(
    state: MutableMapping[str, Any],
    prompt: str | None,
    *,
    max_chars: int = MAX_QUERY_CHARS,
) -> str | None:
    """Queue an example question from the Explore view without mutating active_tab."""
    queued = queue_ask(state, prompt, tab=None, max_chars=max_chars)
    if queued:
        state[SCROLL_TO_ASK_KEY] = True
    return queued


def entity_starter_prompt(
    entity: str | None,
    *,
    max_chars: int = MAX_QUERY_CHARS,
) -> str | None:
    """Build a starter question for a Knowledge Graph entity."""
    cleaned = normalize_prompt(entity, max_chars=max_chars)
    if not cleaned:
        return None
    return normalize_prompt(
        f"What does the knowledge base say about {cleaned}?",
        max_chars=max_chars,
    )


def queue_prefill(
    state: MutableMapping[str, Any],
    prompt: str | None,
    *,
    entity: str | None = None,
    input_key: str = ASK_INPUT_KEY,
    scroll_key: str = SCROLL_TO_ASK_KEY,
    notice_key: str = PREFILL_NOTICE_KEY,
    max_chars: int = MAX_QUERY_CHARS,
) -> str | None:
    """Populate the ask input without auto-submitting, and cue a scroll back to the form."""
    cleaned = normalize_prompt(prompt, max_chars=max_chars)
    if not cleaned:
        return None
    state[input_key] = cleaned
    state[scroll_key] = True
    cleaned_entity = normalize_prompt(entity, max_chars=120) if entity else None
    if cleaned_entity:
        state[notice_key] = (
            f"Drafted starter question for '{cleaned_entity}'. Edit below and click Ask."
        )
    else:
        state[notice_key] = "Drafted starter question. Edit below and click Ask."
    return cleaned


def consume_scroll_to_ask(
    state: MutableMapping[str, Any],
    *,
    scroll_key: str = SCROLL_TO_ASK_KEY,
) -> bool:
    """Pop and return whether the page should scroll back to the ask form."""
    return bool(state.pop(scroll_key, False))


def consume_prefill_notice(
    state: MutableMapping[str, Any],
    *,
    notice_key: str = PREFILL_NOTICE_KEY,
) -> str | None:
    """Pop and return any one-shot notice explaining a prefilled starter prompt."""
    raw = state.pop(notice_key, None)
    return normalize_prompt(raw if isinstance(raw, str) else None)


def consume_pending_prompt(
    state: MutableMapping[str, Any],
    *,
    max_chars: int = MAX_QUERY_CHARS,
) -> str | None:
    """Pop and normalize any queued prompt from state."""
    raw = state.pop("pending_prompt", None)
    return normalize_prompt(raw if isinstance(raw, str) else None, max_chars=max_chars)


def doc_ask_allowed(doc: Mapping[str, Any], active_licenses: Iterable[str]) -> bool:
    """Return True only when the document's license class is in the active retrieval scope."""
    lic = str(doc.get("license_class") or "unknown").strip().lower()
    allowed = {str(x).strip().lower() for x in active_licenses}
    return lic in allowed


def doc_ask_state(
    doc: Mapping[str, Any],
    active_licenses: Iterable[str],
) -> tuple[bool, str]:
    """Return ``(allowed, explanation)`` for the Corpus Browser Ask button."""
    lic = str(doc.get("license_class") or "unknown").strip().lower()
    if doc_ask_allowed(doc, active_licenses):
        return True, "Queries the full scoped corpus for this document's findings."
    if lic == "restricted":
        return (
            False,
            "Disabled under Public & Open Access scope. Enable Institutional Scope under Scope & "
            "year filters to query restricted documents.",
        )
    return (
        False,
        f"Disabled because documents with '{lic}' rights are excluded from retrieval.",
    )


def finalize_assistant_message(
    *,
    full_text: str,
    citations: list[dict[str, Any]] | None = None,
    degraded_stages: list[str] | None = None,
    traces: list[dict[str, Any]] | None = None,
    profile: str | None = None,
    mode: str | None = None,
    audience: str | None = None,
    standalone_query: str | None = None,
    scope: dict[str, Any] | None = None,
    model: str | None = None,
    interrupted: bool = False,
    error_message: str | None = None,
) -> dict[str, Any]:
    """Build a consistent assistant history entry for completed or interrupted streams."""
    content = full_text
    if interrupted and not content:
        content = (
            f"*{error_message}*" if error_message else "*Interrupted before any text arrived.*"
        )
    return {
        "role": "assistant",
        "content": content,
        "citations": list(citations or []),
        "degraded": list(degraded_stages or []),
        "traces": list(traces or []),
        "profile": profile,
        "mode": mode,
        "audience": audience,
        "standalone_query": standalone_query,
        "scope": dict(scope) if isinstance(scope, dict) else None,
        "model": model,
        "interrupted": interrupted,
        "error_message": error_message,
    }


def bug_report_url(
    repo_url: str = DEFAULT_REPO_URL,
    *,
    mode: str | None = None,
) -> str:
    """Build a GitHub new-issue URL with a privacy-safe bug template (no query or doc text)."""
    env_line = f"BioCirV KB Streamlit Demo ({mode})" if mode else "BioCirV KB Streamlit Demo"
    body = (
        "## What happened?\n"
        "<!-- Describe the unexpected behavior or error message. -->\n\n"
        "## Expected behavior\n"
        "<!-- Describe what you expected to happen. -->\n\n"
        "## Steps to reproduce\n"
        "1. \n2. \n\n"
        "## Environment\n"
        f"- Surface: {env_line}\n"
    )
    params = urlencode({"labels": "bug", "title": "[Bug]: ", "body": body})
    return f"{repo_url.rstrip('/')}/issues/new?{params}"


def filter_corpus_documents(
    docs: list[dict[str, Any]],
    *,
    query: str = "",
    license_filter: str = "All",
    theme_filter: str = "All",
    year_min: int | None = None,
    year_max: int | None = None,
    theme_labels: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Filter corpus catalog rows by text query, theme, license class, and publication year."""
    q = query.strip().lower()
    labels = theme_labels or {}
    out: list[dict[str, Any]] = []
    for doc in docs:
        if license_filter != "All" and doc.get("license_class") != license_filter:
            continue
        doc_theme = str(doc.get("theme") or "").strip()
        if theme_filter == "__untagged__":
            if doc_theme:
                continue
        elif theme_filter != "All" and doc_theme != theme_filter:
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
                    doc_theme,
                    labels.get(doc_theme, ""),
                ]
            ).lower()
            if q not in haystack:
                continue
        out.append(doc)
    return out
