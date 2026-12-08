"""HTTP and SSE client for the BioCirV Knowledge Base REST API.

Kept free of Streamlit imports so SSE event parsing, mid-stream error recovery,
and citation/license formatting can be unit-tested offline.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

OPEN_LICENSE_CLASSES: tuple[str, ...] = (
    "public",
    "open_commercial",
    "open_noncommercial",
)

ALL_DEMO_LICENSE_CLASSES: tuple[str, ...] = (
    "public",
    "open_commercial",
    "open_noncommercial",
    "restricted",
)

LICENSE_BADGES: dict[str, tuple[str, str]] = {
    "public": ("Public Domain / Agency", "#10b981"),
    "open_commercial": ("Open Access (CC BY)", "#22c55e"),
    "open_noncommercial": ("Open Access (NC)", "#06b6d4"),
    "aggregate": ("Knowledge Graph Summary", "#3a556a"),
    "restricted": ("Institutional / Restricted", "#f59e0b"),
    "unknown": ("Rights Unverified", "#94a3b8"),
}

_ERROR_MESSAGES = {
    401: "This app is not authorized to reach the knowledge base. Please contact the BioCirV team.",
    403: "This app is not authorized to reach the knowledge base. Please contact the BioCirV team.",
    422: "Your question could not be processed. Try rephrasing it.",
    429: "Too many requests in a short window. Please wait a moment and try again.",
}

_TIMEOUT_MESSAGE = (
    "This question took too long to answer. Try 'Quick' mode or a more specific question."
)

_SERVER_ERROR_MESSAGE = (
    "The knowledge base is temporarily unavailable. Please try again in a moment."
)

INTERRUPTED_WARNING = (
    "Answer generation was interrupted before completion. "
    "The partial text above may be incomplete and citations could not be attached."
)

DEGRADED_WARNING = (
    "One or more retrieval layers degraded or timed out. "
    "Results are grounded in the layers that succeeded but may be incomplete."
)


def translate_error(exc: Exception) -> str:
    """Return a tester-friendly error string for any exception from the API."""
    if isinstance(exc, httpx.TimeoutException):
        return _TIMEOUT_MESSAGE
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in _ERROR_MESSAGES:
            return _ERROR_MESSAGES[code]
        return _SERVER_ERROR_MESSAGE
    return _SERVER_ERROR_MESSAGE


def format_license_badge(license_class: str | None) -> str:
    """Return a compact markdown badge label for a document license class."""
    key = (license_class or "unknown").strip().lower()
    label, _color = LICENSE_BADGES.get(key, ("Rights Unverified", "#94a3b8"))
    return f"`{label}`"


def citation_url(citation: dict[str, Any]) -> str | None:
    """Resolve an official publisher/DOI or agency URL for a citation or document."""
    doi = citation.get("doi")
    if isinstance(doi, str) and doi.strip():
        clean = doi.strip()
        if clean.startswith(("http://", "https://")):
            return clean
        return f"https://doi.org/{clean}"
    for key in ("url", "source_ref"):
        val = citation.get(key)
        if isinstance(val, str) and val.strip().startswith(("http://", "https://")):
            return val.strip()
    return None


def render_citation_line(idx: int, citation: dict[str, Any]) -> str:
    """Format a single citation with numbered label, license badge, and official link."""
    title = citation.get("title") or "Untitled"
    formatted = citation.get("formatted_citation") or citation.get("citation")
    badge = format_license_badge(citation.get("license_class"))
    url = citation_url(citation)

    if isinstance(formatted, str) and formatted.strip():
        body = formatted.strip()
    else:
        authors = citation.get("authors") or []
        year = citation.get("publication_year") or citation.get("year")
        parts: list[str] = []
        if authors:
            author_str = ", ".join(authors[:3])
            if len(authors) > 3:
                author_str += " et al."
            parts.append(author_str)
        if year:
            parts.append(f"({year})")
        parts.append(f"*{title}*")
        body = " ".join(parts)

    section = citation.get("section_path")
    sec_tag = f" · `{section.strip()}`" if isinstance(section, str) and section.strip() else ""
    link = f" · [Open source]({url})" if url else ""
    context_tag = " · `Retrieved context`" if citation.get("cited") is False else ""
    return f"**[{idx}]** {body}  \n{badge}{sec_tag}{context_tag}{link}"


def parse_sse_lines(lines: Iterable[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Parse Server-Sent Events lines into ``(event_name, payload_dict)`` pairs."""
    event_name = "message"
    data_lines: list[str] = []

    def _flush() -> tuple[str, dict[str, Any]] | None:
        nonlocal event_name, data_lines
        if not data_lines:
            event_name = "message"
            return None
        raw = "\n".join(data_lines)
        name = event_name
        event_name = "message"
        data_lines = []
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        if not isinstance(parsed, dict):
            parsed = {"value": parsed}
        return name, parsed

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line:
            emitted = _flush()
            if emitted is not None:
                yield emitted
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[len("event:") :].strip() or "message"
        elif line.startswith("data:"):
            val = line[len("data:") :]
            data_lines.append(val[1:] if val.startswith(" ") else val)

    emitted = _flush()
    if emitted is not None:
        yield emitted


def trace_hit_count(stage: dict[str, Any]) -> int:
    """Return the candidate count from either SSE (``candidates``) or JSON (``candidate_count``)."""
    for key in ("candidates", "candidate_count", "item_count", "count"):
        val = stage.get(key)
        if isinstance(val, int):
            return val
    return 0


_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422, 429})


@dataclass
class StreamResult:
    """Side-channel metadata captured while streaming answer text deltas."""

    text_parts: list[str] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)
    degraded_stages: list[str] = field(default_factory=list)
    profile: str | None = None
    mode: str | None = None
    audience: str | None = None
    standalone_query: str | None = None
    model: str | None = None
    finish_reason: str | None = None
    completed: bool = False
    interrupted: bool = False
    retryable: bool = True
    error_message: str | None = None

    @property
    def full_text(self) -> str:
        return "".join(self.text_parts)


def _headers(api_key: str) -> dict[str, str]:
    return {"X-API-Key": api_key}


MAX_FIGURE_IMAGE_BYTES = 10 * 1024 * 1024


def resolve_figure_image_url(api_url: str, image_url: str | None) -> str | None:
    """Resolve a figure image URL against ``api_url``, rejecting cross-origin or non-figure paths.

    Keeping fetches restricted to ``api_url`` under ``/v1/figures/`` ensures ``X-API-Key``
    is never forwarded to an arbitrary external host or non-figure API endpoint.
    """
    if not isinstance(image_url, str):
        return None
    cleaned = image_url.strip()
    if not cleaned:
        return None
    base = api_url.rstrip("/")
    if cleaned.startswith("/") and not cleaned.startswith("//"):
        candidate = f"{base}{cleaned}"
    else:
        candidate = cleaned
    parsed_target = urlparse(candidate)
    parsed_base = urlparse(base)
    if (
        parsed_target.scheme not in {"http", "https"}
        or parsed_target.scheme != parsed_base.scheme
        or parsed_target.netloc != parsed_base.netloc
    ):
        return None
    path = parsed_target.path or ""
    if not path.startswith("/v1/figures/") or ".." in path.split("/"):
        return None
    return candidate


def fetch_figure_image(
    api_url: str,
    api_key: str,
    image_url: str | None,
    *,
    license_classes: Iterable[str] | None = None,
    timeout: float = 15.0,
    max_bytes: int = MAX_FIGURE_IMAGE_BYTES,
) -> bytes:
    """Fetch authenticated figure image bytes from the API, raising on invalid or failed responses.

    Raises so callers using ``st.cache_data`` never cache transient failures.
    """
    resolved = resolve_figure_image_url(api_url, image_url)
    if not resolved:
        raise ValueError("Invalid or disallowed figure image URL.")
    params: list[tuple[str, str]] = [
        ("license_classes", str(lc).strip()) for lc in (license_classes or ()) if str(lc).strip()
    ]
    resp = httpx.get(resolved, headers=_headers(api_key), params=params or None, timeout=timeout)
    resp.raise_for_status()
    content_type = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if not content_type.startswith("image/"):
        raise ValueError(f"Unexpected figure content-type: {content_type or 'missing'}")
    data = resp.content
    if not data:
        raise ValueError("Empty figure image response.")
    if len(data) > max_bytes:
        raise ValueError(f"Figure image exceeds {max_bytes} byte limit.")
    return data


def _scope_compatible(
    message_scope: dict[str, Any] | None,
    *,
    current_license_classes: list[str] | None,
    current_year_min: int | None,
    current_year_max: int | None,
) -> bool:
    """Return True only when a prior turn's scope is no broader than the current scope.

    Prevents a turn answered under restricted or wider-date scope from leaking
    into follow-up rewriting after the user narrows rights or year filters.
    """
    if current_license_classes is None and current_year_min is None and current_year_max is None:
        return True
    if not isinstance(message_scope, dict):
        return False

    if current_license_classes is not None:
        msg_licenses = message_scope.get("license_classes")
        if not isinstance(msg_licenses, list):
            return False
        allowed_now = {lc.strip().lower() for lc in current_license_classes}
        used_then = {str(lc).strip().lower() for lc in msg_licenses}
        if not used_then.issubset(allowed_now):
            return False

    msg_ymin = message_scope.get("year_min")
    msg_ymax = message_scope.get("year_max")
    if current_year_min is not None and (msg_ymin is None or msg_ymin < current_year_min):
        return False
    return not (current_year_max is not None and (msg_ymax is None or msg_ymax > current_year_max))


def build_history_payload(
    messages: list[dict[str, Any]],
    *,
    max_turns: int = 6,
    current_license_classes: list[str] | None = None,
    current_year_min: int | None = None,
    current_year_max: int | None = None,
) -> list[dict[str, str]]:
    """Extract the most recent completed chat turns compatible with the current scope."""
    turns: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("interrupted"):
            continue
        if not _scope_compatible(
            msg.get("scope"),
            current_license_classes=current_license_classes,
            current_year_min=current_year_min,
            current_year_max=current_year_max,
        ):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            turns.append({"role": role, "content": content.strip()[:2000]})
    return turns[-max_turns:]


def build_answer_payload(
    *,
    query: str,
    profile: str,
    top_k: int | None = None,
    mode: str | None = None,
    audience: str | None = None,
    max_per_document: int | None = None,
    history: list[dict[str, str]] | None = None,
    stream: bool = True,
    year_min: int | None = None,
    year_max: int | None = None,
    license_classes: list[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "query": query,
        "profile": profile,
        "top_k": top_k,
        "mode": mode,
        "audience": audience,
        "max_per_document": max_per_document,
        "history": history if history else None,
        "stream": stream,
        "year_min": year_min,
        "year_max": year_max,
        "license_classes": license_classes,
    }
    return {k: v for k, v in payload.items() if v is not None}


def stream_answer_deltas(
    *,
    api_url: str,
    api_key: str,
    payload: dict[str, Any],
    result: StreamResult,
    on_status: Callable[[str], None] | None = None,
    timeout: float = 120.0,
) -> Iterator[str]:
    """Yield text deltas from ``POST /v1/answer`` SSE while populating ``result``.

    Handles the mid-stream ``error`` event (where the server emits zero or more
    ``delta`` events followed by ``error`` with no ``citations`` or ``done``)
    and transport failures without raising an unhandled exception out of
    ``st.write_stream``.
    """
    url = f"{api_url.rstrip('/')}/v1/answer"
    headers = {**_headers(api_key), "Accept": "text/event-stream"}

    try:
        with httpx.stream("POST", url, json=payload, headers=headers, timeout=timeout) as resp:
            resp.raise_for_status()
            for event_name, data in parse_sse_lines(resp.iter_lines()):
                if event_name == "retrieval_started":
                    result.profile = data.get("profile") or result.profile
                    result.mode = data.get("mode") or result.mode
                    result.audience = data.get("audience") or result.audience
                    if on_status:
                        on_status(f"Searching knowledge base ({result.profile or 'auto'})...")
                elif event_name == "retrieval_done":
                    result.degraded_stages = list(data.get("degraded_stages") or [])
                    result.traces = list(data.get("traces") or [])
                    sq = data.get("standalone_query")
                    if isinstance(sq, str) and sq.strip():
                        result.standalone_query = sq.strip()
                    count = data.get("item_count", 0)
                    if on_status:
                        on_status(f"Found {count} grounded passage(s); drafting answer...")
                elif event_name == "generation_started":
                    result.model = data.get("model")
                    result.mode = data.get("mode") or result.mode
                    result.audience = data.get("audience") or result.audience
                    if on_status:
                        on_status("Streaming cited answer...")
                elif event_name == "delta":
                    chunk = data.get("text")
                    if isinstance(chunk, str) and chunk:
                        result.text_parts.append(chunk)
                        yield chunk
                elif event_name == "citations":
                    result.citations = list(data.get("citations") or [])
                elif event_name == "done":
                    result.finish_reason = data.get("finish_reason")
                    result.completed = True
                elif event_name == "error":
                    result.interrupted = True
                    result.retryable = False
                    msg = data.get("message") or "Answer generation failed."
                    result.error_message = str(msg)
                    return

        if not result.completed and not result.interrupted:
            # Connection closed prematurely without a done event.
            result.interrupted = True
            result.retryable = True
            result.error_message = _SERVER_ERROR_MESSAGE
    except httpx.HTTPStatusError as exc:
        result.interrupted = True
        result.retryable = exc.response.status_code not in _NON_RETRYABLE_STATUS_CODES
        result.error_message = translate_error(exc)
    except Exception as exc:
        result.interrupted = True
        result.retryable = True
        result.error_message = translate_error(exc)


def call_answer_sync(
    *,
    api_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Call ``POST /v1/answer`` with ``stream: false`` and return JSON."""
    sync_payload = {**payload, "stream": False}
    response = httpx.post(
        f"{api_url.rstrip('/')}/v1/answer",
        json=sync_payload,
        headers=_headers(api_key),
        timeout=timeout,
    )
    response.raise_for_status()
    return dict(response.json())


def fetch_status(api_url: str, api_key: str, *, timeout: float = 15.0) -> dict[str, Any]:
    response = httpx.get(
        f"{api_url.rstrip('/')}/v1/status",
        headers=_headers(api_key),
        timeout=timeout,
    )
    response.raise_for_status()
    return dict(response.json())


def fetch_all_documents(
    api_url: str,
    api_key: str,
    *,
    page_size: int = 100,
    timeout: float = 20.0,
) -> list[dict[str, Any]]:
    """Fetch the full document catalog across paginated ``GET /v1/documents`` calls."""
    docs: list[dict[str, Any]] = []
    page = 1
    while True:
        response = httpx.get(
            f"{api_url.rstrip('/')}/v1/documents",
            params={"page": page, "page_size": page_size},
            headers=_headers(api_key),
            timeout=timeout,
        )
        response.raise_for_status()
        body = response.json()
        batch = list(body.get("documents") or [])
        docs.extend(batch)
        total = int(body.get("total") or len(docs))
        if len(docs) >= total or not batch:
            break
        page += 1
    return docs


def fetch_document_detail(
    api_url: str,
    api_key: str,
    document_id: str,
    *,
    license_classes: list[str] | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Fetch one document's metadata and license-gated chunk previews."""
    params: dict[str, Any] = {}
    if license_classes is not None:
        params["license_classes"] = ",".join(license_classes)
    response = httpx.get(
        f"{api_url.rstrip('/')}/v1/documents/{document_id}",
        params=params,
        headers=_headers(api_key),
        timeout=timeout,
    )
    response.raise_for_status()
    return dict(response.json())
