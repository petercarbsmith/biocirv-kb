"""Follow-up query rewriting for multi-turn chat sessions.

Single-turn calls and evaluation runs never invoke this path. When a caller
supplies ``history`` (for example, turn two of a chat session),
:func:`rewrite_followup_query` resolves pronouns like "that pathway" into a
standalone retrieval query before search.

Prior turns are used **only** for the rewrite step and are never passed into
the answer generation prompt, so untrusted or previously scoped assistant text
cannot enter answer generation without passing through scoped retrieval.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from string import Template
from typing import Literal

import structlog

from sci_rag.domain import DomainProfile
from sci_rag.llm import LLMClient
from sci_rag.retrieve.fusion import diversify_items
from sci_rag.retrieve.types import StageTrace

log = structlog.get_logger(__name__)

TurnRole = Literal["user", "assistant"]

MAX_HISTORY_TURNS = 8
MAX_TURN_CHARS = 2000
MAX_REWRITE_CHARS = 500
DEFAULT_REWRITE_TIMEOUT_S = 8.0

# Strips bracketed citation markers ([1], [1, 3], [2-4], [^5], full-width CJK brackets)
# from both user and assistant turns before follow-up rewriting.
_INLINE_CITATION_RE = re.compile(r"\s*(?:\[\s*\^?\d+(?:\s*[-,\u2013]\s*\d+)*\s*\]|\u3010\d+\u3011)")
_NUMERIC_TOKEN_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?%?")

FALLBACK_QUERY_REWRITE_TEMPLATE = Template(
    "You rewrite follow-up chat questions into standalone search queries for $DOMAIN_NAME.\n\n"
    "Given the prior conversation and latest question, return JSON only:\n"
    '{"standalone_query": "..."}\n\n'
    "Rules:\n"
    "- Carry over only the subject (materials, pathways, places, policies, time frames). "
    "Never copy numbers, measurements, or empirical claims from Assistant turns.\n"
    "- Never answer the question or invent facts.\n\n"
    "Prior conversation:\n$HISTORY\n\n"
    "Latest question:\n$QUERY\n"
)


@dataclass(frozen=True)
class ConversationTurn:
    """One prior exchange used only to resolve follow-up intent."""

    role: TurnRole
    content: str


@dataclass(frozen=True)
class RewriteResult:
    """Validated standalone search query plus its content-free stage trace."""

    standalone_query: str
    trace: StageTrace


def normalize_history(history: Sequence[ConversationTurn] | None) -> list[ConversationTurn]:
    """Bound and sanitize prior conversation turns for follow-up rewriting."""
    if not history:
        return []
    cleaned: list[ConversationTurn] = []
    for turn in history:
        if turn.role not in ("user", "assistant"):
            continue
        text = _INLINE_CITATION_RE.sub("", turn.content).strip()
        if text:
            cleaned.append(ConversationTurn(role=turn.role, content=text[:MAX_TURN_CHARS]))
    return cleaned[-MAX_HISTORY_TURNS:]


def format_history_block(turns: Sequence[ConversationTurn]) -> str:
    """Format normalized turns for the query-rewrite prompt."""
    if not turns:
        return "(none)"
    return "\n".join(
        f"{'User' if turn.role == 'user' else 'Assistant'}: {turn.content}" for turn in turns
    )


def _render_rewrite_prompt(
    domain: DomainProfile, *, query: str, turns: Sequence[ConversationTurn]
) -> str:
    slots = {
        "DOMAIN_NAME": domain.name,
        "HISTORY": format_history_block(turns),
        "QUERY": query,
    }
    prompt_path = domain.directory / "prompts" / "query_rewrite.md"
    if prompt_path.exists():
        return domain.render_prompt("query_rewrite", **slots)
    return FALLBACK_QUERY_REWRITE_TEMPLATE.substitute(**slots)


def _numeric_tokens(text: str) -> set[str]:
    """Extract normalized numeric tokens so assistant-only numbers cannot enter rewrites."""
    return {tok.replace(",", "").rstrip("%") for tok in _NUMERIC_TOKEN_RE.findall(text)}


def _has_untrusted_numeric_tokens(
    standalone: str, query: str, turns: Sequence[ConversationTurn]
) -> bool:
    """Return True if ``standalone`` introduces a number absent from the query and user turns."""
    allowed = _numeric_tokens(query)
    for turn in turns:
        if turn.role == "user":
            allowed |= _numeric_tokens(turn.content)
    return bool(_numeric_tokens(standalone) - allowed)


async def rewrite_followup_query(
    llm: LLMClient,
    domain: DomainProfile,
    query: str,
    *,
    turns: Sequence[ConversationTurn],
    timeout_s: float = DEFAULT_REWRITE_TIMEOUT_S,
) -> RewriteResult:
    """Resolve follow-up references into a standalone retrieval query.

    Any timeout, provider error, malformed JSON, or numeric token copied from
    an assistant turn degrades visibly in the returned
    :class:`~sci_rag.retrieve.types.StageTrace` and falls back to ``query``
    untouched. Logs record only exception class names so prior conversation
    text cannot leak into logs through provider error payloads.
    """
    prompt = _render_rewrite_prompt(domain, query=query, turns=turns)
    start = time.monotonic()
    try:
        payload = await asyncio.wait_for(llm.generate_json(prompt, max_tokens=256), timeout_s)
        if not isinstance(payload, dict):
            raise ValueError("query_rewrite output must be a JSON object")
        raw = payload.get("standalone_query")
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("query_rewrite missing non-empty standalone_query")
        standalone = raw.strip()[:MAX_REWRITE_CHARS]
        if _has_untrusted_numeric_tokens(standalone, query, turns):
            raise ValueError("query_rewrite introduced numeric token absent from user turns")
        duration_ms = int((time.monotonic() - start) * 1000)
        return RewriteResult(
            standalone_query=standalone,
            trace=StageTrace(
                stage="query_rewrite",
                status="success",
                duration_ms=duration_ms,
                candidate_count=1,
            ),
        )
    except TimeoutError:
        duration_ms = int((time.monotonic() - start) * 1000)
        log.warning("query_rewrite_timeout", timeout_s=timeout_s)
        return RewriteResult(
            standalone_query=query,
            trace=StageTrace(
                stage="query_rewrite",
                status="timeout",
                duration_ms=duration_ms,
                candidate_count=0,
            ),
        )
    except Exception as exc:
        duration_ms = int((time.monotonic() - start) * 1000)
        log.warning("query_rewrite_error", error=type(exc).__name__)
        return RewriteResult(
            standalone_query=query,
            trace=StageTrace(
                stage="query_rewrite",
                status="error",
                duration_ms=duration_ms,
                candidate_count=0,
            ),
        )


__all__ = [
    "DEFAULT_REWRITE_TIMEOUT_S",
    "MAX_HISTORY_TURNS",
    "MAX_REWRITE_CHARS",
    "MAX_TURN_CHARS",
    "ConversationTurn",
    "RewriteResult",
    "diversify_items",
    "format_history_block",
    "normalize_history",
    "rewrite_followup_query",
]
