"""Grounded answer generation with inline citations.

The contract with users: every empirical claim in an answer is backed by a
numbered source the reader can check, and when the corpus does not contain the
answer, the answer says so instead of improvising. Two modes share that
provenance rule:

* ``strict`` keeps answers tightly extractive.
* ``synthesis`` allows cross-source comparisons and transparent unit
  conversions anchored to cited inputs, while naming uncovered gaps explicitly.

Both entry points share the same preparation (optional follow-up query
rewriting, scoped retrieval with optional per-document diversity, numbered
source assembly, and prompt rendering):

* :meth:`AnswerEngine.answer` returns the complete result.
* :meth:`AnswerEngine.answer_stream` yields typed events (retrieval progress,
  text deltas, citations, done) that the REST SSE endpoint and MCP tools
  translate directly.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from string import Template
from typing import Any

import structlog

from sci_rag.config import Settings, get_settings
from sci_rag.domain import AnswerMode, AnswerTuning, AudienceLevel, DomainProfile
from sci_rag.ingest.tokens import count_tokens
from sci_rag.llm import LLMClient, get_llm
from sci_rag.retrieve import RetrievalResult, RetrievalScope, Retriever
from sci_rag.retrieve.types import StageTrace

from .compress import SnippetCompressor
from .plan import (
    DEFAULT_REWRITE_TIMEOUT_S,
    ConversationTurn,
    normalize_history,
    rewrite_followup_query,
)

log = structlog.get_logger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")
_EXCERPT_ALLOWED_LICENSES = frozenset(
    {"public", "open_commercial", "open_noncommercial", "aggregate"}
)
_DEFAULT_EXCERPT_CHARS = 360


def _citation_excerpt(
    content: str | None,
    license_class: str | None,
    *,
    max_chars: int = _DEFAULT_EXCERPT_CHARS,
) -> str | None:
    """Return a clean, bounded passage excerpt only for redistribution-safe sources.

    Restricted and unknown license classes return None so verbatim chunk text
    is never emitted in citation payloads without explicit rights clearance.
    """
    if (license_class or "").strip().lower() not in _EXCERPT_ALLOWED_LICENSES:
        return None
    if not content:
        return None
    collapsed = " ".join(content.split())
    if not collapsed:
        return None
    if len(collapsed) <= max_chars:
        return collapsed
    cutoff = collapsed.rfind(" ", 0, max_chars)
    if cutoff < max_chars // 2:
        cutoff = max_chars
    return collapsed[:cutoff].rstrip(" ,;:") + "..."


#: Default output token budget for grounded answers. Reasoning models spend
#: output tokens on internal thinking before emitting visible text, so a 2048
#: cap can truncate multi-source answers mid-sentence.
DEFAULT_ANSWER_MAX_TOKENS = 8192

_FALLBACK_SYNTHESIS_TEMPLATE = Template(
    "You are an expert research analyst for this domain: $DOMAIN_NAME.\n\n"
    "Answer the user's question clearly and concisely using ONLY the numbered sources below. "
    "Cite every empirical claim inline by putting the source number in brackets, like [1] or "
    "[2][4], immediately after the claim it supports.\n\n"
    "Ground rules:\n"
    "- Whole-question refusal: if the sources do not contain the answer at all, say so plainly "
    "and say what IS covered instead. Never fill gaps from general knowledge.\n"
    "- Empirical facts are strictly source-bound: every measurement, range, percentage, yield, "
    "cost, emission factor, geographic total, protocol step, or regulatory rule must come from "
    "the numbered sources below and carry its bracketed citation.\n"
    "- Strict conversion and calculation discipline: only exact SI or US unit definitions (such "
    "as metric tonnes to short tons or hectares to acres) may come from general knowledge. Every "
    "physical, chemical, or domain factor (such as moisture basis, bulk density, heating value, "
    "carbon fraction, GWP, or regional acreage) must come from a cited source; if a required "
    "factor is missing, do not perform the calculation and note the missing factor under "
    'Evidence gaps. Mark every derived value with "(derived from [a], [b])" and show the formula '
    "and cited inputs.\n"
    "- No uncited mechanistic or causal leaps: compare reported results and trade-offs side by "
    "side across sources ([1], [3]), but only state a causal or mechanistic link between a "
    "property in one source and an outcome in another when a cited source states that mechanism. "
    "Otherwise phrase the potential connection as an open question under Evidence gaps.\n"
    "- Proportional depth: scale length to the question. For focused questions, aim for 2 to 4 "
    "concise paragraphs (or one short bullet list) covering the key cited findings without "
    "padding or repeating background. For broader multi-part or cross-pathway comparisons, let "
    "the answer breathe with short headings or a compact comparison table, while keeping each "
    "point tight and avoiding repetition.\n"
    "- Distinguish direct findings from synthesis and name gaps plainly: make clear what a "
    "source directly reports ([1]) versus what follows by combining cited figures. If sources "
    "disagree or use different system boundaries, state both and cite each. End with a brief "
    '"Evidence gaps" section (a few short bullets) whenever part of the question is not covered '
    "by the retrieved sources.\n\n"
    "$AUDIENCE_INSTRUCTIONS\n\n"
    "Sources:\n\n$SOURCES\n\nQuestion: $QUERY\n"
)


@dataclass
class SourceCitation:
    index: int
    kind: str  # "chunk" | "community"
    title: str
    citation: str | None
    license_class: str
    document_id: str | None
    chunk_id: str | None
    section_path: str | None
    cited: bool = False
    excerpt: str | None = None
    doi: str | None = None
    source_ref: str | None = None
    is_figure: bool = False
    figure_id: str | None = None
    figure_label: str | None = None
    page_number: int | None = None
    image_uri: str | None = None


@dataclass
class AnswerEvent:
    type: str  # retrieval_started | retrieval_done | compression_done | generation_started | delta | citations | done | error
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnswerResult:
    text: str
    sources: list[SourceCitation]
    retrieval: RetrievalResult
    model: str
    mode: AnswerMode = "strict"
    audience: AudienceLevel = "technical"
    standalone_query: str | None = None
    prompt_retrieval: RetrievalResult | None = None
    prompt_tokens_before: int = 0
    prompt_tokens_after: int = 0
    compression_failure_count: int = 0
    compression_dropped_count: int = 0

    @property
    def cited_sources(self) -> list[SourceCitation]:
        return [s for s in self.sources if s.cited]


class AnswerEngine:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        retriever: Retriever | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or Retriever(settings=self.settings)
        self.domain: DomainProfile = self.retriever.domain
        self._injected_llm = llm
        self._llm = llm
        self._rewrite_llm: LLMClient | None = llm

    def _resolve_llm(self, api_key_override: str | None = None) -> LLMClient:
        if api_key_override:
            # Bring-your-own-key: a per-request client that is never stored.
            return get_llm(self.settings, api_key_override=api_key_override)
        if self._llm is None:
            self._llm = get_llm(self.settings)
        return self._llm

    def _resolve_rewrite_llm(self, api_key_override: str | None = None) -> LLMClient | None:
        """Select a consistent client for follow-up rewriting without leaking server keys.

        When an override key is supplied, builds an ephemeral client from it so
        server credentials are never touched. Otherwise uses an injected test
        client if provided, or caches a dedicated ``extraction``-role client so
        caching ``self._llm`` on later answer calls never changes which model
        performs query rewriting.
        """
        if api_key_override:
            return get_llm(self.settings, api_key_override=api_key_override)
        if self._injected_llm is not None:
            return self._injected_llm
        if self._rewrite_llm is not None:
            return self._rewrite_llm
        if not self.settings.is_offline():
            self._rewrite_llm = get_llm(self.settings, role="extraction")
            return self._rewrite_llm
        return None

    def _answer_tuning(self) -> AnswerTuning:
        if self.domain is not None and getattr(self.domain, "config", None) is not None:
            return self.domain.config.answer
        return AnswerTuning()

    def resolve_params(
        self,
        *,
        mode: AnswerMode | None = None,
        limit: int | None = None,
        max_per_document: int | None = None,
    ) -> tuple[AnswerMode, int, int | None]:
        """Resolve effective ``(mode, limit, max_per_document)`` for a request.

        Budgets are looked up per mode so ``strict`` requests do not inherit a
        wider ``synthesis`` budget. Passing ``max_per_document=0`` explicitly
        disables any domain cap.
        """
        answer_cfg = self._answer_tuning()
        effective_mode: AnswerMode = mode if mode is not None else answer_cfg.mode
        mode_cfg = answer_cfg.tuning_for(effective_mode)
        effective_limit: int = limit if limit is not None else mode_cfg.top_k
        if max_per_document == 0:
            effective_cap: int | None = None
        elif max_per_document is not None:
            effective_cap = max_per_document
        else:
            effective_cap = mode_cfg.max_per_document
        return effective_mode, effective_limit, effective_cap

    def resolve_audience(self, audience: AudienceLevel | None = None) -> AudienceLevel:
        """Resolve effective reader technical level for a request."""
        if audience is not None:
            return audience
        return self._answer_tuning().audience

    async def answer(
        self,
        query: str,
        *,
        profile: str = "deep",
        limit: int | None = None,
        mode: AnswerMode | None = None,
        audience: AudienceLevel | None = None,
        max_per_document: int | None = None,
        history: Sequence[ConversationTurn] | None = None,
        scope: RetrievalScope | None = None,
        api_key_override: str | None = None,
        max_tokens: int = DEFAULT_ANSWER_MAX_TOKENS,
        include_compression: bool | None = None,
    ) -> AnswerResult:
        events = self.answer_stream(
            query,
            profile=profile,
            limit=limit,
            mode=mode,
            audience=audience,
            max_per_document=max_per_document,
            history=history,
            scope=scope,
            api_key_override=api_key_override,
            max_tokens=max_tokens,
            include_compression=include_compression,
        )
        text_parts: list[str] = []
        sources: list[SourceCitation] = []
        retrieval: RetrievalResult | None = None
        prompt_retrieval: RetrievalResult | None = None
        model = str(self.settings.model_spec_for("answer"))
        resolved_mode, _, _ = self.resolve_params(
            mode=mode, limit=limit, max_per_document=max_per_document
        )
        resolved_audience = self.resolve_audience(audience)
        standalone_query: str | None = None
        prompt_tokens_before = 0
        prompt_tokens_after = 0
        compression_failure_count = 0
        compression_dropped_count = 0
        async for event in events:
            if event.type == "delta":
                text_parts.append(event.data["text"])
            elif event.type == "retrieval_done":
                retrieval = event.data["_result"]
                if "standalone_query" in event.data:
                    standalone_query = event.data["standalone_query"]
            elif event.type == "generation_started":
                model = event.data["model"]
                resolved_mode = event.data.get("mode", resolved_mode)
                resolved_audience = event.data.get("audience", resolved_audience)
            elif event.type == "compression_done":
                prompt_retrieval = event.data["_result"]
                prompt_tokens_before = event.data["prompt_tokens_before"]
                prompt_tokens_after = event.data["prompt_tokens_after"]
                compression_failure_count = event.data["failure_count"]
                compression_dropped_count = event.data["dropped_count"]
            elif event.type == "citations":
                sources = event.data["_sources"]
            elif event.type == "error":
                raise RuntimeError(event.data.get("message", "answer generation failed"))
        assert retrieval is not None
        if prompt_retrieval is None:
            prompt_retrieval = retrieval
        return AnswerResult(
            text="".join(text_parts),
            sources=sources,
            retrieval=retrieval,
            model=model,
            mode=resolved_mode,
            audience=resolved_audience,
            standalone_query=standalone_query,
            prompt_retrieval=prompt_retrieval,
            prompt_tokens_before=prompt_tokens_before,
            prompt_tokens_after=prompt_tokens_after,
            compression_failure_count=compression_failure_count,
            compression_dropped_count=compression_dropped_count,
        )

    async def answer_stream(
        self,
        query: str,
        *,
        profile: str = "deep",
        limit: int | None = None,
        mode: AnswerMode | None = None,
        audience: AudienceLevel | None = None,
        max_per_document: int | None = None,
        history: Sequence[ConversationTurn] | None = None,
        scope: RetrievalScope | None = None,
        api_key_override: str | None = None,
        max_tokens: int = DEFAULT_ANSWER_MAX_TOKENS,
        include_compression: bool | None = None,
    ) -> AsyncIterator[AnswerEvent]:
        effective_mode, effective_limit, effective_cap = self.resolve_params(
            mode=mode, limit=limit, max_per_document=max_per_document
        )
        effective_audience = self.resolve_audience(audience)
        turns = normalize_history(history)

        yield AnswerEvent(
            type="retrieval_started",
            data={"profile": profile, "mode": effective_mode, "audience": effective_audience},
        )
        if scope is None:
            scope = RetrievalScope(exclude_retracted=True)

        retrieval_query = query
        standalone_query: str | None = None
        rewrite_trace: StageTrace | None = None
        if turns and not scope.denies_all():
            try:
                rewrite_llm = self._resolve_rewrite_llm(api_key_override)
            except Exception as exc:
                log.warning("query_rewrite_llm_unavailable", error=type(exc).__name__)
                rewrite_llm = None
                rewrite_trace = StageTrace(stage="query_rewrite", status="error")
            else:
                if rewrite_llm is None:
                    rewrite_trace = StageTrace(stage="query_rewrite", status="skipped")
                else:
                    rewrite_timeout = min(
                        DEFAULT_REWRITE_TIMEOUT_S, self.settings.provider_call_timeout_s
                    )
                    rewritten = await rewrite_followup_query(
                        rewrite_llm,
                        self.domain,
                        query,
                        turns=turns,
                        timeout_s=rewrite_timeout,
                    )
                    retrieval_query = rewritten.standalone_query
                    rewrite_trace = rewritten.trace
                    if rewrite_trace.status == "success":
                        standalone_query = retrieval_query

        retrieve_kwargs: dict[str, Any] = {
            "profile": profile,
            "limit": effective_limit,
            "scope": scope,
        }
        if effective_cap is not None:
            retrieve_kwargs["max_per_document"] = effective_cap
        raw_retrieval = await self.retriever.retrieve(retrieval_query, **retrieve_kwargs)
        traces = (
            [rewrite_trace, *raw_retrieval.traces]
            if rewrite_trace is not None
            else list(raw_retrieval.traces)
        )
        retrieval = RetrievalResult(
            items=list(raw_retrieval.items),
            traces=traces,
            profile=raw_retrieval.profile,
        )
        retrieval_done_data: dict[str, Any] = {
            "item_count": len(retrieval.items),
            "degraded_stages": retrieval.degraded_stages,
            "traces": [
                {
                    "stage": t.stage,
                    "status": t.status,
                    "duration_ms": t.duration_ms,
                    "candidates": t.candidate_count,
                }
                for t in retrieval.traces
            ],
            "_result": retrieval,
        }
        if standalone_query is not None:
            retrieval_done_data["standalone_query"] = standalone_query
        yield AnswerEvent(type="retrieval_done", data=retrieval_done_data)

        if not retrieval.items:
            # An empty corpus and a corpus nobody could reach are opposite
            # findings, and they used to read identically. On a live provider
            # slower than the stage budget every candidate-producing stage
            # times out, and reporting that as "no material" tells a reader
            # their knowledge base is empty when it is fine.
            timed_out = sorted(
                t.stage
                for t in retrieval.traces
                if t.status == "timeout" and t.stage != "query_rewrite"
            )
            if timed_out:
                text = (
                    f"Retrieval timed out before any evidence was collected "
                    f"({', '.join(timed_out)}), so I cannot give a grounded answer. "
                    "This is not a statement about the corpus. Raise "
                    "SCI_RAG_PROVIDER_CALL_TIMEOUT_S if a provider call is slow, or "
                    "SCI_RAG_DEEP_STAGE_TIMEOUT_S if the database stage is."
                )
                yield AnswerEvent(type="delta", data={"text": text})
                yield AnswerEvent(type="citations", data={"citations": [], "_sources": []})
                yield AnswerEvent(
                    type="done",
                    data={"finish_reason": "retrieval_timeout", "timed_out_stages": timed_out},
                )
                return
            if rewrite_trace is not None and rewrite_trace.status in (
                "timeout",
                "error",
                "skipped",
            ):
                text = (
                    "Could not resolve your follow-up question against prior conversation "
                    "context, and no matching evidence was found for the raw follow-up text. "
                    "Please restate your question in full."
                )
                yield AnswerEvent(type="delta", data={"text": text})
                yield AnswerEvent(type="citations", data={"citations": [], "_sources": []})
                yield AnswerEvent(
                    type="done",
                    data={"finish_reason": "followup_unresolved"},
                )
                return
            text = (
                "The knowledge base has no material matching this question within "
                "the allowed scope, so I cannot give a grounded answer."
            )
            yield AnswerEvent(type="delta", data={"text": text})
            yield AnswerEvent(type="citations", data={"citations": [], "_sources": []})
            yield AnswerEvent(type="done", data={"finish_reason": "no_sources"})
            return

        try:
            llm = self._resolve_llm(api_key_override)
        except Exception as exc:
            yield AnswerEvent(type="error", data={"code": "llm_unavailable", "message": str(exc)})
            return

        # Prior conversation turns are used ONLY during follow-up rewriting and
        # never injected into the answer prompt, so untrusted or previously
        # scoped assistant prose cannot reach generation without provenance.
        answer_query = retrieval_query
        raw_prompt = self._render_answer_prompt(
            answer_query, retrieval, mode=effective_mode, audience=effective_audience
        )
        prompt_retrieval = retrieval
        failures = 0
        dropped = 0
        compression_on = (
            include_compression
            if include_compression is not None
            else self.domain.config.compression.enabled
        )
        if compression_on:
            tuning = self.domain.config.compression
            compressed = await SnippetCompressor(self.domain, llm).compress(
                answer_query,
                retrieval.items,
                relevance_floor=tuning.relevance_floor,
                max_tokens_per_chunk=tuning.max_tokens_per_chunk,
            )
            prompt_retrieval = RetrievalResult(
                items=compressed.items,
                traces=retrieval.traces,
                profile=retrieval.profile,
            )
            failures = compressed.failure_count
            dropped = compressed.dropped_count

        prompt = self._render_answer_prompt(
            answer_query, prompt_retrieval, mode=effective_mode, audience=effective_audience
        )
        prompt_tokens_before = count_tokens(raw_prompt)
        prompt_tokens_after = count_tokens(prompt)
        yield AnswerEvent(
            type="compression_done",
            data={
                "enabled": compression_on,
                "source_count_before": len(retrieval.items),
                "source_count_after": len(prompt_retrieval.items),
                "failure_count": failures,
                "dropped_count": dropped,
                "prompt_tokens_before": prompt_tokens_before,
                "prompt_tokens_after": prompt_tokens_after,
                "_result": prompt_retrieval,
            },
        )

        if not prompt_retrieval.items:
            text = (
                "The retrieved material did not contain evidence relevant enough "
                "to this question, so I cannot give a grounded answer."
            )
            yield AnswerEvent(type="delta", data={"text": text})
            yield AnswerEvent(type="citations", data={"citations": [], "_sources": []})
            yield AnswerEvent(type="done", data={"finish_reason": "no_relevant_sources"})
            return

        sources = [
            SourceCitation(
                index=i,
                kind=item.kind,
                title=item.title,
                citation=item.citation,
                license_class=item.license_class,
                document_id=item.document_id,
                chunk_id=item.id if item.kind == "chunk" else None,
                section_path=item.section_path,
                excerpt=_citation_excerpt(item.content, item.license_class),
                doi=item.doi,
                source_ref=item.source_ref,
                is_figure=item.is_figure,
                figure_id=item.figure_id,
                figure_label=item.figure_label,
                page_number=item.page_number,
                image_uri=item.image_uri,
            )
            for i, item in enumerate(prompt_retrieval.items, start=1)
        ]
        model = llm.describe()
        yield AnswerEvent(
            type="generation_started",
            data={"model": model, "mode": effective_mode, "audience": effective_audience},
        )

        collected: list[str] = []
        try:
            async for delta in llm.stream(prompt, max_tokens=max_tokens):
                collected.append(delta)
                yield AnswerEvent(type="delta", data={"text": delta})
        except Exception as exc:
            # Full detail goes to the server log; the client gets the class
            # name only, since provider exception text can echo request
            # internals.
            log.warning("answer_generation_failed", error=type(exc).__name__, detail=str(exc)[:500])
            yield AnswerEvent(
                type="error",
                data={
                    "code": "generation_failed",
                    "message": f"{type(exc).__name__}: generation failed (see server logs)",
                },
            )
            return

        text = "".join(collected)
        cited_indices = {int(m) for m in _CITATION_RE.findall(text)}
        for source in sources:
            source.cited = source.index in cited_indices
        yield AnswerEvent(
            type="citations",
            data={
                "citations": [
                    {
                        "index": s.index,
                        "kind": s.kind,
                        "title": s.title,
                        "citation": s.citation,
                        "license_class": s.license_class,
                        "document_id": s.document_id,
                        "chunk_id": s.chunk_id,
                        "section_path": s.section_path,
                        "cited": s.cited,
                        "excerpt": s.excerpt,
                        "doi": s.doi,
                        "source_ref": s.source_ref,
                        "is_figure": s.is_figure,
                        "figure_id": s.figure_id,
                        "figure_label": s.figure_label,
                        "page_number": s.page_number,
                        "image_url": (
                            f"/v1/figures/{s.figure_id}/image"
                            if s.figure_id and s.image_uri
                            else None
                        ),
                    }
                    for s in sources
                ],
                "_sources": sources,
            },
        )
        yield AnswerEvent(type="done", data={"finish_reason": "stop"})

    def _render_answer_prompt(
        self,
        query: str,
        retrieval: RetrievalResult,
        *,
        mode: AnswerMode = "strict",
        audience: AudienceLevel | None = None,
    ) -> str:
        effective_audience = self.resolve_audience(audience)
        slots = {
            "DOMAIN_NAME": self.domain.name,
            "QUERY": query,
            "SOURCES": format_sources(retrieval),
            "AUDIENCE_INSTRUCTIONS": self._answer_tuning().audience_instructions_for(
                effective_audience
            ),
        }
        if mode == "synthesis":
            synthesis_path = self.domain.directory / "prompts" / "answer_synthesis.md"
            if synthesis_path.exists():
                return self.domain.render_prompt("answer_synthesis", **slots)
            return _FALLBACK_SYNTHESIS_TEMPLATE.substitute(**slots)
        return self.domain.render_prompt("answer", **slots)


def format_sources(retrieval: RetrievalResult) -> str:
    """The numbered source block shown to the answer model (and to the blind
    grounding judge, which must see exactly what the assistant saw)."""
    blocks: list[str] = []
    for i, item in enumerate(retrieval.items, start=1):
        header = f"[{i}] {item.title}"
        if item.section_path:
            header += f" ({item.section_path})"
        if item.is_figure:
            fig_tag = item.figure_label or "Figure"
            if item.page_number is not None:
                fig_tag += f", Page {item.page_number}"
            header += f" [{fig_tag}]"
        if item.kind == "community":
            header += " [knowledge graph overview]"
        if item.citation:
            header += f"\nCitation: {item.citation}"
        blocks.append(f"{header}\n{item.content}")
    return "\n\n---\n\n".join(blocks)
