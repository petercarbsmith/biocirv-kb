---
title: "ADR 0012: Grounded synthesis mode, per-document diversity, and follow-up rewriting"
description: Why the answer engine exposes strict and synthesis modes with per-mode budgets, deterministic retrieval diversity, and rewrite-only chat history while keeping the blind grounding judge unchanged.
---

# ADR 0012: Grounded synthesis mode, per-document diversity, and follow-up rewriting

Sci RAG Kit separates strict factual provenance from extractive brevity by offering two explicit answer modes (`strict` and `synthesis`) with per-mode retrieval budgets, a deterministic per-document diversity step inside `Retriever`, and rewrite-only follow-up resolution, while holding the blind grounding judge constant.

**Status:** accepted

## Context

The original answer prompt (`domain/prompts/answer.md`) served single-fact verification questions well: it requested a few tight, cited sentences and forbade extrapolating beyond any retrieved chunk. When applied to multi-document practitioner questions in real deployments, three distinct failure modes surfaced:

1. **Extractive clipping.** Multi-part comparison questions drew terse refusals or fragmented summaries because the prompt treated cross-source comparison and unit conversion the same as ungrounded invention.
2. **Single-document crowding.** A long report or life-cycle assessment often filled four to six of the top eight fused chunks, pushing relevant comparison papers out of the prompt pool even when those papers ranked right behind it.
3. **Stateless chat follow-ups.** Interactive web clients send each user message independently, so turn-two follow-ups ("What about the second feedstock?") hit retrieval without their subject.

At the same time, collaborators auditing outputs and downstream agents consuming citations need deterministic single-turn retrieval, hard provenance for every empirical claim, strict scope boundaries across turns, and a stable blind grounding metric across runs.

## Decision

Extend `Retriever`, `AnswerEngine`, `RagService`, CLI, REST (`POST /v1/query`, `POST /v1/answer`), MCP (`search_corpus`, `answer_question`), and the evaluation harness with four composable controls under `DomainConfig.answer`:

* **Two explicit answer modes (`strict` and `synthesis`) with per-mode budgets.** `AnswerTuning` carries `mode` (schema default `strict`) plus independent `strict` and `synthesis` sub-configs (`top_k` default `8`, `max_per_document` default unset). Keeping budgets per mode ensures a `strict` request never inherits a wider `synthesis` pool silently. `strict` renders `domain/prompts/answer.md` unchanged; `synthesis` renders `domain/prompts/answer_synthesis.md` (with a built-in fallback if absent), requiring cited sources for all empirical figures and physical conversion factors, allowing only exact SI or US unit definitions from general knowledge, marking derived values `(derived from [a], [b])`, requiring cited sources for causal claims, and preserving whole-question refusals.
* **Keep `judge_grounding.md` and `judge_correctness.md` unchanged, and stamp full config in eval reports.** Both modes are graded against the same blind rubric. `sci-rag eval answers` writes resolved `{mode, top_k, max_per_document, max_tokens, compression}` into report `config` and records `mode` on each record; `sci-rag eval diff` warns explicitly whenever compared reports differ in answer configuration.
* **Deterministic per-document diversity inside `Retriever` (`max_per_document`).** `Retriever.retrieve` accepts `max_per_document` (`0` disables any domain cap) and runs a two-pass deterministic filter (`diversify_items`) over a wider scoped pool (`max(limit, min(50, limit * 2))`), emitting a content-free `StageTrace(stage="diversify")` whenever active. Exposing the option on `/v1/query`, MCP `search_corpus`, and `sci-rag eval retrieval --max-per-document` gives diversity an explicit ablation path. Single-turn retrieval adds zero extra model calls.
* **Rewrite-only follow-up resolution (`history`).** Active only when a REST caller passes prior turns and `scope.denies_all()` is false. A dedicated `extraction`-role client (or the caller's ephemeral BYO key) resolves pronouns under a short bounded timeout (`min(8.0, provider_call_timeout_s)`), emitting a content-free `query_rewrite` trace and `finish_reason="followup_unresolved"` if a degraded or skipped rewrite yields no matches. Raw assistant prose never enters the answer generation prompt; the rewrite prompt restricts carryover to subjects only, and a deterministic numeric-token guard rejects any rewrite introducing numbers absent from the latest query and user turns. Generation answers the validated `standalone_query` (echoed in the response body so auditors can inspect what was searched).
* **Default output headroom (`DEFAULT_ANSWER_MAX_TOKENS = 8192`).** Raises the default output budget from `2048` to `8192` (keeping the API ceiling at `8192`) so reasoning models that spend tokens on internal thinking do not truncate multi-source answers. `AnswerRequest.top_k` becomes optional (`None` inherits the mode's domain default).

Multi-query LLM sub-query fan-out is intentionally omitted from `AnswerEngine` so single-turn retrieval remains deterministic and easy to audit; multi-source orchestration belongs in MCP clients and multi-tool routers above `RagService`.

## Consequences

* Existing domains with no `answer:` block in `domain/domain.yaml` keep `mode: strict`, `top_k: 8`, and no per-document cap with zero extra retrieval LLM calls, while gaining the `8192`-token default output ceiling and optional `top_k` inheritance in `AnswerRequest`.
* Domains and interactive clients can configure `answer.synthesis` without altering `strict` behavior, and callers can disable any domain cap explicitly with `max_per_document=0`.
* Keeping raw assistant prose out of the answer prompt and rejecting assistant-only numeric tokens in `standalone_query` closes the primary provenance and numeric-smuggling channels; REST clients that maintain multi-turn state remain responsible for filtering `history` to the active request scope.
* Both `answer` and `answer_synthesis` remain localizable via `sci-rag draft prompts`, while `query_rewrite` is protected in `REFUSED_PROMPTS` because code parses its JSON schema.
* Before quoting synthesis scores as calibrated, domain teams should add hand-labeled synthesis examples to `domain/eval_calibration_labels.jsonl` and run paired `sci-rag eval answers --mode strict` against `--mode synthesis`.

## Reversal conditions

* Paired judged-answer evaluations across multiple domains show `synthesis` mode systematically lowers blind `groundedness` or `citation_accuracy` despite strict conversion-factor and mechanistic provenance rules.
* A future multi-MCP orchestrator replaces `/v1/answer` follow-up handling entirely and no interactive client uses `history`, in which case the rewrite step can be deprecated cleanly.
