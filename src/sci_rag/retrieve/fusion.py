"""Weighted reciprocal rank fusion (RRF) and per-document source diversity.

Each retrieval layer returns an ordered candidate list. RRF turns ranks
into scores so lists with incomparable native scores (cosine distance,
ts_rank, hop counts) still combine sensibly:

    score(c) = sum over layers of  weight_layer / (k + rank_of_c_in_layer)

with rank starting at 1 and k = 60 by default. A candidate several layers
agree on beats a candidate one layer loved. The weights express trust in
each layer; the shipped defaults (vector 1.5, keyword 1.0, graph 0.8,
community 0.6, HyDE 1.2) have held up in production use, and the evaluation
harness's ablation mode is the honest way to revisit them for your corpus.

:func:`diversify_items` adds an optional deterministic per-document cap after
resolution so one long report cannot crowd out other relevant papers in the
returned top-k list.
"""

from __future__ import annotations

from collections.abc import Sequence

from sci_rag.retrieve.types import FusedCandidate, Key, RetrievedItem


def rrf_fuse(
    layer_results: dict[str, list[Key]],
    *,
    weights: dict[str, float],
    k: int = 60,
    limit: int = 8,
) -> list[FusedCandidate]:
    scores: dict[Key, float] = {}
    layers_hit: dict[Key, list[str]] = {}
    for layer, keys in layer_results.items():
        weight = weights.get(layer, 1.0)
        for rank, key in enumerate(keys, start=1):
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
            layers_hit.setdefault(key, []).append(layer)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        FusedCandidate(key=key, score=score, layers=layers_hit[key])
        for key, score in ordered[:limit]
    ]


def diversify_items(
    items: Sequence[RetrievedItem],
    *,
    limit: int,
    max_per_document: int | None,
) -> list[RetrievedItem]:
    """Select up to ``limit`` items, capping per-document repeats before backfill.

    Pass 1 walks ``items`` in rank order and keeps at most ``max_per_document``
    chunks per ``document_id`` so one long report cannot crowd out other
    relevant papers. Items with ``document_id is None`` (such as knowledge
    graph community summaries) are not document-capped. Pass 2 backfills any
    remaining slots from the held-back overflow list (in overflow rank order)
    when distinct documents are scarce. Passing ``None`` or ``0`` disables the
    cap and returns ``items[:limit]`` untouched.
    """
    if limit <= 0:
        return []
    if max_per_document is None or max_per_document <= 0:
        return list(items[:limit])

    selected: list[RetrievedItem] = []
    overflow: list[RetrievedItem] = []
    doc_counts: dict[str, int] = {}

    for item in items:
        doc_id = item.document_id
        if doc_id is None:
            selected.append(item)
        elif doc_counts.get(doc_id, 0) < max_per_document:
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            selected.append(item)
        else:
            overflow.append(item)
        if len(selected) >= limit:
            return selected[:limit]

    if len(selected) < limit and overflow:
        needed = limit - len(selected)
        selected.extend(overflow[:needed])

    return selected[:limit]
