"""Document-condensed citations, inline hover tooltips, and evidence rail rendering.

Kept free of Streamlit imports so condensation, tooltip HTML escaping, and
evidence-card rendering can be unit-tested offline.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from api_client import citation_url
from styles import license_pill_html

# Matches one or more adjacent bracketed numeric citations such as [1], [1][3],
# or [1, 3], while ignoring Markdown links [1](https://...) and reference
# definitions [1]: https://...
_CITATION_CLUSTER_RE = re.compile(r"(?:\[\d+(?:\s*,\s*\d+)*\])+(?!\(|:)")
_SINGLE_BRACKET_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SINGLE_NUM_RE = re.compile(r"\d+")
_FENCE_SPLIT_RE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`)")
_BLOCKQUOTE_RESTORE_RE = re.compile(r"(?m)^([ \t]*)&gt;(?=[ \t])")

_EXCERPT_ALLOWED_LICENSES = frozenset(
    {"public", "open_commercial", "open_noncommercial", "aggregate"}
)
_RESTRICTED_LICENSES = frozenset({"restricted", "unknown"})


def _is_excerpt_allowed(license_class: str | None) -> bool:
    return (license_class or "").strip().lower() in _EXCERPT_ALLOWED_LICENSES


def _escape_markdown_html(text: str) -> str:
    """Escape raw HTML in LLM output while preserving Markdown blockquotes."""
    escaped = html.escape(text, quote=False)
    return _BLOCKQUOTE_RESTORE_RE.sub(r"\1>", escaped)


@dataclass
class CitationPassage:
    """One retrieved chunk or community summary backing a document group."""

    original_index: int
    kind: str
    chunk_id: str | None
    section_path: str | None
    excerpt: str | None
    cited: bool


@dataclass
class DocumentCitationGroup:
    """One unique document (or community summary) with all its backing passages."""

    display_index: int
    doc_key: str
    title: str
    citation_text: str | None
    license_class: str
    url: str | None
    document_id: str | None
    cited: bool
    passages: list[CitationPassage] = field(default_factory=list)

    @property
    def cited_passages(self) -> list[CitationPassage]:
        return [p for p in self.passages if p.cited]


@dataclass
class CondensedCitations:
    """Result of grouping chunk-level citations by source document."""

    cited_groups: list[DocumentCitationGroup]
    uncited_groups: list[DocumentCitationGroup]
    by_original_index: dict[int, tuple[DocumentCitationGroup, CitationPassage]]


def _doc_key(raw: dict[str, Any], fallback_idx: int) -> str:
    doc_id = raw.get("document_id")
    if isinstance(doc_id, str) and doc_id.strip():
        return f"doc:{doc_id.strip()}"
    title = raw.get("title")
    if isinstance(title, str) and title.strip():
        return f"title:{title.strip().lower()}"
    return f"idx:{fallback_idx}"


def _clean_single_line(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(str(text).split())


def _extract_citation_text(raw: dict[str, Any]) -> str | None:
    for key in ("formatted_citation", "citation"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _appearance_order(answer_text: str) -> list[int]:
    """Return original citation indices in order of first appearance outside code fences."""
    seen: set[int] = set()
    ordered: list[int] = []
    parts = _FENCE_SPLIT_RE.split(answer_text or "")
    for i, part in enumerate(parts):
        if i % 2 == 1:
            continue
        for cluster in _CITATION_CLUSTER_RE.finditer(part):
            for num_match in _SINGLE_NUM_RE.finditer(cluster.group(0)):
                num = int(num_match.group(0))
                if num not in seen:
                    seen.add(num)
                    ordered.append(num)
    return ordered


def condense_citations(
    answer_text: str,
    citations: list[dict[str, Any]],
) -> CondensedCitations:
    """Group chunk-level citations by document and assign compact 1..N numbers.

    Cited documents are numbered in order of first appearance in ``answer_text``
    so the reader sees ``1``, ``2``, ``3`` instead of multiple numbers for chunks
    from the same paper. Uncited retrieved documents are separated into
    ``uncited_groups`` without inflating the bibliography count.
    """
    if not citations:
        return CondensedCitations(cited_groups=[], uncited_groups=[], by_original_index={})

    indexed_raw: list[tuple[int, dict[str, Any]]] = []
    for pos, raw in enumerate(citations, start=1):
        idx_val = raw.get("index")
        orig_idx = int(idx_val) if isinstance(idx_val, int) and idx_val > 0 else pos
        indexed_raw.append((orig_idx, raw))

    appeared = _appearance_order(answer_text)
    appeared_set = set(appeared)

    # Group passages by doc_key while preserving metadata from the first chunk.
    groups_by_key: dict[str, DocumentCitationGroup] = {}
    key_order: list[str] = []
    passage_by_orig: dict[int, tuple[str, CitationPassage]] = {}

    for orig_idx, raw in indexed_raw:
        key = _doc_key(raw, orig_idx)
        lic = str(raw.get("license_class") or "unknown")
        is_cited = (orig_idx in appeared_set) or (raw.get("cited") is True)
        # Defense-in-depth rights gate: never retain verbatim excerpts for
        # non-open licenses even if an upstream server sends them.
        raw_excerpt = raw.get("excerpt")
        safe_excerpt = (
            (_clean_single_line(raw_excerpt) or None)
            if _is_excerpt_allowed(lic) and isinstance(raw_excerpt, str)
            else None
        )
        passage = CitationPassage(
            original_index=orig_idx,
            kind=str(raw.get("kind") or "chunk"),
            chunk_id=raw.get("chunk_id") if isinstance(raw.get("chunk_id"), str) else None,
            section_path=(
                raw.get("section_path").strip()
                if isinstance(raw.get("section_path"), str) and raw.get("section_path").strip()
                else None
            ),
            excerpt=safe_excerpt,
            cited=is_cited,
        )
        if key not in groups_by_key:
            groups_by_key[key] = DocumentCitationGroup(
                display_index=0,
                doc_key=key,
                title=str(raw.get("title") or "Untitled"),
                citation_text=_extract_citation_text(raw),
                license_class=lic,
                url=citation_url(raw),
                document_id=(
                    raw.get("document_id") if isinstance(raw.get("document_id"), str) else None
                ),
                cited=is_cited,
                passages=[passage],
            )
            key_order.append(key)
        else:
            grp = groups_by_key[key]
            grp.passages.append(passage)
            if is_cited:
                grp.cited = True
            if not grp.url:
                grp.url = citation_url(raw)
            if not grp.citation_text:
                grp.citation_text = _extract_citation_text(raw)
        passage_by_orig[orig_idx] = (key, passage)

    # Order cited groups by first appearance in the answer text, then fallback order.
    ordered_cited_keys: list[str] = []
    seen_cited_keys: set[str] = set()
    for orig_idx in appeared:
        entry = passage_by_orig.get(orig_idx)
        if entry is None:
            continue
        key = entry[0]
        if key not in seen_cited_keys:
            seen_cited_keys.add(key)
            ordered_cited_keys.append(key)
    for key in key_order:
        if groups_by_key[key].cited and key not in seen_cited_keys:
            seen_cited_keys.add(key)
            ordered_cited_keys.append(key)

    cited_groups: list[DocumentCitationGroup] = []
    for display_num, key in enumerate(ordered_cited_keys, start=1):
        grp = groups_by_key[key]
        grp.display_index = display_num
        # Show cited passages first within each document card.
        grp.passages.sort(key=lambda p: (not p.cited, p.original_index))
        cited_groups.append(grp)

    uncited_groups = [groups_by_key[key] for key in key_order if key not in seen_cited_keys]

    by_original_index: dict[int, tuple[DocumentCitationGroup, CitationPassage]] = {}
    for orig_idx, (key, passage) in passage_by_orig.items():
        by_original_index[orig_idx] = (groups_by_key[key], passage)

    return CondensedCitations(
        cited_groups=cited_groups,
        uncited_groups=uncited_groups,
        by_original_index=by_original_index,
    )


def _tooltip_snippet(
    group: DocumentCitationGroup,
    passages: list[CitationPassage],
    *,
    max_chars: int = 240,
) -> tuple[str, str]:
    """Return ``(section_label, body_text)`` for a hover tooltip."""
    sections = []
    for p in passages:
        if p.section_path and p.section_path not in sections:
            sections.append(p.section_path)
    section_label = " · ".join(sections[:2])
    if len(sections) > 2:
        section_label += f" (+{len(sections) - 2})"

    if not _is_excerpt_allowed(group.license_class):
        return (
            section_label,
            "Passage excerpt withheld for restricted source. Click to view citation details.",
        )

    excerpts = [p.excerpt for p in passages if p.excerpt]
    if excerpts:
        body = excerpts[0]
        if len(body) > max_chars:
            cutoff = body.rfind(" ", 0, max_chars)
            if cutoff < max_chars // 2:
                cutoff = max_chars
            body = body[:cutoff].rstrip(" ,;:") + "..."
        if len(excerpts) > 1:
            body += f" (+{len(excerpts) - 1} more passage{'s' if len(excerpts) > 2 else ''})"
        return section_label, body

    if group.citation_text and group.citation_text != group.title:
        return section_label, group.citation_text
    return section_label, "Click to view full source details in the Sources panel."


def _render_superscript_pill(
    group: DocumentCitationGroup,
    passages: list[CitationPassage],
    *,
    message_key: str,
) -> str:
    """Render one single-line inline HTML superscript pill with CSS hover tooltip."""
    num = group.display_index
    anchor = html.escape(f"src-{message_key}-{num}", quote=True)
    title_esc = html.escape(_clean_single_line(group.title), quote=True)
    section_label, body = _tooltip_snippet(group, passages)
    sec_html = (
        f'<span class="cit-tip-sec">{html.escape(section_label, quote=True)}</span>'
        if section_label
        else ""
    )
    body_html = f'<span class="cit-tip-body">{html.escape(body, quote=True)}</span>'
    return (
        f'<span class="cit-ref">'
        f'<a class="cit-badge" href="#{anchor}" aria-label="Source {num}: {title_esc}">{num}</a>'
        f'<span class="cit-tooltip" role="tooltip">'
        f'<span class="cit-tip-head"><span class="cit-tip-num">[{num}]</span> {title_esc}</span>'
        f"{sec_html}{body_html}"
        f"</span></span>"
    )


def format_answer_with_tooltips(
    answer_text: str,
    condensed: CondensedCitations,
    *,
    message_key: str,
) -> str:
    """Replace inline ``[n]`` markers with condensed superscript hover pills.

    Raw HTML in the answer body is escaped before inserting the trusted
    superscript spans so the output is safe to render via
    ``st.markdown(..., unsafe_allow_html=True)``. Adjacent citations that
    resolve to the same document (for example ``[1][3]`` when both chunks
    belong to document 1) collapse into a single superscript pill whose hover
    tooltip combines the passage context from both chunks. Fenced code blocks
    and inline code spans are left untouched.
    """
    if not answer_text:
        return answer_text

    def _replace_cluster(match: re.Match[str]) -> str:
        raw_cluster = match.group(0)
        # Preserve literal numeric arrays like [12, 18, 24] when any bracket
        # group contains numbers outside the known citation index set.
        bracket_groups = list(_SINGLE_BRACKET_RE.finditer(raw_cluster))
        resolved_nums: list[int] = []
        unknown_tokens: list[str] = []

        for grp_match in bracket_groups:
            group_nums = [int(m.group(0)) for m in _SINGLE_NUM_RE.finditer(grp_match.group(1))]
            if all(
                (
                    n in condensed.by_original_index
                    and condensed.by_original_index[n][0].display_index > 0
                )
                for n in group_nums
            ):
                resolved_nums.extend(group_nums)
            else:
                unknown_tokens.append(grp_match.group(0))

        if not resolved_nums:
            return raw_cluster

        # Preserve document order within this cluster while merging duplicate docs.
        doc_order: list[int] = []
        doc_groups: dict[int, DocumentCitationGroup] = {}
        doc_passages: dict[int, list[CitationPassage]] = {}

        for orig_idx in resolved_nums:
            grp, passage = condensed.by_original_index[orig_idx]
            d_idx = grp.display_index
            if d_idx not in doc_groups:
                doc_order.append(d_idx)
                doc_groups[d_idx] = grp
                doc_passages[d_idx] = [passage]
            else:
                doc_passages[d_idx].append(passage)

        pills = [
            _render_superscript_pill(
                doc_groups[d_idx],
                doc_passages[d_idx],
                message_key=message_key,
            )
            for d_idx in doc_order
        ]
        return "".join(pills) + "".join(unknown_tokens)

    parts = _FENCE_SPLIT_RE.split(answer_text)
    for i in range(0, len(parts), 2):
        escaped = _escape_markdown_html(parts[i])
        if condensed.by_original_index:
            escaped = _CITATION_CLUSTER_RE.sub(_replace_cluster, escaped)
        parts[i] = escaped
    return "".join(parts)


def _render_passage_block(passage: CitationPassage, *, open_by_default: bool, lic: str) -> str:
    sec_label = html.escape(
        passage.section_path
        or ("Knowledge graph summary" if passage.kind == "community" else "Supporting passage")
    )
    open_attr = " open" if open_by_default else ""
    if not _is_excerpt_allowed(lic):
        body_html = (
            '<div class="ev-excerpt ev-excerpt-muted">'
            "Passage excerpt withheld for institutional/restricted source. "
            "Use the official link above to inspect the full publication."
            "</div>"
        )
    elif passage.excerpt:
        body_html = f'<div class="ev-excerpt">&ldquo;{html.escape(passage.excerpt)}&rdquo;</div>'
    else:
        body_html = (
            '<div class="ev-excerpt ev-excerpt-muted">'
            "Passage preview unavailable from this server version."
            "</div>"
        )
    return (
        f'<details class="ev-passage"{open_attr}>'
        f"<summary>{sec_label}</summary>"
        f"{body_html}"
        f"</details>"
    )


def render_evidence_rail_html(
    condensed: CondensedCitations,
    *,
    message_key: str,
) -> str:
    """Render the side-by-side Sources & Evidence panel HTML for one answer."""
    cited = condensed.cited_groups
    uncited = condensed.uncited_groups
    if not cited and not uncited:
        return ""

    total_passages = sum(len(g.cited_passages) for g in cited)
    paper_word = "source" if len(cited) == 1 else "sources"
    passage_word = "passage" if total_passages == 1 else "passages"
    summary_meta = (
        f"{len(cited)} cited {paper_word} &middot; {total_passages} {passage_word}"
        if cited
        else f"{len(uncited)} retrieved (none cited)"
    )

    cards: list[str] = []
    for grp in cited:
        anchor = html.escape(f"src-{message_key}-{grp.display_index}", quote=True)
        title_esc = html.escape(grp.title)
        pill_html = license_pill_html(grp.license_class)

        meta_parts = [pill_html]
        if grp.url:
            url_esc = html.escape(grp.url, quote=True)
            meta_parts.append(
                f'<a class="ev-link" href="{url_esc}" target="_blank" '
                f'rel="noopener noreferrer">Open source &#8599;</a>'
            )

        cite_html = ""
        if grp.citation_text and grp.citation_text.strip() != grp.title.strip():
            cite_html = f'<div class="ev-bib">{html.escape(grp.citation_text)}</div>'

        cited_passages = grp.cited_passages or grp.passages
        passage_blocks = "".join(
            _render_passage_block(
                p,
                open_by_default=(len(cited_passages) == 1 and idx == 0),
                lic=grp.license_class,
            )
            for idx, p in enumerate(cited_passages)
        )
        cards.append(
            f'<div class="ev-card" id="{anchor}">'
            f'<div class="ev-card-head">'
            f'<span class="ev-num">{grp.display_index}</span>'
            f'<div class="ev-title">{title_esc}</div>'
            f"</div>"
            f"{cite_html}"
            f'<div class="ev-meta">{"".join(meta_parts)}</div>'
            f'<div class="ev-passages">{passage_blocks}</div>'
            f"</div>"
        )

    uncited_html = ""
    if uncited:
        uncited_items: list[str] = []
        for grp in uncited:
            title_esc = html.escape(grp.title)
            pill_html = license_pill_html(grp.license_class)
            link_html = ""
            if grp.url:
                url_esc = html.escape(grp.url, quote=True)
                link_html = (
                    f' <a class="ev-link" href="{url_esc}" target="_blank" '
                    f'rel="noopener noreferrer">Open &#8599;</a>'
                )
            uncited_items.append(
                f'<div class="ev-uncited-item">'
                f'<div class="ev-uncited-title">{title_esc}</div>'
                f'<div class="ev-meta">{pill_html}{link_html}</div>'
                f"</div>"
            )
        uncited_html = (
            f'<details class="ev-uncited">'
            f"<summary>Additional retrieved context ({len(uncited)})</summary>"
            f'<div class="ev-uncited-list">{"".join(uncited_items)}</div>'
            f"</details>"
        )

    return (
        f'<div class="ev-rail">'
        f'<div class="ev-rail-head">'
        f'<span class="ev-rail-title">Sources &amp; Evidence</span>'
        f'<span class="ev-rail-count">{summary_meta}</span>'
        f"</div>"
        f"{''.join(cards)}"
        f"{uncited_html}"
        f"</div>"
    )


@dataclass(frozen=True)
class InlineFigure:
    """A cited figure ready to render inline alongside the answer paragraph."""

    display_index: int
    original_index: int
    image_url: str
    caption: str
    figure_label: str | None = None
    page_number: int | None = None
    title: str = "Untitled"


def _split_markdown_paragraphs(text: str) -> list[str]:
    """Split Markdown into paragraph blocks on blank lines without splitting fenced code."""
    blocks: list[str] = []
    current: list[str] = []
    fence_marker: str | None = None
    for line in (text or "").splitlines():
        stripped = line.strip()
        if fence_marker is None and (stripped.startswith("```") or stripped.startswith("~~~")):
            fence_marker = stripped[:3]
            current.append(line)
            continue
        if fence_marker is not None and stripped.startswith(fence_marker):
            fence_marker = None
            current.append(line)
            continue
        if fence_marker is None and not stripped:
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _format_figure_caption(
    display_index: int,
    *,
    figure_label: str | None,
    page_number: int | None,
    title: str,
) -> str:
    label = (figure_label or "").strip() or "Figure"
    page_part = f" (p. {page_number})" if isinstance(page_number, int) else ""
    clean_title = _clean_single_line(title) or "Untitled"
    return f"[{display_index}] {label}{page_part} - {clean_title}"


def plan_inline_figure_blocks(
    answer_text: str,
    citations: list[dict[str, Any]],
    *,
    condensed: CondensedCitations | None = None,
    allowed_license_classes: Iterable[str] | None = None,
) -> tuple[list[tuple[str, list[InlineFigure]]], list[InlineFigure]]:
    """Pair answer paragraphs with cited figures so each figure renders once inline.

    Only reproduces figures whose ``license_class`` permits excerpt/content reproduction
    (matching the evidence rail's restricted-source policy) and, when
    ``allowed_license_classes`` is provided, belongs to the active scope.

    Returns ``(paragraph_blocks, fallback_figures)`` where ``paragraph_blocks`` is a list
    of ``(paragraph_markdown, figures_for_paragraph)`` and ``fallback_figures`` contains
    any ``cited=True`` figure citations that were not matched to a specific paragraph.
    """
    allowed_set: set[str] | None = (
        {str(x).strip().lower() for x in allowed_license_classes}
        if allowed_license_classes is not None
        else None
    )
    figures_by_orig: dict[int, tuple[InlineFigure, bool]] = {}
    for raw in citations or []:
        if not raw.get("is_figure"):
            continue
        license_class = str(raw.get("license_class") or "unknown").strip().lower()
        if not _is_excerpt_allowed(license_class):
            continue
        if allowed_set is not None and license_class not in allowed_set:
            continue
        image_url = raw.get("image_url")
        if not isinstance(image_url, str) or not image_url.strip():
            continue
        orig_idx = raw.get("index")
        if not isinstance(orig_idx, int) or orig_idx < 1 or orig_idx in figures_by_orig:
            continue
        if condensed is not None:
            if orig_idx not in condensed.by_original_index:
                continue
            display_idx = condensed.by_original_index[orig_idx][0].display_index
        else:
            display_idx = orig_idx
        fig_label = raw.get("figure_label")
        clean_label = (
            str(fig_label).strip() if isinstance(fig_label, str) and fig_label.strip() else None
        )
        page_num = raw.get("page_number") if isinstance(raw.get("page_number"), int) else None
        title = _clean_single_line(raw.get("title")) or "Untitled"
        fig = InlineFigure(
            display_index=display_idx,
            original_index=orig_idx,
            image_url=image_url.strip(),
            caption=_format_figure_caption(
                display_idx,
                figure_label=clean_label,
                page_number=page_num,
                title=title,
            ),
            figure_label=clean_label,
            page_number=page_num,
            title=title,
        )
        figures_by_orig[orig_idx] = (fig, bool(raw.get("cited")))

    paragraphs = _split_markdown_paragraphs(answer_text)
    if not figures_by_orig:
        return ([(p, []) for p in paragraphs], [])

    placed: set[int] = set()
    planned: list[tuple[str, list[InlineFigure]]] = []
    for para in paragraphs:
        para_figs: list[InlineFigure] = []
        for idx in _appearance_order(para):
            if idx in figures_by_orig and idx not in placed:
                para_figs.append(figures_by_orig[idx][0])
                placed.add(idx)
        planned.append((para, para_figs))

    fallback: list[InlineFigure] = [
        fig
        for orig_idx, (fig, is_cited) in figures_by_orig.items()
        if is_cited and orig_idx not in placed
    ]
    return planned, fallback
