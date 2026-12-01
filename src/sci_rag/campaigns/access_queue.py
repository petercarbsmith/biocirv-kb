"""Export institutional-access queues and intake manually downloaded restricted PDFs."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from sci_rag.campaigns.build import load_discovered_candidates
from sci_rag.campaigns.dedup import normalize_title_for_dedup, title_similarity
from sci_rag.campaigns.discovery import (
    CandidateWork,
    matches_excluded_prefix,
    normalize_doi,
    normalize_work_key,
)
from sci_rag.campaigns.download import _valid_existing_pdf, pdf_filename, readable_pdf_filename
from sci_rag.campaigns.manifest import ManifestItem, write_campaign_manifest
from sci_rag.campaigns.resolve import OaResolution
from sci_rag.campaigns.state import CampaignState
from sci_rag.licensing import LICENSE_CLASSES, UNKNOWN_CLASS

_PDF_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>[\]{}]+", re.IGNORECASE)
_TITLE_MATCH_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "using",
        "via",
        "with",
    }
)


@dataclass(frozen=True)
class AccessQueueItem:
    work: CandidateWork
    expected_filename: str
    lookup_url: str | None


@dataclass
class AccessQueueReport:
    items: list[AccessQueueItem] = field(default_factory=list)
    md_path: Path | None = None
    bib_path: Path | None = None


@dataclass
class RestrictedIntakeReport:
    accepted: list[str] = field(default_factory=list)
    rejected_invalid_pdf: list[str] = field(default_factory=list)
    unmatched_files: list[str] = field(default_factory=list)
    manifest_path: Path | None = None


@dataclass(frozen=True)
class InboxMatch:
    source_file: str
    work_key: str
    title: str
    target_filename: str
    campaigns: tuple[str, ...]
    match_method: str
    already_present_campaigns: tuple[str, ...] = ()


@dataclass
class InboxIntakeReport:
    matched: list[InboxMatch] = field(default_factory=list)
    unmatched_files: list[str] = field(default_factory=list)
    rejected_invalid_pdf: list[str] = field(default_factory=list)
    manifests_updated: list[Path] = field(default_factory=list)


def _discovered_payloads_map(state: CampaignState) -> dict[str, dict[str, Any]]:
    discovered: dict[str, dict[str, Any]] = {}
    for record in state.records:
        if record.status == "discovered":
            discovered[record.doi] = dict(record.payload)
    return discovered


def _downloaded_payloads_map(state: CampaignState) -> dict[str, dict[str, Any]]:
    downloaded: dict[str, dict[str, Any]] = {}
    for record in state.records:
        if record.status == "downloaded":
            downloaded[record.doi] = dict(record.payload)
    return downloaded


def _cached_resolutions_map(state: CampaignState) -> dict[str, OaResolution]:
    cached: dict[str, OaResolution] = {}
    for record in state.records:
        if record.status != "resolved":
            continue
        raw = record.payload.get("resolution")
        if isinstance(raw, dict):
            try:
                cached[record.doi] = OaResolution(**raw)
            except TypeError:
                continue
    return cached


def _lookup_url(
    work: CandidateWork,
    resolution: OaResolution | None,
    discovered_payload: dict[str, Any] | None = None,
) -> str | None:
    if normalize_doi(work.doi) is not None:
        return f"https://doi.org/{work.doi}"
    if work.doi.startswith("osti:"):
        osti_id = work.doi.split(":", 1)[1]
        return f"https://www.osti.gov/biblio/{osti_id}"
    if discovered_payload is not None:
        raw_url = discovered_payload.get("url")
        if isinstance(raw_url, str) and raw_url.strip():
            return raw_url.strip()
    if resolution is not None and resolution.landing_page_url:
        return resolution.landing_page_url
    return None


def _included_keys(campaign_dir: Path, *, require_screened: bool) -> set[str] | None:
    screening_path = campaign_dir / "screening-report.json"
    if not screening_path.exists():
        if require_screened:
            raise ValueError(
                f"No screening-report.json in {campaign_dir}. Run `campaign screen` first "
                "or pass --include-unscreened."
            )
        return None
    raw = json.loads(screening_path.read_text(encoding="utf-8"))
    included: set[str] = set()
    for item in raw.get("decisions", []):
        if item.get("decision") == "include" and isinstance(item.get("doi"), str):
            norm = normalize_work_key(item["doi"])
            if norm is not None:
                included.add(norm)
    return included


def build_campaign_manifest_items(
    state: CampaignState,
    *,
    max_pdf_bytes: int = 25 * 1024 * 1024,
) -> list[ManifestItem]:
    """Reconstruct manifest items from ``state`` without cross-contaminating rights."""
    works = load_discovered_candidates(state)
    discovered = _discovered_payloads_map(state)
    downloaded = _downloaded_payloads_map(state)
    resolutions = _cached_resolutions_map(state)
    items: list[ManifestItem] = []

    for work in works:
        dl = downloaded.get(work.doi)
        if dl is None:
            continue
        raw_path = dl.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        pdf_path = Path(raw_path)
        if not _valid_existing_pdf(pdf_path, max_bytes=max_pdf_bytes):
            continue

        disc = discovered.get(work.doi, {})
        if dl.get("intake") == "restricted":
            res = OaResolution(
                doi=work.doi,
                is_oa=False,
                oa_status="restricted",
                license_string="institutional_access_intake",
                license_class="restricted",
                pdf_url=None,
                landing_page_url=_lookup_url(work, resolutions.get(work.doi), disc),
            )
            items.append(
                ManifestItem(
                    work=work,
                    resolution=res,
                    pdf_path=pdf_path,
                    license_source="institutional_access_intake",
                )
            )
        elif (
            work.source == "grey_lit"
            or dl.get("source") == "grey_lit"
            or work.doi.startswith("url:")
        ):
            raw_lc = dl.get("license_class") or disc.get("license_class") or UNKNOWN_CLASS
            license_class = raw_lc if raw_lc in LICENSE_CLASSES else UNKNOWN_CLASS
            raw_ls = dl.get("license_source") or disc.get("license_source") or "grey_lit"
            url = dl.get("url") or disc.get("url")
            res = OaResolution(
                doi=work.doi,
                is_oa=False,
                oa_status=None,
                license_string=str(raw_ls),
                license_class=license_class,
                pdf_url=url if isinstance(url, str) else None,
                landing_page_url=url if isinstance(url, str) else None,
            )
            items.append(
                ManifestItem(
                    work=work,
                    resolution=res,
                    pdf_path=pdf_path,
                    license_source=str(raw_ls),
                )
            )
        else:
            oa_res = resolutions.get(work.doi)
            if oa_res is None:
                oa_res = OaResolution(
                    doi=work.doi,
                    is_oa=False,
                    oa_status=None,
                    license_string=None,
                    license_class=UNKNOWN_CLASS,
                    pdf_url=None,
                    landing_page_url=_lookup_url(work, None, disc),
                )
            items.append(ManifestItem(work=work, resolution=oa_res, pdf_path=pdf_path))

    return items


def export_needs_access(
    campaign_dir: Path,
    *,
    md_path: Path | None = None,
    bib_path: Path | None = None,
    require_screened: bool = True,
    max_pdf_bytes: int = 25 * 1024 * 1024,
    exclude_doi_prefixes: Sequence[str] | None = None,
) -> AccessQueueReport:
    """Export included works lacking a valid downloaded PDF to ``needs_access.md``."""
    state = CampaignState(campaign_dir / "state.jsonl")
    works = load_discovered_candidates(state)
    included = _included_keys(campaign_dir, require_screened=require_screened)
    downloaded = _downloaded_payloads_map(state)
    discovered = _discovered_payloads_map(state)
    resolutions = _cached_resolutions_map(state)

    items: list[AccessQueueItem] = []
    for work in works:
        if included is not None and work.doi not in included:
            continue
        if matches_excluded_prefix(work.doi, exclude_doi_prefixes):
            continue
        dl = downloaded.get(work.doi)
        raw_path = dl.get("path") if dl else None
        if (
            isinstance(raw_path, str)
            and raw_path.strip()
            and _valid_existing_pdf(Path(raw_path), max_bytes=max_pdf_bytes)
        ):
            continue
        items.append(
            AccessQueueItem(
                work=work,
                expected_filename=pdf_filename(work.doi),
                lookup_url=_lookup_url(work, resolutions.get(work.doi), discovered.get(work.doi)),
            )
        )

    out_md = md_path or (campaign_dir / "needs_access.md")
    _write_needs_access_md(items, out_md, campaign_name=campaign_dir.name)
    out_bib: Path | None = None
    if bib_path is not None:
        _write_needs_access_bib(items, bib_path)
        out_bib = bib_path
    return AccessQueueReport(items=items, md_path=out_md, bib_path=out_bib)


def _write_needs_access_md(items: list[AccessQueueItem], path: Path, *, campaign_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Institutional Access Queue: `{campaign_name}`",
        "",
        f"Download each PDF via institutional access into `restricted/` using the expected filename "
        f"below, then run `sci-rag campaign needs-access --name {campaign_name} --intake`.",
        "",
        f"- **Queued works**: {len(items)}",
        "",
        "| Work Key | Year | Title | Lookup | Expected Filename (`restricted/`) |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for item in items:
        title = (item.work.title or "Untitled").replace("|", "\\|")
        lookup = f"[Link]({item.lookup_url})" if item.lookup_url else "N/A"
        lines.append(
            f"| `{item.work.doi}` | {item.work.year or ''} | {title} | {lookup} | "
            f"`{item.expected_filename}` |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_needs_access_bib(items: list[AccessQueueItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entries: list[str] = []
    for idx, item in enumerate(items, start=1):
        w = item.work
        cite_key = f"ref_{idx}_{hashlib.sha256(w.doi.encode('utf-8')).hexdigest()[:6]}"
        fields = [f"  title = {{{w.title or 'Untitled'}}}"]
        if w.authors:
            fields.append(f"  author = {{{' and '.join(w.authors)}}}")
        if w.year is not None:
            fields.append(f"  year = {{{w.year}}}")
        if w.journal:
            fields.append(f"  journal = {{{w.journal}}}")
        if normalize_doi(w.doi) is not None:
            fields.append(f"  doi = {{{w.doi}}}")
        if item.lookup_url:
            fields.append(f"  url = {{{item.lookup_url}}}")
        entries.append(f"@article{{{cite_key},\n" + ",\n".join(fields) + "\n}")
    path.write_text("\n\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")


def intake_restricted_pdfs(
    campaign_dir: Path,
    *,
    restricted_dir: Path | None = None,
    manifest_path: Path | None = None,
    max_pdf_bytes: int = 25 * 1024 * 1024,
) -> RestrictedIntakeReport:
    """Verify manually downloaded PDFs in ``restricted/`` and emit ``restricted`` manifest rows."""
    state = CampaignState(campaign_dir / "state.jsonl")
    works = load_discovered_candidates(state)
    downloaded = _downloaded_payloads_map(state)
    target_dir = restricted_dir or (campaign_dir / "restricted")

    report = RestrictedIntakeReport()
    expected_filenames: set[str] = set()

    for work in works:
        readable_name = readable_pdf_filename(work)
        legacy_name = pdf_filename(work.doi)
        expected_filenames.add(readable_name)
        expected_filenames.add(legacy_name)

        dl = downloaded.get(work.doi)
        raw_existing = dl.get("path") if dl else None
        if (
            isinstance(raw_existing, str)
            and raw_existing.strip()
            and _valid_existing_pdf(Path(raw_existing), max_bytes=max_pdf_bytes)
        ):
            continue

        candidate_pdf = target_dir / readable_name
        if not candidate_pdf.exists():
            candidate_pdf = target_dir / legacy_name
        if not candidate_pdf.exists():
            continue
        if not _valid_existing_pdf(candidate_pdf, max_bytes=max_pdf_bytes):
            report.rejected_invalid_pdf.append(work.doi)
            continue

        sha256 = hashlib.sha256(candidate_pdf.read_bytes()).hexdigest()
        state.append(
            doi=work.doi,
            status="downloaded",
            payload={
                "path": str(candidate_pdf),
                "sha256": sha256,
                "intake": "restricted",
            },
        )
        report.accepted.append(work.doi)

    if target_dir.exists():
        for found in sorted(target_dir.glob("*.pdf")):
            if found.name not in expected_filenames:
                report.unmatched_files.append(found.name)

    manifest_items = build_campaign_manifest_items(state, max_pdf_bytes=max_pdf_bytes)
    out_manifest = manifest_path or (campaign_dir / "corpus.jsonl")
    write_campaign_manifest(out_manifest, manifest_items, source=f"campaign:{campaign_dir.name}")
    report.manifest_path = out_manifest
    return report


@dataclass(frozen=True)
class _PdfSignals:
    meta_title: str
    meta_dois: tuple[str, ...]
    page1_text: str
    page1_dois: tuple[str, ...]
    pages23_text: str
    pages23_dois: tuple[str, ...]


def _clean_extracted_doi(raw: str) -> str | None:
    cleaned = raw.strip().rstrip(".,;:\"'")
    while cleaned.endswith(")") and cleaned.count("(") < cleaned.count(")"):
        cleaned = cleaned[:-1].rstrip(".,;:\"'")
    return normalize_doi(cleaned)


def _extract_dois_from_text(text: str) -> tuple[str, ...]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for match in _PDF_DOI_RE.finditer(text):
        norm = _clean_extracted_doi(match.group(0))
        if norm is not None and norm not in seen_set:
            seen_set.add(norm)
            seen.append(norm)
    return tuple(seen)


def _extract_pdf_signals(pdf_path: Path) -> _PdfSignals:
    reader = PdfReader(str(pdf_path))
    meta_values: list[str] = []
    meta_title = ""
    raw_meta: Mapping[Any, Any] = reader.metadata or {}
    for key, value in raw_meta.items():
        try:
            text_val = str(value).strip()
        except Exception:
            continue
        if not text_val:
            continue
        meta_values.append(text_val)
        if str(key).lower() == "/title":
            meta_title = text_val

    page1_text = ""
    pages23_chunks: list[str] = []
    for idx, page in enumerate(reader.pages[:3]):
        try:
            extracted = page.extract_text() or ""
        except Exception:
            extracted = ""
        if idx == 0:
            page1_text = extracted
        else:
            pages23_chunks.append(extracted)

    pages23_text = "\n".join(pages23_chunks)
    return _PdfSignals(
        meta_title=meta_title,
        meta_dois=_extract_dois_from_text("\n".join(meta_values)),
        page1_text=page1_text,
        page1_dois=_extract_dois_from_text(page1_text),
        pages23_text=pages23_text,
        pages23_dois=_extract_dois_from_text(pages23_text),
    )


def _significant_title_tokens(title: str | None) -> list[str]:
    if not title:
        return []
    norm = normalize_title_for_dedup(title)
    return [tok for tok in norm.split() if len(tok) >= 3 and tok not in _TITLE_MATCH_STOPWORDS]


def _title_token_overlap(title: str | None, text: str) -> float:
    tokens = _significant_title_tokens(title)
    if not tokens:
        return 0.0
    text_tokens = set(normalize_title_for_dedup(text).split())
    hits = sum(1 for tok in tokens if tok in text_tokens)
    return hits / len(tokens)


def _match_pdf_to_catalog(
    pdf_name: str,
    signals: _PdfSignals,
    catalog: dict[str, CandidateWork],
    filename_index: dict[str, str],
    *,
    title_threshold: float,
) -> tuple[str, str] | None:
    if pdf_name in filename_index:
        return filename_index[pdf_name], "filename"

    header_text = f"{signals.meta_title}\n{signals.page1_text[:2500]}"
    has_sparse_cover = len(signals.page1_text.strip()) < 100
    frontmatter_text = (
        f"{header_text}\n{signals.pages23_text[:4000]}" if has_sparse_cover else header_text
    )

    meta_hits = [doi for doi in signals.meta_dois if doi in catalog]
    page1_hits = [doi for doi in signals.page1_dois if doi in catalog]
    primary_hits = list(dict.fromkeys([*meta_hits, *page1_hits]))
    if len(primary_hits) == 1:
        doi = primary_hits[0]
        return doi, ("doi_metadata" if doi in meta_hits else "doi_page1")
    if len(primary_hits) > 1:
        best_doi = max(
            primary_hits,
            key=lambda d: (
                1 if d in meta_hits else 0,
                1 if d in page1_hits else 0,
                _title_token_overlap(catalog[d].title, frontmatter_text),
            ),
        )
        return best_doi, ("doi_metadata" if best_doi in meta_hits else "doi_page1")

    pages23_hits = [doi for doi in signals.pages23_dois if doi in catalog]
    if pages23_hits:
        scored_p23 = [
            (_title_token_overlap(catalog[d].title, frontmatter_text), d) for d in pages23_hits
        ]
        scored_p23.sort(reverse=True)
        if scored_p23[0][0] >= 0.40:
            return scored_p23[0][1], "doi_body"

    scored_titles: list[tuple[float, str, str]] = []
    p1_head = signals.page1_text[:2000]
    p23_head = signals.pages23_text[:4000] if has_sparse_cover else ""
    for work_key, work in catalog.items():
        if not work.title:
            continue
        best_score = 0.0
        method = ""
        if len(signals.meta_title) >= 15:
            sim = title_similarity(signals.meta_title, work.title)
            if sim >= title_threshold and sim > best_score:
                best_score = sim
                method = "title_metadata"

        sig_tokens = _significant_title_tokens(work.title)
        if len(sig_tokens) >= 4 and p1_head:
            overlap = _title_token_overlap(work.title, p1_head)
            year_present = work.year is not None and str(work.year) in p1_head
            if (overlap >= 0.90 or (overlap >= 0.85 and year_present)) and overlap > best_score:
                best_score = overlap
                method = "title_page1"

        if len(sig_tokens) >= 4 and p23_head:
            overlap = _title_token_overlap(work.title, p23_head)
            year_present = work.year is not None and str(work.year) in p23_head
            if (overlap >= 0.90 or (overlap >= 0.85 and year_present)) and overlap > best_score:
                best_score = overlap
                method = "title_frontmatter"

        if best_score > 0.0:
            scored_titles.append((best_score, work_key, method))

    if not scored_titles:
        return None
    scored_titles.sort(key=lambda item: item[0], reverse=True)
    if len(scored_titles) > 1 and (scored_titles[0][0] - scored_titles[1][0]) < 0.05:
        return None
    return scored_titles[0][1], scored_titles[0][2]


def intake_inbox_pdfs(
    inbox_dir: Path,
    campaign_dirs: Sequence[Path],
    *,
    max_pdf_bytes: int = 25 * 1024 * 1024,
    title_threshold: float = 0.80,
    move_matched: bool = False,
) -> InboxIntakeReport:
    """Auto-match arbitrarily named PDFs in ``inbox_dir`` across campaigns and rename cleanly.

    Each matched PDF is copied to ``<campaign_dir>/restricted/<readable_pdf_filename>``
    and recorded with ``intake="restricted"`` (fail-closed ``license_class="restricted"``)
    in every matching campaign that does not already have a valid PDF for that work.
    """
    if not inbox_dir.is_dir():
        raise ValueError(f"Inbox directory does not exist: {inbox_dir}")

    unique_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for cdir in campaign_dirs:
        resolved = cdir.resolve()
        if resolved not in seen_dirs:
            seen_dirs.add(resolved)
            unique_dirs.append(cdir)

    states: dict[Path, CampaignState] = {}
    downloaded_by_dir: dict[Path, dict[str, dict[str, Any]]] = {}
    owners_by_key: dict[str, list[tuple[Path, CandidateWork]]] = {}
    canonical_work: dict[str, CandidateWork] = {}
    filename_index: dict[str, str] = {}

    for cdir in unique_dirs:
        state_path = cdir / "state.jsonl"
        if not state_path.exists():
            continue
        state = CampaignState(state_path)
        states[cdir] = state
        downloaded_by_dir[cdir] = _downloaded_payloads_map(state)
        for work in load_discovered_candidates(state):
            owners_by_key.setdefault(work.doi, []).append((cdir, work))
            if work.doi not in canonical_work:
                canonical_work[work.doi] = work
            filename_index[readable_pdf_filename(work)] = work.doi
            filename_index[pdf_filename(work.doi)] = work.doi

    report = InboxIntakeReport()
    dirty_dirs: set[Path] = set()

    for pdf_path in sorted(inbox_dir.glob("*.pdf")):
        if not pdf_path.is_file():
            continue
        if not _valid_existing_pdf(pdf_path, max_bytes=max_pdf_bytes):
            report.rejected_invalid_pdf.append(pdf_path.name)
            continue

        try:
            signals = _extract_pdf_signals(pdf_path)
        except Exception:
            report.rejected_invalid_pdf.append(pdf_path.name)
            continue

        matched = _match_pdf_to_catalog(
            pdf_path.name,
            signals,
            canonical_work,
            filename_index,
            title_threshold=title_threshold,
        )
        if matched is None:
            report.unmatched_files.append(pdf_path.name)
            continue

        work_key, match_method = matched
        work_meta = canonical_work[work_key]
        target_name = readable_pdf_filename(work_meta)
        pdf_bytes = pdf_path.read_bytes()
        sha256 = hashlib.sha256(pdf_bytes).hexdigest()

        added_campaigns: list[str] = []
        already_campaigns: list[str] = []

        for cdir, _work in owners_by_key[work_key]:
            dl = downloaded_by_dir[cdir].get(work_key)
            raw_existing = dl.get("path") if dl else None
            if (
                isinstance(raw_existing, str)
                and raw_existing.strip()
                and _valid_existing_pdf(Path(raw_existing), max_bytes=max_pdf_bytes)
            ):
                already_campaigns.append(cdir.name)
                continue

            dest_dir = cdir / "restricted"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / target_name
            dest_path.write_bytes(pdf_bytes)

            payload: dict[str, Any] = {
                "path": str(dest_path),
                "sha256": sha256,
                "intake": "restricted",
                "original_filename": pdf_path.name,
                "match_method": match_method,
            }
            states[cdir].append(doi=work_key, status="downloaded", payload=payload)
            downloaded_by_dir[cdir][work_key] = payload
            added_campaigns.append(cdir.name)
            dirty_dirs.add(cdir)

        report.matched.append(
            InboxMatch(
                source_file=pdf_path.name,
                work_key=work_key,
                title=work_meta.title or "Untitled",
                target_filename=target_name,
                campaigns=tuple(added_campaigns),
                match_method=match_method,
                already_present_campaigns=tuple(already_campaigns),
            )
        )

        if move_matched and (added_campaigns or already_campaigns):
            processed_dir = inbox_dir / "_processed"
            processed_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(pdf_path), str(processed_dir / pdf_path.name))

    for cdir in sorted(dirty_dirs):
        manifest_items = build_campaign_manifest_items(states[cdir], max_pdf_bytes=max_pdf_bytes)
        out_manifest = cdir / "corpus.jsonl"
        write_campaign_manifest(out_manifest, manifest_items, source=f"campaign:{cdir.name}")
        report.manifests_updated.append(out_manifest)

    return report
