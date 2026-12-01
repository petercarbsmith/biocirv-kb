"""Export institutional-access queues and intake manually downloaded restricted PDFs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sci_rag.campaigns.build import load_discovered_candidates
from sci_rag.campaigns.discovery import (
    CandidateWork,
    matches_excluded_prefix,
    normalize_doi,
    normalize_work_key,
)
from sci_rag.campaigns.download import _valid_existing_pdf, pdf_filename
from sci_rag.campaigns.manifest import ManifestItem, write_campaign_manifest
from sci_rag.campaigns.resolve import OaResolution
from sci_rag.campaigns.state import CampaignState
from sci_rag.licensing import LICENSE_CLASSES, UNKNOWN_CLASS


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
        expected_name = pdf_filename(work.doi)
        expected_filenames.add(expected_name)

        dl = downloaded.get(work.doi)
        raw_existing = dl.get("path") if dl else None
        if (
            isinstance(raw_existing, str)
            and raw_existing.strip()
            and _valid_existing_pdf(Path(raw_existing), max_bytes=max_pdf_bytes)
        ):
            continue

        candidate_pdf = target_dir / expected_name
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
