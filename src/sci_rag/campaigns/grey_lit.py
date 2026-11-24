"""No-DOI grey-literature intake and verified PDF fetching for campaigns."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from sci_rag.campaigns.dedup import canonical_url
from sci_rag.campaigns.discovery import CandidateWork, DiscoveryReport, normalize_doi
from sci_rag.campaigns.download import DownloadOutcome, _valid_existing_pdf, pdf_filename
from sci_rag.campaigns.http import PoliteHttpClient
from sci_rag.campaigns.state import CampaignState
from sci_rag.licensing import UNKNOWN_CLASS, normalize_license_class


def url_work_key(url: str) -> str:
    """Return a deterministic ``url:<sha256_16>`` work key for a canonicalized URL."""
    canon = canonical_url(url) or url.strip()
    digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
    return f"url:{digest}"


class GreyLitEntry(BaseModel):
    url: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = Field(default=None, ge=1800, le=2100)
    publisher: str | None = None
    abstract: str | None = None
    doi: str | None = None
    license_class: str = UNKNOWN_CLASS
    license_source: str | None = None

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("grey-lit url must start with http:// or https://")
        return cleaned

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("grey-lit title must not be blank")
        return cleaned

    @field_validator("license_class", mode="before")
    @classmethod
    def _normalize_license(cls, value: str | None) -> str:
        return normalize_license_class(value)


def discover_grey_lit(
    path: Path,
    *,
    state: CampaignState | None = None,
) -> DiscoveryReport:
    """Read a JSONL file of no-DOI grey-literature records into campaign state."""
    report = DiscoveryReport()
    seen: set[str] = set()

    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        try:
            data = json.loads(raw)
            entry = GreyLitEntry.model_validate(data)
        except (json.JSONDecodeError, ValidationError):
            report.malformed_records += 1
            continue

        doi = normalize_doi(entry.doi or "")
        work_key = doi if doi is not None else url_work_key(entry.url)
        if work_key in seen:
            report.duplicate_records += 1
            continue
        seen.add(work_key)

        if state is not None and state.is_processed(work_key):
            report.skipped_processed += 1
            continue

        candidate = CandidateWork(
            doi=work_key,
            title=entry.title,
            year=entry.year,
            authors=entry.authors,
            journal=entry.publisher,
            abstract=entry.abstract,
            license_hint=entry.license_class if entry.license_class != UNKNOWN_CLASS else None,
            source="grey_lit",
        )
        report.works.append(candidate)
        if state is not None:
            payload: dict[str, Any] = asdict(candidate)
            payload["url"] = entry.url
            payload["license_class"] = entry.license_class
            if entry.license_source:
                payload["license_source"] = entry.license_source
            state.append(doi=work_key, status="discovered", payload=payload)

    return report


async def fetch_grey_lit_pdfs(
    campaign_dir: Path,
    *,
    client: PoliteHttpClient,
    max_pdf_bytes: int = 25 * 1024 * 1024,
) -> list[DownloadOutcome]:
    """Download and verify PDFs for discovered grey-literature entries with a direct URL."""
    state = CampaignState(campaign_dir / "state.jsonl")
    pdf_dir = campaign_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    outcomes: list[DownloadOutcome] = []

    urls_by_key: dict[str, str] = {}
    for record in state.records:
        if record.status == "discovered":
            raw_url = record.payload.get("url")
            if isinstance(raw_url, str) and raw_url.startswith(("http://", "https://")):
                urls_by_key[record.doi] = raw_url

    for work_key, url in urls_by_key.items():
        target = pdf_dir / pdf_filename(work_key)
        if _valid_existing_pdf(target, max_bytes=max_pdf_bytes):
            outcomes.append(
                DownloadOutcome(
                    doi=work_key,
                    status="resumed",
                    path=target,
                    detail="verified existing PDF",
                )
            )
            continue

        part = target.with_suffix(".pdf.part")
        try:
            async with client.stream(url) as response:
                content_type = (response.headers.get("content-type") or "").lower()
                if "pdf" not in content_type and not url.lower().endswith(".pdf"):
                    outcomes.append(
                        DownloadOutcome(
                            doi=work_key,
                            status="rejected",
                            detail=f"unexpected content-type: {content_type or 'missing'}",
                        )
                    )
                    state.append(
                        doi=work_key,
                        status="download_rejected",
                        payload={"url": url, "reason": "non-pdf content-type"},
                    )
                    continue

                total = 0
                chunks: list[bytes] = []
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > max_pdf_bytes:
                        raise ValueError(f"PDF exceeds {max_pdf_bytes} byte limit")
                    chunks.append(chunk)
                data = b"".join(chunks)
                if not data.startswith(b"%PDF-"):
                    outcomes.append(
                        DownloadOutcome(
                            doi=work_key,
                            status="rejected",
                            detail="response did not start with %PDF- signature",
                        )
                    )
                    state.append(
                        doi=work_key,
                        status="download_rejected",
                        payload={"url": url, "reason": "missing %PDF- signature"},
                    )
                    continue
                part.write_bytes(data)
                part.replace(target)
                sha256 = hashlib.sha256(data).hexdigest()
                state.append(
                    doi=work_key,
                    status="downloaded",
                    payload={"path": str(target), "sha256": sha256, "url": url},
                )
                outcomes.append(
                    DownloadOutcome(
                        doi=work_key,
                        status="downloaded",
                        path=target,
                        detail="verified grey-lit PDF",
                    )
                )
        except Exception as exc:
            if part.exists():
                part.unlink(missing_ok=True)
            outcomes.append(
                DownloadOutcome(
                    doi=work_key,
                    status="failed",
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )

    return outcomes
