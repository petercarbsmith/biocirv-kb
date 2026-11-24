"""Cross-campaign and cross-corpus deduplication for campaign manifests."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from sci_rag.campaigns.discovery import normalize_work_key
from sci_rag.ingest.manifest import CorpusEntry, LintReport, lint_manifest, load_manifest

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_title_for_dedup(title: str | None) -> str:
    """Return a punctuation-free, lowercase title string for fuzzy comparison."""
    if not title:
        return ""
    return _NON_ALNUM_RE.sub(" ", title.casefold()).strip()


def title_similarity(a: str, b: str) -> float:
    """Return normalized similarity ratio in [0.0, 1.0]."""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def canonical_url(url: str | None) -> str | None:
    """Normalize an HTTP(S) URL for deduplication (drop fragment, lowercase host)."""
    if not url or not url.strip():
        return None
    parts = urlsplit(url.strip())
    if not parts.scheme or not parts.netloc:
        return url.strip().rstrip("/")
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


@dataclass
class MergeReport:
    output_manifest: Path
    kept: int = 0
    skipped_existing_corpus: int = 0
    duplicate_dois: int = 0
    duplicate_urls: int = 0
    duplicate_titles: int = 0
    sources_merged: list[str] = field(default_factory=list)
    lint_report: LintReport | None = None


def merge_campaigns(
    campaign_dirs: list[Path],
    *,
    output_manifest: Path,
    against_manifest: Path | None = None,
    title_threshold: float = 0.92,
) -> MergeReport:
    """Merge per-theme ``corpus.jsonl`` manifests, deduplicating across themes and ``against``."""
    if not 0.5 <= title_threshold <= 1.0:
        raise ValueError("title_threshold must be between 0.5 and 1.0")

    report = MergeReport(output_manifest=output_manifest)
    seen_keys: set[str] = set()
    seen_urls: set[str] = set()
    seen_titles: list[str] = []

    if against_manifest is not None and against_manifest.exists():
        for entry in load_manifest(against_manifest):
            _index_entry(entry, seen_keys, seen_urls, seen_titles)

    kept_entries: list[CorpusEntry] = []
    for cdir in campaign_dirs:
        manifest_path = cdir / "corpus.jsonl"
        if not manifest_path.exists():
            continue
        report.sources_merged.append(cdir.name)
        for entry in load_manifest(manifest_path):
            reason = _duplicate_reason(
                entry,
                seen_keys=seen_keys,
                seen_urls=seen_urls,
                seen_titles=seen_titles,
                title_threshold=title_threshold,
            )
            if reason == "doi":
                if against_manifest is not None and _in_existing(
                    entry, against_manifest, mode="doi"
                ):
                    report.skipped_existing_corpus += 1
                else:
                    report.duplicate_dois += 1
                continue
            if reason == "url":
                report.duplicate_urls += 1
                continue
            if reason == "title":
                if against_manifest is not None and _in_existing(
                    entry, against_manifest, mode="title", threshold=title_threshold
                ):
                    report.skipped_existing_corpus += 1
                else:
                    report.duplicate_titles += 1
                continue

            _index_entry(entry, seen_keys, seen_urls, seen_titles)
            kept_entries.append(entry)

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_manifest.with_suffix(output_manifest.suffix + ".part")
    with temporary.open("w", encoding="utf-8") as handle:
        for entry in kept_entries:
            row = entry.model_dump(mode="json")
            row["path"] = os.path.relpath(entry.path, output_manifest.parent)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
    temporary.replace(output_manifest)

    report.kept = len(kept_entries)
    report.lint_report = lint_manifest(output_manifest)
    return report


def _index_entry(
    entry: CorpusEntry,
    seen_keys: set[str],
    seen_urls: set[str],
    seen_titles: list[str],
) -> None:
    if entry.doi:
        key = normalize_work_key(entry.doi)
        if key is not None:
            seen_keys.add(key)
    norm_url = canonical_url(entry.url)
    if norm_url is not None:
        seen_urls.add(norm_url)
    norm_title = normalize_title_for_dedup(entry.title)
    if len(norm_title) >= 12:
        seen_titles.append(norm_title)


def _duplicate_reason(
    entry: CorpusEntry,
    *,
    seen_keys: set[str],
    seen_urls: set[str],
    seen_titles: list[str],
    title_threshold: float,
) -> str | None:
    if entry.doi:
        key = normalize_work_key(entry.doi)
        if key is not None and key in seen_keys:
            return "doi"
    norm_url = canonical_url(entry.url)
    if norm_url is not None and norm_url in seen_urls:
        return "url"
    norm_title = normalize_title_for_dedup(entry.title)
    if len(norm_title) >= 12:
        for existing in seen_titles:
            if title_similarity(norm_title, existing) >= title_threshold:
                return "title"
    return None


def _in_existing(
    entry: CorpusEntry,
    against_manifest: Path,
    *,
    mode: str,
    threshold: float = 0.92,
) -> bool:
    if not against_manifest.exists():
        return False
    existing_entries = load_manifest(against_manifest)
    if mode == "doi" and entry.doi:
        key = normalize_work_key(entry.doi)
        return any(e.doi is not None and normalize_work_key(e.doi) == key for e in existing_entries)
    if mode == "title":
        norm_title = normalize_title_for_dedup(entry.title)
        return any(
            title_similarity(norm_title, normalize_title_for_dedup(e.title)) >= threshold
            for e in existing_entries
            if len(normalize_title_for_dedup(e.title)) >= 12
        )
    return False
