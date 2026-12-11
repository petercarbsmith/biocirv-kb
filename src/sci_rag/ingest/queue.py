"""Ad-hoc paper queue: stage, inspect, approve rights, and flush in batches.

Researchers frequently acquire PDFs one at a time outside a discovery
campaign: a colleague sends a paper, a publisher download lands in
``~/Downloads``, or a Supplemental Information (SI) file accompanies an
article. Running full Docling parsing, embedding, and graph extraction on
every single file as it arrives is slow and awkward.

This module provides a lightweight, fail-closed staging queue under
``data/queue/``:

* ``queue_add`` inspects front matter (fast, page 1 for DOI/title and up to
  3 pages for license evidence), detects whether the file is Supplementary
  Information, optionally enriches bibliographic metadata via Crossref or
  OpenAlex, copies or moves the file to ``data/queue/pdfs/`` with a
  human-readable filename, and records a :class:`CorpusEntry` in
  ``data/queue/pending.jsonl``.
* ``license_class`` always defaults to ``"unknown"`` unless explicitly
  supplied by the caller. Advisory license text found in the PDF or
  Crossref metadata is stored in ``license_source`` as evidence only.
* ``queue_approve`` lets a human declare ``license_class``, ``visibility``,
  ``theme``, or corrected metadata on queued rows before a batch run.
* ``queue_flush`` promotes reviewed rows (skipping ``unknown`` rights by
  default and deduplicating against ``data/corpus.jsonl``) via a two-phase
  copy, append-only write to ``data/corpus.jsonl``, atomic rewrite of
  ``pending.jsonl``, and cleanup of staged copies.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from html import unescape
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import quote

import pypdf
import structlog

from sci_rag.draft.manifest import RIGHTS_HEADER
from sci_rag.ingest.manifest import CorpusEntry, load_manifest
from sci_rag.ingest.parsers import SUPPORTED_SUFFIXES
from sci_rag.licensing import LICENSE_CLASSES, UNKNOWN_CLASS, normalize_license_class

log = structlog.get_logger(__name__)

DEFAULT_QUEUE_DIR = Path("data/queue")
DEFAULT_CORPUS_MANIFEST = Path("data/corpus.jsonl")
DEFAULT_PROMOTED_DIR = Path("data/raw/queued")

# Allow balanced parentheses inside DOIs such as 10.1016/S0960-8524(99)00001-X.
_DOI_CORE = r"10\.\d{4,9}/(?:[^\s\]>,;\"'()]|\([^\s\]>,;\"'()]*\))+"
_DOI_LABELED_RE = re.compile(
    rf"(?:https?://(?:dx\.)?doi\.org/|doi\s*[:=]\s*)({_DOI_CORE})",
    re.IGNORECASE,
)
_DOI_BARE_RE = re.compile(rf"\b({_DOI_CORE})")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

_SI_FILENAME_PATTERNS = (
    re.compile(r"\bsupporting\s+information\b", re.IGNORECASE),
    re.compile(r"\bsupplementary\s+(?:information|materials?|data|text|files?)\b", re.IGNORECASE),
    re.compile(r"\bsupplemental\b", re.IGNORECASE),
    re.compile(r"MOESM\d+", re.IGNORECASE),
    re.compile(r"(?:^|[\s_-])SI(?:[\s_.-]|$)"),
)
_SI_TITLE_LINE_RE = re.compile(
    r"^\s*(?:supporting|supplementary|supplemental)\s+(?:information|materials?|data)\b",
    re.IGNORECASE,
)

_BANNER_LINE_RE = re.compile(
    r"(?:https?://|doi\.org/|pubs\.acs\.org|www\.|^cite\s+this:|^doi\s*[:=])",
    re.IGNORECASE,
)
_NOISE_LINE_RE = re.compile(
    r"^(?:s\d+|access|read\s+online|metrics\s*&\s*more|article\s+recommendations|research\s+article|review)$",
    re.IGNORECASE,
)

_LICENSE_PATTERNS = (
    re.compile(r"Creative\s+Commons[^\n]{0,100}", re.IGNORECASE),
    re.compile(r"\bCC[\s-]?BY(?:[\s-]?(?:NC|ND|SA)){0,2}(?:\s*\d\.\d)?[^\n]{0,60}", re.IGNORECASE),
    re.compile(r"This\s+is\s+an\s+open\s+access\s+article[^\n]{0,100}", re.IGNORECASE),
    re.compile(r"©\s*\d{4}[^\n]{0,100}"),
)

_GENERATIONAL_SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "phd", "md"}
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}
_VISIBILITIES = ("external", "internal")
_OPENALEX_MIN_JACCARD = 0.65


class JsonClient(Protocol):
    """Minimal async JSON GET interface (satisfied by PoliteHttpClient)."""

    async def get_json(
        self, url: str, *, params: Mapping[str, str | int] | None = None
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class FrontmatterInfo:
    """Metadata and signals extracted quickly from the start of a document."""

    title: str | None = None
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    is_supplemental: bool = False
    license_source: str | None = None
    search_title: str | None = None


@dataclass(frozen=True)
class QueueAddOutcome:
    source_path: str
    status: str  # "queued" | "skipped_duplicate" | "failed"
    staged_path: str | None = None
    doi: str | None = None
    doi_source: str | None = None  # "override" | "pdf" | "title-match" | None
    title: str | None = None
    is_supplemental: bool = False
    detail: str = ""


@dataclass
class QueueAddReport:
    outcomes: list[QueueAddOutcome] = field(default_factory=list)

    @property
    def queued(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "queued")

    @property
    def skipped(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "skipped_duplicate")

    @property
    def failed(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "failed")


@dataclass
class QueueFlushReport:
    promoted: list[CorpusEntry] = field(default_factory=list)
    skipped_unknown: list[CorpusEntry] = field(default_factory=list)
    skipped_duplicate: list[CorpusEntry] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)


def _validate_license_class(value: str) -> str:
    """Normalize known license aliases and reject unrecognized strings."""
    cleaned = value.strip().lower().replace("-", "_").replace(" ", "_")
    normalized = normalize_license_class(value)
    if cleaned not in LICENSE_CLASSES and normalized == UNKNOWN_CLASS:
        raise ValueError(
            f"Unknown license_class {value!r}. Expected one of: {', '.join(LICENSE_CLASSES)}"
        )
    return normalized


def _clean_doi(raw: str) -> str:
    cleaned = raw.strip().rstrip(".,;:>\"'")
    # Strip unbalanced trailing closing parentheses only.
    while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
        cleaned = cleaned[:-1]
    return cleaned


def _extract_doi(text: str, *, allow_bare: bool = True) -> str | None:
    match = _DOI_LABELED_RE.search(text)
    if match:
        return _clean_doi(match.group(1))
    if allow_bare:
        match = _DOI_BARE_RE.search(text)
        if match:
            return _clean_doi(match.group(1))
    return None


def _is_supplemental_text(filename: str, page1_text: str) -> bool:
    if any(pattern.search(filename) for pattern in _SI_FILENAME_PATTERNS):
        return True
    non_empty = [line.strip() for line in page1_text.splitlines() if line.strip()]
    # Only check title-position lines (first 5 non-empty lines), never body text
    # or publisher header links like "Supporting Information" on primary articles.
    return any(_SI_TITLE_LINE_RE.match(line) for line in non_empty[:5])


def _extract_license_hint(text: str) -> str | None:
    for pattern in _LICENSE_PATTERNS:
        match = pattern.search(text)
        if match:
            snippet = " ".join(match.group(0).split())
            return snippet[:160]
    return None


def _strip_si_prefix(text: str) -> str:
    cleaned = re.sub(
        r"^(?:supporting|supplementary|supplemental)\s+(?:information|materials?|data)\s*[:\-\u2013\u2014]?\s*",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


def _split_metadata_authors(raw: str) -> list[str]:
    if ";" in raw:
        return [a.strip() for a in raw.split(";") if a.strip()]
    # A single comma is usually "Last, First"; only split on commas when >= 2.
    if raw.count(",") >= 2:
        return [a.strip() for a in raw.split(",") if a.strip()]
    cleaned = raw.strip()
    return [cleaned] if cleaned else []


def _heuristic_title_from_text(text: str, *, fallback: str) -> str:
    lines = [" ".join(line.split()) for line in text.splitlines()]
    candidates = [
        line
        for line in lines
        if 8 <= len(line) <= 220
        and not _BANNER_LINE_RE.search(line)
        and not _NOISE_LINE_RE.match(line)
        and "@" not in line
    ]
    if not candidates:
        return fallback
    joined: list[str] = [candidates[0]]
    for nxt in candidates[1:3]:
        if (
            nxt.count(",") >= 2
            or ("," in nxt and len(candidates[0]) >= 45)
            or nxt.endswith(".")
            or re.search(
                r"\b(?:university|laboratory|institute|department|usa|email|abstract)\b",
                nxt,
                re.IGNORECASE,
            )
        ):
            break
        if len(" ".join(joined)) + len(nxt) > 220:
            break
        joined.append(nxt)
    first = " ".join(joined)
    stripped = _strip_si_prefix(first)
    return stripped or first


def extract_frontmatter(path: Path, *, max_pages: int = 3) -> FrontmatterInfo:
    """Extract DOI, SI status, license evidence, and fallback title quickly."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file type {suffix!r} for {path.name}. "
            f"Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )

    meta_title: str | None = None
    meta_authors: list[str] = []
    meta_text_parts: list[str] = []
    page1_text = ""
    head_text = ""

    if suffix == ".pdf":
        reader = pypdf.PdfReader(str(path))
        metadata: Mapping[str, Any] = reader.metadata or {}
        raw_title = metadata.get("/Title")
        if isinstance(raw_title, str) and raw_title.strip():
            meta_title = " ".join(raw_title.split())
        raw_author = metadata.get("/Author")
        if isinstance(raw_author, str) and raw_author.strip():
            meta_authors = _split_metadata_authors(raw_author)
        for key in ("/Subject", "/Keywords", "/doi", "/DOI"):
            val = metadata.get(key)
            if isinstance(val, str) and val.strip():
                meta_text_parts.append(val)
        pages = reader.pages[:max_pages]
        page_texts = [(page.extract_text() or "") for page in pages]
        page1_text = page_texts[0] if page_texts else ""
        head_text = "\n".join(page_texts)
    else:
        head_text = path.read_text(encoding="utf-8", errors="replace")[:8000]
        page1_text = head_text[:3000]

    is_si = _is_supplemental_text(path.name, page1_text)
    # Only extract DOIs from metadata and page 1 to avoid grabbing reference DOIs;
    # for SI files, never use bare DOI fallback.
    combined_for_doi = "\n".join([*meta_text_parts, page1_text])
    doi = _extract_doi(combined_for_doi, allow_bare=not is_si)
    license_hint = _extract_license_hint(head_text)

    year_match = _YEAR_RE.search(page1_text[:2000])
    year = int(year_match.group(1)) if year_match else None

    fallback_title = path.stem.replace("_", " ").replace("-", " ").strip()
    text_title = _heuristic_title_from_text(page1_text, fallback=fallback_title)
    if (
        meta_title
        and len(meta_title.strip()) >= 8
        and not re.search(r"\.(?:pdf|docx?)$|^Microsoft Word", meta_title, re.IGNORECASE)
    ):
        chosen_title = _strip_si_prefix(meta_title) or meta_title
    else:
        chosen_title = text_title

    return FrontmatterInfo(
        title=chosen_title,
        authors=meta_authors,
        year=year,
        doi=doi,
        is_supplemental=is_si,
        license_source=license_hint,
        search_title=text_title,
    )


def _title_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 2 and tok not in _STOP_WORDS
    }


def _title_similarity(a: str, b: str) -> float:
    ta = _title_tokens(a)
    tb = _title_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


async def lookup_online_metadata(
    client: JsonClient,
    *,
    doi: str | None,
    title: str | None,
    expected_year: int | None = None,
) -> dict[str, Any] | None:
    """Resolve authoritative bibliographic metadata from Crossref or OpenAlex."""
    if doi:
        url = f"https://api.crossref.org/works/{quote(doi, safe='')}"
        payload = await client.get_json(url)
        work = payload.get("message")
        if not isinstance(work, dict):
            return None
        titles = work.get("title") or []
        resolved_title = unescape(titles[0]) if isinstance(titles, list) and titles else None
        authors: list[str] = []
        for author in work.get("author") or []:
            if not isinstance(author, dict):
                continue
            given = str(author.get("given") or "").strip()
            family = str(author.get("family") or "").strip()
            full = f"{given} {family}".strip()
            if full:
                authors.append(full)
        year = _crossref_year(work)
        journals = work.get("container-title") or []
        journal = unescape(journals[0]) if isinstance(journals, list) and journals else None
        licenses = work.get("license") or []
        license_url = (
            str(licenses[0].get("URL"))
            if isinstance(licenses, list) and licenses and isinstance(licenses[0], dict)
            else None
        )
        return {
            "doi": doi,
            "doi_source": None,
            "title": resolved_title,
            "authors": authors,
            "year": year,
            "journal": journal,
            "url": f"https://doi.org/{doi}",
            "license_source": license_url,
        }

    if title and len(_title_tokens(title)) >= 3:
        payload = await client.get_json(
            "https://api.openalex.org/works",
            params={"search": title, "per-page": 3},
        )
        results = payload.get("results") or []
        if not isinstance(results, list):
            return None
        best: dict[str, Any] | None = None
        best_sim = 0.0
        for item in results:
            if not isinstance(item, dict):
                continue
            cand_title = str(item.get("title") or "")
            sim = _title_similarity(title, cand_title)
            cand_year = item.get("publication_year")
            if (
                expected_year is not None
                and isinstance(cand_year, int)
                and abs(cand_year - expected_year) > 1
            ):
                continue
            if sim > best_sim:
                best_sim = sim
                best = item
        if best is None or best_sim < _OPENALEX_MIN_JACCARD:
            return None
        raw_doi = str(best.get("doi") or "").strip()
        clean_doi = raw_doi.removeprefix("https://doi.org/").removeprefix("http://doi.org/") or None
        authors = []
        for authorship in best.get("authorships") or []:
            if isinstance(authorship, dict):
                author_obj = authorship.get("author") or {}
                if isinstance(author_obj, dict) and author_obj.get("display_name"):
                    authors.append(str(author_obj["display_name"]))
        primary_loc = best.get("primary_location") or {}
        source_obj = primary_loc.get("source") if isinstance(primary_loc, dict) else None
        journal = (
            str(source_obj.get("display_name"))
            if isinstance(source_obj, dict) and source_obj.get("display_name")
            else None
        )
        year = best.get("publication_year")
        return {
            "doi": clean_doi,
            "doi_source": "title-match" if clean_doi else None,
            "title": str(best.get("title") or "") or None,
            "authors": authors,
            "year": int(year) if isinstance(year, int) else None,
            "journal": journal,
            "url": f"https://doi.org/{clean_doi}" if clean_doi else None,
            "license_source": None,
        }

    return None


def _crossref_year(work: dict[str, Any]) -> int | None:
    for key in ("published-print", "published-online", "issued", "created"):
        part = work.get(key)
        if not isinstance(part, dict):
            continue
        date_parts = part.get("date-parts")
        if isinstance(date_parts, list) and date_parts and isinstance(date_parts[0], list):
            first = date_parts[0][0]
            if isinstance(first, int):
                return first
    return None


def _surname_slug(author_name: str) -> str:
    """Extract a clean surname token, stripping initials and generational suffixes."""
    cleaned = author_name.split(",")[0].strip() if "," in author_name else author_name.strip()
    tokens = [t.strip(".,") for t in cleaned.split() if t.strip(".,")]
    while tokens and tokens[-1].lower() in _GENERATIONAL_SUFFIXES:
        tokens.pop()
    # Handle "Smith J" / "Smith JA" (trailing initials after surname).
    while len(tokens) > 1 and len(tokens[-1]) <= 2 and tokens[-1].isupper():
        tokens.pop()
    raw = tokens[-1] if tokens else "author"
    ascii_raw = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "", ascii_raw.lower())
    return slug or "author"


def readable_filename(
    *,
    title: str | None,
    authors: list[str],
    year: int | None,
    sha256: str,
    suffix: str,
    is_supplemental: bool = False,
) -> str:
    """Build ``<year>_<author>_<slug>[_si]_<sha6><suffix>``."""
    parts: list[str] = []
    if year is not None:
        parts.append(str(year))
    if authors:
        parts.append(_surname_slug(authors[0]))
    words = [w for w in re.findall(r"[a-z0-9]+", (title or "").lower()) if w not in _STOP_WORDS]
    slug_parts: list[str] = []
    total_len = 0
    for word in words[:6]:
        added = len(word) + (1 if slug_parts else 0)
        if total_len + added > 48 and slug_parts:
            break
        slug_parts.append(word)
        total_len += added
    slug = "_".join(slug_parts) or "document"
    parts.append(slug)
    if is_supplemental:
        parts.append("si")
    parts.append(sha256[:6])
    return "_".join(parts) + suffix.lower()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _entry_is_si(entry: CorpusEntry) -> bool:
    title = entry.title or ""
    return "(supplementary information)" in title.lower() or _is_supplemental_text(
        entry.path.name, title
    )


def _manifest_entries_safe(manifests: list[Path]) -> list[CorpusEntry]:
    entries: list[CorpusEntry] = []
    for manifest in manifests:
        if manifest.exists():
            entries.extend(load_manifest(manifest))
    return entries


def _known_doi_keys(entries: list[CorpusEntry]) -> set[tuple[str, bool]]:
    return {(entry.doi.strip().lower(), _entry_is_si(entry)) for entry in entries if entry.doi}


def _known_file_hashes(entries: list[CorpusEntry]) -> set[str]:
    hashes: set[str] = set()
    for entry in entries:
        if entry.path.is_file():
            try:
                hashes.add(_file_sha256(entry.path))
            except OSError:
                continue
    return hashes


def _pending_manifest_path(queue_dir: Path) -> Path:
    return queue_dir / "pending.jsonl"


def _serialize_entry(entry: CorpusEntry, *, base_dir: Path) -> str:
    data = entry.model_dump(mode="json")
    try:
        rel = Path(entry.path).resolve().relative_to(base_dir.resolve())
        data["path"] = rel.as_posix()
    except ValueError:
        data["path"] = str(entry.path)
    return json.dumps(data, ensure_ascii=False)


def _write_manifest(path: Path, entries: list[CorpusEntry], *, base_dir: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [RIGHTS_HEADER.rstrip("\n")]
    lines.extend(_serialize_entry(entry, base_dir=base_dir) for entry in entries)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_manifest_entries(path: Path, entries: list[CorpusEntry], *, base_dir: Path) -> None:
    """Append new entries to a JSONL manifest without altering existing lines/comments."""
    if not entries:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [_serialize_entry(entry, base_dir=base_dir) for entry in entries]
    if not path.exists():
        content = RIGHTS_HEADER.rstrip("\n") + "\n" + "\n".join(serialized) + "\n"
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
        return
    existing = path.read_text(encoding="utf-8")
    prefix = "" if (not existing or existing.endswith("\n")) else "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(prefix + "\n".join(serialized) + "\n")


def queue_list(queue_dir: Path = DEFAULT_QUEUE_DIR) -> list[CorpusEntry]:
    """Return all currently queued entries in ``pending.jsonl``."""
    pending = _pending_manifest_path(queue_dir)
    if not pending.exists():
        return []
    return load_manifest(pending)


async def queue_add(
    paths: list[Path],
    *,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    corpus_manifest: Path = DEFAULT_CORPUS_MANIFEST,
    extra_manifests: list[Path] | None = None,
    theme: str | None = None,
    source: str = "queued",
    visibility: Literal["external", "internal"] = "external",
    license_class: str = UNKNOWN_CLASS,
    move: bool = False,
    supplemental: bool | None = None,
    doi_override: str | None = None,
    online: bool = True,
    client: JsonClient | None = None,
) -> QueueAddReport:
    """Inspect, deduplicate, and stage one or more files into the pending queue."""
    normalized_license = _validate_license_class(license_class)
    if visibility not in _VISIBILITIES:
        raise ValueError(
            f"Unknown visibility {visibility!r}. Expected one of: {', '.join(_VISIBILITIES)}"
        )
    if doi_override and len(paths) > 1:
        raise ValueError("--doi cannot be used when adding multiple files at once.")

    pending_path = _pending_manifest_path(queue_dir)
    pdfs_dir = queue_dir / "pdfs"
    pdfs_dir.mkdir(parents=True, exist_ok=True)

    existing_entries = queue_list(queue_dir)
    reference_entries = [
        *existing_entries,
        *_manifest_entries_safe([corpus_manifest, *(extra_manifests or [])]),
    ]
    seen_hashes = _known_file_hashes(reference_entries)
    seen_doi_keys = _known_doi_keys(reference_entries)

    report = QueueAddReport()

    try:
        for src in paths:
            if not src.exists() or not src.is_file():
                report.outcomes.append(
                    QueueAddOutcome(source_path=str(src), status="failed", detail="file not found")
                )
                continue

            file_hash = _file_sha256(src)
            if file_hash in seen_hashes:
                report.outcomes.append(
                    QueueAddOutcome(
                        source_path=str(src),
                        status="skipped_duplicate",
                        detail="identical file content already queued or in corpus",
                    )
                )
                continue

            try:
                fm = extract_frontmatter(src)
            except Exception as exc:
                report.outcomes.append(
                    QueueAddOutcome(
                        source_path=str(src), status="failed", detail=f"parse error: {exc}"
                    )
                )
                continue

            is_si = fm.is_supplemental if supplemental is None else supplemental
            doi = doi_override or fm.doi
            doi_source: str | None = "override" if doi_override else ("pdf" if fm.doi else None)
            title = fm.title
            authors = list(fm.authors)
            year = fm.year
            journal: str | None = None
            url: str | None = f"https://doi.org/{doi}" if doi else None
            license_source = fm.license_source

            if online and client is not None and (doi or fm.search_title):
                try:
                    resolved = await lookup_online_metadata(
                        client,
                        doi=doi,
                        title=fm.search_title,
                        expected_year=fm.year,
                    )
                except Exception as exc:
                    log.warning("queue_online_lookup_failed", path=str(src), error=str(exc))
                    resolved = None
                if resolved:
                    if not doi_override and resolved.get("doi"):
                        doi = resolved["doi"]
                        if resolved.get("doi_source"):
                            doi_source = resolved["doi_source"]
                    title = resolved.get("title") or title
                    authors = resolved.get("authors") or authors
                    year = resolved.get("year") or year
                    journal = resolved.get("journal") or journal
                    url = resolved.get("url") or url
                    license_source = license_source or resolved.get("license_source")

            if doi and (doi.strip().lower(), is_si) in seen_doi_keys:
                report.outcomes.append(
                    QueueAddOutcome(
                        source_path=str(src),
                        status="skipped_duplicate",
                        doi=doi,
                        doi_source=doi_source,
                        title=title,
                        is_supplemental=is_si,
                        detail="DOI already present in queue or corpus manifest",
                    )
                )
                continue

            if is_si and title and "(supplementary information)" not in title.lower():
                title = f"{title} (Supplementary Information)"

            dest_name = readable_filename(
                title=title,
                authors=authors,
                year=year,
                sha256=file_hash,
                suffix=src.suffix,
                is_supplemental=is_si,
            )
            dest_path = pdfs_dir / dest_name
            try:
                if move:
                    shutil.move(str(src), str(dest_path))
                else:
                    shutil.copy2(src, dest_path)
            except OSError as exc:
                report.outcomes.append(
                    QueueAddOutcome(
                        source_path=str(src), status="failed", detail=f"copy/move error: {exc}"
                    )
                )
                continue

            entry = CorpusEntry(
                path=dest_path.resolve(),
                title=title,
                authors=authors,
                year=year,
                doi=doi,
                journal=journal,
                url=url,
                license_class=normalized_license,
                license_source=license_source,
                visibility=visibility,
                source=source,
                theme=theme,
            )
            existing_entries.append(entry)
            seen_hashes.add(file_hash)
            if doi:
                seen_doi_keys.add((doi.strip().lower(), is_si))
            _write_manifest(pending_path, existing_entries, base_dir=queue_dir)

            report.outcomes.append(
                QueueAddOutcome(
                    source_path=str(src),
                    status="queued",
                    staged_path=str(dest_path),
                    doi=doi,
                    doi_source=doi_source,
                    title=title,
                    is_supplemental=is_si,
                )
            )
    finally:
        if existing_entries or pending_path.exists():
            _write_manifest(pending_path, existing_entries, base_dir=queue_dir)

    return report


def queue_approve(
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    *,
    targets: list[str] | None = None,
    all_entries: bool = False,
    license_class: str | None = None,
    visibility: Literal["external", "internal"] | None = None,
    theme: str | None = None,
    source: str | None = None,
    doi: str | None = None,
    title: str | None = None,
    year: int | None = None,
) -> list[CorpusEntry]:
    """Update rights, visibility, theme, or metadata on selected queued rows."""
    if all(v is None for v in (license_class, visibility, theme, source, doi, title, year)):
        raise ValueError(
            "Specify at least one field to update (e.g. --license-class, --visibility, --theme)."
        )
    if license_class is not None:
        license_class = _validate_license_class(license_class)
    if visibility is not None and visibility not in _VISIBILITIES:
        raise ValueError(
            f"Unknown visibility {visibility!r}. Expected one of: {', '.join(_VISIBILITIES)}"
        )

    entries = queue_list(queue_dir)
    if not entries:
        return []

    target_tokens = [t.strip() for t in (targets or []) if t.strip()]
    if not all_entries and not target_tokens:
        raise ValueError("Specify target indices/filenames or pass all_entries=True.")

    updated: list[CorpusEntry] = []
    for idx, entry in enumerate(entries, start=1):
        matched = all_entries or any(
            (tok == str(idx) if tok.isdigit() else tok.lower() in entry.path.name.lower())
            for tok in target_tokens
        )
        if not matched:
            continue
        if license_class is not None:
            entry.license_class = license_class
        if visibility is not None:
            entry.visibility = visibility
        if theme is not None:
            entry.theme = theme.strip() or None
        if source is not None:
            entry.source = source.strip() or entry.source
        if doi is not None:
            entry.doi = doi.strip() or None
            if entry.doi and not entry.url:
                entry.url = f"https://doi.org/{entry.doi}"
        if title is not None:
            entry.title = title.strip() or entry.title
        if year is not None:
            entry.year = year
        updated.append(entry)

    _write_manifest(_pending_manifest_path(queue_dir), entries, base_dir=queue_dir)
    return updated


def queue_flush(
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    *,
    corpus_manifest: Path = DEFAULT_CORPUS_MANIFEST,
    dest_dir: Path = DEFAULT_PROMOTED_DIR,
    include_unknown: bool = False,
) -> QueueFlushReport:
    """Promote reviewed entries into ``corpus_manifest`` with two-phase safety.

    Files are copied first, newly promoted rows are appended to
    ``corpus_manifest`` without touching existing comments, ``pending.jsonl``
    is atomically rewritten, and only then are the staged source copies removed.
    """
    entries = queue_list(queue_dir)
    report = QueueFlushReport()
    if not entries:
        return report

    dest_dir.mkdir(parents=True, exist_ok=True)
    corpus_entries = load_manifest(corpus_manifest) if corpus_manifest.exists() else []
    corpus_doi_keys = _known_doi_keys(corpus_entries)
    corpus_paths = {entry.path.resolve() for entry in corpus_entries}
    corpus_hashes = _known_file_hashes(corpus_entries)

    remaining: list[CorpusEntry] = []
    sources_to_unlink: list[Path] = []

    for entry in entries:
        if entry.license_class == UNKNOWN_CLASS and not include_unknown:
            report.skipped_unknown.append(entry)
            remaining.append(entry)
            continue

        src = entry.path
        if not src.exists():
            report.failed.append((str(src), "staged file missing"))
            remaining.append(entry)
            continue

        is_si = _entry_is_si(entry)
        src_hash = _file_sha256(src)
        if (
            (entry.doi and (entry.doi.strip().lower(), is_si) in corpus_doi_keys)
            or src.resolve() in corpus_paths
            or src_hash in corpus_hashes
        ):
            report.skipped_duplicate.append(entry)
            remaining.append(entry)
            continue

        target = dest_dir / src.name
        if target.exists() and target.resolve() != src.resolve():
            target = dest_dir / f"{src.stem}_{src_hash[:6]}{src.suffix}"
        try:
            shutil.copy2(src, target)
        except OSError as exc:
            report.failed.append((str(src), f"copy failed: {exc}"))
            remaining.append(entry)
            continue

        promoted_entry = entry.model_copy(update={"path": target.resolve()})
        report.promoted.append(promoted_entry)
        sources_to_unlink.append(src)
        corpus_paths.add(target.resolve())
        corpus_hashes.add(src_hash)
        if entry.doi:
            corpus_doi_keys.add((entry.doi.strip().lower(), is_si))

    if report.promoted:
        _append_manifest_entries(corpus_manifest, report.promoted, base_dir=corpus_manifest.parent)
    _write_manifest(_pending_manifest_path(queue_dir), remaining, base_dir=queue_dir)

    for src in sources_to_unlink:
        try:
            src.unlink(missing_ok=True)
        except OSError as exc:
            log.warning("queue_flush_cleanup_failed", path=str(src), error=str(exc))

    return report
