"""Theme-aware campaign orchestration, drafting, and page-budget coverage reporting.

This module keeps domain semantics out of Python: themes, queries, geographic
criteria, and Phase 1/2 budgets are loaded from a validated ``themes.yaml``
file (typically ``domain/themes.yaml``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from pypdf import PdfReader

from sci_rag.campaigns.discovery import (
    JsonClient,
    discover_by_osti,
    discover_by_topic,
    normalize_doi_prefix,
    normalize_work_key,
)
from sci_rag.campaigns.state import CampaignState
from sci_rag.draft import complete
from sci_rag.llm import LLMClient

_THEME_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_DEFAULT_ESTIMATED_PAGES = 15


def _default_sources() -> list[Literal["openalex", "osti", "grey_lit"]]:
    return ["openalex"]


class ThemeBudget(BaseModel):
    phase1_docs: int = Field(ge=1)
    phase1_pages: int = Field(ge=1)
    phase2_docs: int | None = Field(default=None, ge=1)
    phase2_pages: int | None = Field(default=None, ge=1)


class ThemeConfig(BaseModel):
    id: str
    name: str
    description: str
    queries: list[str] = Field(min_length=1)
    sources: list[Literal["openalex", "osti", "grey_lit"]] = Field(default_factory=_default_sources)
    geo_scope: str | None = None
    allow_unbounded_years: bool = False
    criteria: str
    budget: ThemeBudget

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not _THEME_ID_RE.fullmatch(cleaned):
            raise ValueError(f"theme id {value!r} must match ^[a-z][a-z0-9_]*$")
        return cleaned

    @field_validator("name", "description", "criteria")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("field must not be blank")
        return cleaned

    @field_validator("queries")
    @classmethod
    def _validate_queries(cls, value: list[str]) -> list[str]:
        cleaned = [" ".join(q.split()) for q in value if q.strip()]
        if not cleaned:
            raise ValueError("queries must contain at least one non-blank query")
        return cleaned


class ThemesFile(BaseModel):
    domain_name: str
    geo_scope: str
    year_min: int = Field(default=2015, ge=1900, le=2100)
    year_max: int = Field(default=2026, ge=1900, le=2100)
    exclude_doi_prefixes: list[str] = Field(default_factory=list)
    themes: list[ThemeConfig] = Field(min_length=1)

    @field_validator("exclude_doi_prefixes")
    @classmethod
    def _normalize_prefixes(cls, value: list[str]) -> list[str]:
        return [norm for item in value if (norm := normalize_doi_prefix(item))]

    @field_validator("domain_name", "geo_scope")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("field must not be blank")
        return cleaned

    @field_validator("themes")
    @classmethod
    def _validate_unique_ids(cls, value: list[ThemeConfig]) -> list[ThemeConfig]:
        seen: set[str] = set()
        for theme in value:
            if theme.id in seen:
                raise ValueError(f"duplicate theme id: {theme.id!r}")
            seen.add(theme.id)
        return value

    @model_validator(mode="after")
    def _validate_year_window(self) -> ThemesFile:
        if self.year_min > self.year_max:
            raise ValueError(f"year_min ({self.year_min}) must be <= year_max ({self.year_max})")
        return self


def load_themes(path: Path) -> ThemesFile:
    """Load and validate a ``themes.yaml`` file."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path.name} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name} must contain a YAML mapping")
    return ThemesFile.model_validate(raw)


def save_themes(themes: ThemesFile, path: Path, *, header: str | None = None) -> None:
    """Serialize a validated ``ThemesFile`` to YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(themes.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    text = f"{header.rstrip()}\n\n{body}" if header else body
    path.write_text(text, encoding="utf-8")


def build_screening_criteria(theme: ThemeConfig, themes_file: ThemesFile) -> str:
    """Build explicit screening criteria folding in theme scope, geography, and year window."""
    geo = theme.geo_scope or themes_file.geo_scope
    return (
        f"Theme: {theme.name} ({theme.id})\n"
        f"Geographic scope: {geo}\n"
        f"Default publication window: {themes_file.year_min}-{themes_file.year_max} "
        "(allow foundational methods outside this window only if explicitly relevant).\n"
        f"Criteria: {theme.criteria.strip()}"
    )


def _unwrap_passages(passages: Any) -> Sequence[Any]:
    if hasattr(passages, "passages"):
        return list(passages.passages)
    return list(passages)


def render_themes_prompt(
    domain_name: str,
    *,
    passages: Any,
    extra_guidance: str | None = None,
) -> str:
    """Render a corpus-grounded prompt for drafting ``domain/themes.yaml``."""
    items = _unwrap_passages(passages)[:12]
    snippets = "\n".join(
        f"- [{getattr(p, 'document_title', None) or getattr(p, 'title', 'unknown')}] "
        f"{str(getattr(p, 'text', ''))[:300]}"
        for p in items
    )
    guidance = f"\nAdditional user guidance:\n{extra_guidance.strip()}\n" if extra_guidance else ""
    return (
        f"You are designing a literature-curation theme taxonomy for the '{domain_name}' "
        "scientific knowledge base.\n"
        "Return ONLY valid JSON matching this schema:\n"
        "{\n"
        '  "domain_name": "string",\n'
        '  "geo_scope": "string",\n'
        '  "year_min": 2015,\n'
        '  "year_max": 2026,\n'
        '  "themes": [\n'
        "    {\n"
        '      "id": "snake_case_id",\n'
        '      "name": "Human Name",\n'
        '      "description": "What this theme covers.",\n'
        '      "queries": ["boolean or phrase query 1", "query 2"],\n'
        '      "sources": ["openalex"],\n'
        '      "geo_scope": "optional override",\n'
        '      "criteria": "Clear include/exclude screening protocol.",\n'
        '      "budget": {"phase1_docs": 25, "phase1_pages": 600, '
        '"phase2_docs": 60, "phase2_pages": 1800}\n'
        "    }\n"
        "  ]\n"
        "}\n"
        f"{guidance}\n"
        "Sampled seed corpus passages:\n"
        f"{snippets or '(no seed passages provided)'}\n"
    )


def draft_themes_from_reply(raw_reply: str) -> ThemesFile:
    """Parse and validate a JSON or YAML reply into a ``ThemesFile``."""
    cleaned = raw_reply.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        try:
            parsed = yaml.safe_load(cleaned)
        except yaml.YAMLError as exc:
            raise ValueError(f"Themes reply is not valid JSON or YAML: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Themes reply must decode to a JSON/YAML object")
    try:
        return ThemesFile.model_validate(parsed)
    except ValidationError as exc:
        raise ValueError(f"Invalid themes specification: {exc}") from exc


async def draft_themes(
    client: LLMClient | None,
    domain_name: str,
    *,
    passages: Any,
    raw_reply: str | None = None,
    extra_guidance: str | None = None,
) -> ThemesFile:
    """Draft a ``ThemesFile`` either from a provided reply or via ``LLMClient``."""
    if raw_reply is not None:
        return draft_themes_from_reply(raw_reply)
    if client is None:
        raise ValueError("LLMClient is required when --from-file is not provided")
    prompt = render_themes_prompt(domain_name, passages=passages, extra_guidance=extra_guidance)
    response = await complete(prompt, llm=client)
    return draft_themes_from_reply(response)


@dataclass
class ThemeRunResult:
    theme_id: str
    status: Literal["ok", "error", "skipped"]
    discovered_new: int = 0
    error: str | None = None


@dataclass
class ThemePlanReport:
    results: list[ThemeRunResult] = field(default_factory=list)

    @property
    def failed(self) -> int:
        return sum(1 for result in self.results if result.status == "error")


async def run_theme_plan(
    client: JsonClient,
    themes_file: ThemesFile,
    *,
    campaign_root: Path,
    theme_ids: list[str] | None = None,
    max_results_per_query: int = 50,
    api_key: str | None = None,
) -> ThemePlanReport:
    """Run discovery per theme using one shared ``PoliteHttpClient`` and per-theme checkpoints."""
    known_ids = {theme.id for theme in themes_file.themes}
    selected: set[str] | None = None
    if theme_ids:
        selected = set(theme_ids)
        unknown = sorted(selected - known_ids)
        if unknown:
            raise ValueError(f"unknown theme id(s): {', '.join(unknown)}")

    report = ThemePlanReport()
    for theme in themes_file.themes:
        if selected is not None and theme.id not in selected:
            report.results.append(ThemeRunResult(theme_id=theme.id, status="skipped"))
            continue

        theme_dir = campaign_root / theme.id
        state = CampaignState(theme_dir / "state.jsonl")
        new_count = 0
        try:
            for source in theme.sources:
                if source == "grey_lit":
                    continue
                for query in theme.queries:
                    # Offset by already-processed count so query #2+ and subsequent
                    # sources are not starved when query #1 fills max_results_per_query.
                    per_call_cap = len(state.processed_dois) + max_results_per_query
                    y_min = None if theme.allow_unbounded_years else themes_file.year_min
                    y_max = None if theme.allow_unbounded_years else themes_file.year_max
                    if source == "openalex":
                        res = await discover_by_topic(
                            client,
                            query,
                            max_results=per_call_cap,
                            state=state,
                            api_key=api_key,
                            year_min=y_min,
                            year_max=y_max,
                            exclude_doi_prefixes=themes_file.exclude_doi_prefixes,
                        )
                    elif source == "osti":
                        res = await discover_by_osti(
                            client,
                            query,
                            max_results=per_call_cap,
                            state=state,
                            year_min=y_min,
                            year_max=y_max,
                            exclude_doi_prefixes=themes_file.exclude_doi_prefixes,
                        )
                    else:
                        continue
                    new_count += len(res.works)
            report.results.append(
                ThemeRunResult(theme_id=theme.id, status="ok", discovered_new=new_count)
            )
        except Exception as exc:
            report.results.append(
                ThemeRunResult(
                    theme_id=theme.id,
                    status="error",
                    discovered_new=new_count,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    return report


@dataclass
class ThemeCoverageRow:
    theme_id: str
    theme_name: str
    discovered: int
    included: int
    excluded: int
    awaiting_review: int
    downloaded_pdfs: int
    unreadable_pdfs: int
    measured_pages: int
    estimated_pages: int
    phase1_docs: int
    phase1_pages: int


@dataclass
class CoverageReport:
    rows: list[ThemeCoverageRow]
    unique_discovered: int
    unique_included: int
    unique_downloaded_pdfs: int
    unique_unreadable_pdfs: int
    unique_measured_pages: int
    unique_estimated_pages: int
    phase1_total_docs: int
    phase1_total_pages: int


def _count_pdf_pages(pdf_path: Path) -> int | None:
    try:
        return len(PdfReader(pdf_path).pages)
    except Exception:
        return None


def _latest_downloaded_paths(state: CampaignState) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for record in state.records:
        if record.status != "downloaded":
            continue
        raw_path = record.payload.get("path")
        if isinstance(raw_path, str) and raw_path.strip():
            paths[record.doi] = Path(raw_path)
    return paths


def build_coverage_report(
    themes_file: ThemesFile,
    *,
    campaign_root: Path,
    estimated_pages_per_doc: int = _DEFAULT_ESTIMATED_PAGES,
) -> CoverageReport:
    """Compute per-theme and globally deduplicated coverage against Phase 1 budgets."""
    rows: list[ThemeCoverageRow] = []
    seen_discovered: set[str] = set()
    seen_included: set[str] = set()
    seen_pdfs: dict[str, int] = {}
    seen_unreadable: set[str] = set()

    for theme in themes_file.themes:
        theme_dir = campaign_root / theme.id
        state = CampaignState(theme_dir / "state.jsonl")
        discovered_keys = set(state.latest)
        seen_discovered.update(discovered_keys)

        included = 0
        excluded = 0
        awaiting_review = 0
        screening_path = theme_dir / "screening-report.json"
        if screening_path.exists():
            raw_screen = json.loads(screening_path.read_text(encoding="utf-8"))
            for item in raw_screen.get("decisions", []):
                raw_key = item.get("doi")
                key = normalize_work_key(raw_key) if isinstance(raw_key, str) else None
                decision = item.get("decision")
                if decision == "include":
                    included += 1
                    if key is not None:
                        seen_included.add(key)
                elif decision == "exclude":
                    excluded += 1
                elif decision == "review":
                    awaiting_review += 1

        downloaded_pdfs = 0
        unreadable_pdfs = 0
        measured_pages = 0
        for key, pdf_path in _latest_downloaded_paths(state).items():
            if not pdf_path.exists():
                continue
            downloaded_pdfs += 1
            pages = _count_pdf_pages(pdf_path)
            if pages is None:
                unreadable_pdfs += 1
                seen_unreadable.add(key)
            else:
                measured_pages += pages
                seen_pdfs[key] = max(seen_pdfs.get(key, 0), pages)

        est_basis = included if screening_path.exists() else len(discovered_keys)
        readable_pdfs = downloaded_pdfs - unreadable_pdfs
        est_pages = measured_pages + max(0, est_basis - readable_pdfs) * estimated_pages_per_doc

        rows.append(
            ThemeCoverageRow(
                theme_id=theme.id,
                theme_name=theme.name,
                discovered=len(discovered_keys),
                included=included,
                excluded=excluded,
                awaiting_review=awaiting_review,
                downloaded_pdfs=downloaded_pdfs,
                unreadable_pdfs=unreadable_pdfs,
                measured_pages=measured_pages,
                estimated_pages=est_pages,
                phase1_docs=theme.budget.phase1_docs,
                phase1_pages=theme.budget.phase1_pages,
            )
        )

    unique_measured = sum(seen_pdfs.values())
    est_pool = seen_included if seen_included else seen_discovered
    unique_est = unique_measured + len(est_pool - set(seen_pdfs)) * estimated_pages_per_doc
    return CoverageReport(
        rows=rows,
        unique_discovered=len(seen_discovered),
        unique_included=len(seen_included),
        unique_downloaded_pdfs=len(seen_pdfs) + len(seen_unreadable - set(seen_pdfs)),
        unique_unreadable_pdfs=len(seen_unreadable),
        unique_measured_pages=unique_measured,
        unique_estimated_pages=unique_est,
        phase1_total_docs=sum(t.budget.phase1_docs for t in themes_file.themes),
        phase1_total_pages=sum(t.budget.phase1_pages for t in themes_file.themes),
    )


def write_coverage_report(report: CoverageReport, path: Path) -> None:
    """Write a human-readable Markdown coverage dashboard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Campaign Coverage Report",
        "",
        f"- **Unique Discovered**: {report.unique_discovered}",
        f"- **Unique Included**: {report.unique_included} / {report.phase1_total_docs} (Phase 1 target)",
        f"- **Unique Downloaded PDFs**: {report.unique_downloaded_pdfs}"
        + (
            f" ({report.unique_unreadable_pdfs} unreadable)"
            if report.unique_unreadable_pdfs
            else ""
        ),
        f"- **Measured Pages**: {report.unique_measured_pages} "
        f"(Estimated Total: {report.unique_estimated_pages} / {report.phase1_total_pages} pp)",
        "",
        "| Theme | Discovered | Included | Excluded | Review | PDFs | Measured pp | Phase 1 Target |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.rows:
        lines.append(
            f"| `{row.theme_id}` | {row.discovered} | {row.included} | {row.excluded} | "
            f"{row.awaiting_review} | {row.downloaded_pdfs} | {row.measured_pages} | "
            f"{row.phase1_docs} docs / {row.phase1_pages} pp |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
