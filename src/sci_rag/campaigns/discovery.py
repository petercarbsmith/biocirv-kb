"""Discover scientific works from a topic or a DOI seed file.

The public functions return one normalized record shape regardless of the
upstream catalog. Network and persistence seams are injected so discovery is
fully testable offline and a campaign can resume without a database.
"""

from __future__ import annotations

import html
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, unquote

import httpx

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
CROSSREF_WORKS_URL = "https://api.crossref.org/works"
OSTI_RECORDS_URL = "https://www.osti.gov/api/v1/records"
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)
_DOI_PREFIX_RE = re.compile(
    r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)",
    re.IGNORECASE,
)
_OSTI_KEY_RE = re.compile(r"^osti:(\d+)$", re.IGNORECASE)
_URL_KEY_RE = re.compile(r"^url:([a-z0-9_-]+)$", re.IGNORECASE)


class JsonClient(Protocol):
    async def get_json(
        self, url: str, *, params: Mapping[str, str | int] | None = None
    ) -> dict[str, Any]: ...


class CampaignStateSink(Protocol):
    @property
    def processed_dois(self) -> set[str]: ...

    def is_processed(self, doi: str) -> bool: ...

    def append(
        self,
        *,
        doi: str,
        status: str,
        payload: dict[str, Any] | None = None,
    ) -> None: ...


@dataclass(frozen=True)
class CandidateWork:
    doi: str
    title: str | None = None
    year: int | None = None
    authors: list[str] = field(default_factory=list)
    journal: str | None = None
    oa_status_hint: str | None = None
    license_hint: str | None = None
    source: str = "unknown"
    abstract: str | None = None


@dataclass
class DiscoveryReport:
    works: list[CandidateWork] = field(default_factory=list)
    malformed_records: int = 0
    duplicate_records: int = 0
    skipped_processed: int = 0


def normalize_doi(value: str) -> str | None:
    """Return a lowercase bare DOI, or ``None`` for an invalid value."""
    if not isinstance(value, str):
        return None
    normalized = unquote(value.strip())
    normalized = _DOI_PREFIX_RE.sub("", normalized).strip().lower()
    if not normalized or any(character.isspace() for character in normalized):
        return None
    return normalized if _DOI_RE.fullmatch(normalized) else None


def normalize_work_key(value: str) -> str | None:
    """Return a canonical work key (bare DOI, ``osti:<id>``, or ``url:<hash>``)."""
    doi = normalize_doi(value)
    if doi is not None:
        return doi
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    osti_match = _OSTI_KEY_RE.fullmatch(cleaned)
    if osti_match:
        return f"osti:{osti_match.group(1)}"
    url_match = _URL_KEY_RE.fullmatch(cleaned)
    if url_match:
        return f"url:{url_match.group(1).lower()}"
    return None


def normalize_doi_prefix(value: str) -> str:
    """Normalize a DOI registrant prefix (for example ``10.3390/``) for prefix checks."""
    cleaned = _DOI_PREFIX_RE.sub("", value.strip()).strip().lower()
    if cleaned and not cleaned.endswith("/"):
        cleaned = f"{cleaned}/"
    return cleaned


def matches_excluded_prefix(work_key: str, prefixes: Sequence[str] | None) -> bool:
    """Return True when ``work_key`` starts with any excluded DOI prefix."""
    if not prefixes:
        return False
    lowered = work_key.strip().lower()
    return any(
        norm and lowered.startswith(norm)
        for prefix in prefixes
        if (norm := normalize_doi_prefix(prefix))
    )


async def discover_by_topic(
    client: JsonClient,
    topic: str,
    *,
    max_results: int = 100,
    per_page: int = 100,
    state: CampaignStateSink | None = None,
    api_key: str | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    exclude_doi_prefixes: Sequence[str] | None = None,
) -> DiscoveryReport:
    """Page OpenAlex by cursor and return normalized, unique DOI records."""
    topic = " ".join(topic.split())
    if not topic:
        raise ValueError("topic must not be empty")
    if max_results <= 0:
        raise ValueError("max_results must be positive")
    if not 1 <= per_page <= 100:
        raise ValueError("per_page must be between 1 and 100")

    report = DiscoveryReport()
    processed_count = len(state.processed_dois) if state is not None else 0
    report.skipped_processed = processed_count
    new_result_limit = max(0, max_results - processed_count)
    seen: set[str] = set()
    cursor: str | None = "*"
    used_cursors: set[str] = set()

    while cursor is not None and len(report.works) < new_result_limit:
        if cursor in used_cursors:
            raise ValueError("OpenAlex repeated a cursor instead of advancing")
        used_cursors.add(cursor)
        params: dict[str, str | int] = {
            "search": topic,
            "cursor": cursor,
            "per_page": min(per_page, new_result_limit - len(report.works)),
            "select": (
                "doi,title,abstract_inverted_index,publication_year,authorships,primary_location,"
                "open_access,best_oa_location"
            ),
        }
        if api_key:
            params["api_key"] = api_key
        if year_min is not None or year_max is not None:
            lo = str(year_min) if year_min is not None else ""
            hi = str(year_max) if year_max is not None else ""
            params["filter"] = f"publication_year:{lo}-{hi}"
        payload = await client.get_json(OPENALEX_WORKS_URL, params=params)
        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise ValueError("OpenAlex response results must be a list")

        for raw in raw_results:
            candidate = _candidate_from_openalex(raw)
            if candidate is None:
                report.malformed_records += 1
                continue
            if matches_excluded_prefix(candidate.doi, exclude_doi_prefixes):
                continue
            if candidate.doi in seen:
                report.duplicate_records += 1
                continue
            seen.add(candidate.doi)
            if state is not None and state.is_processed(candidate.doi):
                continue
            _record_candidate(report, candidate, state)
            if len(report.works) == new_result_limit:
                break

        meta = payload.get("meta")
        if not isinstance(meta, dict):
            raise ValueError("OpenAlex response meta must be an object")
        next_cursor = meta.get("next_cursor")
        if next_cursor is not None and not isinstance(next_cursor, str):
            raise ValueError("OpenAlex next_cursor must be a string or null")
        cursor = next_cursor
        if not raw_results:
            break

    return report


async def discover_by_dois(
    client: JsonClient,
    path: Path,
    *,
    state: CampaignStateSink | None = None,
) -> DiscoveryReport:
    """Read DOI seeds, enrich them through Crossref, and deduplicate them."""
    report = DiscoveryReport()
    seen: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        raw_line = raw_line.strip()
        if not raw_line or raw_line.startswith("#"):
            continue
        doi = normalize_doi(raw_line)
        if doi is None:
            report.malformed_records += 1
            continue
        if doi in seen:
            report.duplicate_records += 1
            continue
        seen.add(doi)
        if state is not None and state.is_processed(doi):
            report.skipped_processed += 1
            continue

        payload = await client.get_json(f"{CROSSREF_WORKS_URL}/{quote(doi, safe='')}")
        candidate = _candidate_from_crossref(payload)
        if candidate is None:
            report.malformed_records += 1
            continue
        _record_candidate(report, candidate, state)
    return report


async def discover_by_osti(
    client: JsonClient,
    topic: str,
    *,
    max_results: int = 100,
    rows: int = 50,
    state: CampaignStateSink | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    exclude_doi_prefixes: Sequence[str] | None = None,
) -> DiscoveryReport:
    """Page DOE OSTI.gov records and return normalized, unique candidate works."""
    topic = " ".join(topic.split())
    if not topic:
        raise ValueError("topic must not be empty")
    if max_results <= 0:
        raise ValueError("max_results must be positive")
    if not 1 <= rows <= 100:
        raise ValueError("rows must be between 1 and 100")

    report = DiscoveryReport()
    processed_count = len(state.processed_dois) if state is not None else 0
    report.skipped_processed = processed_count
    new_result_limit = max(0, max_results - processed_count)
    seen: set[str] = set()
    page = 1

    while len(report.works) < new_result_limit:
        params: dict[str, str | int] = {"q": topic, "rows": rows, "page": page}
        if year_min is not None:
            params["publication_date_start"] = f"01/01/{year_min}"
        if year_max is not None:
            params["publication_date_end"] = f"12/31/{year_max}"
        payload = await _fetch_json_value(client, OSTI_RECORDS_URL, params=params)
        if isinstance(payload, dict) and isinstance(payload.get("records"), list):
            raw_results = payload["records"]
        elif isinstance(payload, list):
            raw_results = payload
        else:
            raise ValueError("OSTI response must be a list of records")

        for raw in raw_results:
            candidate = _candidate_from_osti(raw)
            if candidate is None:
                report.malformed_records += 1
                continue
            if matches_excluded_prefix(candidate.doi, exclude_doi_prefixes):
                continue
            if candidate.doi in seen:
                report.duplicate_records += 1
                continue
            seen.add(candidate.doi)
            if state is not None and state.is_processed(candidate.doi):
                continue
            _record_candidate(report, candidate, state)
            if len(report.works) == new_result_limit:
                break

        if len(raw_results) < rows:
            break
        page += 1

    return report


async def snowball_from_dois(
    client: JsonClient,
    path: Path,
    *,
    direction: str = "both",
    max_results: int = 100,
    per_page: int = 100,
    state: CampaignStateSink | None = None,
    api_key: str | None = None,
    exclude_doi_prefixes: Sequence[str] | None = None,
) -> DiscoveryReport:
    """Expand seed DOIs via OpenAlex forward (cited-by) and/or backward (references) links."""
    if direction not in {"both", "forward", "backward"}:
        raise ValueError("direction must be 'both', 'forward', or 'backward'")
    if max_results <= 0:
        raise ValueError("max_results must be positive")
    if not 1 <= per_page <= 100:
        raise ValueError("per_page must be between 1 and 100")

    report = DiscoveryReport()
    seen_seeds: set[str] = set()
    seed_dois: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        raw_line = raw_line.strip()
        if not raw_line or raw_line.startswith("#"):
            continue
        doi = normalize_doi(raw_line)
        if doi is None:
            report.malformed_records += 1
            continue
        if doi in seen_seeds:
            report.duplicate_records += 1
            continue
        seen_seeds.add(doi)
        seed_dois.append(doi)

    seen: set[str] = set(seen_seeds)
    seen_ref_ids: set[str] = set()
    select_fields = (
        "doi,title,abstract_inverted_index,publication_year,authorships,primary_location,"
        "open_access,best_oa_location"
    )

    for seed_doi in seed_dois:
        if len(report.works) >= max_results:
            break
        seed_params: dict[str, str | int] = {"select": "id,doi,referenced_works"}
        if api_key:
            seed_params["api_key"] = api_key
        try:
            seed_work = await client.get_json(
                f"{OPENALEX_WORKS_URL}/doi:{quote(seed_doi, safe='/')}",
                params=seed_params,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                report.malformed_records += 1
                continue
            raise
        openalex_id = _short_openalex_id(seed_work.get("id"))
        if openalex_id is None:
            report.malformed_records += 1
            continue

        if direction in {"backward", "both"} and len(report.works) < max_results:
            raw_refs = seed_work.get("referenced_works")
            ref_ids: list[str] = []
            if isinstance(raw_refs, list):
                for raw_ref in raw_refs:
                    short_id = _short_openalex_id(raw_ref)
                    if short_id is not None and short_id not in seen_ref_ids:
                        seen_ref_ids.add(short_id)
                        ref_ids.append(short_id)
            for start in range(0, len(ref_ids), 50):
                if len(report.works) >= max_results:
                    break
                batch = ref_ids[start : start + 50]
                await _collect_openalex_filter(
                    client,
                    filter_expr=f"openalex:{'|'.join(batch)}",
                    select_fields=select_fields,
                    max_results=max_results,
                    per_page=min(per_page, 50),
                    seen=seen,
                    report=report,
                    state=state,
                    api_key=api_key,
                    exclude_doi_prefixes=exclude_doi_prefixes,
                )

        if direction in {"forward", "both"} and len(report.works) < max_results:
            await _collect_openalex_filter(
                client,
                filter_expr=f"cites:{openalex_id}",
                select_fields=select_fields,
                max_results=max_results,
                per_page=per_page,
                seen=seen,
                report=report,
                state=state,
                api_key=api_key,
                exclude_doi_prefixes=exclude_doi_prefixes,
            )

    return report


async def _collect_openalex_filter(
    client: JsonClient,
    *,
    filter_expr: str,
    select_fields: str,
    max_results: int,
    per_page: int,
    seen: set[str],
    report: DiscoveryReport,
    state: CampaignStateSink | None,
    api_key: str | None,
    exclude_doi_prefixes: Sequence[str] | None = None,
) -> None:
    cursor: str | None = "*"
    used_cursors: set[str] = set()
    while cursor is not None and len(report.works) < max_results:
        if cursor in used_cursors:
            raise ValueError("OpenAlex repeated a cursor instead of advancing")
        used_cursors.add(cursor)
        params: dict[str, str | int] = {
            "filter": filter_expr,
            "cursor": cursor,
            "per_page": min(per_page, max_results - len(report.works)),
            "select": select_fields,
        }
        if api_key:
            params["api_key"] = api_key
        payload = await client.get_json(OPENALEX_WORKS_URL, params=params)
        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise ValueError("OpenAlex response results must be a list")

        for raw in raw_results:
            candidate = _candidate_from_openalex(raw)
            if candidate is None:
                report.malformed_records += 1
                continue
            if matches_excluded_prefix(candidate.doi, exclude_doi_prefixes):
                continue
            if candidate.doi in seen:
                report.duplicate_records += 1
                continue
            seen.add(candidate.doi)
            if state is not None and state.is_processed(candidate.doi):
                report.skipped_processed += 1
                continue
            _record_candidate(report, candidate, state)
            if len(report.works) >= max_results:
                break

        meta = payload.get("meta")
        if not isinstance(meta, dict):
            raise ValueError("OpenAlex response meta must be an object")
        next_cursor = meta.get("next_cursor")
        if next_cursor is not None and not isinstance(next_cursor, str):
            raise ValueError("OpenAlex next_cursor must be a string or null")
        cursor = next_cursor
        if not raw_results:
            break


async def _fetch_json_value(
    client: JsonClient,
    url: str,
    *,
    params: Mapping[str, str | int] | None = None,
) -> Any:
    getter = getattr(client, "get_json_value", None)
    if callable(getter):
        return await getter(url, params=params)
    return await client.get_json(url, params=params)


def _short_openalex_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().rstrip("/")
    if not cleaned:
        return None
    tail = cleaned.rsplit("/", 1)[-1]
    return tail if tail.startswith("W") and tail[1:].isdigit() else None


def _candidate_from_osti(raw: Any) -> CandidateWork | None:
    if not isinstance(raw, dict):
        return None
    doi = normalize_doi(raw.get("doi") or "")
    osti_id = raw.get("osti_id")
    if doi is not None:
        work_key = doi
    elif osti_id is not None and str(osti_id).strip().isdigit():
        work_key = f"osti:{str(osti_id).strip()}"
    else:
        return None

    title = raw.get("title")
    raw_authors = raw.get("authors")
    authors: list[str] = []
    if isinstance(raw_authors, list):
        for author in raw_authors:
            if isinstance(author, str) and author.strip():
                authors.append(" ".join(author.split()))

    year: int | None = None
    pub_date = raw.get("publication_date")
    if isinstance(pub_date, str):
        year_match = re.search(r"\b((?:19|20)\d{2})\b", pub_date)
        if year_match:
            year = int(year_match.group(1))

    journal = raw.get("journal_name")
    if not isinstance(journal, str) or not journal.strip():
        orgs = raw.get("research_orgs")
        if isinstance(orgs, list) and orgs and isinstance(orgs[0], str) and orgs[0].strip():
            journal = orgs[0]
        else:
            journal = None

    abstract = raw.get("description")
    return CandidateWork(
        doi=work_key,
        title=title.strip() if isinstance(title, str) and title.strip() else None,
        year=year,
        authors=authors,
        journal=journal.strip() if isinstance(journal, str) and journal.strip() else None,
        abstract=" ".join(abstract.split())
        if isinstance(abstract, str) and abstract.strip()
        else None,
        source="osti",
    )


def _record_candidate(
    report: DiscoveryReport,
    candidate: CandidateWork,
    state: CampaignStateSink | None,
) -> None:
    report.works.append(candidate)
    if state is not None:
        state.append(doi=candidate.doi, status="discovered", payload=asdict(candidate))


def _candidate_from_openalex(raw: Any) -> CandidateWork | None:
    if not isinstance(raw, dict):
        return None
    doi = normalize_doi(raw.get("doi", ""))
    if doi is None:
        return None
    authors: list[str] = []
    raw_authorships = raw.get("authorships")
    if isinstance(raw_authorships, list):
        for authorship in raw_authorships:
            if not isinstance(authorship, dict) or not isinstance(authorship.get("author"), dict):
                continue
            name = authorship["author"].get("display_name")
            if isinstance(name, str) and name.strip():
                authors.append(" ".join(name.split()))

    location = raw.get("primary_location")
    source = location.get("source") if isinstance(location, dict) else None
    journal = source.get("display_name") if isinstance(source, dict) else None
    open_access = raw.get("open_access")
    oa_status = open_access.get("oa_status") if isinstance(open_access, dict) else None
    best_location = raw.get("best_oa_location")
    license_hint = best_location.get("license") if isinstance(best_location, dict) else None
    year = raw.get("publication_year")
    title = raw.get("title")
    return CandidateWork(
        doi=doi,
        title=title.strip() if isinstance(title, str) and title.strip() else None,
        abstract=_abstract_from_openalex(raw.get("abstract_inverted_index")),
        year=year if isinstance(year, int) and not isinstance(year, bool) else None,
        authors=authors,
        journal=journal.strip() if isinstance(journal, str) and journal.strip() else None,
        oa_status_hint=oa_status if isinstance(oa_status, str) else None,
        license_hint=license_hint if isinstance(license_hint, str) else None,
        source="openalex",
    )


def _candidate_from_crossref(payload: dict[str, Any]) -> CandidateWork | None:
    message = payload.get("message")
    if not isinstance(message, dict):
        return None
    doi = normalize_doi(message.get("DOI", ""))
    if doi is None:
        return None
    titles = message.get("title")
    title = (
        titles[0] if isinstance(titles, list) and titles and isinstance(titles[0], str) else None
    )
    journals = message.get("container-title")
    journal = (
        journals[0]
        if isinstance(journals, list) and journals and isinstance(journals[0], str)
        else None
    )
    authors: list[str] = []
    raw_authors = message.get("author")
    if isinstance(raw_authors, list):
        for raw_author in raw_authors:
            if not isinstance(raw_author, dict):
                continue
            name = " ".join(
                part.strip()
                for part in (raw_author.get("given"), raw_author.get("family"))
                if isinstance(part, str) and part.strip()
            )
            if name:
                authors.append(name)
    year = _crossref_year(message)
    raw_licenses = message.get("license")
    license_hint = None
    if isinstance(raw_licenses, list):
        for raw_license in raw_licenses:
            if isinstance(raw_license, dict) and isinstance(raw_license.get("URL"), str):
                license_hint = raw_license["URL"]
                break
    return CandidateWork(
        doi=doi,
        title=title.strip() if title and title.strip() else None,
        abstract=_abstract_from_crossref(message.get("abstract")),
        year=year,
        authors=authors,
        journal=journal.strip() if journal and journal.strip() else None,
        license_hint=license_hint,
        source="crossref",
    )


def _abstract_from_openalex(raw: Any) -> str | None:
    """Reconstruct OpenAlex's inverted-index abstract without guessing gaps."""
    if not isinstance(raw, dict):
        return None
    positioned: dict[int, str] = {}
    for token, raw_positions in raw.items():
        if not isinstance(token, str) or not isinstance(raw_positions, list):
            return None
        for position in raw_positions:
            if (
                isinstance(position, bool)
                or not isinstance(position, int)
                or position < 0
                or position in positioned
            ):
                return None
            positioned[position] = token
    if not positioned or sorted(positioned) != list(range(len(positioned))):
        return None
    return " ".join(positioned[position] for position in range(len(positioned)))


def _abstract_from_crossref(raw: Any) -> str | None:
    """Normalize Crossref's optional JATS fragment to plain screening text."""
    if not isinstance(raw, str):
        return None
    without_tags = re.sub(r"<[^>]+>", " ", raw)
    normalized = " ".join(html.unescape(without_tags).split())
    return normalized or None


def _crossref_year(message: dict[str, Any]) -> int | None:
    for field_name in ("published", "published-print", "published-online", "issued"):
        value = message.get(field_name)
        parts = value.get("date-parts") if isinstance(value, dict) else None
        if (
            isinstance(parts, list)
            and parts
            and isinstance(parts[0], list)
            and parts[0]
            and isinstance(parts[0][0], int)
            and not isinstance(parts[0][0], bool)
        ):
            return parts[0][0]
    return None
