from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from sci_rag.campaigns.discovery import (
    discover_by_dois,
    discover_by_osti,
    discover_by_topic,
    normalize_doi,
    normalize_work_key,
    snowball_from_dois,
)
from sci_rag.campaigns.state import CampaignState

FIXTURES = Path(__file__).parents[1] / "fixtures" / "campaigns"


class StubClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, str | int]]] = []

    async def get_json(
        self, url: str, *, params: dict[str, str | int] | None = None
    ) -> dict[str, Any]:
        self.calls.append((url, dict(params or {})))
        return self.responses.pop(0)


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10.7717/PEERJ.4375", "10.7717/peerj.4375"),
        ("https://doi.org/10.7717/PEERJ.4375", "10.7717/peerj.4375"),
        ("doi:10.7717/peerj.4375", "10.7717/peerj.4375"),
        ("not a doi", None),
        ("", None),
    ],
)
def test_normalize_doi(raw: str, expected: str | None) -> None:
    assert normalize_doi(raw) == expected


@pytest.mark.asyncio
async def test_openalex_cursor_paging_deduplicates_and_counts_malformed_records() -> None:
    first_page = _fixture("openalex_page1.json")
    first_page["results"][0]["abstract_inverted_index"] = {
        "Open": [0],
        "access": [1],
        "improves": [2],
        "visibility.": [3],
    }
    client = StubClient([first_page, _fixture("openalex_page2.json")])

    report = await discover_by_topic(
        client,
        "open access",
        max_results=10,
        per_page=3,
    )

    assert [work.doi for work in report.works] == [
        "10.7717/peerj.4375",
        "10.1038/s41586-020-2649-2",
    ]
    assert report.malformed_records == 1
    assert report.duplicate_records == 1
    assert report.works[0].authors == ["Heather Piwowar", "Jason Priem"]
    assert report.works[0].journal == "PeerJ"
    assert report.works[0].oa_status_hint == "gold"
    assert report.works[0].abstract == "Open access improves visibility."
    assert "abstract_inverted_index" in client.calls[0][1]["select"]
    assert [params["cursor"] for _url, params in client.calls] == ["*", "cursor-page-2"]
    assert all(params["search"] == "open access" for _url, params in client.calls)


@pytest.mark.asyncio
async def test_doi_file_uses_crossref_metadata_and_collapses_duplicate_forms(
    tmp_path: Path,
) -> None:
    doi_file = tmp_path / "dois.txt"
    doi_file.write_text(
        "# seed list\n10.7717/PEERJ.4375\nhttps://doi.org/10.7717/peerj.4375\ninvalid\n",
        encoding="utf-8",
    )
    crossref = _fixture("crossref_work.json")
    crossref["message"]["abstract"] = "<jats:p>Open access &amp; citation impact.</jats:p>"
    client = StubClient([crossref])

    report = await discover_by_dois(client, doi_file)

    assert [work.doi for work in report.works] == ["10.7717/peerj.4375"]
    assert report.duplicate_records == 1
    assert report.malformed_records == 1
    assert report.works[0].title.startswith("The state of OA")
    assert report.works[0].year == 2018
    assert report.works[0].license_hint == "https://creativecommons.org/licenses/by/4.0/"
    assert report.works[0].abstract == "Open access & citation impact."
    assert client.calls[0][0].endswith("10.7717%2Fpeerj.4375")


@pytest.mark.asyncio
async def test_malformed_openalex_envelope_fails_visibly() -> None:
    client = StubClient([{"meta": {}, "results": "not-a-list"}])

    with pytest.raises(ValueError, match="results"):
        await discover_by_topic(client, "rice straw", max_results=2)


@pytest.mark.asyncio
async def test_topic_discovery_skips_dois_already_in_campaign_state(tmp_path: Path) -> None:
    state = CampaignState(tmp_path / "state.jsonl")
    state.append(doi="10.7717/peerj.4375", status="discovered")
    client = StubClient([_fixture("openalex_page1.json"), _fixture("openalex_page2.json")])

    report = await discover_by_topic(
        client,
        "open access",
        max_results=10,
        per_page=3,
        state=state,
    )

    assert [work.doi for work in report.works] == ["10.1038/s41586-020-2649-2"]
    assert report.skipped_processed == 1
    assert state.is_processed("10.1038/s41586-020-2649-2")


@pytest.mark.asyncio
async def test_topic_discovery_does_no_network_work_when_state_is_at_total_cap(
    tmp_path: Path,
) -> None:
    state = CampaignState(tmp_path / "state.jsonl")
    state.append(doi="10.7717/peerj.4375", status="discovered")
    state.append(doi="10.1038/s41586-020-2649-2", status="discovered")
    client = StubClient([])

    report = await discover_by_topic(
        client,
        "open access",
        max_results=2,
        state=state,
    )

    assert report.works == []
    assert report.skipped_processed == 2
    assert client.calls == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10.2172/1987654", "10.2172/1987654"),
        ("osti:1987654", "osti:1987654"),
        ("OSTI:1987654", "osti:1987654"),
        ("url:AbC123", "url:abc123"),
        ("invalid-key", None),
    ],
)
def test_normalize_work_key(raw: str, expected: str | None) -> None:
    assert normalize_work_key(raw) == expected


@pytest.mark.asyncio
async def test_osti_discovery_handles_doi_and_non_doi_records(tmp_path: Path) -> None:
    class OstiStubClient(StubClient):
        async def get_json_value(
            self, url: str, *, params: dict[str, str | int] | None = None
        ) -> Any:
            self.calls.append((url, dict(params or {})))
            return self.responses.pop(0)

    page1 = [
        {
            "osti_id": 1987654,
            "doi": "10.2172/1987654",
            "title": "Sample Technical Report One",
            "authors": ["Doe, Jane"],
            "publication_date": "2024-03-01",
            "description": "Technical evaluation summary.",
            "research_orgs": ["National Lab"],
        },
        {
            "osti_id": "2001234",
            "title": "Regional Synthesis Report",
            "authors": ["Smith, John"],
            "publication_date": "05/12/2025",
            "description": "Regional assessment.",
        },
        {"title": "Missing IDs"},
    ]
    state = CampaignState(tmp_path / "state.jsonl")
    client = OstiStubClient([page1])

    report = await discover_by_osti(client, "open science", max_results=10, rows=5, state=state)

    assert [work.doi for work in report.works] == ["10.2172/1987654", "osti:2001234"]
    assert report.malformed_records == 1
    assert report.works[0].journal == "National Lab"
    assert report.works[1].year == 2025
    assert state.is_processed("osti:2001234")


@pytest.mark.asyncio
async def test_osti_discovery_keeps_rows_constant_across_pages_and_validates_envelopes() -> None:
    class OstiStubClient(StubClient):
        async def get_json_value(
            self, url: str, *, params: dict[str, str | int] | None = None
        ) -> Any:
            self.calls.append((url, dict(params or {})))
            return self.responses.pop(0)

    page1 = {
        "records": [
            {"osti_id": 101, "title": "First"},
            {"osti_id": 102, "title": "Second"},
        ]
    }
    page2 = [
        {"osti_id": 103, "title": "Third"},
        {"osti_id": 104, "title": "Fourth"},
    ]
    client = OstiStubClient([page1, page2])

    report = await discover_by_osti(client, "energy", max_results=3, rows=2)

    assert [work.doi for work in report.works] == ["osti:101", "osti:102", "osti:103"]
    assert [params["rows"] for _url, params in client.calls] == [2, 2]
    assert [params["page"] for _url, params in client.calls] == [1, 2]

    bad_client = OstiStubClient([{"unexpected": "shape"}])
    with pytest.raises(ValueError, match="OSTI response must be a list"):
        await discover_by_osti(bad_client, "energy", max_results=5, rows=2)


@pytest.mark.asyncio
async def test_snowball_from_dois_collects_backward_and_forward_citations(tmp_path: Path) -> None:
    doi_file = tmp_path / "seeds.txt"
    doi_file.write_text("10.7717/peerj.4375\n10.7717/peerj.4375\n", encoding="utf-8")

    seed_work = {
        "id": "https://openalex.org/W100",
        "doi": "https://doi.org/10.7717/peerj.4375",
        "referenced_works": ["https://openalex.org/W200"],
    }
    backward_page = {
        "results": [
            {
                "doi": "https://doi.org/10.1000/ref1",
                "title": "Referenced Paper",
                "publication_year": 2020,
            }
        ],
        "meta": {"next_cursor": None},
    }
    forward_page = {
        "results": [
            {
                "doi": "https://doi.org/10.1000/cite1",
                "title": "Citing Paper",
                "publication_year": 2024,
            },
            {
                "doi": "https://doi.org/10.1000/ref1",
                "title": "Duplicate Paper",
                "publication_year": 2020,
            },
        ],
        "meta": {"next_cursor": None},
    }
    state = CampaignState(tmp_path / "state.jsonl")
    client = StubClient([seed_work, backward_page, forward_page])

    report = await snowball_from_dois(
        client, doi_file, direction="both", max_results=10, state=state
    )

    assert [work.doi for work in report.works] == ["10.1000/ref1", "10.1000/cite1"]
    assert report.duplicate_records == 2
    assert client.calls[0][0].endswith("/doi:10.7717/peerj.4375")
    assert client.calls[1][1]["filter"] == "openalex:W200"
    assert client.calls[2][1]["filter"] == "cites:W100"
    assert state.is_processed("10.1000/cite1")


@pytest.mark.asyncio
async def test_snowball_batches_over_50_refs_handles_404_and_validates_direction(
    tmp_path: Path,
) -> None:
    doi_file = tmp_path / "seeds.txt"
    doi_file.write_text("10.1000/missing\n10.1000/seed\n", encoding="utf-8")

    class SnowballClient(StubClient):
        async def get_json(
            self, url: str, *, params: dict[str, str | int] | None = None
        ) -> dict[str, Any]:
            self.calls.append((url, dict(params or {})))
            nxt = self.responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    req = httpx.Request("GET", "https://api.openalex.org/works/doi:10.1000/missing")
    not_found = httpx.HTTPStatusError("404", request=req, response=httpx.Response(404, request=req))
    refs = [f"https://openalex.org/W{idx}" for idx in range(51)]
    seed_work = {"id": "https://openalex.org/W10", "referenced_works": refs}
    batch1 = {
        "results": [{"doi": "https://doi.org/10.1000/r1", "title": "R1"}],
        "meta": {"next_cursor": None},
    }
    batch2 = {
        "results": [{"doi": "https://doi.org/10.1000/r2", "title": "R2"}],
        "meta": {"next_cursor": None},
    }
    client = SnowballClient([not_found, seed_work, batch1, batch2])

    report = await snowball_from_dois(client, doi_file, direction="backward", max_results=10)

    assert [w.doi for w in report.works] == ["10.1000/r1", "10.1000/r2"]
    assert report.malformed_records == 1
    assert client.calls[2][1]["filter"].startswith("openalex:W0|")
    assert client.calls[3][1]["filter"] == "openalex:W50"

    with pytest.raises(ValueError, match="direction"):
        await snowball_from_dois(client, doi_file, direction="sideways")


@pytest.mark.asyncio
async def test_discover_by_topic_skips_excluded_doi_prefixes() -> None:
    page = {
        "results": [
            {"doi": "https://doi.org/10.3390/sample1", "title": "Excluded Publisher"},
            {"doi": "https://doi.org/10.1016/sample2", "title": "Kept Publisher"},
        ],
        "meta": {"next_cursor": None},
    }
    client = StubClient([page])
    report = await discover_by_topic(
        client,
        "biomass",
        max_results=10,
        exclude_doi_prefixes=["10.3390"],
    )
    assert [w.doi for w in report.works] == ["10.1016/sample2"]
