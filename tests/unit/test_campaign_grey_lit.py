from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from sci_rag.campaigns.build import load_discovered_candidates
from sci_rag.campaigns.grey_lit import discover_grey_lit, fetch_grey_lit_pdfs, url_work_key
from sci_rag.campaigns.state import CampaignState
from sci_rag.cli.main import app

runner = CliRunner()


def test_discover_grey_lit_assigns_url_keys_deduplicates_and_reloads(tmp_path: Path) -> None:
    jsonl = tmp_path / "grey.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                "# agency reports",
                json.dumps(
                    {
                        "url": "https://example.gov/reports/2025.pdf",
                        "title": "Annual Regional Report 2025",
                        "authors": ["State Agency"],
                        "year": 2025,
                        "publisher": "State Agency",
                        "license_class": "public",
                    }
                ),
                json.dumps(
                    {
                        "url": "https://example.gov/reports/2025.pdf#page=2",
                        "title": "Duplicate URL with fragment",
                    }
                ),
                '{"url": "ftp://invalid", "title": "Bad scheme"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    state = CampaignState(tmp_path / "state.jsonl")
    report = discover_grey_lit(jsonl, state=state)

    expected_key = url_work_key("https://example.gov/reports/2025.pdf")
    assert [w.doi for w in report.works] == [expected_key]
    assert report.duplicate_records == 1
    assert report.malformed_records == 1

    reloaded = load_discovered_candidates(CampaignState(tmp_path / "state.jsonl"))
    assert [w.doi for w in reloaded] == [expected_key]
    assert reloaded[0].source == "grey_lit"


@pytest.mark.asyncio
async def test_fetch_grey_lit_pdfs_verifies_pdf_and_rejects_html(tmp_path: Path) -> None:
    jsonl = tmp_path / "grey.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                json.dumps({"url": "https://example.gov/valid.pdf", "title": "Valid PDF"}),
                json.dumps({"url": "https://example.gov/landing.html", "title": "HTML Page"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cdir = tmp_path / "policy_theme"
    state = CampaignState(cdir / "state.jsonl")
    discover_grey_lit(jsonl, state=state)

    class StubStreamClient:
        @asynccontextmanager
        async def stream(self, url: str) -> Any:
            if url.endswith("valid.pdf"):
                resp = httpx.Response(
                    200,
                    headers={"content-type": "application/pdf"},
                    content=b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n",
                )
            else:
                resp = httpx.Response(
                    200,
                    headers={"content-type": "text/html"},
                    content=b"<html><body>Not a PDF</body></html>",
                )
            yield resp

    outcomes = await fetch_grey_lit_pdfs(cdir, client=StubStreamClient())  # type: ignore[arg-type]
    by_status = {o.status: o for o in outcomes}
    assert "downloaded" in by_status
    assert "rejected" in by_status
    assert by_status["downloaded"].path is not None and by_status["downloaded"].path.exists()


def test_cli_campaign_grey_lit(tmp_path: Path) -> None:
    jsonl = tmp_path / "grey.jsonl"
    jsonl.write_text(
        json.dumps({"url": "https://example.gov/doc.pdf", "title": "Agency Guidance"}) + "\n",
        encoding="utf-8",
    )
    res = runner.invoke(
        app,
        [
            "campaign",
            "grey-lit",
            "--file",
            str(jsonl),
            "--name",
            "policy_theme",
            "--campaign-root",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "1 discovered" in res.output
    assert (tmp_path / "policy_theme" / "state.jsonl").exists()
