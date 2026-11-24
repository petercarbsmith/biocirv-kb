from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from sci_rag.campaigns.build import load_discovered_candidates
from sci_rag.campaigns.dedup import merge_campaigns
from sci_rag.campaigns.download import pdf_filename
from sci_rag.campaigns.grey_lit import discover_grey_lit, fetch_grey_lit_pdfs, url_work_key
from sci_rag.campaigns.state import CampaignState
from sci_rag.cli.main import app
from sci_rag.ingest.manifest import load_manifest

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


@pytest.mark.asyncio
async def test_grey_lit_end_to_end_manifest_merge_and_edge_cases(tmp_path: Path) -> None:
    jsonl = tmp_path / "grey.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "url": "https://example.gov/good.pdf",
                        "title": "Public Agency Report",
                        "license_class": "public",
                        "license_source": "us_gov",
                    }
                ),
                json.dumps(
                    {
                        "url": "https://example.gov/fake.pdf",
                        "title": "HTML Stub With PDF Extension",
                    }
                ),
                json.dumps(
                    {
                        "url": "https://example.gov/huge.pdf",
                        "title": "Oversized PDF",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cdir = tmp_path / "policy_theme"
    state = CampaignState(cdir / "state.jsonl")
    discover_grey_lit(jsonl, state=state)

    # Pre-seed a valid resumed PDF on disk without a downloaded state record.
    resumed_key = url_work_key("https://example.gov/good.pdf")
    resumed_pdf = cdir / "pdfs" / pdf_filename(resumed_key)
    resumed_pdf.parent.mkdir(parents=True, exist_ok=True)
    resumed_pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n")

    class EdgeStubClient:
        @asynccontextmanager
        async def stream(self, url: str) -> Any:
            if url.endswith("fake.pdf"):
                yield httpx.Response(
                    200,
                    headers={"content-type": "application/pdf"},
                    content=b"<html>not actually pdf</html>",
                )
            else:
                yield httpx.Response(
                    200,
                    headers={"content-type": "application/pdf", "content-length": "9999"},
                    content=b"%PDF-1.4\n" + b"x" * 200,
                )

    outcomes = await fetch_grey_lit_pdfs(
        cdir,
        client=EdgeStubClient(),  # type: ignore[arg-type]
        max_pdf_bytes=100,
    )
    statuses = {o.doi: o.status for o in outcomes}
    assert statuses[resumed_key] == "resumed"
    assert statuses[url_work_key("https://example.gov/fake.pdf")] == "rejected"
    assert statuses[url_work_key("https://example.gov/huge.pdf")] == "failed"

    # Resumed PDF synced to state.jsonl and emitted to corpus.jsonl -> merge -> lint.
    reloaded = CampaignState(cdir / "state.jsonl")
    assert reloaded.latest[resumed_key].status == "downloaded"
    assert (
        not (cdir / "pdfs" / pdf_filename(url_work_key("https://example.gov/huge.pdf")))
        .with_suffix(".pdf.part")
        .exists()
    )

    merged_out = tmp_path / "merged.jsonl"
    merge_report = merge_campaigns([cdir], output_manifest=merged_out)
    assert merge_report.kept == 1
    assert merge_report.lint_report is not None and merge_report.lint_report.ok
    merged_entries = load_manifest(merged_out)
    assert merged_entries[0].doi is None
    assert merged_entries[0].url == "https://example.gov/good.pdf"
    assert merged_entries[0].license_class == "public"
