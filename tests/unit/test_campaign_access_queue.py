from __future__ import annotations

import json
from pathlib import Path

import pytest
from pypdf import PdfWriter
from typer.testing import CliRunner

from sci_rag.campaigns.access_queue import export_needs_access, intake_restricted_pdfs
from sci_rag.campaigns.download import pdf_filename
from sci_rag.campaigns.state import CampaignState
from sci_rag.cli.main import app
from sci_rag.ingest.manifest import load_manifest

runner = CliRunner()


def _write_pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with path.open("wb") as handle:
        writer.write(handle)


def test_export_needs_access_filters_included_skips_downloaded_and_writes_bib(
    tmp_path: Path,
) -> None:
    cdir = tmp_path / "theme_alpha"
    state = CampaignState(cdir / "state.jsonl")
    for doi, title in [
        ("10.1000/paywalled", "Paywalled Study"),
        ("10.1000/already_oa", "Already OA"),
        ("osti:5555", "OSTI Technical Report"),
    ]:
        state.append(
            doi=doi,
            status="discovered",
            payload={
                "doi": doi,
                "title": title,
                "year": 2024,
                "authors": ["Doe, Jane"],
                "journal": "Journal of Science",
            },
        )
    oa_pdf = cdir / "pdfs" / pdf_filename("10.1000/already_oa")
    _write_pdf(oa_pdf)
    state.append(doi="10.1000/already_oa", status="downloaded", payload={"path": str(oa_pdf)})

    with pytest.raises(ValueError, match=r"No screening-report\.json"):
        export_needs_access(cdir)

    (cdir / "screening-report.json").write_text(
        json.dumps(
            {
                "decisions": [
                    {"doi": "10.1000/paywalled", "decision": "include"},
                    {"doi": "10.1000/already_oa", "decision": "include"},
                    {"doi": "osti:5555", "decision": "exclude"},
                ]
            }
        ),
        encoding="utf-8",
    )

    report = export_needs_access(cdir, bib_path=cdir / "needs_access.bib")
    assert [item.work.doi for item in report.items] == ["10.1000/paywalled"]
    md_text = (cdir / "needs_access.md").read_text(encoding="utf-8")
    assert "Paywalled Study" in md_text
    assert "https://doi.org/10.1000/paywalled" in md_text
    bib_text = (cdir / "needs_access.bib").read_text(encoding="utf-8")
    assert "doi = {10.1000/paywalled}" in bib_text


def test_intake_restricted_pdfs_validates_pdf_and_enforces_restricted_license(
    tmp_path: Path,
) -> None:
    cdir = tmp_path / "theme_alpha"
    state = CampaignState(cdir / "state.jsonl")
    state.append(
        doi="10.1000/paywalled",
        status="discovered",
        payload={"doi": "10.1000/paywalled", "title": "Paywalled", "authors": []},
    )
    state.append(
        doi="10.1000/corrupt",
        status="discovered",
        payload={"doi": "10.1000/corrupt", "title": "Corrupt", "authors": []},
    )
    restricted_dir = cdir / "restricted"
    _write_pdf(restricted_dir / pdf_filename("10.1000/paywalled"))
    (restricted_dir / pdf_filename("10.1000/corrupt")).write_bytes(b"<html>paywall</html>")

    report = intake_restricted_pdfs(cdir)
    assert report.accepted == ["10.1000/paywalled"]
    assert report.rejected_invalid_pdf == ["10.1000/corrupt"]
    assert report.manifest_path is not None

    entries = load_manifest(report.manifest_path)
    assert len(entries) == 1
    assert entries[0].license_class == "restricted"
    assert entries[0].license_source == "unpaywall:institutional_access_intake"


def test_cli_campaign_needs_access_export_and_intake(tmp_path: Path) -> None:
    cdir = tmp_path / "theme_alpha"
    state = CampaignState(cdir / "state.jsonl")
    state.append(
        doi="10.1000/p1",
        status="discovered",
        payload={"doi": "10.1000/p1", "title": "Paper 1", "authors": []},
    )
    (cdir / "screening-report.json").write_text(
        json.dumps({"decisions": [{"doi": "10.1000/p1", "decision": "include"}]}),
        encoding="utf-8",
    )

    res_exp = runner.invoke(
        app,
        [
            "campaign",
            "needs-access",
            "--name",
            "theme_alpha",
            "--campaign-root",
            str(tmp_path),
            "--bib",
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    assert (cdir / "needs_access.md").exists()
    assert (cdir / "needs_access.bib").exists()

    _write_pdf(cdir / "restricted" / pdf_filename("10.1000/p1"))
    res_in = runner.invoke(
        app,
        [
            "campaign",
            "needs-access",
            "--name",
            "theme_alpha",
            "--campaign-root",
            str(tmp_path),
            "--intake",
        ],
    )
    assert res_in.exit_code == 0, res_in.output
    assert "1 accepted" in res_in.output
