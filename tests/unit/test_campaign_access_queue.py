from __future__ import annotations

import json
from pathlib import Path

import pytest
from pypdf import PdfWriter
from typer.testing import CliRunner

from sci_rag.campaigns.access_queue import (
    export_needs_access,
    intake_inbox_pdfs,
    intake_restricted_pdfs,
)
from sci_rag.campaigns.discovery import CandidateWork
from sci_rag.campaigns.download import pdf_filename, readable_pdf_filename
from sci_rag.campaigns.state import CampaignState
from sci_rag.cli.main import app
from sci_rag.ingest.manifest import load_manifest

runner = CliRunner()


def _write_pdf(
    path: Path,
    *,
    metadata: dict[str, str] | None = None,
    page_texts: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    pages = page_texts or [""]
    for text in pages:
        page = writer.add_blank_page(width=400, height=400)
        if text:
            from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
            )
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 20 350 Td ({escaped}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if metadata:
        writer.add_metadata(metadata)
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

    filtered = export_needs_access(
        cdir,
        md_path=cdir / "filtered.md",
        exclude_doi_prefixes=["10.1000"],
    )
    assert filtered.items == []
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
    assert entries[0].license_source == "institutional_access_intake"


def test_intake_restricted_preserves_rights_across_reruns_and_mixed_sources(
    tmp_path: Path,
) -> None:
    cdir = tmp_path / "mixed_theme"
    state = CampaignState(cdir / "state.jsonl")

    # 1. Paywalled work with stale Unpaywall resolution ("open_commercial" or "unknown").
    state.append(
        doi="10.1000/paywalled",
        status="discovered",
        payload={"doi": "10.1000/paywalled", "title": "Paywalled", "authors": []},
    )
    state.append(
        doi="10.1000/paywalled",
        status="resolved",
        payload={
            "resolution": {
                "doi": "10.1000/paywalled",
                "is_oa": True,
                "oa_status": "hybrid",
                "license_string": "cc-by",
                "license_class": "open_commercial",
                "pdf_url": "https://example.org/broken.pdf",
                "landing_page_url": "https://example.org/broken",
            }
        },
    )

    # 2. OA work already downloaded.
    oa_pdf = cdir / "pdfs" / pdf_filename("10.1000/oa_ok")
    _write_pdf(oa_pdf)
    state.append(
        doi="10.1000/oa_ok",
        status="discovered",
        payload={"doi": "10.1000/oa_ok", "title": "OA Ok", "authors": []},
    )
    state.append(
        doi="10.1000/oa_ok",
        status="resolved",
        payload={
            "resolution": {
                "doi": "10.1000/oa_ok",
                "is_oa": True,
                "oa_status": "gold",
                "license_string": "cc-by",
                "license_class": "open_commercial",
                "pdf_url": "https://example.org/oa.pdf",
                "landing_page_url": "https://example.org/oa",
            }
        },
    )
    state.append(doi="10.1000/oa_ok", status="downloaded", payload={"path": str(oa_pdf)})

    # 3. Grey-lit work already downloaded with public license.
    grey_pdf = cdir / "pdfs" / pdf_filename("url:abcd1234")
    _write_pdf(grey_pdf)
    state.append(
        doi="url:abcd1234",
        status="discovered",
        payload={
            "doi": "url:abcd1234",
            "title": "Public Report",
            "authors": [],
            "source": "grey_lit",
            "url": "https://example.gov/report.pdf",
            "license_class": "public",
            "license_source": "us_gov",
        },
    )
    state.append(
        doi="url:abcd1234",
        status="downloaded",
        payload={
            "path": str(grey_pdf),
            "source": "grey_lit",
            "url": "https://example.gov/report.pdf",
            "license_class": "public",
            "license_source": "us_gov",
        },
    )

    # Place restricted PDF + one unmatched typo PDF.
    _write_pdf(cdir / "restricted" / pdf_filename("10.1000/paywalled"))
    _write_pdf(cdir / "restricted" / "typo_filename.pdf")

    first = intake_restricted_pdfs(cdir)
    assert first.accepted == ["10.1000/paywalled"]
    assert first.unmatched_files == ["typo_filename.pdf"]

    # Re-run intake_restricted_pdfs(); restricted must stay restricted, OA stays open_commercial,
    # and grey-lit stays public.
    second = intake_restricted_pdfs(cdir)
    assert second.manifest_path is not None
    by_title = {e.title: e for e in load_manifest(second.manifest_path)}
    assert by_title["Paywalled"].license_class == "restricted"
    assert by_title["OA Ok"].license_class == "open_commercial"
    assert by_title["Public Report"].license_class == "public"
    assert by_title["Public Report"].doi is None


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


def test_readable_pdf_filename_formats_cleanly_and_handles_edge_cases() -> None:
    w1 = CandidateWork(
        doi="10.1016/j.example.2024.01",
        title="A Techno-Economic Analysis of Biochar Production and Carbon Markets",
        authors=["Hernández-Betancur, Juan", "Smith, Jane"],
        year=2024,
    )
    name1 = readable_pdf_filename(w1)
    assert name1.startswith("2024_hernandez_betancur_techno_economic_analysis_biochar_production_")
    assert name1.endswith(".pdf")
    assert len(name1.rsplit("_", 1)[1]) == 10  # 6 hex chars + ".pdf"

    w2 = CandidateWork(
        doi="10.1000/second",
        title="Thermal Conversion Study",
        authors=["Ada Lovelace"],
        year=2023,
    )
    assert readable_pdf_filename(w2).startswith("2023_lovelace_thermal_conversion_study_")

    w3 = CandidateWork(doi="osti:999", title=None, authors=[], year=None)
    assert readable_pdf_filename(w3).startswith("nd_anon_untitled_")


def test_intake_inbox_matches_doi_title_multi_theme_and_fails_closed(tmp_path: Path) -> None:
    theme_a = tmp_path / "theme_a"
    theme_b = tmp_path / "theme_b"
    inbox = tmp_path / "inbox"
    inbox.mkdir()

    state_a = CampaignState(theme_a / "state.jsonl")
    state_b = CampaignState(theme_b / "state.jsonl")

    # Shared work across both themes (matches via PDF metadata DOI, stale OA resolution present).
    shared_payload = {
        "doi": "10.1016/j.shared.2022.01",
        "title": "Shared Reactor Kinetics Study",
        "authors": ["Ada Lovelace"],
        "year": 2022,
    }
    state_a.append(doi="10.1016/j.shared.2022.01", status="discovered", payload=shared_payload)
    state_a.append(
        doi="10.1016/j.shared.2022.01",
        status="resolved",
        payload={
            "resolution": {
                "doi": "10.1016/j.shared.2022.01",
                "is_oa": True,
                "oa_status": "hybrid",
                "license_string": "cc-by",
                "license_class": "open_commercial",
                "pdf_url": None,
                "landing_page_url": None,
            }
        },
    )
    state_b.append(doi="10.1016/j.shared.2022.01", status="discovered", payload=shared_payload)

    # Theme A work matched via page-1 DOI.
    state_a.append(
        doi="10.1021/acs.pageone.001",
        status="discovered",
        payload={
            "doi": "10.1021/acs.pageone.001",
            "title": "Catalytic Upgrading of Pyrolysis Vapors",
            "authors": ["Curie, Marie"],
            "year": 2023,
        },
    )

    # Theme B work matched via fuzzy title fallback (no DOI in PDF).
    state_b.append(
        doi="10.1002/nodoi.2025",
        status="discovered",
        payload={
            "doi": "10.1002/nodoi.2025",
            "title": "Regional Water Balance and Nutrient Recovery Across Agricultural Basins",
            "authors": ["Mendel, Gregor"],
            "year": 2025,
        },
    )

    # Cited work in catalog whose DOI appears on page 2 of an unrelated paper (must NOT match).
    state_a.append(
        doi="10.1000/cited-only",
        status="discovered",
        payload={
            "doi": "10.1000/cited-only",
            "title": "Completely Different Superconductor Measurement",
            "authors": ["Bardeen, John"],
            "year": 2020,
        },
    )

    _write_pdf(
        inbox / "1-s2.0-S0001-main.pdf",
        metadata={"/Subject": "doi:10.1016/j.shared.2022.01"},
        page_texts=["Shared Reactor Kinetics Study"],
    )
    _write_pdf(
        inbox / "acs_download.pdf",
        metadata={"/Title": "acs_download 1..10"},
        page_texts=["DOI: 10.1021/acs.pageone.001. Catalytic Upgrading of Pyrolysis Vapors"],
    )
    _write_pdf(
        inbox / "publisher_export_nodoi.pdf",
        page_texts=[
            "Regional Water Balance and Nutrient Recovery Across Agricultural Basins (2025)"
        ],
    )
    _write_pdf(
        inbox / "unrelated_citing_paper.pdf",
        page_texts=[
            "Unrelated Polymer Synthesis Note",
            "References: see 10.1000/cited-only for background.",
        ],
    )
    (inbox / "corrupt.pdf").write_bytes(b"<html>not a pdf</html>")

    report = intake_inbox_pdfs(inbox, [theme_a, theme_b])
    assert len(report.matched) == 3
    assert report.unmatched_files == ["unrelated_citing_paper.pdf"]
    assert report.rejected_invalid_pdf == ["corrupt.pdf"]

    by_src = {m.source_file: m for m in report.matched}
    assert by_src["1-s2.0-S0001-main.pdf"].campaigns == ("theme_a", "theme_b")
    assert by_src["1-s2.0-S0001-main.pdf"].match_method == "doi_metadata"
    assert by_src["1-s2.0-S0001-main.pdf"].target_filename.startswith(
        "2022_lovelace_shared_reactor_kinetics_study_"
    )
    assert by_src["acs_download.pdf"].campaigns == ("theme_a",)
    assert by_src["acs_download.pdf"].match_method == "doi_page1"
    assert by_src["publisher_export_nodoi.pdf"].campaigns == ("theme_b",)
    assert by_src["publisher_export_nodoi.pdf"].match_method == "title_page1"

    # Fail-closed license check even though shared work had stale OA resolution.
    entries_a = {e.doi: e for e in load_manifest(theme_a / "corpus.jsonl")}
    assert entries_a["10.1016/j.shared.2022.01"].license_class == "restricted"
    assert entries_a["10.1021/acs.pageone.001"].license_class == "restricted"
    assert Path(entries_a["10.1016/j.shared.2022.01"].path).name.startswith(
        "2022_lovelace_shared_reactor_kinetics_study_"
    )

    # Idempotent re-run with move_matched moves matched files into _processed/ without re-writing.
    (inbox / "corrupt.pdf").unlink()
    second = intake_inbox_pdfs(inbox, [theme_a, theme_b], move_matched=True)
    assert len(second.matched) == 3
    assert all(m.campaigns == () for m in second.matched)
    assert second.manifests_updated == []
    assert (inbox / "_processed" / "acs_download.pdf").exists()
    assert (inbox / "unrelated_citing_paper.pdf").exists()


def test_cli_campaign_needs_access_inbox_with_themes_file(tmp_path: Path) -> None:
    cdir = tmp_path / "theme_alpha"
    state = CampaignState(cdir / "state.jsonl")
    state.append(
        doi="10.1000/cli_inbox",
        status="discovered",
        payload={
            "doi": "10.1000/cli_inbox",
            "title": "CLI Inbox Test Study",
            "authors": ["Franklin, Rosalind"],
            "year": 2024,
        },
    )
    themes_yaml = tmp_path / "themes.yaml"
    themes_yaml.write_text(
        "\n".join(
            [
                "domain_name: Test Domain",
                "geo_scope: Test Region",
                "themes:",
                "  - id: theme_alpha",
                "    name: Theme Alpha",
                "    description: Test theme",
                "    criteria: Include test studies.",
                "    queries:",
                "      - test query",
                "    budget:",
                "      phase1_docs: 10",
                "      phase1_pages: 200",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inbox = tmp_path / "inbox"
    _write_pdf(
        inbox / "random_vendor_name.pdf",
        metadata={"/Subject": "10.1000/cli_inbox"},
    )

    res = runner.invoke(
        app,
        [
            "campaign",
            "needs-access",
            "--inbox",
            str(inbox),
            "--themes-file",
            str(themes_yaml),
            "--campaign-root",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "1 matched" in res.output
    assert (cdir / "corpus.jsonl").exists()
    restricted_pdfs = list((cdir / "restricted").glob("*.pdf"))
    assert len(restricted_pdfs) == 1
    assert restricted_pdfs[0].name.startswith("2024_franklin_cli_inbox_test_study_")


def test_intake_inbox_matches_scanned_cover_report_on_frontmatter_without_false_positive(
    tmp_path: Path,
) -> None:
    cdir = tmp_path / "theme_methods"
    state = CampaignState(cdir / "state.jsonl")
    state.append(
        doi="10.2172/99999",
        status="discovered",
        payload={
            "doi": "10.2172/99999",
            "title": "Model 1.5 - Transportation Fuel-Cycle Framework Methodology and Results",
            "authors": ["Wang, Michael"],
            "year": 1999,
        },
    )
    inbox = tmp_path / "inbox"
    # Blank scanned cover page 1, disclaimer page 2, actual title page on page 3.
    _write_pdf(
        inbox / "34035.pdf",
        metadata={"/Title": "TECH_RPT_V1"},
        page_texts=[
            "",
            "National Laboratory disclaimer notice and contract information.",
            "Model 1.5 Transportation Fuel-Cycle Framework Methodology and Results August 1999",
        ],
    )
    # Normal paper with full page 1 text that merely cites the report on page 3 must not match.
    _write_pdf(
        inbox / "citing_paper.pdf",
        page_texts=[
            (
                "Unrelated Catalytic Kinetics Study. Abstract: This paper investigates "
                "heterogeneous catalyst deactivation rates across temperature regimes in detail."
            ),
            "Methods section describing reactor setup.",
            "See Model 1.5 Transportation Fuel-Cycle Framework Methodology and Results (1999).",
        ],
    )

    report = intake_inbox_pdfs(inbox, [cdir])
    assert len(report.matched) == 1
    assert report.matched[0].source_file == "34035.pdf"
    assert report.matched[0].work_key == "10.2172/99999"
    assert report.matched[0].match_method == "title_frontmatter"
    assert report.unmatched_files == ["citing_paper.pdf"]
