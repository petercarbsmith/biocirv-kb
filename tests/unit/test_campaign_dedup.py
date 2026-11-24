from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from sci_rag.campaigns.dedup import merge_campaigns
from sci_rag.cli.main import app
from sci_rag.ingest.manifest import load_manifest

runner = CliRunner()


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_merge_campaigns_deduplicates_across_themes_and_existing_corpus(tmp_path: Path) -> None:
    existing_pdf = tmp_path / "data" / "raw" / "existing.pdf"
    existing_pdf.parent.mkdir(parents=True)
    existing_pdf.write_bytes(b"%PDF-1.4\n")

    existing_manifest = tmp_path / "data" / "corpus.jsonl"
    _write_manifest(
        existing_manifest,
        [
            {
                "path": "raw/existing.pdf",
                "title": "Existing Baseline Study on Regional Systems",
                "doi": "10.1000/existing",
                "license_class": "public",
                "source": "seed",
            }
        ],
    )

    c1 = tmp_path / "campaigns" / "theme_alpha"
    c2 = tmp_path / "campaigns" / "theme_beta"
    for folder, fname in [
        (c1, "a.pdf"),
        (c1, "b.pdf"),
        (c2, "c.pdf"),
        (c2, "d.pdf"),
        (c2, "e.pdf"),
    ]:
        pdf = folder / "pdfs" / fname
        pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.write_bytes(b"%PDF-1.4\n")

    _write_manifest(
        c1 / "corpus.jsonl",
        [
            {
                "path": "pdfs/a.pdf",
                "title": "Existing Baseline Study on Regional Systems",
                "doi": "10.1000/existing",
                "license_class": "open_commercial",
                "source": "campaign:theme_alpha",
            },
            {
                "path": "pdfs/b.pdf",
                "title": "Unique Alpha Study on Transport Networks",
                "doi": "10.1000/alpha1",
                "url": "https://example.org/alpha1",
                "license_class": "open_commercial",
                "source": "campaign:theme_alpha",
            },
        ],
    )
    _write_manifest(
        c2 / "corpus.jsonl",
        [
            {
                "path": "pdfs/c.pdf",
                "title": "Duplicate DOI in Beta",
                "doi": "10.1000/alpha1",
                "license_class": "open_commercial",
                "source": "campaign:theme_beta",
            },
            {
                "path": "pdfs/d.pdf",
                "title": "Unique Alpha Study on Transport Network",  # fuzzy match
                "doi": "10.1000/other",
                "license_class": "open_commercial",
                "source": "campaign:theme_beta",
            },
            {
                "path": "pdfs/e.pdf",
                "title": "Completely Distinct Beta Study",
                "doi": "10.1000/beta1",
                "license_class": "restricted",
                "source": "campaign:theme_beta",
            },
        ],
    )

    out = tmp_path / "campaigns" / "merged_corpus.jsonl"
    report = merge_campaigns(
        [c1, c2],
        output_manifest=out,
        against_manifest=existing_manifest,
    )

    assert report.kept == 2
    assert report.skipped_existing_corpus == 1
    assert report.duplicate_dois == 1
    assert report.duplicate_titles == 1
    assert report.lint_report is not None and report.lint_report.ok
    merged = load_manifest(out)
    assert [e.doi for e in merged] == ["10.1000/alpha1", "10.1000/beta1"]


def test_cli_campaign_merge(tmp_path: Path) -> None:
    c1 = tmp_path / "c1"
    pdf = c1 / "pdfs" / "doc.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"%PDF-1.4\n")
    _write_manifest(
        c1 / "corpus.jsonl",
        [
            {
                "path": "pdfs/doc.pdf",
                "title": "Clean Document",
                "doi": "10.1000/clean",
                "license_class": "public",
                "source": "campaign:c1",
            }
        ],
    )
    out = tmp_path / "merged.jsonl"
    res = runner.invoke(
        app,
        [
            "campaign",
            "merge",
            "--campaign-dir",
            str(c1),
            "--against",
            str(tmp_path / "nonexistent.jsonl"),
            "--output",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "1 kept" in res.output
    assert out.exists()


def test_merge_campaigns_counts_existing_url_and_cross_theme_url_duplicates(
    tmp_path: Path,
) -> None:
    existing_pdf = tmp_path / "data" / "raw" / "existing.pdf"
    existing_pdf.parent.mkdir(parents=True)
    existing_pdf.write_bytes(b"%PDF-1.4\n")
    existing_manifest = tmp_path / "data" / "corpus.jsonl"
    _write_manifest(
        existing_manifest,
        [
            {
                "path": "raw/existing.pdf",
                "title": "Existing Grey Lit",
                "url": "https://example.gov/report.pdf",
                "license_class": "public",
                "source": "gov",
            }
        ],
    )

    c1 = tmp_path / "c1"
    c2 = tmp_path / "c2"
    for folder, name in [(c1, "a.pdf"), (c1, "b.pdf"), (c2, "c.pdf")]:
        p = folder / "pdfs" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"%PDF-1.4\n")

    _write_manifest(
        c1 / "corpus.jsonl",
        [
            {
                "path": "pdfs/a.pdf",
                "title": "Different Title Same URL as Existing",
                "url": "https://example.gov/report.pdf#page=1",
                "license_class": "public",
                "source": "campaign:c1",
            },
            {
                "path": "pdfs/b.pdf",
                "title": "Unique Grey Lit One",
                "url": "https://example.gov/unique.pdf",
                "license_class": "public",
                "source": "campaign:c1",
            },
        ],
    )
    _write_manifest(
        c2 / "corpus.jsonl",
        [
            {
                "path": "pdfs/c.pdf",
                "title": "Sibling Duplicate URL",
                "url": "https://example.gov/unique.pdf",
                "license_class": "public",
                "source": "campaign:c2",
            }
        ],
    )

    out = tmp_path / "merged.jsonl"
    report = merge_campaigns([c1, c2], output_manifest=out, against_manifest=existing_manifest)
    assert report.kept == 1
    assert report.skipped_existing_corpus == 1
    assert report.duplicate_urls == 1


def test_cli_campaign_merge_prints_lint_errors_and_exits_nonzero(tmp_path: Path) -> None:
    c1 = tmp_path / "c1"
    _write_manifest(
        c1 / "corpus.jsonl",
        [
            {
                "path": "pdfs/missing.pdf",
                "title": "Missing PDF Target",
                "doi": "10.1000/missing",
                "license_class": "public",
                "source": "campaign:c1",
            }
        ],
    )
    out = tmp_path / "merged.jsonl"
    res = runner.invoke(
        app,
        [
            "campaign",
            "merge",
            "--campaign-dir",
            str(c1),
            "--against",
            str(tmp_path / "nonexistent.jsonl"),
            "--output",
            str(out),
        ],
    )
    assert res.exit_code == 1
    assert "Line 1" in res.output
