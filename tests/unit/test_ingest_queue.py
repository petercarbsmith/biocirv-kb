"""Unit tests for the ad-hoc paper intake queue (stage, approve, flush)."""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pypdf
import pytest
from typer.testing import CliRunner

from sci_rag.cli.main import app
from sci_rag.ingest.ingester import IngestOutcome, IngestReport
from sci_rag.ingest.manifest import load_manifest
from sci_rag.ingest.queue import (
    _surname_slug,
    extract_frontmatter,
    queue_add,
    queue_approve,
    queue_flush,
    queue_list,
    readable_filename,
)


def _write_minimal_pdf(path: Path, *, title: str | None = None, author: str | None = None) -> Path:
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=612, height=792)
    meta: dict[str, str] = {}
    if title:
        meta["/Title"] = title
    if author:
        meta["/Author"] = author
    if meta:
        writer.add_metadata(meta)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


class _FakeJsonClient:
    def __init__(self, responses: dict[str, dict[str, Any]]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, Mapping[str, str | int] | None]] = []

    async def get_json(
        self, url: str, *, params: Mapping[str, str | int] | None = None
    ) -> dict[str, Any]:
        self.calls.append((url, params))
        for key, payload in self.responses.items():
            if key in url:
                return payload
        return {}


def test_readable_filename_and_surname_slug() -> None:
    assert _surname_slug("D.J. Muth Jr.") == "muth"
    assert _surname_slug("Smith J") == "smith"
    assert _surname_slug("Pedro Verdía Barbará") == "barbara"
    assert _surname_slug("山田太郎") == "author"

    name = readable_filename(
        title="Sustainable Pretreatment of Lignocellulosic Biomass",
        authors=["D.J. Muth Jr.", "Jane Doe"],
        year=2013,
        sha256="abcdef123456",
        suffix=".pdf",
        is_supplemental=False,
    )
    assert name == "2013_muth_sustainable_pretreatment_lignocellulosic_biomass_abcdef.pdf"

    si_name = readable_filename(
        title="Temporal and geographic drivers of biomass residues in California",
        authors=["Hanna Marie Breunig"],
        year=2018,
        sha256="998877665544",
        suffix=".pdf",
        is_supplemental=True,
    )
    assert si_name == "2018_breunig_temporal_geographic_drivers_biomass_residues_si_998877.pdf"


def test_extract_frontmatter_doi_parentheses_si_and_banners(tmp_path: Path) -> None:
    # Balanced parentheses in Elsevier-style DOIs must survive extraction.
    paren_doc = tmp_path / "elsevier.md"
    paren_doc.write_text(
        "Environmental Science & Technology pubs.acs.org/est\n"
        "Accessibility of lignin during pretreatment\n"
        "DOI: 10.1016/S0960-8524(99)00001-X.\n"
        "See Supporting Information for additional tables.\n",
        encoding="utf-8",
    )
    fm = extract_frontmatter(paren_doc)
    assert fm.doi == "10.1016/S0960-8524(99)00001-X"
    assert fm.title == "Accessibility of lignin during pretreatment"
    # Primary article mentioning "Supporting Information" in body is NOT an SI file.
    assert fm.is_supplemental is False

    # S100 title is not dropped by noise filter.
    s100_doc = tmp_path / "s100.md"
    s100_doc.write_text("S100 proteins in agricultural soils\n", encoding="utf-8")
    assert extract_frontmatter(s100_doc).title == "S100 proteins in agricultural soils"

    # SI file with a bare reference DOI does NOT grab the cited paper's DOI.
    si_doc = tmp_path / "paper_si.md"
    si_doc.write_text(
        "Supporting Information: Biomass Residue Inventory\n"
        "References: 1. Smith et al. 10.1000/cited-ref-only\n",
        encoding="utf-8",
    )
    fm_si = extract_frontmatter(si_doc)
    assert fm_si.is_supplemental is True
    assert fm_si.doi is None


def test_extract_frontmatter_reads_pdf_metadata_without_splitting_last_first(
    tmp_path: Path,
) -> None:
    pdf = _write_minimal_pdf(
        tmp_path / "paper.pdf",
        title="Ionic Liquids for Biorefineries",
        author="Smith, John; Doe, Jane",
    )
    fm = extract_frontmatter(pdf)
    assert fm.title == "Ionic Liquids for Biorefineries"
    assert fm.authors == ["Smith, John", "Doe, Jane"]
    assert fm.is_supplemental is False


@pytest.mark.asyncio
async def test_queue_add_enriches_and_keeps_rights_fail_closed(tmp_path: Path) -> None:
    paper = tmp_path / "cr4c00754.md"
    paper.write_text(
        "Recent Advances in Ionic Liquids for Lignocellulosic Biorefineries\n"
        "https://doi.org/10.1021/acs.chemrev.4c00754\n"
        "Creative Commons CC-BY 4.0\n",
        encoding="utf-8",
    )
    si_file = tmp_path / "Breunig_Supplemental.md"
    si_file.write_text(
        "Supporting Information: Temporal and geographic drivers of biomass residues in California\n"
        "Hanna Marie Breunig, Corinne D. Scown\n",
        encoding="utf-8",
    )

    client = _FakeJsonClient(
        {
            "api.crossref.org/works/10.1021%2Facs.chemrev.4c00754": {
                "message": {
                    "title": ["Recent Advances in the Use of Ionic Liquids"],
                    "author": [{"given": "Pedro", "family": "Verdía Barbará"}],
                    "published-print": {"date-parts": [[2025]]},
                    "container-title": ["Chemical Reviews"],
                }
            },
            "api.openalex.org/works": {
                "results": [
                    {
                        "doi": "https://doi.org/10.1016/j.resconrec.2018.08.022",
                        "title": "Temporal and geographic drivers of biomass residues in California",
                        "publication_year": 2018,
                        "authorships": [{"author": {"display_name": "Hanna Marie Breunig"}}],
                        "primary_location": {
                            "source": {"display_name": "Resources, Conservation and Recycling"}
                        },
                    }
                ]
            },
        }
    )

    queue_dir = tmp_path / "data" / "queue"
    corpus_manifest = tmp_path / "data" / "corpus.jsonl"

    report = await queue_add(
        [paper, si_file],
        queue_dir=queue_dir,
        corpus_manifest=corpus_manifest,
        client=client,
    )
    assert report.queued == 2
    assert report.failed == 0
    assert report.outcomes[0].doi_source == "pdf"
    assert report.outcomes[1].doi_source == "title-match"

    entries = queue_list(queue_dir)
    assert len(entries) == 2
    assert all(e.license_class == "unknown" for e in entries)
    assert entries[0].doi == "10.1021/acs.chemrev.4c00754"
    assert entries[0].year == 2025
    assert entries[0].license_source is not None
    assert entries[1].doi == "10.1016/j.resconrec.2018.08.022"
    assert entries[1].title is not None
    assert entries[1].title.endswith("(Supplementary Information)")

    # Re-adding the same files is a duplicate skip.
    dup_report = await queue_add(
        [paper, si_file],
        queue_dir=queue_dir,
        corpus_manifest=corpus_manifest,
        online=False,
    )
    assert dup_report.skipped == 2
    assert dup_report.queued == 0


@pytest.mark.asyncio
async def test_queue_add_rejects_multi_file_doi_and_dedupes_against_corpus_hashes(
    tmp_path: Path,
) -> None:
    doc1 = tmp_path / "nodoi_a.md"
    doc1.write_text("County Crop Report Without DOI\n", encoding="utf-8")
    doc2 = tmp_path / "nodoi_b.md"
    doc2.write_text("Another Report Without DOI\n", encoding="utf-8")

    queue_dir = tmp_path / "queue"
    corpus_manifest = tmp_path / "data" / "corpus.jsonl"
    dest_dir = tmp_path / "data" / "raw" / "queued"

    with pytest.raises(ValueError, match="--doi cannot be used"):
        await queue_add(
            [doc1, doc2],
            queue_dir=queue_dir,
            corpus_manifest=corpus_manifest,
            doi_override="10.1000/only-one",
            online=False,
        )

    # License alias consistency: cc_by is normalized in queue_add too.
    res = await queue_add(
        [doc1],
        queue_dir=queue_dir,
        corpus_manifest=corpus_manifest,
        license_class="cc_by",
        online=False,
    )
    assert res.queued == 1
    assert queue_list(queue_dir)[0].license_class == "open_commercial"

    # Flush doc1 into corpus.jsonl, then re-add doc1 (no DOI) -> caught by content hash!
    queue_flush(queue_dir, corpus_manifest=corpus_manifest, dest_dir=dest_dir)
    readd = await queue_add(
        [doc1], queue_dir=queue_dir, corpus_manifest=corpus_manifest, online=False
    )
    assert readd.skipped == 1
    assert readd.queued == 0


@pytest.mark.asyncio
async def test_queue_allows_si_when_parent_doi_exists_in_corpus(tmp_path: Path) -> None:
    parent = tmp_path / "parent.md"
    parent.write_text("Main paper\nDOI: 10.1016/j.resconrec.2018.08.022\n", encoding="utf-8")
    si_file = tmp_path / "si.md"
    si_file.write_text(
        "Supporting Information: Main paper\nDOI: 10.1016/j.resconrec.2018.08.022\n",
        encoding="utf-8",
    )

    queue_dir = tmp_path / "queue"
    corpus_manifest = tmp_path / "corpus.jsonl"
    dest_dir = tmp_path / "raw" / "queued"

    await queue_add([parent], queue_dir=queue_dir, corpus_manifest=corpus_manifest, online=False)
    queue_approve(queue_dir, all_entries=True, license_class="restricted")
    queue_flush(queue_dir, corpus_manifest=corpus_manifest, dest_dir=dest_dir)

    si_report = await queue_add(
        [si_file], queue_dir=queue_dir, corpus_manifest=corpus_manifest, online=False
    )
    assert si_report.queued == 1
    assert si_report.outcomes[0].is_supplemental is True


@pytest.mark.asyncio
async def test_queue_flush_preserves_comments_dedupes_and_handles_partial_copy_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc1 = tmp_path / "doc1.md"
    doc1.write_text("First paper on biomass logistics\nDOI: 10.1000/one\n", encoding="utf-8")
    doc2 = tmp_path / "doc2.md"
    doc2.write_text("Second paper on pyrolysis\nDOI: 10.1000/two\n", encoding="utf-8")
    doc_dup = tmp_path / "doc_dup.md"
    doc_dup.write_text(
        "Duplicate of existing corpus DOI\nDOI: 10.1000/existing\n", encoding="utf-8"
    )

    queue_dir = tmp_path / "queue"
    corpus_manifest = tmp_path / "data" / "corpus.jsonl"
    dest_dir = tmp_path / "data" / "raw" / "queued"

    # Seed corpus.jsonl with a custom comment and an existing entry.
    existing_file = tmp_path / "data" / "raw" / "existing.md"
    existing_file.parent.mkdir(parents=True, exist_ok=True)
    existing_file.write_text("Existing corpus paper\n", encoding="utf-8")
    corpus_manifest.write_text(
        "# Custom hand-written comment that must survive flush\n"
        '{"path": "raw/existing.md", "title": "Existing", "doi": "10.1000/existing", '
        '"license_class": "public", "source": "local"}\n',
        encoding="utf-8",
    )

    # Add doc1, doc2, and doc_dup (bypassing add-time corpus check to test flush-time dedupe).
    await queue_add(
        [doc1, doc2, doc_dup],
        queue_dir=queue_dir,
        corpus_manifest=tmp_path / "nonexistent.jsonl",
        online=False,
    )
    queue_approve(queue_dir, all_entries=True, license_class="restricted")

    # Simulate copy failure on doc2 only.
    real_copy2 = shutil.copy2

    def flaky_copy2(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        if "pyrolysis" in str(src):
            raise OSError("simulated disk error")
        return real_copy2(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copy2", flaky_copy2)

    flush_report = queue_flush(queue_dir, corpus_manifest=corpus_manifest, dest_dir=dest_dir)
    assert len(flush_report.promoted) == 1
    assert flush_report.promoted[0].doi == "10.1000/one"
    assert len(flush_report.skipped_duplicate) == 1
    assert flush_report.skipped_duplicate[0].doi == "10.1000/existing"
    assert len(flush_report.failed) == 1

    # Custom comment is preserved (append-only write) and corpus has existing + doc1 only.
    raw_manifest_text = corpus_manifest.read_text(encoding="utf-8")
    assert "# Custom hand-written comment that must survive flush" in raw_manifest_text
    corpus_entries = load_manifest(corpus_manifest)
    assert len(corpus_entries) == 2

    # Remaining queued entries still point at existing files on disk (no stranding).
    remaining = queue_list(queue_dir)
    assert len(remaining) == 2
    assert all(e.path.exists() for e in remaining)


@pytest.mark.asyncio
async def test_queue_approve_validation_and_include_unknown(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("Unknown rights document\nDOI: 10.1000/unk\n", encoding="utf-8")
    queue_dir = tmp_path / "queue"
    corpus_manifest = tmp_path / "data" / "corpus.jsonl"
    dest_dir = tmp_path / "data" / "raw" / "queued"

    await queue_add([doc], queue_dir=queue_dir, corpus_manifest=corpus_manifest, online=False)

    with pytest.raises(ValueError, match="Specify at least one field"):
        queue_approve(queue_dir, targets=["1"])

    with pytest.raises(ValueError, match="Unknown license_class"):
        queue_approve(queue_dir, targets=["1"], license_class="bogus")

    # Default flush holds back unknown.
    held = queue_flush(queue_dir, corpus_manifest=corpus_manifest, dest_dir=dest_dir)
    assert len(held.skipped_unknown) == 1
    assert not held.promoted

    # include_unknown promotes it explicitly.
    forced = queue_flush(
        queue_dir, corpus_manifest=corpus_manifest, dest_dir=dest_dir, include_unknown=True
    )
    assert len(forced.promoted) == 1
    assert forced.promoted[0].license_class == "unknown"


def test_cli_queue_flush_ingest_only_passes_promoted_batch_and_runs_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner(env={"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "300"})
    queue_dir = tmp_path / "queue"
    manifest = tmp_path / "data" / "corpus.jsonl"
    dest_dir = tmp_path / "data" / "raw" / "queued"

    # Seed corpus.jsonl with an already-ingested document.
    existing = tmp_path / "data" / "raw" / "old.md"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text("Old document already in DB\n", encoding="utf-8")
    manifest.write_text(
        '{"path": "raw/old.md", "title": "Old", "license_class": "public", "source": "local"}\n',
        encoding="utf-8",
    )

    new_doc = tmp_path / "new.md"
    new_doc.write_text("Cellulose Pretreatment\nDOI: 10.1000/cli-batch\n", encoding="utf-8")

    res_add = runner.invoke(
        app,
        [
            "queue",
            "add",
            str(new_doc),
            "--queue-dir",
            str(queue_dir),
            "--manifest",
            str(manifest),
            "--offline",
        ],
    )
    assert res_add.exit_code == 0, res_add.output

    res_approve = runner.invoke(
        app,
        [
            "queue",
            "approve",
            "1",
            "--queue-dir",
            str(queue_dir),
            "--license-class",
            "restricted",
            "--visibility",
            "internal",
        ],
    )
    assert res_approve.exit_code == 0, res_approve.output

    ingested_manifests: list[list[str | None]] = []
    graph_called = False

    def fake_ingest_and_report(
        path: Path | None, manifest_arg: Path | None, **kwargs: Any
    ) -> IngestReport:
        assert manifest_arg is not None
        entries = load_manifest(manifest_arg)
        ingested_manifests.append([e.doi for e in entries])
        return IngestReport(
            outcomes=[IngestOutcome(path=str(entries[0].path), status="ingested", chunk_count=3)]
        )

    def fake_graph_extract(**kwargs: Any) -> None:
        nonlocal graph_called
        graph_called = True

    import sci_rag.cli.main as cli_main

    monkeypatch.setattr(cli_main, "_ingest_and_report", fake_ingest_and_report)
    monkeypatch.setattr(cli_main, "_has_model_credential", lambda _settings: True)
    monkeypatch.setattr(cli_main, "_run_graph_extract", fake_graph_extract)

    res_flush = runner.invoke(
        app,
        [
            "queue",
            "flush",
            "--queue-dir",
            str(queue_dir),
            "--manifest",
            str(manifest),
            "--dest-dir",
            str(dest_dir),
            "--ingest",
            "--graph",
        ],
    )
    assert res_flush.exit_code == 0, res_flush.output
    assert "1 promoted" in res_flush.output
    # Only the 1 newly promoted entry was passed to ingest, NOT the pre-existing corpus row!
    assert ingested_manifests == [["10.1000/cli-batch"]]
    assert graph_called is True
    assert len(load_manifest(manifest)) == 2
