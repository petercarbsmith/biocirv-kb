import json
from pathlib import Path

import pytest

from sci_rag.ingest import discover_folder, load_manifest
from sci_rag.licensing import EXTERNAL_SAFE_CLASSES, normalize_license_class


def test_license_normalization_aliases() -> None:
    assert normalize_license_class("CC-BY") == "open_commercial"
    assert normalize_license_class("cc0") == "public"
    assert normalize_license_class("US gov") == "public"
    assert normalize_license_class("CC BY-NC") == "open_noncommercial"
    assert normalize_license_class("paywalled") == "restricted"


def test_unrecognized_values_fail_closed_to_unknown() -> None:
    assert normalize_license_class(None) == "unknown"
    assert normalize_license_class("MIT-ish") == "unknown"
    assert "unknown" not in EXTERNAL_SAFE_CLASSES


def test_manifest_roundtrip(tmp_path: Path) -> None:
    doc = tmp_path / "report.txt"
    doc.write_text("Rice straw yields were measured across three seasons in the valley.")
    manifest = tmp_path / "corpus.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "path": "report.txt",
                "title": "Rice Straw Report",
                "authors": ["Ag Dept"],
                "year": 2023,
                "license_class": "CC-BY",
                "source": "demo",
            }
        )
        + "\n# a comment line\n\n"
    )
    [entry] = load_manifest(manifest)
    assert entry.path == doc.resolve()
    assert entry.license_class == "open_commercial"
    assert entry.source == "demo"


def test_manifest_rejects_bad_json(tmp_path: Path) -> None:
    manifest = tmp_path / "corpus.jsonl"
    manifest.write_text("{not json}\n")
    with pytest.raises(ValueError, match="line 1"):
        load_manifest(manifest)


def test_discover_folder_finds_supported_files_only(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("text")
    (tmp_path / "b.md").write_text("# md")
    (tmp_path / "c.docx").write_text("nope")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "d.pdf").write_bytes(b"%PDF-1.4 fake")
    entries = discover_folder(tmp_path, source="demo")
    names = sorted(e.path.name for e in entries)
    assert names == ["a.txt", "b.md", "d.pdf"]
    assert all(e.source == "demo" for e in entries)


def test_manifest_and_domain_themes(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from sci_rag.cli.doctor import _manifest_check, _ontology_coherence_check
    from sci_rag.domain import DomainConfig, EntityTypeSpec, ThemeSpec, load_domain

    domain_dir = tmp_path / "domain"
    domain_dir.mkdir()
    (domain_dir / "domain.yaml").write_text(
        "name: test-domain\n"
        "themes:\n"
        "  - name: alpha\n"
        "    label: Alpha\n"
        '    color: "#112233"\n'
        "  - name: beta\n"
        "    label: Beta\n",
        encoding="utf-8",
    )
    domain = load_domain(domain_dir)
    assert domain.theme_names == ["alpha", "beta"]

    dup_cfg = DomainConfig(
        name="dup",
        entity_types=[EntityTypeSpec(name=f"E{i}") for i in range(4)],
        themes=[ThemeSpec(name="alpha"), ThemeSpec(name="alpha")],
    )
    dup_check = _ontology_coherence_check(dup_cfg)
    assert dup_check.status == "fail"
    assert "theme 'alpha'" in dup_check.detail

    doc = tmp_path / "paper.txt"
    doc.write_text("almond shells")
    manifest = tmp_path / "corpus.jsonl"
    manifest.write_text(
        json.dumps({"path": "paper.txt", "license_class": "public", "theme": "  alpha  "})
        + "\n"
        + json.dumps({"path": "paper.txt", "license_class": "public", "theme": "   "})
        + "\n"
    )
    entries = load_manifest(manifest)
    assert entries[0].theme == "alpha"
    assert entries[1].theme is None

    ok_manifest = _manifest_check(manifest, known_themes={"alpha", "beta"})
    assert ok_manifest is not None and ok_manifest.status == "ok"

    typo_manifest = tmp_path / "typo.jsonl"
    typo_manifest.write_text(
        json.dumps({"path": "paper.txt", "license_class": "public", "theme": "alpa"}) + "\n"
    )
    warn_manifest = _manifest_check(typo_manifest, known_themes={"alpha", "beta"})
    assert warn_manifest is not None and warn_manifest.status == "warn"
    assert "alpa" in warn_manifest.detail

    for bad_theme in [["alpha"], 123, True]:
        bad_manifest = tmp_path / "bad.jsonl"
        bad_manifest.write_text(json.dumps({"path": "paper.txt", "theme": bad_theme}) + "\n")
        with pytest.raises(ValidationError):
            load_manifest(bad_manifest)
