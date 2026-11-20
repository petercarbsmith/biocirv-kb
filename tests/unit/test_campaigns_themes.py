from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sci_rag.campaigns.state import CampaignState
from sci_rag.campaigns.themes import (
    ThemeBudget,
    ThemeConfig,
    ThemesFile,
    build_coverage_report,
    build_screening_criteria,
    draft_themes_from_reply,
    load_themes,
    run_theme_plan,
    save_themes,
    write_coverage_report,
)


def _sample_themes() -> ThemesFile:
    return ThemesFile(
        domain_name="biocirv-kb",
        geo_scope="Broader Central Valley with a focus on the San Joaquin Valley",
        year_min=2015,
        year_max=2026,
        themes=[
            ThemeConfig(
                id="feedstock_supply",
                name="Feedstock Supply",
                description="Agricultural residue availability.",
                queries=["almond shell availability Central Valley"],
                sources=["openalex"],
                criteria="Include regional residue supply assessments.",
                budget=ThemeBudget(phase1_docs=25, phase1_pages=750),
            ),
            ThemeConfig(
                id="ag_logistics",
                name="Ag Logistics",
                description="Harvesting, hulling, shelling, and transport.",
                queries=["almond huller sheller residue"],
                sources=["openalex", "osti"],
                criteria="Include pre-biorefinery handling and transport studies.",
                budget=ThemeBudget(phase1_docs=25, phase1_pages=550),
            ),
        ],
    )


def test_themes_round_trip_and_duplicate_id_rejection(tmp_path: Path) -> None:
    themes = _sample_themes()
    path = tmp_path / "themes.yaml"
    save_themes(themes, path, header="# test header")
    loaded = load_themes(path)
    assert loaded.domain_name == "biocirv-kb"
    assert [t.id for t in loaded.themes] == ["feedstock_supply", "ag_logistics"]

    with pytest.raises(ValueError, match="duplicate theme id"):
        ThemesFile(
            domain_name="x",
            geo_scope="CA",
            themes=[themes.themes[0], themes.themes[0]],
        )


def test_draft_themes_from_reply_parses_fenced_json_and_rejects_bad_input() -> None:
    payload = _sample_themes().model_dump(mode="json")
    fenced = f"```json\n{json.dumps(payload)}\n```"
    parsed = draft_themes_from_reply(fenced)
    assert len(parsed.themes) == 2

    with pytest.raises(ValueError, match="Invalid themes specification"):
        draft_themes_from_reply('{"domain_name": "x"}')


def test_build_screening_criteria_includes_geo_and_window() -> None:
    themes = _sample_themes()
    criteria = build_screening_criteria(themes.themes[1], themes)
    assert "San Joaquin Valley" in criteria
    assert "2015-2026" in criteria
    assert "pre-biorefinery handling" in criteria


@pytest.mark.asyncio
async def test_run_theme_plan_isolates_per_theme_failures(tmp_path: Path) -> None:
    class FlakyClient:
        def __init__(self) -> None:
            self.calls = 0

        async def get_json(
            self, url: str, *, params: dict[str, str | int] | None = None
        ) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient upstream outage")
            return {
                "results": [
                    {
                        "doi": "https://doi.org/10.1000/logistics1",
                        "title": "Almond Hulling Logistics",
                        "publication_year": 2023,
                    }
                ],
                "meta": {"next_cursor": None},
            }

        async def get_json_value(
            self, url: str, *, params: dict[str, str | int] | None = None
        ) -> Any:
            return []

    themes = _sample_themes()
    report = await run_theme_plan(
        FlakyClient(),
        themes,
        campaign_root=tmp_path,
        max_results_per_query=5,
    )

    assert [r.status for r in report.results] == ["error", "ok"]
    assert report.results[0].error == "RuntimeError: transient upstream outage"
    assert report.results[1].discovered_new == 1


def test_coverage_report_deduplicates_shared_dois_across_themes(tmp_path: Path) -> None:
    themes = _sample_themes()
    shared_doi = "10.1000/shared"
    for theme in themes.themes:
        tdir = tmp_path / theme.id
        state = CampaignState(tdir / "state.jsonl")
        state.append(doi=shared_doi, status="discovered", payload={"title": "Shared Work"})
        (tdir / "screening-report.json").write_text(
            json.dumps({"decisions": [{"doi": shared_doi, "decision": "include"}]}),
            encoding="utf-8",
        )

    report = build_coverage_report(themes, campaign_root=tmp_path)

    assert report.rows[0].included == 1
    assert report.rows[1].included == 1
    assert report.unique_discovered == 1
    assert report.unique_included == 1

    out = tmp_path / "coverage_report.md"
    write_coverage_report(report, out)
    text = out.read_text(encoding="utf-8")
    assert "Unique Included**: 1 / 50" in text
    assert "`ag_logistics`" in text
