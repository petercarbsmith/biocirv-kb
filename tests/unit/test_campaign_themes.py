from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pypdf import PdfWriter
from typer.testing import CliRunner

from sci_rag.campaigns.build import build_campaign, load_discovered_candidates
from sci_rag.campaigns.discovery import CandidateWork
from sci_rag.campaigns.screen import apply_human_review, screen_campaign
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
from sci_rag.cli.main import app
from sci_rag.config import get_settings
from sci_rag.domain import load_domain
from sci_rag.llm import MockLLM

runner = CliRunner()


def _sample_themes() -> ThemesFile:
    return ThemesFile(
        domain_name="sample-kb",
        geo_scope="Region A with focus on Subregion B",
        year_min=2015,
        year_max=2026,
        themes=[
            ThemeConfig(
                id="theme_alpha",
                name="Theme Alpha",
                description="Primary topic area.",
                queries=["query alpha one", "query alpha two"],
                sources=["openalex", "osti"],
                criteria="Include empirical studies in Region A.",
                budget=ThemeBudget(phase1_docs=25, phase1_pages=750),
            ),
            ThemeConfig(
                id="theme_beta",
                name="Theme Beta",
                description="Secondary topic area.",
                queries=["query beta one"],
                sources=["openalex"],
                criteria="Include logistics and transport studies.",
                budget=ThemeBudget(phase1_docs=25, phase1_pages=550),
            ),
        ],
    )


def _write_pdf(path: Path, *, pages: int) -> None:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    with path.open("wb") as handle:
        writer.write(handle)


def test_themes_round_trip_and_validation(tmp_path: Path) -> None:
    themes = _sample_themes()
    path = tmp_path / "themes.yaml"
    save_themes(themes, path, header="# test header")
    loaded = load_themes(path)
    assert loaded.domain_name == "sample-kb"
    assert [t.id for t in loaded.themes] == ["theme_alpha", "theme_beta"]

    with pytest.raises(ValueError, match="duplicate theme id"):
        ThemesFile(
            domain_name="x",
            geo_scope="Region",
            themes=[themes.themes[0], themes.themes[0]],
        )

    with pytest.raises(ValueError, match="year_min"):
        ThemesFile(
            domain_name="x",
            geo_scope="Region",
            year_min=2027,
            year_max=2025,
            themes=[themes.themes[0]],
        )


def test_draft_themes_from_reply_parses_fenced_json_yaml_and_rejects_bad_input() -> None:
    payload = _sample_themes().model_dump(mode="json")
    fenced = f"```json\n{json.dumps(payload)}\n```"
    parsed = draft_themes_from_reply(fenced)
    assert len(parsed.themes) == 2

    with pytest.raises(ValueError, match="Invalid themes specification"):
        draft_themes_from_reply('{"domain_name": "x"}')

    with pytest.raises(ValueError, match="not valid JSON or YAML"):
        draft_themes_from_reply("themes: [unclosed")


def test_build_screening_criteria_includes_geo_and_window() -> None:
    themes = _sample_themes()
    criteria = build_screening_criteria(themes.themes[1], themes)
    assert "Subregion B" in criteria
    assert "2015-2026" in criteria
    assert "logistics and transport" in criteria


@pytest.mark.asyncio
async def test_run_theme_plan_runs_all_queries_and_osti_when_q1_saturates(
    tmp_path: Path,
) -> None:
    class MultiSourceClient:
        def __init__(self) -> None:
            self.openalex_queries: list[str] = []
            self.osti_queries: list[str] = []

        async def get_json(
            self, url: str, *, params: dict[str, str | int] | None = None
        ) -> dict[str, Any]:
            q = str((params or {}).get("search", ""))
            self.openalex_queries.append(q)
            if q == "query alpha one":
                return {
                    "results": [
                        {"doi": "https://doi.org/10.1000/q1a", "title": "Q1A"},
                        {"doi": "https://doi.org/10.1000/q1b", "title": "Q1B"},
                    ],
                    "meta": {"next_cursor": None},
                }
            return {
                "results": [{"doi": "https://doi.org/10.1000/q2a", "title": "Q2A"}],
                "meta": {"next_cursor": None},
            }

        async def get_json_value(
            self, url: str, *, params: dict[str, str | int] | None = None
        ) -> Any:
            q = str((params or {}).get("q", ""))
            self.osti_queries.append(q)
            return [{"osti_id": 9001, "title": f"OSTI {q}"}]

    themes = _sample_themes()
    client = MultiSourceClient()
    report = await run_theme_plan(
        client,
        themes,
        campaign_root=tmp_path,
        theme_ids=["theme_alpha"],
        max_results_per_query=2,
    )

    assert report.results[0].status == "ok"
    assert report.results[0].discovered_new == 4
    assert client.openalex_queries == ["query alpha one", "query alpha two"]
    assert client.osti_queries == ["query alpha one", "query alpha two"]

    with pytest.raises(ValueError, match="unknown theme id"):
        await run_theme_plan(client, themes, campaign_root=tmp_path, theme_ids=["nope"])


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
                        "doi": "https://doi.org/10.1000/beta1",
                        "title": "Beta Study",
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
    assert report.failed == 1
    assert report.results[0].error == "RuntimeError: transient upstream outage"
    assert report.results[1].discovered_new == 1


def test_coverage_report_reads_path_counts_pdf_pages_and_deduplicates(tmp_path: Path) -> None:
    themes = _sample_themes()
    shared_doi = "10.1000/shared"
    pdf_ok = tmp_path / "shared.pdf"
    _write_pdf(pdf_ok, pages=3)
    pdf_bad = tmp_path / "corrupt.pdf"
    pdf_bad.write_bytes(b"not-a-pdf")

    for theme in themes.themes:
        tdir = tmp_path / theme.id
        state = CampaignState(tdir / "state.jsonl")
        state.append(doi=shared_doi, status="discovered", payload={"title": "Shared Work"})
        state.append(
            doi=shared_doi,
            status="downloaded",
            payload={"path": str(pdf_ok), "sha256": "abc"},
        )
        # Subsequent status appended after download should not hide the download.
        state.append(doi=shared_doi, status="screened", payload={"decision": "include"})
        if theme.id == "theme_alpha":
            state.append(doi="osti:777", status="discovered", payload={"title": "Unfetched"})
            state.append(doi="osti:888", status="discovered", payload={"title": "Corrupt"})
            state.append(doi="osti:888", status="downloaded", payload={"path": str(pdf_bad)})
            decisions = [
                {"doi": shared_doi, "decision": "include"},
                {"doi": "osti:777", "decision": "include"},
                {"doi": "osti:888", "decision": "include"},
            ]
        else:
            decisions = [{"doi": shared_doi, "decision": "include"}]
        (tdir / "screening-report.json").write_text(
            json.dumps({"decisions": decisions}),
            encoding="utf-8",
        )

    report = build_coverage_report(themes, campaign_root=tmp_path, estimated_pages_per_doc=10)

    assert report.rows[0].downloaded_pdfs == 2
    assert report.rows[0].unreadable_pdfs == 1
    assert report.rows[0].measured_pages == 3
    assert report.rows[0].estimated_pages == 23  # 3 measured + (3 - 1 readable) * 10
    assert report.unique_discovered == 3
    assert report.unique_included == 3
    assert report.unique_measured_pages == 3
    assert report.unique_unreadable_pdfs == 1

    out = tmp_path / "coverage_report.md"
    write_coverage_report(report, out)
    text = out.read_text(encoding="utf-8")
    assert "Unique Included**: 3 / 50" in text
    assert "(1 unreadable)" in text


@pytest.mark.asyncio
async def test_non_doi_osti_lifecycle_through_screen_review_and_build(tmp_path: Path) -> None:
    state = CampaignState(tmp_path / "state.jsonl")
    work = CandidateWork(doi="osti:1987654", title="OSTI Report", year=2024, source="osti")
    state.append(
        doi=work.doi,
        status="discovered",
        payload={
            "doi": work.doi,
            "title": work.title,
            "year": work.year,
            "authors": [],
            "source": "osti",
        },
    )
    reloaded = CampaignState(tmp_path / "state.jsonl")
    works = load_discovered_candidates(reloaded)
    assert [w.doi for w in works] == ["osti:1987654"]

    llm = MockLLM(
        [
            json.dumps(
                {
                    "decisions": [
                        {
                            "index": 1,
                            "decision": "include",
                            "confidence": 0.5,
                            "reason": "Borderline.",
                        }
                    ]
                }
            )
        ]
    )
    screen_report = await screen_campaign(
        works,
        domain=load_domain(Path("domain")),
        criteria="Include technical reports.",
        llm=llm,
        state=reloaded,
        confidence_threshold=0.8,
    )
    assert screen_report.prisma.awaiting_review == 1

    reviewed = apply_human_review(
        reloaded,
        doi="osti:1987654",
        criteria_sha256=screen_report.criteria_sha256,
        confidence_threshold=0.8,
        decision="include",
        reason="Relevant technical report.",
    )
    assert reviewed.decision == "include"

    class UnusedHttp:
        mailto = "test@example.org"

        async def get_json(self, url: str, *, params: Any = None) -> dict[str, Any]:
            raise AssertionError(f"unexpected HTTP call to {url}")

    build_report = await build_campaign(
        works,
        client=UnusedHttp(),
        campaign_dir=tmp_path,
        state=reloaded,
        dry_run=True,
    )
    assert build_report.failed == 0
    assert build_report.resolutions["osti:1987654"].license_class == "unknown"


def test_cli_draft_themes_print_prompt_and_from_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    domain_dir = tmp_path / "domain"
    domain_dir.mkdir()
    (domain_dir / "domain.yaml").write_text("name: demo-kb\ndescription: Demo.\n", encoding="utf-8")
    monkeypatch.setenv("SCI_RAG_DOMAIN_DIR", str(domain_dir))
    get_settings.cache_clear()
    try:
        res_prompt = runner.invoke(
            app,
            ["draft", "themes", "--folder", "data/demo", "--print-prompt"],
        )
        assert res_prompt.exit_code == 0, res_prompt.output
        assert "Sampled seed corpus passages:" in res_prompt.output
        assert "[unknown]" not in res_prompt.output

        reply_file = tmp_path / "reply.json"
        reply_file.write_text(
            json.dumps(_sample_themes().model_dump(mode="json")), encoding="utf-8"
        )
        res_apply = runner.invoke(
            app,
            [
                "draft",
                "themes",
                "--from-file",
                str(reply_file),
                "--output",
                str(domain_dir / "themes.yaml"),
                "--apply",
            ],
        )
        assert res_apply.exit_code == 0, res_apply.output
        assert (domain_dir / "themes.yaml").exists()

        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("themes: [unclosed", encoding="utf-8")
        res_bad = runner.invoke(app, ["draft", "themes", "--from-file", str(bad_yaml)])
        assert res_bad.exit_code != 0
    finally:
        get_settings.cache_clear()


def test_cli_campaign_plan_exits_nonzero_on_error_and_coverage_renders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    themes_path = tmp_path / "themes.yaml"
    save_themes(_sample_themes(), themes_path)
    out_md = tmp_path / "cov.md"

    res_cov = runner.invoke(
        app,
        [
            "campaign",
            "coverage",
            "--themes-file",
            str(themes_path),
            "--campaign-root",
            str(tmp_path / "campaigns"),
            "--output",
            str(out_md),
        ],
    )
    assert res_cov.exit_code == 0, res_cov.output
    assert out_md.exists()

    async def failing_plan(*_args: Any, **_kwargs: Any) -> Any:
        from sci_rag.campaigns.themes import ThemePlanReport, ThemeRunResult

        return ThemePlanReport(
            results=[ThemeRunResult(theme_id="theme_alpha", status="error", error="boom")]
        )

    monkeypatch.setattr("sci_rag.campaigns.themes.run_theme_plan", failing_plan)
    res_plan = runner.invoke(
        app,
        [
            "campaign",
            "plan",
            "--themes-file",
            str(themes_path),
            "--mailto",
            "test@example.org",
            "--campaign-root",
            str(tmp_path / "campaigns"),
        ],
    )
    assert res_plan.exit_code == 1


def test_cli_campaign_screen_with_themes_file_uses_snake_case_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    themes_path = tmp_path / "themes.yaml"
    save_themes(_sample_themes(), themes_path)
    campaign_root = tmp_path / "campaigns"
    state = CampaignState(campaign_root / "theme_alpha" / "state.jsonl")
    state.append(
        doi="10.1000/a1",
        status="discovered",
        payload={
            "doi": "10.1000/a1",
            "title": "Alpha Study",
            "abstract": "Empirical study in Region A.",
            "authors": [],
            "source": "openalex",
        },
    )

    monkeypatch.setattr(
        "sci_rag.llm.get_llm",
        lambda *_a, **_kw: MockLLM(
            [
                json.dumps(
                    {
                        "decisions": [
                            {
                                "index": 1,
                                "decision": "include",
                                "confidence": 0.95,
                                "reason": "Matches Region A.",
                            }
                        ]
                    }
                )
            ]
        ),
    )

    res = runner.invoke(
        app,
        [
            "campaign",
            "screen",
            "--name",
            "theme_alpha",
            "--themes-file",
            str(themes_path),
            "--campaign-root",
            str(campaign_root),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (campaign_root / "theme_alpha" / "screening-report.json").exists()
