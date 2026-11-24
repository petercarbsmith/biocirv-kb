"""Build, screen, and report reproducible scientific-document campaigns."""

from sci_rag.campaigns.build import (
    CampaignBuildReport,
    build_campaign,
    load_discovered_candidates,
)
from sci_rag.campaigns.discovery import (
    CandidateWork,
    DiscoveryReport,
    discover_by_dois,
    discover_by_osti,
    discover_by_topic,
    normalize_doi,
    normalize_work_key,
    snowball_from_dois,
)
from sci_rag.campaigns.download import DownloadOutcome, download_pdf, pdf_filename
from sci_rag.campaigns.licensing_map import license_class_for
from sci_rag.campaigns.manifest import ManifestItem, write_campaign_manifest
from sci_rag.campaigns.resolve import OaResolution, resolve_unpaywall
from sci_rag.campaigns.screen import (
    ScreeningDecision,
    ScreeningReport,
    apply_human_review,
    screen_campaign,
)
from sci_rag.campaigns.state import CampaignRecord, CampaignState
from sci_rag.campaigns.themes import (
    CoverageReport,
    ThemeBudget,
    ThemeConfig,
    ThemePlanReport,
    ThemesFile,
    build_coverage_report,
    build_screening_criteria,
    load_themes,
    run_theme_plan,
    save_themes,
    write_coverage_report,
)

__all__ = [
    "CampaignBuildReport",
    "CampaignRecord",
    "CampaignState",
    "CandidateWork",
    "CoverageReport",
    "DiscoveryReport",
    "DownloadOutcome",
    "ManifestItem",
    "OaResolution",
    "ScreeningDecision",
    "ScreeningReport",
    "ThemeBudget",
    "ThemeConfig",
    "ThemePlanReport",
    "ThemesFile",
    "apply_human_review",
    "build_campaign",
    "build_coverage_report",
    "build_screening_criteria",
    "discover_by_dois",
    "discover_by_osti",
    "discover_by_topic",
    "download_pdf",
    "license_class_for",
    "load_discovered_candidates",
    "load_themes",
    "normalize_doi",
    "normalize_work_key",
    "pdf_filename",
    "resolve_unpaywall",
    "run_theme_plan",
    "save_themes",
    "screen_campaign",
    "snowball_from_dois",
    "write_campaign_manifest",
    "write_coverage_report",
]
