"""Build, screen, and report reproducible scientific-document campaigns."""

from sci_rag.campaigns.access_queue import (
    AccessQueueItem,
    AccessQueueReport,
    InboxIntakeReport,
    InboxMatch,
    RestrictedIntakeReport,
    export_needs_access,
    intake_inbox_pdfs,
    intake_restricted_pdfs,
)
from sci_rag.campaigns.build import (
    CampaignBuildReport,
    build_campaign,
    load_discovered_candidates,
)
from sci_rag.campaigns.dedup import (
    MergeReport,
    canonical_url,
    merge_campaigns,
    normalize_title_for_dedup,
    title_similarity,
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
from sci_rag.campaigns.download import (
    DownloadOutcome,
    download_pdf,
    pdf_filename,
    readable_pdf_filename,
)
from sci_rag.campaigns.grey_lit import (
    GreyLitEntry,
    discover_grey_lit,
    fetch_grey_lit_pdfs,
    url_work_key,
)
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
    "AccessQueueItem",
    "AccessQueueReport",
    "CampaignBuildReport",
    "CampaignRecord",
    "CampaignState",
    "CandidateWork",
    "CoverageReport",
    "DiscoveryReport",
    "DownloadOutcome",
    "GreyLitEntry",
    "InboxIntakeReport",
    "InboxMatch",
    "ManifestItem",
    "MergeReport",
    "OaResolution",
    "RestrictedIntakeReport",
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
    "canonical_url",
    "discover_by_dois",
    "discover_by_osti",
    "discover_by_topic",
    "discover_grey_lit",
    "download_pdf",
    "export_needs_access",
    "fetch_grey_lit_pdfs",
    "intake_inbox_pdfs",
    "intake_restricted_pdfs",
    "license_class_for",
    "load_discovered_candidates",
    "load_themes",
    "merge_campaigns",
    "normalize_doi",
    "normalize_title_for_dedup",
    "normalize_work_key",
    "pdf_filename",
    "readable_pdf_filename",
    "resolve_unpaywall",
    "run_theme_plan",
    "save_themes",
    "screen_campaign",
    "snowball_from_dois",
    "title_similarity",
    "url_work_key",
    "write_campaign_manifest",
    "write_coverage_report",
]
