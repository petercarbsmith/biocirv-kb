"""CLI for the ad-hoc paper queue: add, list, approve, and flush in batches."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from sci_rag.ingest.parsers import SUPPORTED_SUFFIXES
from sci_rag.ingest.queue import (
    DEFAULT_CORPUS_MANIFEST,
    DEFAULT_PROMOTED_DIR,
    DEFAULT_QUEUE_DIR,
    queue_add,
    queue_approve,
    queue_flush,
    queue_list,
)
from sci_rag.licensing import UNKNOWN_CLASS

queue_app = typer.Typer(
    help="Stage ad-hoc papers and supplemental files, review rights, and flush them in batches.",
    no_args_is_help=True,
)
console = Console()


def _expand_inputs(paths: list[Path]) -> list[Path]:
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(
                sorted(
                    p
                    for p in path.rglob("*")
                    if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
                )
            )
        else:
            expanded.append(path)
    return expanded


def _validate_theme_if_configured(theme: str | None) -> None:
    if theme is None:
        return
    from sci_rag.config import get_settings
    from sci_rag.domain import load_domain

    domain_dir = get_settings().domain_dir
    if not (domain_dir / "domain.yaml").is_file():
        return
    domain = load_domain(domain_dir)
    if domain.config.themes:
        valid = {t.name for t in domain.config.themes}
        if theme not in valid:
            raise typer.BadParameter(
                f"Unknown theme {theme!r}. Configured themes: {', '.join(sorted(valid))}"
            )


@queue_app.command("add")
def queue_add_command(
    paths: list[Path] = typer.Argument(
        ..., help="PDF, Markdown, HTML, or text files (or folders) to stage."
    ),
    queue_dir: Path = typer.Option(
        DEFAULT_QUEUE_DIR, "--queue-dir", help="Queue directory (holds pdfs/ and pending.jsonl)."
    ),
    corpus_manifest: Path = typer.Option(
        DEFAULT_CORPUS_MANIFEST,
        "--manifest",
        "-m",
        help="Corpus manifest to check for existing DOIs and file hashes.",
    ),
    check_manifest: list[Path] | None = typer.Option(
        None,
        "--check-manifest",
        help="Additional JSONL manifests to check for duplicates (repeatable).",
    ),
    theme: str | None = typer.Option(None, "--theme", help="Optional domain theme tag."),
    source: str = typer.Option("queued", "--source", help="Source label recorded on queued rows."),
    visibility: Literal["external", "internal"] = typer.Option(
        "external", "--visibility", help="Visibility tier: external or internal."
    ),
    license_class: str = typer.Option(
        UNKNOWN_CLASS,
        "--license-class",
        help="Redistribution class (defaults to 'unknown' until reviewed).",
    ),
    doi: str | None = typer.Option(
        None, "--doi", help="Override or supply the paper DOI (single file only)."
    ),
    si: bool | None = typer.Option(
        None,
        "--si/--no-si",
        help="Mark explicitly as Supporting Information (auto-detected if omitted).",
    ),
    move: bool = typer.Option(
        False, "--move", help="Move files into the queue instead of copying."
    ),
    offline: bool = typer.Option(
        False, "--offline", help="Skip Crossref and OpenAlex metadata lookups."
    ),
    mailto: str | None = typer.Option(
        None,
        "--mailto",
        envvar="SCI_RAG_CAMPAIGN_MAILTO",
        help="Contact email for Crossref and OpenAlex metadata enrichment (offline if omitted).",
    ),
) -> None:
    """Stage one or more papers into the pending queue."""
    from sci_rag.campaigns.http import PoliteHttpClient
    from sci_rag.cli.main import run_async

    _validate_theme_if_configured(theme)
    expanded = _expand_inputs(paths)
    if not expanded:
        console.print("[yellow]No supported files found in the provided paths.[/yellow]")
        raise typer.Exit(1)

    extra_manifests = list(check_manifest or [])
    use_online = not offline and bool(mailto)

    async def run():  # type: ignore[no-untyped-def]
        if not use_online:
            return await queue_add(
                expanded,
                queue_dir=queue_dir,
                corpus_manifest=corpus_manifest,
                extra_manifests=extra_manifests,
                theme=theme,
                source=source,
                visibility=visibility,
                license_class=license_class,
                move=move,
                supplemental=si,
                doi_override=doi,
                online=False,
            )
        assert mailto is not None
        async with PoliteHttpClient(mailto=mailto) as client:
            return await queue_add(
                expanded,
                queue_dir=queue_dir,
                corpus_manifest=corpus_manifest,
                extra_manifests=extra_manifests,
                theme=theme,
                source=source,
                visibility=visibility,
                license_class=license_class,
                move=move,
                supplemental=si,
                doi_override=doi,
                online=True,
                client=client,
            )

    try:
        report = run_async(run())
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    table = Table(title="Queue add summary")
    table.add_column("Source")
    table.add_column("Status")
    table.add_column("DOI")
    table.add_column("SI")
    table.add_column("Staged file / detail")
    for outcome in report.outcomes:
        color = {"queued": "green", "skipped_duplicate": "yellow", "failed": "red"}[outcome.status]
        doi_label = outcome.doi or ""
        if doi_label and outcome.doi_source == "title-match":
            doi_label = f"{doi_label} (title-match)"
        detail = Path(outcome.staged_path).name if outcome.staged_path else outcome.detail
        table.add_row(
            Path(outcome.source_path).name,
            f"[{color}]{outcome.status}[/{color}]",
            doi_label,
            "yes" if outcome.is_supplemental else "",
            detail,
        )
    console.print(table)
    console.print(
        f"[green]{report.queued} queued[/green], "
        f"[yellow]{report.skipped} skipped[/yellow], "
        f"[red]{report.failed} failed[/red]."
    )
    if not offline and not mailto:
        console.print(
            "[dim]Staged offline (set --mailto or SCI_RAG_CAMPAIGN_MAILTO to enable "
            "Crossref/OpenAlex metadata enrichment).[/dim]"
        )
    if report.failed:
        raise typer.Exit(1)


@queue_app.command("list")
def queue_list_command(
    queue_dir: Path = typer.Option(
        DEFAULT_QUEUE_DIR, "--queue-dir", help="Queue directory to inspect."
    ),
) -> None:
    """Show papers waiting in the pending queue."""
    entries = queue_list(queue_dir)
    if not entries:
        console.print("[dim]Queue is empty.[/dim]")
        return

    table = Table(title=f"Pending queue ({len(entries)} item(s))")
    table.add_column("#", justify="right")
    table.add_column("File")
    table.add_column("Year", justify="right")
    table.add_column("DOI")
    table.add_column("Rights")
    table.add_column("Visibility")
    table.add_column("Theme")
    table.add_column("Title")
    for idx, entry in enumerate(entries, start=1):
        rights_style = "yellow" if entry.license_class == UNKNOWN_CLASS else "green"
        table.add_row(
            str(idx),
            entry.path.name,
            str(entry.year or ""),
            entry.doi or "",
            f"[{rights_style}]{entry.license_class}[/{rights_style}]",
            entry.visibility,
            entry.theme or "",
            (entry.title or "")[:70],
        )
    console.print(table)
    unknown_count = sum(1 for e in entries if e.license_class == UNKNOWN_CLASS)
    if unknown_count:
        console.print(
            f"[yellow]{unknown_count} item(s) still have license_class 'unknown'[/yellow] "
            "and will be held back on flush until reviewed with `sci-rag queue approve`."
        )


@queue_app.command("approve")
def queue_approve_command(
    targets: list[str] = typer.Argument(
        None, help="1-based queue indices or filename substrings to update."
    ),
    all_entries: bool = typer.Option(False, "--all", help="Apply updates to every queued item."),
    license_class: str | None = typer.Option(
        None, "--license-class", help="Declare redistribution rights class."
    ),
    visibility: Literal["external", "internal"] | None = typer.Option(
        None, "--visibility", help="Set visibility tier (external or internal)."
    ),
    theme: str | None = typer.Option(None, "--theme", help="Assign a domain theme."),
    source: str | None = typer.Option(None, "--source", help="Set source bucket label."),
    doi: str | None = typer.Option(None, "--doi", help="Set or correct the DOI."),
    title: str | None = typer.Option(None, "--title", help="Set or correct the title."),
    year: int | None = typer.Option(None, "--year", help="Set or correct the publication year."),
    queue_dir: Path = typer.Option(
        DEFAULT_QUEUE_DIR, "--queue-dir", help="Queue directory to update."
    ),
) -> None:
    """Review and update rights, visibility, theme, or metadata on queued papers."""
    _validate_theme_if_configured(theme)
    try:
        updated = queue_approve(
            queue_dir,
            targets=targets,
            all_entries=all_entries,
            license_class=license_class,
            visibility=visibility,
            theme=theme,
            source=source,
            doi=doi,
            title=title,
            year=year,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if not updated:
        console.print("[yellow]No matching queued items found.[/yellow]")
        raise typer.Exit(1)
    console.print(f"[green]Updated {len(updated)} queued item(s):[/green]")
    for entry in updated:
        console.print(
            f"  - {entry.path.name} (rights={entry.license_class}, visibility={entry.visibility})"
        )


@queue_app.command("flush")
def queue_flush_command(
    queue_dir: Path = typer.Option(
        DEFAULT_QUEUE_DIR, "--queue-dir", help="Queue directory to promote from."
    ),
    corpus_manifest: Path = typer.Option(
        DEFAULT_CORPUS_MANIFEST,
        "--manifest",
        "-m",
        help="Target corpus manifest to append promoted entries to.",
    ),
    dest_dir: Path = typer.Option(
        DEFAULT_PROMOTED_DIR,
        "--dest-dir",
        help="Destination folder for promoted PDFs.",
    ),
    include_unknown: bool = typer.Option(
        False,
        "--include-unknown",
        help="Promote entries still marked 'unknown' (excluded from external retrieval).",
    ),
    ingest_now: bool = typer.Option(
        False,
        "--ingest",
        help="Run incremental ingestion on newly promoted entries after flush.",
    ),
    graph: bool = typer.Option(
        False,
        "--graph",
        help="Also run incremental graph extraction after ingestion (requires --ingest).",
    ),
    no_docling: bool = typer.Option(
        False, "--no-docling", help="Skip Docling during ingestion (use pypdf fallback)."
    ),
    chunk_tokens: int = typer.Option(800, help="Target tokens per chunk during ingestion."),
    overlap_tokens: int = typer.Option(150, help="Overlap tokens between chunks during ingestion."),
) -> None:
    """Promote reviewed queued papers into data/corpus.jsonl and optionally ingest."""
    from sci_rag.cli.main import _has_model_credential, _ingest_and_report, _run_graph_extract
    from sci_rag.config import get_settings

    if graph and not ingest_now:
        raise typer.BadParameter("--graph requires --ingest.")

    report = queue_flush(
        queue_dir,
        corpus_manifest=corpus_manifest,
        dest_dir=dest_dir,
        include_unknown=include_unknown,
    )
    if (
        not report.promoted
        and not report.skipped_unknown
        and not report.skipped_duplicate
        and not report.failed
    ):
        console.print("[dim]Queue is empty; nothing to flush.[/dim]")
        return

    console.print(
        f"[green]{len(report.promoted)} promoted[/green] to {corpus_manifest}, "
        f"[yellow]{len(report.skipped_unknown)} held (unknown rights)[/yellow], "
        f"[yellow]{len(report.skipped_duplicate)} skipped (duplicate)[/yellow], "
        f"[red]{len(report.failed)} failed[/red]."
    )
    promoted_unknown = sum(1 for e in report.promoted if e.license_class == UNKNOWN_CLASS)
    if promoted_unknown:
        console.print(
            f"[yellow]Warning: {promoted_unknown} promoted item(s) still carry "
            "license_class 'unknown' and are excluded from external retrieval.[/yellow]"
        )
    if report.failed:
        for path_str, reason in report.failed:
            console.print(f"[red]  {path_str}: {reason}[/red]")

    ingest_failed = False
    if ingest_now and report.promoted:
        # Write only the newly promoted entries to a temporary manifest so
        # Docling never re-parses documents already in data/corpus.jsonl.
        with tempfile.TemporaryDirectory(prefix="sci_rag_flush_") as tmp_dir:
            batch_manifest = Path(tmp_dir) / "promoted.jsonl"
            lines = [
                json.dumps(entry.model_dump(mode="json"), ensure_ascii=False)
                for entry in report.promoted
            ]
            batch_manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
            ingest_report = _ingest_and_report(
                None,
                batch_manifest,
                source="queued",
                no_docling=no_docling,
                chunk_tokens=chunk_tokens,
                overlap_tokens=overlap_tokens,
            )
        if ingest_report.failed:
            ingest_failed = True
        elif graph:
            if not _has_model_credential(get_settings()):
                console.print(
                    "[yellow]Skipping graph extraction: no Google model credential configured.[/yellow]"
                )
            else:
                _run_graph_extract(batch_size=10, reprocess_all=False, max_chunks=None)

    if report.failed or ingest_failed:
        raise typer.Exit(1)
