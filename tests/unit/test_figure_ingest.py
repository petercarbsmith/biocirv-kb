"""Unit tests for figure caption parsing, PNG encoding, and image stores."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote

import httpx
import pytest

from sci_rag.ingest.image_store import GcsImageStore, LocalImageStore
from sci_rag.ingest.parsers import (
    Block,
    ExtractedFigure,
    encode_rgb_png,
    extract_figure_label,
    find_figure_mentions,
    image_dimensions,
    looks_like_figure_caption,
    parse_markdown,
    populate_figure_blocks,
)


def test_caption_detection_and_label_extraction() -> None:
    assert looks_like_figure_caption("Figure 1: Feedstock moisture distribution.")
    assert looks_like_figure_caption("Fig. 2a. Pyrolysis yield curve across temperatures.")
    assert looks_like_figure_caption("Scheme 3 - Catalytic upgrading pathway")
    assert not looks_like_figure_caption("Figure 1 shows that moisture drops rapidly in summer.")
    assert not looks_like_figure_caption("Normal prose paragraph without a figure header.")

    assert extract_figure_label("Figure 1: Feedstock moisture distribution.") == "Figure 1"
    assert extract_figure_label("Fig. 2a. Pyrolysis yield curve.") == "Figure 2a"
    assert extract_figure_label("Scheme 3: Upgrading") == "Scheme 3"
    assert extract_figure_label("No label here") is None


def test_find_figure_mentions_excludes_caption_itself() -> None:
    caption = "Figure 2: Reactor temperature profile across beds."
    prose = [
        "As shown in Fig. 2, bed temperature peaks near 500 C. Unrelated sentence here.",
        caption,
        "See also Figure 2 for the steady-state regime after 30 minutes.",
    ]
    mentions = find_figure_mentions("Figure 2", prose, caption=caption)
    assert len(mentions) == 2
    assert "As shown in Fig. 2" in mentions[0]
    assert "See also Figure 2" in mentions[1]


def test_encode_rgb_png_and_dimensions_round_trip() -> None:
    width, height = 120, 105
    raw_rgb = b"\x80\x40\x20" * (width * height)
    png_bytes = encode_rgb_png(width, height, raw_rgb)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert image_dimensions(png_bytes) == (width, height)


def test_populate_figure_blocks_drops_uncaptioned_placeholders_and_pairs_mentions() -> None:
    large_png = encode_rgb_png(140, 110, b"\x00\xff\x00" * (140 * 110))
    blocks = [
        Block(kind="heading", text="Results", level=1),
        Block(
            kind="figure",
            text="<!-- image -->",
            figure=ExtractedFigure(figure_index=0, figure_label=None, caption=""),
        ),
        Block(
            kind="text",
            text="Figure 1 illustrates the seasonal harvest window across counties.",
        ),
        Block(
            kind="figure",
            text="Figure 1: Seasonal harvest window by county and crop.",
            figure=ExtractedFigure(
                figure_index=1,
                figure_label="Figure 1",
                caption="Figure 1: Seasonal harvest window by county and crop.",
                page_number=2,
                width=140,
                height=110,
                png_bytes=large_png,
            ),
        ),
    ]
    populated = populate_figure_blocks(blocks)
    fig_blocks = [b for b in populated if b.kind == "figure"]
    assert len(fig_blocks) == 1
    fig = fig_blocks[0].figure
    assert fig is not None
    assert fig.figure_index == 0
    assert fig.figure_label == "Figure 1"
    assert fig.page_number == 2
    assert fig.width == 140
    assert fig.height == 110
    assert fig.png_bytes == large_png
    assert any("illustrates the seasonal harvest" in m for m in fig.mention_snippets)


def test_parse_markdown_strips_docling_image_comments_and_extracts_figures() -> None:
    png = encode_rgb_png(120, 100, b"\x11\x22\x33" * (120 * 100))
    extracted = [
        ExtractedFigure(
            figure_index=0,
            figure_label=None,
            caption="",
            page_number=4,
            width=120,
            height=100,
            png_bytes=png,
            image_sha256="ab" * 32,
        )
    ]
    md = (
        "# Paper Title\n\n"
        "<!-- image -->\n\n"
        "Figure 4: Mass balance for the two-stage gasifier.\n\n"
        "As summarized in Figure 4, char recycle improves carbon conversion to 88 percent."
    )
    doc = parse_markdown(md, fallback_title="fallback", extracted_figures=extracted)
    assert doc.blocks is not None
    assert all("<!-- image -->" not in b.text for b in doc.blocks)
    fig_blocks = [b for b in doc.blocks if b.kind == "figure"]
    assert len(fig_blocks) == 1
    assert fig_blocks[0].figure is not None
    assert fig_blocks[0].figure.figure_label == "Figure 4"
    assert fig_blocks[0].figure.page_number == 4
    assert fig_blocks[0].figure.png_bytes == png
    assert any("char recycle improves" in m for m in fig_blocks[0].figure.mention_snippets)


async def test_local_image_store_round_trip(tmp_path: Path) -> None:
    store = LocalImageStore(tmp_path / "images")
    payload = encode_rgb_png(100, 100, b"\x10\x20\x30" * (100 * 100))
    uri = await store.put_figure("doc-123", 0, payload)
    assert uri.endswith("doc-123/fig_000.png")
    loaded = await store.get_figure_bytes(uri)
    assert loaded == payload


async def test_gcs_image_store_round_trip() -> None:
    objects: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer fake-gcs-token"
        if request.method == "POST" and "/upload/storage/v1/b/test-bucket/o" in str(request.url):
            name = request.url.params["name"]
            objects[name] = request.content
            return httpx.Response(200, json={"name": name})
        if request.method == "GET" and "/storage/v1/b/test-bucket/o/" in str(request.url):
            encoded = str(request.url.path).split("/o/", 1)[1]
            name = unquote(encoded)
            if name not in objects:
                return httpx.Response(404, json={"error": "not found"})
            return httpx.Response(200, content=objects[name])
        return httpx.Response(500)

    async def fake_token() -> str:
        return "fake-gcs-token"

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        store = GcsImageStore(
            "test-bucket",
            prefix="figures",
            http_client=client,
            token_provider=fake_token,
        )
        payload = b"\x89PNG\r\n\x1a\nfake"
        uri = await store.put_figure("doc-abc", 2, payload)
        assert uri == "gs://test-bucket/figures/doc-abc/fig_002.png"
        fetched = await store.get_figure_bytes(uri)
        assert fetched == payload
    finally:
        await client.aclose()


def test_manifest_per_document_extract_figures_flag(tmp_path: Path) -> None:
    from sci_rag.ingest.manifest import load_manifest

    manifest_file = tmp_path / "corpus.jsonl"
    manifest_file.write_text(
        '{"path": "a.pdf", "title": "Doc A", "license_class": "public", "extract_figures": true}\n'
        '{"path": "b.pdf", "title": "Doc B", "license_class": "public", "extract_figures": false}\n'
        '{"path": "c.pdf", "title": "Doc C", "license_class": "public"}\n',
        encoding="utf-8",
    )
    entries = load_manifest(manifest_file)
    assert len(entries) == 3
    assert entries[0].extract_figures is True
    assert entries[1].extract_figures is False
    assert entries[2].extract_figures is None


def test_chapter_numbered_and_multi_figure_captions_and_page_matching() -> None:
    from sci_rag.ingest.chunker import chunk_document
    from sci_rag.ingest.parsers import ParsedDocument

    assert looks_like_figure_caption("Figure 1-1. Almond Harvest by anatomical fraction.")
    assert looks_like_figure_caption(
        "Figure 2-3, Figure 2-4, Figure 2-5. Illustration of material flows."
    )
    assert (
        extract_figure_label("Figure 1-1. Almond Harvest by anatomical fraction.") == "Figure 1-1"
    )
    assert (
        extract_figure_label("Figure 2-3, Figure 2-4, Figure 2-5. Illustration of material flows.")
        == "Figure 2-3"
    )

    cover_png = encode_rgb_png(120, 100, b"\x01\x01\x01" * (120 * 100))
    fig_png = encode_rgb_png(140, 110, b"\x22\x44\x88" * (140 * 110))
    doc = ParsedDocument(
        title="Biomass Report",
        raw_text=(
            "Cover Page\n\n\f\n\n"
            "As shown in Figure 1-1, almond hulls account for half of the harvest.\n\n"
            "Figure 1-1. Almond Harvest by anatomical fraction based on county data."
        ),
        blocks=None,
        page_count=2,
        metadata={"parser": "pypdf"},
        figures=[
            ExtractedFigure(
                figure_index=0,
                page_number=1,
                width=120,
                height=100,
                png_bytes=cover_png,
            ),
            ExtractedFigure(
                figure_index=1,
                page_number=2,
                width=140,
                height=110,
                png_bytes=fig_png,
            ),
        ],
    )
    drafts = chunk_document(doc, extract_figures=True)
    fig_drafts = [d for d in drafts if d.is_figure]
    assert len(fig_drafts) == 1
    assert fig_drafts[0].figure is not None
    assert fig_drafts[0].figure.figure_label == "Figure 1-1"
    # Matches the Page 2 chart image rather than the Page 1 cover image
    assert fig_drafts[0].figure.page_number == 2
    assert fig_drafts[0].figure.png_bytes == fig_png
    assert any("almond hulls account for half" in m for m in fig_drafts[0].figure.mention_snippets)


@pytest.mark.asyncio
async def test_image_store_rejects_path_traversal_and_cross_bucket_reads(tmp_path: Path) -> None:
    from sci_rag.ingest.image_store import GcsImageStore, LocalImageStore

    store = LocalImageStore(tmp_path / "images")
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"secret")

    for bad_doc in ("", ".", "..", "../escape", "a/b"):
        with pytest.raises(ValueError, match="Invalid document_id"):
            await store.put_figure(bad_doc, 0, b"png")

    uri = await store.put_figure("doc_123", 0, b"png-bytes")
    assert await store.get_figure_bytes(uri) == b"png-bytes"
    await store.delete_figure(uri)
    with pytest.raises(FileNotFoundError):
        await store.get_figure_bytes(uri)

    with pytest.raises(ValueError, match="escapes configured image directory"):
        await store.get_figure_bytes(str(outside))
    with pytest.raises(ValueError, match="cannot read gs://"):
        await store.get_figure_bytes("gs://some-bucket/images/doc/fig_000.png")

    gcs = GcsImageStore(bucket="owned-bucket")
    with pytest.raises(ValueError, match="Expected gs://"):
        await gcs.get_figure_bytes(str(outside))
    with pytest.raises(ValueError, match="does not match configured bucket"):
        await gcs.get_figure_bytes("gs://other-bucket/images/doc/fig_000.png")


def test_figure_regex_no_backtracking_and_strict_mentions() -> None:
    import time

    # Guard against quadratic backtracking on malformed whitespace runs.
    t0 = time.monotonic()
    assert not looks_like_figure_caption("Figure 1, " + " " * 4000 + "!")
    assert (time.monotonic() - t0) < 0.05

    # Prose sentences starting with Figure N + capitalized noun are not captions.
    assert not looks_like_figure_caption("Figure 1 California almond acreage grew steadily.")
    assert not looks_like_figure_caption("Fig. 2 LCA results show lower emissions.")

    # Mentions respect kind and do not match sub-numbered figures like 1-1 or 1.2.
    prose = [
        "Scheme 1 illustrates the catalyst regeneration loop.",
        "As shown in Figure 1-1, orchard residues peak in winter.",
        "Data in Figure 1.2 summarize regional transport costs.",
        "In Figure 1, total California biomass exceeds 70 million dry tons.",
    ]
    mentions = find_figure_mentions("Figure 1", prose)
    assert len(mentions) == 1
    assert "exceeds 70 million" in mentions[0]


def test_content_hash_ignores_figure_chunks() -> None:
    from sci_rag.ingest.chunker import ChunkDraft
    from sci_rag.ingest.ingester import content_hash_for

    prose = ChunkDraft(
        content="Prose body",
        body="Prose body",
        token_count=2,
        section_path="Intro",
        is_table=False,
        is_figure=False,
    )
    fig = ChunkDraft(
        content="Figure 1: Caption",
        body="Figure 1: Caption",
        token_count=3,
        section_path="Intro",
        is_table=False,
        is_figure=True,
    )
    assert content_hash_for([prose]) == content_hash_for([prose, fig])


@pytest.mark.asyncio
async def test_figures_internal_only_by_default() -> None:
    from sci_rag.config import Settings
    from sci_rag.server.errors import ApiError
    from sci_rag.server.service import RagService

    default_svc = RagService(settings=Settings(allow_external_figures=False))
    assert default_svc.figures_allowed_for(None) is True  # open localhost dev
    assert default_svc.figures_allowed_for(["external", "internal"]) is True
    assert default_svc.figures_allowed_for(["internal"]) is True
    assert default_svc.figures_allowed_for(["external"]) is False
    assert default_svc.figures_allowed_for([]) is False

    # External-only callers fail closed with 404 before touching the DB.
    with pytest.raises(ApiError) as exc_info:
        await default_svc.get_figure_image("fig_1", visibilities=["external"])
    assert exc_info.value.status == 404
    assert exc_info.value.code == "figure_not_found"

    opt_in_svc = RagService(settings=Settings(allow_external_figures=True))
    assert opt_in_svc.figures_allowed_for(["external"]) is True
