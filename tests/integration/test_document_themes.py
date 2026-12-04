"""Integration tests for document themes: ingest persistence, backfill, API/MCP, and migration 0007."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import httpx
import pytest
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from sqlalchemy import select, text

from sci_rag.config import get_settings
from sci_rag.db.engine import get_engine, session_scope
from sci_rag.db.models import Document
from sci_rag.embed import get_embedder
from sci_rag.ingest import CorpusEntry, ingest_entries
from sci_rag.server import build_mcp_server, create_app

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).parents[2]


async def test_ingest_persists_and_backfills_theme_with_rest_and_mcp_parity(
    clean_tables: Any, tmp_path: Path
) -> None:
    _ = clean_tables
    f_alpha = tmp_path / "alpha.txt"
    f_beta = tmp_path / "beta.txt"
    f_plain = tmp_path / "plain.txt"
    f_alpha.write_text("Almond shell supply and tonnage in the North San Joaquin Valley.")
    f_beta.write_text("SJVAPCD Rule 4103 air quality policy for orchard removals.")
    f_plain.write_text("Proximate analysis moisture and ash laboratory protocol.")

    embedder = get_embedder(get_settings())
    outcomes = await ingest_entries(
        [
            CorpusEntry(
                path=f_alpha,
                title="Alpha Supply",
                license_class="public",
                source="reports",
                theme="feedstock_supply",
            ),
            CorpusEntry(
                path=f_beta,
                title="Beta Policy",
                license_class="public",
                source="reports",
                theme="policy_markets_infra",
            ),
            CorpusEntry(
                path=f_plain,
                title="Plain Protocol",
                license_class="public",
                source="protocols",
                theme=None,
            ),
        ],
        embedder=embedder,
    )
    assert [o.status for o in outcomes.outcomes] == ["ingested", "ingested", "ingested"]

    # Re-ingesting the unthemed document with a theme backfills Document.theme in place.
    backfill = await ingest_entries(
        [
            CorpusEntry(
                path=f_plain,
                title="Plain Protocol",
                license_class="public",
                source="protocols",
                theme="methods_reference",
            )
        ],
        embedder=embedder,
    )
    assert backfill.outcomes[0].status == "skipped_duplicate"
    assert backfill.outcomes[0].detail is not None
    assert "updated theme" in backfill.outcomes[0].detail

    async with session_scope() as session:
        rows = (await session.execute(select(Document))).scalars().all()
        by_title = {d.title: d for d in rows}
    assert by_title["Alpha Supply"].theme == "feedstock_supply"
    assert by_title["Beta Policy"].theme == "policy_markets_infra"
    assert by_title["Plain Protocol"].theme == "methods_reference"

    # REST: positive theme filter, AND composition with license_class, and detail theme.
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res_alpha = await client.get("/v1/documents", params={"theme": "feedstock_supply"})
        assert res_alpha.status_code == 200
        alpha_docs = res_alpha.json()["documents"]
        assert len(alpha_docs) == 1
        assert alpha_docs[0]["title"] == "Alpha Supply"
        assert alpha_docs[0]["theme"] == "feedstock_supply"

        # AND composition with license_class must not widen access.
        res_and = await client.get(
            "/v1/documents",
            params={"theme": "feedstock_supply", "license_class": "restricted"},
        )
        assert res_and.status_code == 200
        assert res_and.json()["total"] == 0

        detail = await client.get(f"/v1/documents/{alpha_docs[0]['id']}")
        assert detail.status_code == 200
        assert detail.json()["theme"] == "feedstock_supply"

    # MCP parity: get_document returns the persisted theme.
    _mcp, tools = build_mcp_server(app.state.service)
    payload = await tools["get_document"](document_id=by_title["Alpha Supply"].id)
    assert isinstance(payload, dict)
    assert payload["theme"] == "feedstock_supply"


async def test_migration_0007_upgrade_and_downgrade_idempotent(clean_tables: Any) -> None:
    _ = clean_tables
    mig_path = REPO_ROOT / "migrations" / "versions" / "0007_document_theme.py"
    spec = importlib.util.spec_from_file_location("mig_0007", mig_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _run_op(conn: Any, fn: Any) -> None:
        ctx = MigrationContext.configure(conn)
        with Operations.context(ctx):
            fn()

    async with get_engine().begin() as conn:
        # Downgrade removes column + index cleanly.
        await conn.run_sync(lambda c: _run_op(c, mod.downgrade))
        col = await conn.scalar(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'documents' AND column_name = 'theme'"
            )
        )
        assert col is None

        # Upgrade restores column + index, and a second upgrade is idempotent.
        await conn.run_sync(lambda c: _run_op(c, mod.upgrade))
        await conn.run_sync(lambda c: _run_op(c, mod.upgrade))
        col_after = await conn.scalar(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'documents' AND column_name = 'theme'"
            )
        )
        idx_after = await conn.scalar(
            text(
                "SELECT indexname FROM pg_indexes "
                "WHERE tablename = 'documents' AND indexname = 'ix_documents_theme'"
            )
        )
        assert col_after == "theme"
        assert idx_after == "ix_documents_theme"
