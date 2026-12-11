"""PostgreSQL integration tests for PostgresOAuthStore (PR 2).

Covers:
- DCR client persistence & retrieval
- In-flight OIDC state single-use consumption
- Authorization code PKCE ``code_challenge`` round-trip & single-use consumption
- Refresh-token rotation with OAuth 2.1 family-based reuse detection
- Bounded batch TTL pruning (Cloud Run scale-to-zero safety)
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import delete, update

from sci_rag.db import get_session_factory
from sci_rag.db.models import OAuthAuthCode, OAuthAuthState, OAuthClient, OAuthRefreshToken
from sci_rag.server.oauth_policy import IdentityGrant
from sci_rag.server.oauth_store import (
    ClientStoreCapacityError,
    PostgresOAuthStore,
    RefreshTokenReuseError,
)

pytestmark = pytest.mark.integration


def _sample_grant() -> IdentityGrant:
    return IdentityGrant(
        email="collab@university.edu",
        scopes=("retrieval:query", "corpus:read"),
        allowed_visibilities=("external",),
        allowed_license_classes=("public", "open_commercial", "open_noncommercial"),
        rate_limit_per_minute=30,
        matched_by="email:collab@university.edu",
    )


async def _clean_oauth_tables() -> None:
    factory = get_session_factory()
    async with factory() as session:
        for model in (OAuthRefreshToken, OAuthAuthCode, OAuthAuthState, OAuthClient):
            await session.execute(delete(model))
        await session.commit()


async def test_client_state_and_pkce_auth_code_round_trip(database) -> None:  # type: ignore[no-untyped-def]
    await _clean_oauth_tables()
    store = PostgresOAuthStore(get_session_factory())

    # DCR client save & load.
    await store.save_client("cid-1", {"client_id": "cid-1", "redirect_uris": ["http://127.0.0.1"]})
    loaded_client = await store.get_client("cid-1")
    assert loaded_client is not None
    assert loaded_client["client_id"] == "cid-1"

    # Auth state is single-use.
    state = await store.save_auth_state(
        client_id="cid-1",
        redirect_uri="http://127.0.0.1:9999/cb",
        redirect_uri_provided_explicitly=True,
        code_challenge="E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
        scopes=["retrieval:query"],
        client_state="xyz",
        resource="https://kb.example.org/mcp",
        nonce="nonce-123",
    )
    consumed_state = await store.consume_auth_state(state)
    assert consumed_state is not None
    assert consumed_state.code_challenge == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    assert consumed_state.nonce == "nonce-123"
    assert await store.consume_auth_state(state) is None

    # Auth code preserves PKCE code_challenge through Postgres round-trip and is single-use.
    raw_code = await store.save_auth_code(
        client_id="cid-1",
        redirect_uri="http://127.0.0.1:9999/cb",
        redirect_uri_provided_explicitly=True,
        code_challenge="E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
        scopes=["retrieval:query"],
        resource="https://kb.example.org/mcp",
        user_email="collab@university.edu",
        user_hd="university.edu",
        grant=_sample_grant(),
    )
    loaded_code = await store.get_auth_code("cid-1", raw_code)
    assert loaded_code is not None
    assert loaded_code.code_challenge == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    assert loaded_code.grant.allowed_visibilities == ("external",)

    # Consuming once succeeds; replaying fails.
    consumed = await store.consume_auth_code("cid-1", raw_code)
    assert consumed is not None
    assert await store.consume_auth_code("cid-1", raw_code) is None
    assert await store.get_auth_code("cid-1", raw_code) is None


async def test_refresh_token_rotation_and_family_reuse_detection(database) -> None:  # type: ignore[no-untyped-def]
    await _clean_oauth_tables()
    store = PostgresOAuthStore(get_session_factory())
    grant = _sample_grant()

    rt1, family_id = await store.issue_refresh_token(
        client_id="cid-1",
        scopes=["retrieval:query"],
        resource="https://kb.example.org/mcp",
        user_email=grant.email,
        user_hd=None,
        grant=grant,
    )

    # Normal rotation rt1 -> rt2 succeeds.
    rt2, stored2 = await store.rotate_refresh_token(
        client_id="cid-1",
        raw_token=rt1,
        scopes=["retrieval:query"],
        grant=grant,
    )
    assert stored2.family_id == family_id
    assert rt2 != rt1

    # Replay of already-rotated rt1 triggers family-wide revocation!
    with pytest.raises(RefreshTokenReuseError):
        await store.rotate_refresh_token(
            client_id="cid-1",
            raw_token=rt1,
            scopes=["retrieval:query"],
            grant=grant,
        )

    # Because the whole family was revoked, rt2 is now also rejected!
    with pytest.raises(RefreshTokenReuseError):
        await store.rotate_refresh_token(
            client_id="cid-1",
            raw_token=rt2,
            scopes=["retrieval:query"],
            grant=grant,
        )


async def test_bounded_batch_pruning(database) -> None:  # type: ignore[no-untyped-def]
    await _clean_oauth_tables()
    factory = get_session_factory()
    store = PostgresOAuthStore(factory)

    # Insert 5 clients and backdate their expires_at to the past.
    for i in range(5):
        await store.save_client(f"old-{i}", {"client_id": f"old-{i}"})
    past = datetime.now(UTC) - timedelta(hours=1)
    async with factory() as session:
        await session.execute(update(OAuthClient).values(expires_at=past))
        await session.commit()

    # Batch limit=2 deletes only 2 expired rows on the first sweep.
    first = await store.prune_expired(batch_limit=2)
    assert first["oauth_clients"] == 2
    second = await store.prune_expired(batch_limit=10)
    assert second["oauth_clients"] == 3


async def test_concurrent_refresh_rotation_and_state_consumption_are_atomic(database) -> None:  # type: ignore[no-untyped-def]
    """B2-1 & B2-2: Concurrent rotation/consumption allows exactly one winner."""
    await _clean_oauth_tables()
    store = PostgresOAuthStore(get_session_factory())
    grant = _sample_grant()

    # B2-2: Concurrent consume_auth_state -> exactly one returns the state, others None.
    state = await store.save_auth_state(
        client_id="cid-race",
        redirect_uri="http://127.0.0.1:9999/cb",
        redirect_uri_provided_explicitly=True,
        code_challenge="E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
        scopes=["retrieval:query"],
        client_state="s1",
        resource="https://kb.example.org/mcp",
        nonce="n1",
    )
    state_results = await asyncio.gather(
        store.consume_auth_state(state),
        store.consume_auth_state(state),
        store.consume_auth_state(state),
    )
    assert sum(1 for r in state_results if r is not None) == 1

    # B2-1: Concurrent rotate_refresh_token -> exactly one succeeds, loser raises ReuseError
    # and revokes the entire token family.
    rt1, _family = await store.issue_refresh_token(
        client_id="cid-race",
        scopes=["retrieval:query"],
        resource="https://kb.example.org/mcp",
        user_email=grant.email,
        user_hd=None,
        grant=grant,
    )
    rot_results = await asyncio.gather(
        store.rotate_refresh_token(
            client_id="cid-race", raw_token=rt1, scopes=["retrieval:query"], grant=grant
        ),
        store.rotate_refresh_token(
            client_id="cid-race", raw_token=rt1, scopes=["retrieval:query"], grant=grant
        ),
        return_exceptions=True,
    )
    successes = [r for r in rot_results if not isinstance(r, BaseException)]
    reuse_errors = [r for r in rot_results if isinstance(r, RefreshTokenReuseError)]
    assert len(successes) == 1
    assert len(reuse_errors) == 1


async def test_client_store_enforces_hard_row_cap(database) -> None:  # type: ignore[no-untyped-def]
    await _clean_oauth_tables()
    store = PostgresOAuthStore(get_session_factory(), max_clients=2)
    await store.save_client("c1", {"client_id": "c1"})
    await store.save_client("c2", {"client_id": "c2"})
    with pytest.raises(ClientStoreCapacityError):
        await store.save_client("c3", {"client_id": "c3"})


async def test_refresh_token_rotation_blocks_scope_escalation(database) -> None:  # type: ignore[no-untyped-def]
    await _clean_oauth_tables()
    store = PostgresOAuthStore(get_session_factory())
    grant = _sample_grant()
    rt1, _family = await store.issue_refresh_token(
        client_id="cid-scope",
        scopes=["retrieval:query"],
        resource="https://kb.example.org/mcp",
        user_email=grant.email,
        user_hd=None,
        grant=grant,
    )
    # Trying to widen from ["retrieval:query"] to ["retrieval:query", "corpus:read"] is rejected.
    with pytest.raises(ValueError, match="invalid_scope"):
        await store.rotate_refresh_token(
            client_id="cid-scope",
            raw_token=rt1,
            scopes=["retrieval:query", "corpus:read"],
            grant=grant,
        )
    # Original token was rolled back cleanly and still rotates with its original scope.
    rt2, _stored = await store.rotate_refresh_token(
        client_id="cid-scope",
        raw_token=rt1,
        scopes=["retrieval:query"],
        grant=grant,
    )
    assert rt2 != rt1
