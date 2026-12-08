"""PostgreSQL persistence for multi-replica MCP OAuth 2.1 state.

Stores DCR clients, short-lived OIDC authorization states, single-use
authorization codes (preserving PKCE ``code_challenge``), and SHA-256-hashed
refresh tokens with OAuth 2.1 family-based reuse detection and bounded batch
TTL pruning (Cloud Run scale-to-zero safe).
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from sci_rag.db.models import (
    OAuthAuthCode,
    OAuthAuthState,
    OAuthClient,
    OAuthRefreshToken,
)
from sci_rag.server.oauth_policy import IdentityGrant


def hash_token(raw: str) -> str:
    """SHA-256 hex digest so raw auth codes and refresh tokens are never stored at rest."""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StoredAuthState:
    state: str
    client_id: str
    redirect_uri: str
    redirect_uri_provided_explicitly: bool
    code_challenge: str
    scopes: list[str]
    client_state: str | None
    resource: str | None
    nonce: str
    expires_at: datetime


@dataclass(frozen=True)
class StoredAuthCode:
    code_hash: str
    client_id: str
    redirect_uri: str
    redirect_uri_provided_explicitly: bool
    code_challenge: str
    scopes: list[str]
    resource: str | None
    user_email: str
    user_hd: str | None
    grant: IdentityGrant
    expires_at: datetime


@dataclass(frozen=True)
class StoredRefreshToken:
    token_hash: str
    family_id: str
    client_id: str
    scopes: list[str]
    resource: str | None
    user_email: str
    user_hd: str | None
    grant: IdentityGrant
    expires_at: datetime
    revoked_at: datetime | None
    replaced_by_hash: str | None


class RefreshTokenReuseError(Exception):
    """Raised when a previously rotated refresh token is replayed (revokes family)."""


class ClientStoreCapacityError(Exception):
    """Raised when the DCR client table has reached its configured row cap."""


class PostgresOAuthStore:
    """Async SQLAlchemy store for OAuth 2.1 state across Cloud Run replicas."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        initial_client_ttl_s: int = 3600,
        client_ttl_s: int = 30 * 24 * 3600,
        max_clients: int = 1000,
        auth_state_ttl_s: int = 600,
        auth_code_ttl_s: int = 300,
        refresh_token_ttl_s: int = 30 * 24 * 3600,
    ) -> None:
        self._session_factory = session_factory
        self.initial_client_ttl_s = initial_client_ttl_s
        self.client_ttl_s = client_ttl_s
        self.max_clients = max_clients
        self.auth_state_ttl_s = auth_state_ttl_s
        self.auth_code_ttl_s = auth_code_ttl_s
        self.refresh_token_ttl_s = refresh_token_ttl_s

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC)

    # --- Clients (DCR) ------------------------------------------------------

    async def save_client(self, client_id: str, metadata: dict[str, Any]) -> None:
        """Persist a newly registered client with a short initial TTL and hard row cap."""
        now = self._now()
        expires_at = now + timedelta(seconds=self.initial_client_ttl_s)
        async with self._session_factory() as session:
            existing = await session.get(OAuthClient, client_id)
            if existing is None:
                active_count = int(
                    await session.scalar(
                        select(func.count(OAuthClient.client_id)).where(
                            OAuthClient.expires_at > now
                        )
                    )
                    or 0
                )
                if active_count >= self.max_clients:
                    raise ClientStoreCapacityError(
                        f"DCR client capacity reached ({self.max_clients} active clients)"
                    )
                session.add(
                    OAuthClient(
                        client_id=client_id,
                        client_metadata=metadata,
                        expires_at=expires_at,
                    )
                )
            else:
                existing.client_metadata = metadata
                existing.expires_at = expires_at
            await session.commit()

    async def touch_client(self, client_id: str) -> None:
        """Extend an active client's TTL to ``client_ttl_s`` once it completes authorization."""
        now = self._now()
        expires_at = now + timedelta(seconds=self.client_ttl_s)
        async with self._session_factory() as session:
            await session.execute(
                update(OAuthClient)
                .where(OAuthClient.client_id == client_id, OAuthClient.expires_at > now)
                .values(expires_at=expires_at)
            )
            await session.commit()

    async def get_client(self, client_id: str) -> dict[str, Any] | None:
        now = self._now()
        async with self._session_factory() as session:
            row = await session.get(OAuthClient, client_id)
            if row is None or row.expires_at <= now:
                return None
            return dict(row.client_metadata)

    # --- In-flight OIDC authorization state ---------------------------------

    async def save_auth_state(
        self,
        *,
        client_id: str,
        redirect_uri: str,
        redirect_uri_provided_explicitly: bool,
        code_challenge: str,
        scopes: list[str],
        client_state: str | None,
        resource: str | None,
        nonce: str,
    ) -> str:
        state = secrets.token_urlsafe(32)
        expires_at = self._now() + timedelta(seconds=self.auth_state_ttl_s)
        async with self._session_factory() as session:
            session.add(
                OAuthAuthState(
                    state=state,
                    client_id=client_id,
                    redirect_uri=redirect_uri,
                    redirect_uri_provided_explicitly=redirect_uri_provided_explicitly,
                    code_challenge=code_challenge,
                    scopes=list(scopes),
                    client_state=client_state,
                    resource=resource,
                    nonce=nonce,
                    expires_at=expires_at,
                )
            )
            await session.commit()
        return state

    async def consume_auth_state(self, state: str) -> StoredAuthState | None:
        """Atomically delete and return an in-flight OIDC state (single-use, B2-2)."""
        now = self._now()
        async with self._session_factory() as session:
            result = await session.execute(
                delete(OAuthAuthState)
                .where(OAuthAuthState.state == state)
                .returning(OAuthAuthState)
            )
            row = result.scalar_one_or_none()
            await session.commit()
            if row is None or row.expires_at <= now:
                return None
            return StoredAuthState(
                state=row.state,
                client_id=row.client_id,
                redirect_uri=row.redirect_uri,
                redirect_uri_provided_explicitly=row.redirect_uri_provided_explicitly,
                code_challenge=row.code_challenge,
                scopes=list(row.scopes),
                client_state=row.client_state,
                resource=row.resource,
                nonce=row.nonce,
                expires_at=row.expires_at,
            )

    # --- Authorization codes (with PKCE code_challenge) ---------------------

    async def save_auth_code(
        self,
        *,
        client_id: str,
        redirect_uri: str,
        redirect_uri_provided_explicitly: bool,
        code_challenge: str,
        scopes: list[str],
        resource: str | None,
        user_email: str,
        user_hd: str | None,
        grant: IdentityGrant,
    ) -> str:
        # >= 160 bits of entropy per RFC 6749 §10.10 and mcp.server.auth contract.
        raw_code = secrets.token_urlsafe(32)
        expires_at = self._now() + timedelta(seconds=self.auth_code_ttl_s)
        async with self._session_factory() as session:
            session.add(
                OAuthAuthCode(
                    code_hash=hash_token(raw_code),
                    client_id=client_id,
                    redirect_uri=redirect_uri,
                    redirect_uri_provided_explicitly=redirect_uri_provided_explicitly,
                    code_challenge=code_challenge,
                    scopes=list(scopes),
                    resource=resource,
                    user_email=user_email,
                    user_hd=user_hd,
                    grant_snapshot=grant.to_dict(),
                    expires_at=expires_at,
                )
            )
            await session.commit()
        return raw_code

    async def get_auth_code(self, client_id: str, raw_code: str) -> StoredAuthCode | None:
        now = self._now()
        async with self._session_factory() as session:
            row = await session.get(OAuthAuthCode, hash_token(raw_code))
            if (
                row is None
                or row.client_id != client_id
                or row.consumed_at is not None
                or row.expires_at <= now
            ):
                return None
            return StoredAuthCode(
                code_hash=row.code_hash,
                client_id=row.client_id,
                redirect_uri=row.redirect_uri,
                redirect_uri_provided_explicitly=row.redirect_uri_provided_explicitly,
                code_challenge=row.code_challenge,
                scopes=list(row.scopes),
                resource=row.resource,
                user_email=row.user_email,
                user_hd=row.user_hd,
                grant=IdentityGrant.from_dict(row.grant_snapshot),
                expires_at=row.expires_at,
            )

    async def consume_auth_code(self, client_id: str, raw_code: str) -> StoredAuthCode | None:
        """Atomically mark an authorization code as consumed (single-use)."""
        now = self._now()
        code_hash = hash_token(raw_code)
        async with self._session_factory() as session:
            result = await session.execute(
                update(OAuthAuthCode)
                .where(
                    OAuthAuthCode.code_hash == code_hash,
                    OAuthAuthCode.client_id == client_id,
                    OAuthAuthCode.consumed_at.is_(None),
                    OAuthAuthCode.expires_at > now,
                )
                .values(consumed_at=now)
                .returning(OAuthAuthCode)
            )
            row = result.scalar_one_or_none()
            await session.commit()
            if row is None:
                return None
            return StoredAuthCode(
                code_hash=row.code_hash,
                client_id=row.client_id,
                redirect_uri=row.redirect_uri,
                redirect_uri_provided_explicitly=row.redirect_uri_provided_explicitly,
                code_challenge=row.code_challenge,
                scopes=list(row.scopes),
                resource=row.resource,
                user_email=row.user_email,
                user_hd=row.user_hd,
                grant=IdentityGrant.from_dict(row.grant_snapshot),
                expires_at=row.expires_at,
            )

    # --- Refresh tokens (with family-based reuse detection) -----------------

    async def issue_refresh_token(
        self,
        *,
        client_id: str,
        scopes: list[str],
        resource: str | None,
        user_email: str,
        user_hd: str | None,
        grant: IdentityGrant,
        family_id: str | None = None,
    ) -> tuple[str, str]:
        """Issue a new hashed refresh token. Returns ``(raw_token, family_id)``."""
        raw_token = secrets.token_urlsafe(32)
        resolved_family = family_id or secrets.token_hex(16)
        expires_at = self._now() + timedelta(seconds=self.refresh_token_ttl_s)
        async with self._session_factory() as session:
            session.add(
                OAuthRefreshToken(
                    token_hash=hash_token(raw_token),
                    family_id=resolved_family,
                    client_id=client_id,
                    scopes=list(scopes),
                    resource=resource,
                    user_email=user_email,
                    user_hd=user_hd,
                    grant_snapshot=grant.to_dict(),
                    expires_at=expires_at,
                )
            )
            await session.commit()
        return raw_token, resolved_family

    async def get_refresh_token(self, client_id: str, raw_token: str) -> StoredRefreshToken | None:
        """Load refresh token metadata (including rotated/revoked state for reuse detection)."""
        now = self._now()
        async with self._session_factory() as session:
            row = await session.get(OAuthRefreshToken, hash_token(raw_token))
            if row is None or row.client_id != client_id or row.expires_at <= now:
                return None
            return StoredRefreshToken(
                token_hash=row.token_hash,
                family_id=row.family_id,
                client_id=row.client_id,
                scopes=list(row.scopes),
                resource=row.resource,
                user_email=row.user_email,
                user_hd=row.user_hd,
                grant=IdentityGrant.from_dict(row.grant_snapshot),
                expires_at=row.expires_at,
                revoked_at=row.revoked_at,
                replaced_by_hash=row.replaced_by_hash,
            )

    async def rotate_refresh_token(
        self,
        *,
        client_id: str,
        raw_token: str,
        scopes: list[str],
        grant: IdentityGrant,
    ) -> tuple[str, StoredRefreshToken]:
        """Atomically rotate a refresh token, revoking the entire family on replay (B2-1)."""
        now = self._now()
        old_hash = hash_token(raw_token)
        new_raw = secrets.token_urlsafe(32)
        new_hash = hash_token(new_raw)
        expires_at = now + timedelta(seconds=self.refresh_token_ttl_s)

        async with self._session_factory() as session:
            # Atomic compare-and-swap: only one concurrent caller can claim an unrotated token.
            claimed = (
                await session.execute(
                    update(OAuthRefreshToken)
                    .where(
                        OAuthRefreshToken.token_hash == old_hash,
                        OAuthRefreshToken.client_id == client_id,
                        OAuthRefreshToken.replaced_by_hash.is_(None),
                        OAuthRefreshToken.revoked_at.is_(None),
                        OAuthRefreshToken.expires_at > now,
                    )
                    .values(replaced_by_hash=new_hash, revoked_at=now)
                    .returning(OAuthRefreshToken)
                )
            ).scalar_one_or_none()

            if claimed is None:
                existing = await session.get(OAuthRefreshToken, old_hash)
                if (
                    existing is not None
                    and existing.client_id == client_id
                    and (existing.replaced_by_hash is not None or existing.revoked_at is not None)
                ):
                    await session.execute(
                        update(OAuthRefreshToken)
                        .where(
                            OAuthRefreshToken.family_id == existing.family_id,
                            OAuthRefreshToken.revoked_at.is_(None),
                        )
                        .values(revoked_at=now)
                    )
                    await session.commit()
                    raise RefreshTokenReuseError(
                        "Refresh token reuse detected; token family has been revoked."
                    )
                raise ValueError("Invalid or expired refresh token")

            if not scopes or not set(scopes).issubset(set(claimed.scopes)):
                await session.rollback()
                raise ValueError(
                    "invalid_scope: requested scopes exceed the refresh token's original grant"
                )

            session.add(
                OAuthRefreshToken(
                    token_hash=new_hash,
                    family_id=claimed.family_id,
                    client_id=claimed.client_id,
                    scopes=list(scopes),
                    resource=claimed.resource,
                    user_email=claimed.user_email,
                    user_hd=claimed.user_hd,
                    grant_snapshot=grant.to_dict(),
                    expires_at=expires_at,
                )
            )
            stored = StoredRefreshToken(
                token_hash=new_hash,
                family_id=claimed.family_id,
                client_id=claimed.client_id,
                scopes=list(scopes),
                resource=claimed.resource,
                user_email=claimed.user_email,
                user_hd=claimed.user_hd,
                grant=grant,
                expires_at=expires_at,
                revoked_at=None,
                replaced_by_hash=None,
            )
            await session.commit()
        return new_raw, stored

    async def revoke_refresh_token(self, raw_token: str) -> None:
        """Revoke the given refresh token and its entire token family."""
        now = self._now()
        async with self._session_factory() as session:
            row = await session.get(OAuthRefreshToken, hash_token(raw_token))
            if row is None:
                return
            await session.execute(
                update(OAuthRefreshToken)
                .where(
                    OAuthRefreshToken.family_id == row.family_id,
                    OAuthRefreshToken.revoked_at.is_(None),
                )
                .values(revoked_at=now)
            )
            await session.commit()

    # --- Bounded batch TTL pruning (Cloud Run scale-to-zero safe) -----------

    async def prune_expired(self, *, batch_limit: int = 100) -> dict[str, int]:
        """Delete at most ``batch_limit`` expired rows per OAuth table."""
        now = self._now()
        deleted: dict[str, int] = {}
        tables: list[tuple[str, Any, Any]] = [
            ("oauth_auth_states", OAuthAuthState, OAuthAuthState.state),
            ("oauth_auth_codes", OAuthAuthCode, OAuthAuthCode.code_hash),
            ("oauth_refresh_tokens", OAuthRefreshToken, OAuthRefreshToken.token_hash),
            ("oauth_clients", OAuthClient, OAuthClient.client_id),
        ]
        async with self._session_factory() as session:
            for name, model, pk_col in tables:
                subq = select(pk_col).where(model.expires_at <= now).limit(batch_limit)
                res = await session.execute(delete(model).where(pk_col.in_(subq)))
                deleted[name] = int(res.rowcount or 0)  # type: ignore[attr-defined]
            await session.commit()
        return deleted
