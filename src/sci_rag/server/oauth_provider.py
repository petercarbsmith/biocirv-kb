"""Built-in OIDC (Google preset) OAuth 2.1 provider for ``mcp.server.auth``.

Implements ``OAuthAuthorizationServerProvider`` so MCP clients (Claude Code,
Antigravity, local clients) complete standard OAuth 2.1 + PKCE + DCR against
``sci-rag`` while delegating interactive authentication to an upstream OIDC
identity provider (Google OIDC by default).

Security invariants:
- ``register_client`` validates every ``redirect_uri`` via ``oauth_redirect``
  and rejects ``urn:ietf:params:oauth:grant-type:jwt-bearer``.
- ``exchange_identity_assertion`` is intentionally NOT overridden
  (``AuthSettings.identity_assertion_enabled`` stays ``False``).
- ``load_access_token`` enforces RFC 8707 ``aud`` == ``resource_url``.
- Refresh tokens are rotated with family-based reuse detection, and policy is
  re-evaluated on every refresh so removed users lose access promptly.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlencode

import httpx
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    OAuthAuthorizationServerProvider,
    RefreshToken,
    RegistrationError,
    TokenError,
    construct_redirect_uri,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from pydantic import AnyUrl

from sci_rag.server.oauth_policy import IdentityGrant, OAuthPolicy
from sci_rag.server.oauth_redirect import RedirectUriError, validate_redirect_uri
from sci_rag.server.oauth_store import (
    ClientStoreCapacityError,
    PostgresOAuthStore,
    RefreshTokenReuseError,
)
from sci_rag.server.oauth_tokens import OAuthTokenManager

JWT_BEARER_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:jwt-bearer"
MAX_CLIENT_METADATA_BYTES = 4096


@dataclass(frozen=True)
class OidcProviderConfig:
    """Upstream OIDC endpoints (Google preset shipped; extensible to any OIDC IdP)."""

    name: str
    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    scopes: tuple[str, ...] = ("openid", "email")


GOOGLE_OIDC_CONFIG = OidcProviderConfig(
    name="google",
    issuer="https://accounts.google.com",
    authorization_endpoint="https://accounts.google.com/o/oauth2/v2/auth",
    token_endpoint="https://oauth2.googleapis.com/token",
    scopes=("openid", "email"),
)


@dataclass(frozen=True)
class VerifiedOidcIdentity:
    """Verified identity claims extracted from the upstream OIDC ID token."""

    email: str
    email_verified: bool
    hd: str | None
    nonce: str | None


class OidcCodeExchanger(Protocol):
    """Protocol for exchanging an upstream OIDC auth code for a verified identity."""

    async def exchange_code(self, *, code: str, redirect_uri: str) -> VerifiedOidcIdentity: ...


class GoogleOidcExchanger:
    """Exchanges a Google OAuth2 code and verifies the RS256 ID token against Google JWKS."""

    def __init__(
        self,
        *,
        client_id: str,
        client_secret: str,
        config: OidcProviderConfig = GOOGLE_OIDC_CONFIG,
        timeout_s: float = 15.0,
    ) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.config = config
        self.timeout_s = timeout_s

    async def exchange_code(self, *, code: str, redirect_uri: str) -> VerifiedOidcIdentity:
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(
                self.config.token_endpoint,
                data={
                    "code": code,
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                },
            )
            resp.raise_for_status()
            token_data = resp.json()

        raw_id_token = token_data.get("id_token")
        if not isinstance(raw_id_token, str) or not raw_id_token:
            raise ValueError("Google token response did not include an id_token")

        # google-auth's verify_oauth2_token fetches/caches Google's JWKS and verifies
        # RS256 signature, exp, aud == client_id, and iss in accounts.google.com.
        def _verify() -> dict[str, Any]:
            req = google_requests.Request()
            return dict(
                google_id_token.verify_oauth2_token(raw_id_token, req, audience=self.client_id)
            )

        claims = await asyncio.to_thread(_verify)
        iss = str(claims.get("iss", ""))
        if iss not in ("https://accounts.google.com", "accounts.google.com"):
            raise ValueError(f"Unexpected OIDC issuer: {iss!r}")
        return VerifiedOidcIdentity(
            email=str(claims.get("email", "")),
            email_verified=bool(claims.get("email_verified", False)),
            hd=str(claims["hd"]) if claims.get("hd") else None,
            nonce=str(claims["nonce"]) if claims.get("nonce") else None,
        )


@dataclass(frozen=True)
class CallbackResult:
    """Outcome of handling ``GET /oauth/callback``."""

    redirect_url: str | None = None
    error_status: int | None = None
    error_message: str | None = None


class OidcOAuthProvider(
    OAuthAuthorizationServerProvider[AuthorizationCode, RefreshToken, AccessToken]
):
    """MCP OAuth 2.1 authorization server backed by Postgres + upstream OIDC."""

    def __init__(
        self,
        *,
        issuer_url: str,
        resource_url: str,
        store: PostgresOAuthStore,
        policy: OAuthPolicy,
        token_manager: OAuthTokenManager,
        oidc_client_id: str,
        oidc_exchanger: OidcCodeExchanger,
        oidc_config: OidcProviderConfig = GOOGLE_OIDC_CONFIG,
        allowed_remote_redirect_uris: Sequence[str] = (),
    ) -> None:
        self.issuer_url = issuer_url.rstrip("/")
        self.resource_url = resource_url.rstrip("/")
        self.callback_url = f"{self.issuer_url}/oauth/callback"
        self.store = store
        self.policy = policy
        self.token_manager = token_manager
        self.oidc_client_id = oidc_client_id
        self.oidc_exchanger = oidc_exchanger
        self.oidc_config = oidc_config
        self.allowed_remote_redirect_uris = tuple(allowed_remote_redirect_uris)

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        raw = await self.store.get_client(client_id)
        if raw is None:
            return None
        return OAuthClientInformationFull.model_validate(raw)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        if not client_info.client_id:
            raise RegistrationError(
                error="invalid_client_metadata",
                error_description="client_id is required",
            )
        if client_info.grant_types and JWT_BEARER_GRANT_TYPE in client_info.grant_types:
            raise RegistrationError(
                error="invalid_client_metadata",
                error_description="jwt-bearer grant type is not supported",
            )
        uris = client_info.redirect_uris or []
        if not uris:
            raise RegistrationError(
                error="invalid_redirect_uri",
                error_description="At least one redirect_uri is required",
            )
        for uri in uris:
            try:
                validate_redirect_uri(
                    str(uri),
                    allowed_remote_uris=self.allowed_remote_redirect_uris,
                )
            except RedirectUriError as exc:
                raise RegistrationError(
                    error="invalid_redirect_uri",
                    error_description=str(exc),
                ) from exc

        dumped = client_info.model_dump(mode="json")
        if len(json.dumps(dumped).encode("utf-8")) > MAX_CLIENT_METADATA_BYTES:
            raise RegistrationError(
                error="invalid_client_metadata",
                error_description=(
                    f"Client metadata exceeds maximum size ({MAX_CLIENT_METADATA_BYTES} bytes)"
                ),
            )

        # Bounded lazy cleanup before checking hard row cap so expired clients are reclaimed.
        await self.store.prune_expired(batch_limit=100)
        try:
            await self.store.save_client(client_info.client_id, dumped)
        except ClientStoreCapacityError as exc:
            raise RegistrationError(
                error="invalid_client_metadata",
                error_description=str(exc),
            ) from exc

    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        # Re-validate redirect_uri and resource defensively at authorize time.
        try:
            validate_redirect_uri(
                str(params.redirect_uri),
                allowed_remote_uris=self.allowed_remote_redirect_uris,
            )
        except RedirectUriError as exc:
            raise ValueError(str(exc)) from exc
        if params.resource and params.resource.rstrip("/") != self.resource_url:
            raise ValueError("Requested resource does not match this MCP server")

        nonce = secrets.token_urlsafe(24)
        state = await self.store.save_auth_state(
            client_id=client.client_id or "",
            redirect_uri=str(params.redirect_uri),
            redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
            code_challenge=params.code_challenge,
            scopes=list(params.scopes or []),
            client_state=params.state,
            resource=params.resource,
            nonce=nonce,
        )
        query = urlencode(
            {
                "client_id": self.oidc_client_id,
                "redirect_uri": self.callback_url,
                "response_type": "code",
                "scope": " ".join(self.oidc_config.scopes),
                "state": state,
                "nonce": nonce,
                "prompt": "select_account",
            }
        )
        return f"{self.oidc_config.authorization_endpoint}?{query}"

    async def handle_callback(
        self,
        *,
        code: str | None,
        state: str | None,
        error: str | None = None,
    ) -> CallbackResult:
        """Finish upstream OIDC login, check access policy, and issue MCP auth code."""
        if error:
            return CallbackResult(error_status=400, error_message=f"OIDC error: {error}")
        if not code or not state:
            return CallbackResult(
                error_status=400, error_message="Missing OIDC code or state parameter"
            )

        stored_state = await self.store.consume_auth_state(state)
        if stored_state is None:
            return CallbackResult(error_status=400, error_message="Invalid or expired OAuth state")

        try:
            identity = await self.oidc_exchanger.exchange_code(
                code=code, redirect_uri=self.callback_url
            )
        except Exception:
            return CallbackResult(
                error_status=401, error_message="Failed to verify upstream OIDC identity"
            )

        if not identity.nonce or not hmac.compare_digest(identity.nonce, stored_state.nonce):
            return CallbackResult(error_status=401, error_message="OIDC nonce mismatch")

        grant = self.policy.evaluate_identity(
            email=identity.email,
            email_verified=identity.email_verified,
            hd=identity.hd,
        )
        if grant is None:
            return CallbackResult(
                error_status=403,
                error_message="Access denied: account is not authorized by server OAuth policy.",
            )

        # Intersect requested scopes with policy grant (never escalate).
        effective_scopes = (
            [s for s in stored_state.scopes if s in grant.scopes]
            if stored_state.scopes
            else list(grant.scopes)
        )
        if not effective_scopes:
            effective_scopes = list(grant.scopes)

        mcp_code = await self.store.save_auth_code(
            client_id=stored_state.client_id,
            redirect_uri=stored_state.redirect_uri,
            redirect_uri_provided_explicitly=stored_state.redirect_uri_provided_explicitly,
            code_challenge=stored_state.code_challenge,
            scopes=effective_scopes,
            resource=stored_state.resource or self.resource_url,
            user_email=grant.email,
            user_hd=identity.hd,
            grant=grant,
        )
        redirect_url = construct_redirect_uri(
            stored_state.redirect_uri,
            code=mcp_code,
            state=stored_state.client_state,
        )
        return CallbackResult(redirect_url=redirect_url)

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        stored = await self.store.get_auth_code(client.client_id or "", authorization_code)
        if stored is None:
            return None
        return AuthorizationCode(
            code=authorization_code,
            scopes=stored.scopes,
            expires_at=stored.expires_at.timestamp(),
            client_id=stored.client_id,
            code_challenge=stored.code_challenge,
            redirect_uri=AnyUrl(stored.redirect_uri),
            redirect_uri_provided_explicitly=stored.redirect_uri_provided_explicitly,
            resource=stored.resource,
            subject=stored.user_email,
        )

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        consumed = await self.store.consume_auth_code(
            client.client_id or "", authorization_code.code
        )
        if consumed is None:
            raise TokenError(
                error="invalid_grant",
                error_description="Authorization code is invalid, expired, or already used",
            )
        target_resource = (consumed.resource or self.resource_url).rstrip("/")
        if target_resource != self.resource_url:
            raise TokenError(
                error="invalid_target",
                error_description="Requested resource does not match this MCP server",
            )
        access_jwt, expires_in = self.token_manager.mint_access_token(
            client_id=consumed.client_id,
            grant=consumed.grant,
            scopes=consumed.scopes,
            resource=self.resource_url,
        )
        # Extend newly registered client's short initial TTL once it completes authorization.
        await self.store.touch_client(consumed.client_id)
        refresh_raw, _family = await self.store.issue_refresh_token(
            client_id=consumed.client_id,
            scopes=consumed.scopes,
            resource=self.resource_url,
            user_email=consumed.user_email,
            user_hd=consumed.user_hd,
            grant=consumed.grant,
        )
        return OAuthToken(
            access_token=access_jwt,
            token_type="Bearer",
            expires_in=expires_in,
            scope=" ".join(consumed.scopes),
            refresh_token=refresh_raw,
        )

    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> RefreshToken | None:
        stored = await self.store.get_refresh_token(client.client_id or "", refresh_token)
        if stored is None:
            return None
        return RefreshToken(
            token=refresh_token,
            client_id=stored.client_id,
            scopes=stored.scopes,
            expires_at=int(stored.expires_at.timestamp()),
            resource=stored.resource,
            subject=stored.user_email,
        )

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        stored = await self.store.get_refresh_token(client.client_id or "", refresh_token.token)
        if stored is None:
            raise TokenError(
                error="invalid_grant",
                error_description="Refresh token is invalid or expired",
            )
        # Re-evaluate live policy on refresh so removed/downgraded users take effect promptly.
        fresh_grant: IdentityGrant | None = self.policy.evaluate_identity(
            email=stored.user_email,
            email_verified=True,
            hd=stored.user_hd,
        )
        if fresh_grant is None:
            await self.store.revoke_refresh_token(refresh_token.token)
            raise TokenError(
                error="invalid_grant",
                error_description="User is no longer authorized by server OAuth policy",
            )
        allowed_refresh_scopes = [s for s in stored.scopes if s in fresh_grant.scopes]
        effective_scopes = (
            [s for s in scopes if s in allowed_refresh_scopes] if scopes else allowed_refresh_scopes
        )
        if not effective_scopes:
            raise TokenError(
                error="invalid_scope",
                error_description="No requested scopes are permitted on refresh",
            )

        try:
            new_refresh_raw, _rotated = await self.store.rotate_refresh_token(
                client_id=stored.client_id,
                raw_token=refresh_token.token,
                scopes=effective_scopes,
                grant=fresh_grant,
            )
        except RefreshTokenReuseError as exc:
            raise TokenError(
                error="invalid_grant",
                error_description=str(exc),
            ) from exc
        except ValueError as exc:
            raise TokenError(
                error="invalid_grant",
                error_description=str(exc),
            ) from exc

        access_jwt, expires_in = self.token_manager.mint_access_token(
            client_id=stored.client_id,
            grant=fresh_grant,
            scopes=effective_scopes,
            resource=self.resource_url,
        )
        return OAuthToken(
            access_token=access_jwt,
            token_type="Bearer",
            expires_in=expires_in,
            scope=" ".join(effective_scopes),
            refresh_token=new_refresh_raw,
        )

    async def load_access_token(self, token: str) -> AccessToken | None:
        verified = self.token_manager.verify_access_token(token)
        if verified is None:
            return None
        return AccessToken(
            token=verified.token,
            client_id=verified.client_id,
            scopes=list(verified.scopes),
            expires_at=verified.expires_at,
            resource=verified.resource,
            subject=verified.subject,
            claims={
                "allowed_visibilities": (
                    list(verified.auth_context.allowed_visibilities)
                    if verified.auth_context.allowed_visibilities is not None
                    else None
                ),
                "allowed_license_classes": (
                    list(verified.auth_context.allowed_license_classes)
                    if verified.auth_context.allowed_license_classes is not None
                    else None
                ),
                "rate_limit_per_minute": verified.auth_context.rate_limit_per_minute,
            },
        )

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        if isinstance(token, RefreshToken):
            await self.store.revoke_refresh_token(token.token)
