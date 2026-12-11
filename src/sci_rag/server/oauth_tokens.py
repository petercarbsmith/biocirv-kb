"""Stateless JWT access-token minting and verification for MCP OAuth 2.1.

ADR note on HS256 vs. asymmetric signing:
``sci-rag`` runs REST and MCP inside a single FastAPI process, so HS256 with
``kid``-tagged dual-key rotation is simple, fast, and zero-dependency beyond
PyJWT. Because symmetric keys allow any verifier to also sign tokens, migrate
to asymmetric ``EdDSA`` or ``RS256`` (JWKS) if API and MCP are ever split into
separate processes or trust domains.
"""

from __future__ import annotations

import json
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jwt

from sci_rag.server.auth import AuthContext
from sci_rag.server.oauth_policy import IdentityGrant


@dataclass(frozen=True)
class VerifiedJwtToken:
    """Decoded and verified access token payload."""

    token: str
    client_id: str
    subject: str
    scopes: tuple[str, ...]
    resource: str
    expires_at: int
    auth_context: AuthContext


class OAuthTokenManager:
    """Mints and verifies short-lived HS256 JWT access tokens with dual-key rotation."""

    def __init__(
        self,
        *,
        issuer_url: str,
        resource_url: str,
        signing_keys: dict[str, str],
        access_token_ttl_s: int = 1800,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not signing_keys:
            raise ValueError("signing_keys must contain at least one key id -> secret entry.")
        for kid, secret in signing_keys.items():
            if not kid or not secret or len(secret.encode("utf-8")) < 32:
                raise ValueError(
                    f"JWT signing key {kid!r} must be a non-empty string of at least 32 bytes."
                )
        self.issuer_url = issuer_url.rstrip("/")
        self.resource_url = resource_url.rstrip("/")
        self._keys = dict(signing_keys)
        self._active_kid = next(iter(self._keys))
        self.access_token_ttl_s = access_token_ttl_s
        self._clock = clock

    @classmethod
    def from_json(
        cls,
        *,
        issuer_url: str,
        resource_url: str,
        keys_json: str,
        access_token_ttl_s: int = 1800,
        clock: Callable[[], float] = time.time,
    ) -> OAuthTokenManager:
        try:
            parsed = json.loads(keys_json)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"SCI_RAG_OAUTH_JWT_KEYS is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict) or not parsed:
            raise RuntimeError("SCI_RAG_OAUTH_JWT_KEYS must be a non-empty JSON object.")
        return cls(
            issuer_url=issuer_url,
            resource_url=resource_url,
            signing_keys={str(k): str(v) for k, v in parsed.items()},
            access_token_ttl_s=access_token_ttl_s,
            clock=clock,
        )

    def mint_access_token(
        self,
        *,
        client_id: str,
        grant: IdentityGrant,
        scopes: list[str] | None = None,
        resource: str | None = None,
    ) -> tuple[str, int]:
        """Mint a signed JWT bound to ``resource`` (RFC 8707) and ``grant`` ceilings."""
        now = int(self._clock())
        exp = now + self.access_token_ttl_s
        # Scopes are always intersected with the policy grant; empty result fails closed.
        if scopes is None:
            effective_scopes = list(grant.scopes)
        else:
            effective_scopes = [s for s in scopes if s in grant.scopes]
        if not effective_scopes:
            raise ValueError("invalid_scope: no requested scopes are permitted by policy")

        audience = (resource if resource is not None else self.resource_url).rstrip("/")
        if audience != self.resource_url:
            raise ValueError(
                f"invalid_target: resource {audience!r} does not match {self.resource_url!r}"
            )
        payload: dict[str, Any] = {
            "iss": self.issuer_url,
            "sub": grant.email,
            "aud": audience,
            "client_id": client_id,
            "iat": now,
            "exp": exp,
            "jti": secrets.token_urlsafe(16),
            "scopes": effective_scopes,
            "allowed_visibilities": (
                list(grant.allowed_visibilities) if grant.allowed_visibilities is not None else None
            ),
            "allowed_license_classes": (
                list(grant.allowed_license_classes)
                if grant.allowed_license_classes is not None
                else None
            ),
            "rate_limit_per_minute": grant.rate_limit_per_minute,
        }
        encoded = jwt.encode(
            payload,
            self._keys[self._active_kid],
            algorithm="HS256",
            headers={"kid": self._active_kid, "typ": "JWT"},
        )
        return encoded, self.access_token_ttl_s

    def verify_access_token(self, token: str) -> VerifiedJwtToken | None:
        """Verify signature (with ``kid`` lookup), ``iss``, ``aud`` (RFC 8707), and ``exp``."""
        try:
            header = jwt.get_unverified_header(token)
        except jwt.InvalidTokenError:
            return None
        if header.get("alg") != "HS256":
            return None
        kid = header.get("kid")
        if not isinstance(kid, str) or kid not in self._keys:
            return None
        try:
            payload = jwt.decode(
                token,
                self._keys[kid],
                algorithms=["HS256"],
                issuer=self.issuer_url,
                audience=self.resource_url,
                options={
                    "require": ["iss", "sub", "aud", "exp", "iat", "client_id", "scopes"],
                    # Enforced below against ``self._clock()`` for deterministic testing.
                    "verify_exp": False,
                    "verify_iat": False,
                },
            )
        except jwt.InvalidTokenError:
            return None

        try:
            now = int(self._clock())
            exp = int(payload["exp"])
            iat = int(payload["iat"])
            rate_limit = payload.get("rate_limit_per_minute")
            parsed_rate_limit = int(rate_limit) if rate_limit is not None else None
        except (TypeError, ValueError):
            return None
        if exp <= now or iat > now + 60:
            return None

        email = str(payload["sub"])
        scopes = tuple(str(s) for s in payload.get("scopes", []))
        raw_vis = payload.get("allowed_visibilities")
        raw_lic = payload.get("allowed_license_classes")
        auth_context = AuthContext(
            key_id=f"oauth:{email}",
            scopes=scopes,
            allowed_visibilities=tuple(str(v) for v in raw_vis) if raw_vis is not None else None,
            allowed_license_classes=(
                tuple(str(c) for c in raw_lic) if raw_lic is not None else None
            ),
            rate_limit_per_minute=parsed_rate_limit,
            rate_limit_id=f"oauth:{email}",
        )
        return VerifiedJwtToken(
            token=token,
            client_id=str(payload["client_id"]),
            subject=email,
            scopes=scopes,
            resource=str(payload["aud"]),
            expires_at=exp,
            auth_context=auth_context,
        )
