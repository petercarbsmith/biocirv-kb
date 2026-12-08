"""Identity-to-authorization policy engine for OAuth 2.1 / OIDC callers.

Maps verified OIDC identities (email + hosted domain ``hd``) to explicit
``scopes``, ``allowed_visibilities``, ``allowed_license_classes``, and
``rate_limit_per_minute`` ceilings. Always fails closed: unverified emails,
unlisted identities, and ``hd`` mismatches on domain rules are denied.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from sci_rag.server.auth import ALL_SCOPES, AuthContext


def _norm_tuple(values: list[str] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    return tuple(dict.fromkeys(v.strip().lower() for v in values if v and v.strip()))


class PolicyRule(BaseModel):
    """Access grant for a matched email or Workspace domain."""

    model_config = ConfigDict(extra="forbid")

    scopes: list[str] = Field(default_factory=lambda: ["retrieval:query", "corpus:read"])
    allowed_visibilities: list[str] | None = Field(default_factory=lambda: ["external"])
    allowed_license_classes: list[str] | None = Field(
        default_factory=lambda: ["public", "open_commercial", "open_noncommercial"]
    )
    rate_limit_per_minute: int | None = 60
    # When matched via a domain rule, require the OIDC ``hd`` claim to match the domain.
    require_hd_match: bool = True

    @field_validator("scopes")
    @classmethod
    def _validate_scopes(cls, value: list[str]) -> list[str]:
        cleaned = [s.strip() for s in value if s and s.strip()]
        unknown = [s for s in cleaned if s not in ALL_SCOPES]
        if unknown:
            raise ValueError(f"Unknown scope(s) in OAuth policy: {unknown}")
        return cleaned


@dataclass(frozen=True)
class IdentityGrant:
    """Resolved authorization grant for a verified OIDC user."""

    email: str
    scopes: tuple[str, ...]
    allowed_visibilities: tuple[str, ...] | None
    allowed_license_classes: tuple[str, ...] | None
    rate_limit_per_minute: int | None
    matched_by: str  # "email:<addr>" or "domain:<dom>"

    def to_dict(self) -> dict[str, Any]:
        return {
            "email": self.email,
            "scopes": list(self.scopes),
            "allowed_visibilities": (
                list(self.allowed_visibilities) if self.allowed_visibilities is not None else None
            ),
            "allowed_license_classes": (
                list(self.allowed_license_classes)
                if self.allowed_license_classes is not None
                else None
            ),
            "rate_limit_per_minute": self.rate_limit_per_minute,
            "matched_by": self.matched_by,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IdentityGrant:
        return cls(
            email=str(data["email"]),
            scopes=tuple(data["scopes"]),
            allowed_visibilities=(
                tuple(data["allowed_visibilities"])
                if data.get("allowed_visibilities") is not None
                else None
            ),
            allowed_license_classes=(
                tuple(data["allowed_license_classes"])
                if data.get("allowed_license_classes") is not None
                else None
            ),
            rate_limit_per_minute=data.get("rate_limit_per_minute"),
            matched_by=str(data.get("matched_by", "snapshot")),
        )

    def to_auth_context(self) -> AuthContext:
        return AuthContext(
            key_id=f"oauth:{self.email}",
            scopes=self.scopes,
            allowed_visibilities=self.allowed_visibilities,
            allowed_license_classes=self.allowed_license_classes,
            rate_limit_per_minute=self.rate_limit_per_minute,
            rate_limit_id=f"oauth:{self.email}",
        )


class OAuthPolicy(BaseModel):
    """Fail-closed access policy parsed from ``SCI_RAG_OAUTH_POLICY`` JSON."""

    model_config = ConfigDict(extra="forbid")

    default_action: Literal["deny"] = "deny"
    domains: dict[str, PolicyRule] = Field(default_factory=dict)
    emails: dict[str, PolicyRule] = Field(default_factory=dict)

    @field_validator("domains", "emails", mode="before")
    @classmethod
    def _lowercase_keys(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k).strip().lower(): v for k, v in value.items()}
        return value

    @classmethod
    def from_json(cls, raw: str) -> OAuthPolicy:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"SCI_RAG_OAUTH_POLICY is not valid JSON: {exc}") from exc
        return cls.model_validate(parsed)

    def evaluate_identity(
        self,
        *,
        email: str | None,
        email_verified: bool,
        hd: str | None = None,
    ) -> IdentityGrant | None:
        """Evaluate an OIDC identity against this policy. Returns ``None`` to deny."""
        if email_verified is not True or not email:
            return None
        normalized_email = email.strip().lower()
        if normalized_email.count("@") != 1:
            return None
        normalized_hd = hd.strip().lower() if hd else None
        local, domain = normalized_email.split("@", 1)
        if not local or not domain:
            return None

        # Exact per-email allowlist takes precedence (supports consumer Gmail where hd is None).
        email_rule = self.emails.get(normalized_email)
        if email_rule is not None:
            return IdentityGrant(
                email=normalized_email,
                scopes=tuple(email_rule.scopes),
                allowed_visibilities=_norm_tuple(email_rule.allowed_visibilities),
                allowed_license_classes=_norm_tuple(email_rule.allowed_license_classes),
                rate_limit_per_minute=email_rule.rate_limit_per_minute,
                matched_by=f"email:{normalized_email}",
            )

        domain_rule = self.domains.get(domain)
        if domain_rule is not None:
            # Hard-reject on hd mismatch for domain rules: never fall through silently.
            if domain_rule.require_hd_match and normalized_hd != domain:
                return None
            return IdentityGrant(
                email=normalized_email,
                scopes=tuple(domain_rule.scopes),
                allowed_visibilities=_norm_tuple(domain_rule.allowed_visibilities),
                allowed_license_classes=_norm_tuple(domain_rule.allowed_license_classes),
                rate_limit_per_minute=domain_rule.rate_limit_per_minute,
                matched_by=f"domain:{domain}",
            )

        return None
