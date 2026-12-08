"""Unit tests for OAuthPolicy and OAuthTokenManager (PR 2)."""

from __future__ import annotations

import json

import pytest

from sci_rag.server.oauth_policy import OAuthPolicy
from sci_rag.server.oauth_tokens import OAuthTokenManager

SAMPLE_POLICY = {
    "default_action": "deny",
    "domains": {
        "lbl.gov": {
            "scopes": ["retrieval:query", "retrieval:answer", "corpus:read"],
            "allowed_visibilities": None,
            "allowed_license_classes": None,
            "rate_limit_per_minute": 120,
            "require_hd_match": True,
        }
    },
    "emails": {
        "collab@university.edu": {
            "scopes": ["retrieval:query", "corpus:read"],
            "allowed_visibilities": ["external"],
            "allowed_license_classes": ["public", "open_commercial", "open_noncommercial"],
            "rate_limit_per_minute": 30,
        },
        "external.person@gmail.com": {
            "scopes": ["retrieval:query"],
            "allowed_visibilities": ["external"],
            "allowed_license_classes": ["public"],
            "rate_limit_per_minute": 20,
        },
        # Explicit email override for a restricted LBL account (narrows domain grant).
        "contractor@lbl.gov": {
            "scopes": ["retrieval:query"],
            "allowed_visibilities": ["external"],
            "allowed_license_classes": ["public"],
            "rate_limit_per_minute": 15,
        },
    },
}


def test_policy_domain_match_requires_hd_and_email_verified() -> None:
    policy = OAuthPolicy.from_json(json.dumps(SAMPLE_POLICY))

    # Valid LBL Workspace account -> full unrestricted grant.
    grant = policy.evaluate_identity(email="Alice@LBL.gov", email_verified=True, hd="lbl.gov")
    assert grant is not None
    assert grant.email == "alice@lbl.gov"
    assert grant.allowed_visibilities is None
    assert grant.allowed_license_classes is None
    assert grant.matched_by == "domain:lbl.gov"

    # Unverified email -> denied.
    assert (
        policy.evaluate_identity(email="alice@lbl.gov", email_verified=False, hd="lbl.gov") is None
    )

    # Missing hd on Workspace domain -> hard-rejected.
    assert policy.evaluate_identity(email="alice@lbl.gov", email_verified=True, hd=None) is None

    # Wrong hd on Workspace domain -> hard-rejected.
    assert (
        policy.evaluate_identity(email="alice@lbl.gov", email_verified=True, hd="evil.org") is None
    )

    # Multi-@ email spoofing attempt -> rejected.
    assert (
        policy.evaluate_identity(email="a@evil.com@lbl.gov", email_verified=True, hd="lbl.gov")
        is None
    )


def test_policy_exact_email_precedence_and_consumer_gmail() -> None:
    policy = OAuthPolicy.from_json(json.dumps(SAMPLE_POLICY))

    # Exact email overrides broader domain rule.
    contractor = policy.evaluate_identity(
        email="contractor@lbl.gov", email_verified=True, hd="lbl.gov"
    )
    assert contractor is not None
    assert contractor.matched_by == "email:contractor@lbl.gov"
    assert contractor.allowed_visibilities == ("external",)
    assert contractor.allowed_license_classes == ("public",)

    # Consumer Gmail has hd=None and succeeds via explicit email allowlist.
    gmail = policy.evaluate_identity(
        email="external.person@gmail.com", email_verified=True, hd=None
    )
    assert gmail is not None
    assert gmail.matched_by == "email:external.person@gmail.com"

    # Unlisted email -> fail closed.
    assert policy.evaluate_identity(email="stranger@gmail.com", email_verified=True) is None


def test_policy_rejects_unknown_scopes() -> None:
    bad = {"default_action": "deny", "emails": {"a@b.com": {"scopes": ["admin:everything"]}}}
    with pytest.raises(ValueError, match="Unknown scope"):
        OAuthPolicy.from_json(json.dumps(bad))


def test_jwt_dual_key_rotation_aud_binding_and_expiry() -> None:
    now = 1_800_000_000.0
    policy = OAuthPolicy.from_json(json.dumps(SAMPLE_POLICY))
    grant = policy.evaluate_identity(
        email="collab@university.edu", email_verified=True, hd="university.edu"
    )
    assert grant is not None

    # Mint with k1.
    mgr_k1 = OAuthTokenManager(
        issuer_url="https://kb.example.org",
        resource_url="https://kb.example.org/mcp",
        signing_keys={"k1": "secret-key-one-at-least-32-bytes!"},
        access_token_ttl_s=600,
        clock=lambda: now,
    )
    token_k1, ttl = mgr_k1.mint_access_token(
        client_id="client-1",
        grant=grant,
        scopes=["retrieval:query", "retrieval:answer"],  # retrieval:answer not in grant!
    )
    assert ttl == 600

    # Verify with dual-key manager where k2 is now active for signing and k1 stays valid for verify.
    mgr_rotated = OAuthTokenManager(
        issuer_url="https://kb.example.org",
        resource_url="https://kb.example.org/mcp",
        signing_keys={
            "k2": "secret-key-two-at-least-32-bytes!",
            "k1": "secret-key-one-at-least-32-bytes!",
        },
        access_token_ttl_s=600,
        clock=lambda: now + 10,
    )
    verified = mgr_rotated.verify_access_token(token_k1)
    assert verified is not None
    assert verified.subject == "collab@university.edu"
    # Scope escalation was stripped at mint time.
    assert verified.scopes == ("retrieval:query",)
    assert verified.auth_context.allowed_visibilities == ("external",)
    assert verified.auth_context.allowed_license_classes == (
        "public",
        "open_commercial",
        "open_noncommercial",
    )

    # Mint rejects mismatched resource (RFC 8707) and empty/disallowed scopes.
    with pytest.raises(ValueError, match="invalid_target"):
        mgr_k1.mint_access_token(
            client_id="client-1",
            grant=grant,
            resource="https://other-service.example.org/mcp",
        )
    with pytest.raises(ValueError, match="invalid_scope"):
        mgr_k1.mint_access_token(client_id="client-1", grant=grant, scopes=[])
    with pytest.raises(ValueError, match="invalid_scope"):
        mgr_k1.mint_access_token(client_id="client-1", grant=grant, scopes=["byo_llm"])

    # RFC 8707 aud mismatch: token minted for a different resource must be rejected at verify!
    other_mgr = OAuthTokenManager(
        issuer_url="https://kb.example.org",
        resource_url="https://other-service.example.org/mcp",
        signing_keys={"k1": "secret-key-one-at-least-32-bytes!"},
        access_token_ttl_s=600,
        clock=lambda: now,
    )
    wrong_aud_token, _ = other_mgr.mint_access_token(client_id="client-1", grant=grant)
    assert mgr_rotated.verify_access_token(wrong_aud_token) is None

    # Expired token is rejected.
    mgr_expired = OAuthTokenManager(
        issuer_url="https://kb.example.org",
        resource_url="https://kb.example.org/mcp",
        signing_keys={"k1": "secret-key-one-at-least-32-bytes!"},
        clock=lambda: now + 601,
    )
    assert mgr_expired.verify_access_token(token_k1) is None
