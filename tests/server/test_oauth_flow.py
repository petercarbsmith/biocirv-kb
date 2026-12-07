"""End-to-end mocked-Google OAuth 2.1 flow tests through mcp.server.auth routes (PR 3)."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import delete

from sci_rag.db import get_session_factory
from sci_rag.db.models import OAuthAuthCode, OAuthAuthState, OAuthClient, OAuthRefreshToken
from sci_rag.server.oauth_policy import OAuthPolicy
from sci_rag.server.oauth_provider import OidcOAuthProvider, VerifiedOidcIdentity
from sci_rag.server.oauth_routes import build_auth_settings, mount_oauth_routes
from sci_rag.server.oauth_store import PostgresOAuthStore
from sci_rag.server.oauth_tokens import OAuthTokenManager

pytestmark = pytest.mark.integration

ISSUER = "https://kb.example.org"
RESOURCE = "https://kb.example.org/mcp"


class FakeOidcExchanger:
    def __init__(self, identity: VerifiedOidcIdentity) -> None:
        self.identity = identity
        self.last_code: str | None = None

    async def exchange_code(self, *, code: str, redirect_uri: str) -> VerifiedOidcIdentity:
        self.last_code = code
        return self.identity


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    return verifier, challenge


async def _clean_oauth_tables() -> None:
    factory = get_session_factory()
    async with factory() as session:
        for model in (OAuthRefreshToken, OAuthAuthCode, OAuthAuthState, OAuthClient):
            await session.execute(delete(model))
        await session.commit()


def _build_test_oauth_app(identity: VerifiedOidcIdentity) -> tuple[FastAPI, OidcOAuthProvider]:
    policy = OAuthPolicy.from_json(
        json.dumps(
            {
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
                        "allowed_license_classes": [
                            "public",
                            "open_commercial",
                            "open_noncommercial",
                        ],
                        "rate_limit_per_minute": 30,
                    }
                },
            }
        )
    )
    store = PostgresOAuthStore(get_session_factory())
    token_mgr = OAuthTokenManager(
        issuer_url=ISSUER,
        resource_url=RESOURCE,
        signing_keys={"k1": "test-signing-key-at-least-32-characters"},
    )
    provider = OidcOAuthProvider(
        issuer_url=ISSUER,
        resource_url=RESOURCE,
        store=store,
        policy=policy,
        token_manager=token_mgr,
        oidc_client_id="google-client-id-123",
        oidc_exchanger=FakeOidcExchanger(identity),
    )
    app = FastAPI()
    auth_settings = build_auth_settings(issuer_url=ISSUER, resource_url=RESOURCE)
    mount_oauth_routes(app, provider=provider, auth_settings=auth_settings, resource_name="test-kb")
    return app, provider


async def test_full_oauth21_pkce_flow_and_refresh_reuse_detection(database) -> None:  # type: ignore[no-untyped-def]
    await _clean_oauth_tables()
    exchanger = FakeOidcExchanger(
        VerifiedOidcIdentity(email="alice@lbl.gov", email_verified=True, hd="lbl.gov", nonce=None)
    )
    app, provider = _build_test_oauth_app(exchanger.identity)
    provider.oidc_exchanger = exchanger

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=ISSUER) as c:
        # 1. Discovery endpoints live at origin root.
        prm = await c.get("/.well-known/oauth-protected-resource/mcp")
        assert prm.status_code == 200
        assert prm.json()["resource"] == RESOURCE
        assert prm.json()["authorization_servers"] == [f"{ISSUER}/"]

        asm = await c.get("/.well-known/oauth-authorization-server")
        assert asm.status_code == 200
        meta = asm.json()
        assert meta["registration_endpoint"].endswith("/register")
        assert "S256" in meta["code_challenge_methods_supported"]

        # 2. DCR rejects non-loopback redirect_uri (B5).
        bad_reg = await c.post(
            "/register",
            json={
                "client_name": "evil-client",
                "redirect_uris": ["http://localhost.evil.com/cb"],
            },
        )
        assert bad_reg.status_code == 400

        # 3. DCR accepts canonical loopback redirect_uri.
        reg = await c.post(
            "/register",
            json={
                "client_name": "claude-code",
                "redirect_uris": ["http://127.0.0.1:54321/callback"],
                "token_endpoint_auth_method": "none",
            },
        )
        assert reg.status_code == 201
        client_id = reg.json()["client_id"]

        # 4. /authorize redirects to Google OIDC with state + nonce.
        verifier, challenge = _pkce_pair()
        auth_resp = await c.get(
            "/authorize",
            params={
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": "http://127.0.0.1:54321/callback",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": "client-csrf-1",
                "scope": "retrieval:query corpus:read",
                "resource": RESOURCE,
            },
            follow_redirects=False,
        )
        assert auth_resp.status_code == 302
        google_url = urlparse(auth_resp.headers["location"])
        assert google_url.netloc == "accounts.google.com"
        google_qs = parse_qs(google_url.query)
        state = google_qs["state"][0]
        nonce = google_qs["nonce"][0]

        # Inject the expected nonce into our fake Google ID token response.
        exchanger.identity = VerifiedOidcIdentity(
            email="alice@lbl.gov", email_verified=True, hd="lbl.gov", nonce=nonce
        )

        # 5. /oauth/callback exchanges Google code and redirects back to loopback with MCP code.
        cb_resp = await c.get(
            "/oauth/callback",
            params={"code": "google-code-abc", "state": state},
            follow_redirects=False,
        )
        assert cb_resp.status_code == 302
        cb_url = urlparse(cb_resp.headers["location"])
        assert cb_url.netloc == "127.0.0.1:54321"
        cb_qs = parse_qs(cb_url.query)
        mcp_code = cb_qs["code"][0]
        assert cb_qs["state"][0] == "client-csrf-1"

        # 6. /token with wrong PKCE verifier is rejected by the SDK.
        bad_tok = await c.post(
            "/token",
            data={
                "grant_type": "authorization_code",
                "code": mcp_code,
                "redirect_uri": "http://127.0.0.1:54321/callback",
                "client_id": client_id,
                "code_verifier": "wrong-verifier-" + "x" * 40,
            },
        )
        assert bad_tok.status_code == 400

        # 7. /token with valid PKCE verifier succeeds and mints RFC 8707-bound JWT.
        tok_resp = await c.post(
            "/token",
            data={
                "grant_type": "authorization_code",
                "code": mcp_code,
                "redirect_uri": "http://127.0.0.1:54321/callback",
                "client_id": client_id,
                "code_verifier": verifier,
                "resource": RESOURCE,
            },
        )
        assert tok_resp.status_code == 200
        tokens = tok_resp.json()
        access_token = tokens["access_token"]
        refresh_1 = tokens["refresh_token"]

        loaded = await provider.load_access_token(access_token)
        assert loaded is not None
        assert loaded.subject == "alice@lbl.gov"
        assert loaded.resource == RESOURCE

        # 8. Refresh token rotation works, and replaying refresh_1 revokes the entire family.
        ref_resp = await c.post(
            "/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_1,
                "client_id": client_id,
            },
        )
        assert ref_resp.status_code == 200
        refresh_2 = ref_resp.json()["refresh_token"]
        assert refresh_2 != refresh_1

        # Replaying rotated refresh_1 -> invalid_grant + revokes family.
        replay_resp = await c.post(
            "/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_1,
                "client_id": client_id,
            },
        )
        assert replay_resp.status_code == 400

        # refresh_2 is now also dead because the family was revoked.
        dead_resp = await c.post(
            "/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_2,
                "client_id": client_id,
            },
        )
        assert dead_resp.status_code == 400


async def test_unlisted_email_and_jwt_bearer_grant_rejected(database) -> None:  # type: ignore[no-untyped-def]
    await _clean_oauth_tables()
    exchanger = FakeOidcExchanger(
        VerifiedOidcIdentity(email="stranger@evil.org", email_verified=True, hd=None, nonce=None)
    )
    app, provider = _build_test_oauth_app(exchanger.identity)
    provider.oidc_exchanger = exchanger

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=ISSUER) as c:
        reg = await c.post(
            "/register",
            json={
                "client_name": "test-cli",
                "redirect_uris": ["http://localhost:8080/cb"],
                "token_endpoint_auth_method": "none",
            },
        )
        assert reg.status_code == 201
        client_id = reg.json()["client_id"]

        # Unlisted email gets 403 at /oauth/callback (fail closed).
        _v, challenge = _pkce_pair()
        auth_resp = await c.get(
            "/authorize",
            params={
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": "http://localhost:8080/cb",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            },
            follow_redirects=False,
        )
        qs = parse_qs(urlparse(auth_resp.headers["location"]).query)
        exchanger.identity = VerifiedOidcIdentity(
            email="stranger@evil.org", email_verified=True, hd=None, nonce=qs["nonce"][0]
        )
        cb = await c.get(
            "/oauth/callback",
            params={"code": "g-code", "state": qs["state"][0]},
            follow_redirects=False,
        )
        assert cb.status_code == 403

        # jwt-bearer grant is rejected end-to-end (identity_assertion_enabled=False).
        jb = await c.post(
            "/token",
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.sig",
                "client_id": client_id,
            },
        )
        assert jb.status_code == 400


async def test_dcr_metadata_size_cap_row_cap_and_rate_limit(database) -> None:  # type: ignore[no-untyped-def]
    """B3-1: Unauthenticated DCR enforces metadata size cap, hard row cap, and rate limit."""
    await _clean_oauth_tables()
    identity = VerifiedOidcIdentity(
        email="alice@lbl.gov", email_verified=True, hd="lbl.gov", nonce="n"
    )
    _app, provider = _build_test_oauth_app(identity)
    # Tighten store cap and mount a fresh app with low DCR rate limit for deterministic testing.
    provider.store.max_clients = 2
    rl_app = FastAPI()
    auth_settings = build_auth_settings(issuer_url=ISSUER, resource_url=RESOURCE)
    mount_oauth_routes(
        rl_app,
        provider=provider,
        auth_settings=auth_settings,
        resource_name="test-kb",
        dcr_per_ip_per_minute=4,
        dcr_global_per_minute=10,
    )

    transport = httpx.ASGITransport(app=rl_app)
    async with httpx.AsyncClient(transport=transport, base_url=ISSUER) as c:
        # 1. Oversized metadata (> 4 KB) is rejected with 400.
        huge = await c.post(
            "/register",
            json={
                "client_name": "x" * 5000,
                "redirect_uris": ["http://127.0.0.1:8080/cb"],
                "token_endpoint_auth_method": "none",
            },
        )
        assert huge.status_code == 400

        # 2. First two valid clients succeed; third hits hard max_clients=2 row cap.
        r1 = await c.post(
            "/register",
            json={
                "client_name": "c1",
                "redirect_uris": ["http://127.0.0.1:8081/cb"],
                "token_endpoint_auth_method": "none",
            },
        )
        assert r1.status_code == 201
        r2 = await c.post(
            "/register",
            json={
                "client_name": "c2",
                "redirect_uris": ["http://127.0.0.1:8082/cb"],
                "token_endpoint_auth_method": "none",
            },
        )
        assert r2.status_code == 201
        r3 = await c.post(
            "/register",
            json={
                "client_name": "c3",
                "redirect_uris": ["http://127.0.0.1:8083/cb"],
                "token_endpoint_auth_method": "none",
            },
        )
        assert r3.status_code == 400

        # 3. Fifth POST /register from same IP hits per-IP rate limit (4/min) -> 429.
        r5 = await c.post(
            "/register",
            json={
                "client_name": "c4",
                "redirect_uris": ["http://127.0.0.1:8084/cb"],
                "token_endpoint_auth_method": "none",
            },
        )
        assert r5.status_code == 429
        assert "retry-after" in r5.headers
