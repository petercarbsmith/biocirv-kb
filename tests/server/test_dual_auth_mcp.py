"""End-to-end dual-mode auth integration tests (OAuth 2.1 JWT + Static API Keys) (PR 4).

Verifies:
- Root-level ``/.well-known/oauth-protected-resource/mcp`` and
  ``/.well-known/oauth-authorization-server`` discovery on ``create_app()``
- Unauthenticated ``/mcp/`` returns 401 with RFC 9728
  ``WWW-Authenticate: Bearer resource_metadata=...``
- Authenticated ``/mcp/`` calls succeed with OAuth JWT, static Bearer key, and ``X-API-Key``
- Wrong-``aud`` JWT is rejected with 401 on both ``/mcp/`` and ``/v1/status`` (B4)
- Per-email OAuth rate limiting returns 429 and stays isolated from static-key buckets
- Backward compatibility when OAuth env vars are unset (plain ``WWW-Authenticate: Bearer``)
- Confidential client ``jwt-bearer`` grant returns ``error == "unsupported_grant_type"``
- Partial OAuth config raises ``RuntimeError`` at startup (B4-1)
- ``OpenBackend`` lifespan passes without internal docs and refuses startup when internal docs exist
"""

from __future__ import annotations

import json
import uuid

import httpx
import pytest
from sqlalchemy import delete

from sci_rag.config import Settings
from sci_rag.db import Chunk, Document, get_session_factory, session_scope
from sci_rag.db.models import OAuthAuthCode, OAuthAuthState, OAuthClient, OAuthRefreshToken
from sci_rag.server import create_app
from sci_rag.server.oauth_provider import VerifiedOidcIdentity
from sci_rag.server.oauth_tokens import OAuthTokenManager

pytestmark = pytest.mark.integration

ISSUER = "https://kb.example.org"
RESOURCE = "https://kb.example.org/mcp"
SIGNING_SECRET = "dual-auth-test-signing-key-32-chars"

MCP_INIT_PAYLOAD = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "pytest", "version": "1.0"},
    },
}
MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


class _StubExchanger:
    async def exchange_code(self, *, code: str, redirect_uri: str) -> VerifiedOidcIdentity:
        return VerifiedOidcIdentity(
            email="alice@lbl.gov", email_verified=True, hd="lbl.gov", nonce="unused"
        )


async def _clean_oauth_tables() -> None:
    factory = get_session_factory()
    async with factory() as session:
        for model in (OAuthRefreshToken, OAuthAuthCode, OAuthAuthState, OAuthClient):
            await session.execute(delete(model))
        await session.commit()


def _dual_auth_app(service, *, ext_rate_limit: int = 30):  # type: ignore[no-untyped-def]
    policy = {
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
                "rate_limit_per_minute": ext_rate_limit,
            }
        },
    }
    static_keys = {
        "streamlit-service-key": {
            "scopes": ["retrieval:query", "retrieval:answer", "corpus:read"],
            "allowed_visibilities": ["external"],
            "allowed_license_classes": ["public", "open_commercial", "open_noncommercial"],
            "rate_limit_per_minute": 10,
        }
    }
    settings = Settings(
        api_keys=json.dumps(static_keys),
        oauth_issuer_url=ISSUER,
        oauth_resource_url=RESOURCE,
        oauth_client_id="google-client-id-test",
        oauth_jwt_keys=json.dumps({"k1": SIGNING_SECRET}),
        oauth_policy=json.dumps(policy),
    )
    return create_app(settings=settings, service=service, oauth_exchanger=_StubExchanger())


async def test_dual_auth_mcp_and_rest_end_to_end(service, local_embedder) -> None:  # type: ignore[no-untyped-def]
    await _clean_oauth_tables()
    vec = (await local_embedder.embed(["internal confidential test"], task="document"))[0]
    async with session_scope() as db:
        internal_doc = Document(
            title="Internal Confidential Protocol",
            source="internal_memos",
            license_class="restricted",
            visibility="internal",
            content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
            chunk_count=1,
        )
        db.add(internal_doc)
        await db.flush()
        db.add(
            Chunk(
                document_id=internal_doc.id,
                chunk_index=0,
                content="Internal confidential protocol text.",
                token_count=6,
                embedding=vec,
                embedding_version="test-v1",
            )
        )
        internal_doc_id = internal_doc.id

    app = _dual_auth_app(service)
    provider = app.state.oauth_provider

    lbl_grant = provider.policy.evaluate_identity(
        email="alice@lbl.gov", email_verified=True, hd="lbl.gov"
    )
    ext_grant = provider.policy.evaluate_identity(
        email="collab@university.edu", email_verified=True, hd="university.edu"
    )
    assert lbl_grant is not None and ext_grant is not None

    lbl_jwt, _ = provider.token_manager.mint_access_token(client_id="c1", grant=lbl_grant)
    ext_jwt, _ = provider.token_manager.mint_access_token(client_id="c1", grant=ext_grant)
    foreign_mgr = OAuthTokenManager(
        issuer_url=ISSUER,
        resource_url="https://wrong-resource.example.org/mcp",
        signing_keys={"k1": SIGNING_SECRET},
    )
    wrong_aud_jwt, _ = foreign_mgr.mint_access_token(client_id="c1", grant=lbl_grant)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=ISSUER) as c:
            # 1. Root-level OAuth discovery routes return 200.
            prm = await c.get("/.well-known/oauth-protected-resource/mcp")
            assert prm.status_code == 200
            assert prm.json()["resource"] == RESOURCE
            asm = await c.get("/.well-known/oauth-authorization-server")
            assert asm.status_code == 200

            # 2. Unauthenticated /mcp/ returns 401 with RFC 9728 resource_metadata URL.
            unauth = await c.post("/mcp/", headers=MCP_HEADERS, json=MCP_INIT_PAYLOAD)
            assert unauth.status_code == 401
            www_auth = unauth.headers.get("www-authenticate", "")
            assert (
                'resource_metadata="https://kb.example.org/.well-known/oauth-protected-resource/mcp"'
                in www_auth
            )

            # 3. Wrong-aud JWT is rejected with 401 on BOTH /mcp/ and /v1/status (B4).
            bad_aud_mcp = await c.post(
                "/mcp/",
                headers={**MCP_HEADERS, "Authorization": f"Bearer {wrong_aud_jwt}"},
                json=MCP_INIT_PAYLOAD,
            )
            assert bad_aud_mcp.status_code == 401
            bad_aud_rest = await c.get(
                "/v1/status", headers={"Authorization": f"Bearer {wrong_aud_jwt}"}
            )
            assert bad_aud_rest.status_code == 401

            # 4. Authenticated /mcp/ initialize succeeds with OAuth JWT, static Bearer key,
            #    and X-API-Key (overriding a dummy Cloud Run Authorization header).
            mcp_oauth = await c.post(
                "/mcp/",
                headers={**MCP_HEADERS, "Authorization": f"Bearer {lbl_jwt}"},
                json=MCP_INIT_PAYLOAD,
            )
            assert mcp_oauth.status_code == 200

            mcp_static = await c.post(
                "/mcp/",
                headers={**MCP_HEADERS, "Authorization": "Bearer streamlit-service-key"},
                json=MCP_INIT_PAYLOAD,
            )
            assert mcp_static.status_code == 200

            mcp_xapikey = await c.post(
                "/mcp/",
                headers={
                    **MCP_HEADERS,
                    "Authorization": "Bearer cloud-run-oidc-id-token-not-a-sci-rag-jwt",
                    "X-API-Key": "streamlit-service-key",
                },
                json=MCP_INIT_PAYLOAD,
            )
            assert mcp_xapikey.status_code == 200

            # 5. External OAuth JWT gets 404 for internal doc; @lbl.gov JWT gets 200.
            ext_doc = await c.get(
                f"/v1/documents/{internal_doc_id}",
                headers={"Authorization": f"Bearer {ext_jwt}"},
            )
            assert ext_doc.status_code == 404
            lbl_doc = await c.get(
                f"/v1/documents/{internal_doc_id}",
                headers={"Authorization": f"Bearer {lbl_jwt}"},
            )
            assert lbl_doc.status_code == 200

            # 6. Static API key works via X-API-Key on REST and sees external sources only.
            static_ok = await c.get(
                "/v1/status",
                headers={
                    "Authorization": "Bearer cloud-run-oidc-id-token-not-a-sci-rag-jwt",
                    "X-API-Key": "streamlit-service-key",
                },
            )
            assert static_ok.status_code == 200
            assert "internal_memos" not in static_ok.json()["sources"]

            # 7. Confidential client attempting jwt-bearer grant is rejected with
            #    error == "unsupported_grant_type" (proving client_secret auth succeeded first).
            reg = await c.post(
                "/register",
                json={
                    "client_name": "confidential-client",
                    "redirect_uris": ["http://127.0.0.1:9999/cb"],
                    "token_endpoint_auth_method": "client_secret_post",
                },
            )
            assert reg.status_code == 201
            cid = reg.json()["client_id"]
            csec = reg.json()["client_secret"]
            jb = await c.post(
                "/token",
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                    "assertion": "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.sig",
                    "client_id": cid,
                    "client_secret": csec,
                },
            )
            assert jb.status_code == 400
            assert jb.json()["error"] == "unsupported_grant_type"


async def test_oauth_rate_limiting_isolated_from_static_key_and_backward_compat(
    service,
) -> None:  # type: ignore[no-untyped-def]
    await _clean_oauth_tables()
    app = _dual_auth_app(service, ext_rate_limit=1)
    provider = app.state.oauth_provider
    ext_grant = provider.policy.evaluate_identity(
        email="collab@university.edu", email_verified=True, hd="university.edu"
    )
    assert ext_grant is not None
    ext_jwt, _ = provider.token_manager.mint_access_token(client_id="c1", grant=ext_grant)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=ISSUER) as c:
        r1 = await c.get("/v1/status", headers={"Authorization": f"Bearer {ext_jwt}"})
        assert r1.status_code == 200
        r2 = await c.get("/v1/status", headers={"Authorization": f"Bearer {ext_jwt}"})
        assert r2.status_code == 429
        # Static key bucket is unaffected by OAuth email throttling.
        r_static = await c.get("/v1/status", headers={"X-API-Key": "streamlit-service-key"})
        assert r_static.status_code == 200

    # Backward compatibility when OAuth env vars are unset: plain Bearer challenge.
    static_only_app = create_app(
        settings=Settings(
            api_keys=json.dumps(
                {
                    "only-key": {
                        "scopes": ["corpus:read"],
                        "allowed_visibilities": ["external"],
                    }
                }
            )
        ),
        service=service,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=static_only_app), base_url=ISSUER
    ) as c:
        unauth = await c.get("/v1/status")
        assert unauth.status_code == 401
        assert unauth.headers.get("www-authenticate") == "Bearer"


async def test_partial_oauth_config_refuses_to_fall_back_to_open_mode(service) -> None:  # type: ignore[no-untyped-def]
    """B4-1: Partial OAuth env vars must raise RuntimeError at startup (never open mode)."""
    partial = Settings(
        api_keys=None,
        oauth_issuer_url=ISSUER,
        oauth_client_id="google-client-id-test",
    )
    with pytest.raises(RuntimeError, match="Partial OAuth configuration"):
        create_app(settings=partial, service=service)


async def test_open_backend_startup_guard_passes_without_internal_and_blocks_with_internal(
    service, local_embedder
) -> None:  # type: ignore[no-untyped-def]
    """B4-1: OpenBackend lifespan passes when only external docs exist, refuses with internal."""
    open_app = create_app(settings=Settings(api_keys=None), service=service)
    # 1. Demo corpus has only external docs -> lifespan starts cleanly.
    async with open_app.router.lifespan_context(open_app):
        pass

    # 2. Plant an internal doc -> OpenBackend refuses to start.
    vec = (await local_embedder.embed(["internal startup guard"], task="document"))[0]
    async with session_scope() as db:
        internal_doc = Document(
            title="Internal Startup Guard Doc",
            source="internal_memos",
            license_class="restricted",
            visibility="internal",
            content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
            chunk_count=1,
        )
        db.add(internal_doc)
        await db.flush()
        db.add(
            Chunk(
                document_id=internal_doc.id,
                chunk_index=0,
                content="Internal doc that must not be served by OpenBackend.",
                token_count=9,
                embedding=vec,
                embedding_version="test-v1",
            )
        )

    open_app_2 = create_app(settings=Settings(api_keys=None), service=service)
    with pytest.raises(RuntimeError, match="visibility='internal'"):
        async with open_app_2.router.lifespan_context(open_app_2):
            pass
