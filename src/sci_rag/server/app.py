"""The FastAPI application factory.

One process serves three doors onto the same :class:`RagService`:

* the versioned REST API under ``/v1`` (interactive docs at ``/docs``),
* the MCP server for agents, mounted at ``/mcp`` (streamable HTTP),
* the public corpus manifest at ``/v1/corpus-manifest``.

Auth wraps both REST and MCP with the same key backend, so an operator
configures access once.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from mcp.server.transport_security import TransportSecuritySettings
from sqlalchemy import select
from sqlalchemy.exc import ProgrammingError
from starlette.types import ASGIApp, Receive, Scope, Send

import sci_rag
from sci_rag.config import Settings, get_settings
from sci_rag.db.models import Document
from sci_rag.server.auth import (
    API_KEY_HEADER,
    AuthBackend,
    CompositeAuthBackend,
    OAuthJwtBackend,
    OpenBackend,
    StaticKeyBackend,
    api_key_from_headers,
    build_auth_backend,
    current_auth_context,
)
from sci_rag.server.errors import (
    ApiError,
    RequestIdMiddleware,
    install_error_handlers,
    problem_response,
)
from sci_rag.server.mcp_server import build_mcp_server
from sci_rag.server.oauth_policy import OAuthPolicy
from sci_rag.server.oauth_provider import (
    GOOGLE_OIDC_CONFIG,
    GoogleOidcExchanger,
    OidcCodeExchanger,
    OidcOAuthProvider,
)
from sci_rag.server.oauth_routes import build_auth_settings, mount_oauth_routes
from sci_rag.server.oauth_store import PostgresOAuthStore
from sci_rag.server.oauth_tokens import OAuthTokenManager
from sci_rag.server.routers import answer_router, documents_router, meta_router, query_router
from sci_rag.server.service import RagService

API_DESCRIPTION = """
Retrieval-augmented generation, built around your scientific domain.
Built with
[sci-rag-kit](https://github.com/sustainability-software-lab/sci-rag-kit).

* `POST /v1/query`: retrieval only; ranked evidence with per-layer traces.
* `POST /v1/answer`: grounded, cited answers; Server-Sent Events by default.
* `GET /v1/documents`: the corpus catalog with provenance and licenses.
* `GET /v1/corpus-manifest`: public machine-readable descriptor (no auth).
* `/mcp`: the same capabilities as MCP tools for agents.

Authenticate with `Authorization: Bearer <key>` when the operator has
configured keys; errors come back as RFC 9457 `application/problem+json`.
"""


class _BearerAuthASGI:
    """Applies the API-key backend to the mounted MCP app (all of /mcp)."""

    def __init__(self, app: ASGIApp, backend: AuthBackend, required_scope: str) -> None:
        self.app = app
        self.backend = backend
        self.required_scope = required_scope

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            # Fail closed: nothing behind this wrapper speaks websocket (or
            # anything else) today, and an unknown scope type must never
            # slide past authentication.
            if scope["type"] == "websocket":
                await receive()  # the websocket.connect event
                await send({"type": "websocket.close", "code": 1008})
            return
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])
        }
        token = api_key_from_headers(
            headers.get("authorization", ""), headers.get(API_KEY_HEADER.lower())
        )
        try:
            context = self.backend.authenticate(token)
            if not context.has_scope(self.required_scope):
                raise ApiError(
                    403,
                    "insufficient_scope",
                    "Insufficient scope",
                    headers={
                        "WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{self.required_scope}"'
                    },
                )
            self.backend.check_rate(context)
        except ApiError as exc:
            response = problem_response(exc.status, exc.code, exc.title, exc.detail, exc.headers)
            await response(scope, receive, send)
            return
        ctx_token = current_auth_context.set(context)
        try:
            await self.app(scope, receive, send)
        finally:
            current_auth_context.reset(ctx_token)


def _check_oauth_config(settings: Settings, *, has_custom_exchanger: bool) -> bool:
    """Validate OAuth config fail-closed (B4-1).

    Returns ``False`` only when NO OAuth setting is configured. If ANY OAuth
    variable is set, all required OAuth settings must be present or startup
    fails loudly instead of silently falling back to ``OpenBackend``.
    """
    any_oauth = any(
        (
            settings.oauth_issuer_url,
            settings.oauth_resource_url,
            settings.oauth_client_id,
            settings.oauth_client_secret,
            settings.oauth_jwt_keys,
            settings.oauth_policy,
            bool(settings.oauth_allowed_redirect_uris.strip()),
        )
    )
    if not any_oauth:
        return False
    missing: list[str] = []
    if not settings.oauth_issuer_url:
        missing.append("SCI_RAG_OAUTH_ISSUER_URL")
    if not settings.oauth_client_id:
        missing.append("SCI_RAG_OAUTH_CLIENT_ID")
    if not settings.oauth_jwt_keys:
        missing.append("SCI_RAG_OAUTH_JWT_KEYS")
    if not settings.oauth_policy:
        missing.append("SCI_RAG_OAUTH_POLICY")
    if not has_custom_exchanger and not settings.oauth_client_secret:
        missing.append("SCI_RAG_OAUTH_CLIENT_SECRET")
    if missing:
        raise RuntimeError(
            "Partial OAuth configuration detected; refusing to fall back to unauthenticated "
            f"mode. Missing required variable(s): {', '.join(missing)}"
        )
    return True


async def _assert_no_internal_docs_with_open_auth(service: RagService) -> None:
    """Fail closed at startup if ``OpenBackend`` would expose ``visibility='internal'`` docs."""
    try:
        async with service.session_factory() as session:
            has_internal = await session.scalar(
                select(Document.id).where(Document.visibility == "internal").limit(1)
            )
    except ProgrammingError as exc:
        raise RuntimeError(
            "Database schema is missing 'documents.visibility'; run 'sci-rag db upgrade' "
            "(migration 0008) before starting the server."
        ) from exc
    if has_internal is not None:
        raise RuntimeError(
            "Refusing to start with OpenBackend (no auth configured) while documents with "
            "visibility='internal' exist in the database. Configure SCI_RAG_API_KEYS or "
            "SCI_RAG_OAUTH_* before serving."
        )


def create_app(
    *,
    settings: Settings | None = None,
    service: RagService | None = None,
    oauth_exchanger: OidcCodeExchanger | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    service = service or RagService(settings=settings)
    oauth_enabled = _check_oauth_config(settings, has_custom_exchanger=oauth_exchanger is not None)

    mcp, _tools = build_mcp_server(service, require_auth_context=True)
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/",
        # Stateless HTTP ensures every request runs inside the caller's own
        # AuthContext (no cross-caller session inheritance) and works across
        # multi-instance deployments such as Cloud Run without sticky sessions.
        stateless_http=True,
        # The API-key / OAuth layer above is the access control; DNS-rebinding
        # protection would reject the arbitrary Host headers seen behind
        # Cloud Run and other proxies, so it stays off here.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if isinstance(_app.state.auth_backend, OpenBackend):
            await _assert_no_internal_docs_with_open_auth(service)
        # Starlette does not run nested lifespans under Mount, so the parent
        # app drives the MCP session manager itself.
        async with mcp.session_manager.run():
            yield

    app = FastAPI(
        title=service.domain.name,
        version=sci_rag.__version__,
        description=API_DESCRIPTION,
        lifespan=lifespan,
    )

    if oauth_enabled:
        if (
            settings.oauth_issuer_url is None
            or settings.oauth_client_id is None
            or settings.oauth_jwt_keys is None
            or settings.oauth_policy is None
        ):
            raise RuntimeError("Incomplete OAuth configuration.")
        issuer_url = settings.oauth_issuer_url.rstrip("/")
        resource_url = (settings.oauth_resource_url or f"{issuer_url}/mcp").rstrip("/")
        exchanger: OidcCodeExchanger
        if oauth_exchanger is not None:
            exchanger = oauth_exchanger
        else:
            if not settings.oauth_client_secret:
                raise RuntimeError("SCI_RAG_OAUTH_CLIENT_SECRET is required when OAuth is enabled.")
            exchanger = GoogleOidcExchanger(
                client_id=settings.oauth_client_id,
                client_secret=settings.oauth_client_secret,
                config=GOOGLE_OIDC_CONFIG,
            )
        policy = OAuthPolicy.from_json(settings.oauth_policy)
        token_manager = OAuthTokenManager.from_json(
            issuer_url=issuer_url,
            resource_url=resource_url,
            keys_json=settings.oauth_jwt_keys,
            access_token_ttl_s=settings.oauth_access_token_ttl_s,
        )
        store = PostgresOAuthStore(
            service.session_factory,
            refresh_token_ttl_s=settings.oauth_refresh_token_ttl_s,
        )
        allowed_remote = [
            u.strip() for u in settings.oauth_allowed_redirect_uris.split(",") if u.strip()
        ]
        provider = OidcOAuthProvider(
            issuer_url=issuer_url,
            resource_url=resource_url,
            store=store,
            policy=policy,
            token_manager=token_manager,
            oidc_client_id=settings.oauth_client_id,
            oidc_exchanger=exchanger,
            oidc_config=GOOGLE_OIDC_CONFIG,
            allowed_remote_redirect_uris=allowed_remote,
        )
        auth_settings = build_auth_settings(issuer_url=issuer_url, resource_url=resource_url)
        resource_metadata_url = mount_oauth_routes(
            app,
            provider=provider,
            auth_settings=auth_settings,
            resource_name=service.domain.name,
        )
        app.state.oauth_provider = provider
        oauth_backend = OAuthJwtBackend(
            token_manager=token_manager,
            resource_metadata_url=resource_metadata_url,
        )
        if settings.api_keys:
            static_backend = StaticKeyBackend.from_json(settings.api_keys)
            auth_backend: AuthBackend = CompositeAuthBackend(
                backends=(oauth_backend, static_backend),
                resource_metadata_url=resource_metadata_url,
            )
        else:
            auth_backend = oauth_backend
    else:
        auth_backend = build_auth_backend(settings.api_keys, cors_origins=settings.cors_origins)

    app.state.service = service
    app.state.auth_backend = auth_backend

    install_error_handlers(app)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "Retry-After", "WWW-Authenticate"],
    )
    app.add_middleware(RequestIdMiddleware)

    app.include_router(meta_router)
    app.include_router(query_router)
    app.include_router(answer_router)
    app.include_router(documents_router)
    app.mount("/mcp", _BearerAuthASGI(mcp_app, auth_backend, required_scope="retrieval:query"))

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    return app
