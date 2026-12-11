"""Root-level FastAPI mounting for ``mcp.server.auth`` OAuth 2.1 routes.

Because ``sci-rag`` mounts the MCP streamable-HTTP app at ``/mcp``, mounting
``create_auth_routes`` and ``create_protected_resource_routes`` on the parent
FastAPI application ensures ``/.well-known/oauth-protected-resource`` and
``/.well-known/oauth-authorization-server`` are served at the origin root as
required by RFC 9728 and the MCP Authorization specification.
"""

from __future__ import annotations

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse, RedirectResponse
from mcp.server.auth.routes import (
    REGISTRATION_PATH,
    build_resource_metadata_url,
    create_auth_routes,
    create_protected_resource_routes,
)
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions, RevocationOptions
from pydantic import AnyHttpUrl
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from sci_rag.server.auth import ALL_SCOPES, _MinuteWindowLimiter
from sci_rag.server.oauth_provider import OidcOAuthProvider


class _DcrRateLimitASGI:
    """Enforces per-IP and global rate limits on unauthenticated ``POST /register`` (B3-1)."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        per_ip_per_minute: int = 10,
        global_per_minute: int = 60,
    ) -> None:
        self.app = app
        self.per_ip_per_minute = per_ip_per_minute
        self.global_per_minute = global_per_minute
        self._limiter = _MinuteWindowLimiter()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("method", "").upper() == "POST":
            headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in scope.get("headers", [])
            }
            # On Cloud Run and reverse proxies, the rightmost X-Forwarded-For entry
            # is the hop appended by the trusted edge (not spoofable by the client).
            xff_parts = [
                p.strip() for p in headers.get("x-forwarded-for", "").split(",") if p.strip()
            ]
            client = scope.get("client")
            ip = xff_parts[-1] if xff_parts else (client[0] if client else "unknown")

            ok_ip, retry_ip = self._limiter.allow(f"dcr:ip:{ip}", self.per_ip_per_minute)
            if not ok_ip:
                resp = JSONResponse(
                    status_code=429,
                    content={
                        "error": "too_many_requests",
                        "error_description": "Dynamic client registration rate limit exceeded",
                    },
                    headers={"Retry-After": str(max(retry_ip, 1))},
                )
                await resp(scope, receive, send)
                return
            ok_global, retry_global = self._limiter.allow("dcr:global", self.global_per_minute)
            if not ok_global:
                resp = JSONResponse(
                    status_code=429,
                    content={
                        "error": "too_many_requests",
                        "error_description": "Dynamic client registration rate limit exceeded",
                    },
                    headers={"Retry-After": str(max(retry_global, 1))},
                )
                await resp(scope, receive, send)
                return
        await self.app(scope, receive, send)


def build_auth_settings(
    *,
    issuer_url: str,
    resource_url: str,
) -> AuthSettings:
    """Build hardened ``mcp.server.auth.AuthSettings`` with RFC 8707 binding enabled."""
    return AuthSettings(
        issuer_url=AnyHttpUrl(issuer_url.rstrip("/")),
        resource_server_url=AnyHttpUrl(resource_url.rstrip("/")),
        # B4: explicitly enable RFC 8707 resource validation (off by default in mcp==2.3.0).
        validate_token_resource=True,
        # Explicitly keep SEP-990 jwt-bearer grant disabled.
        identity_assertion_enabled=False,
        client_registration_options=ClientRegistrationOptions(
            enabled=True,
            valid_scopes=list(ALL_SCOPES),
            default_scopes=["retrieval:query", "corpus:read"],
        ),
        revocation_options=RevocationOptions(enabled=True),
        required_scopes=["retrieval:query"],
    )


def mount_oauth_routes(
    app: FastAPI,
    *,
    provider: OidcOAuthProvider,
    auth_settings: AuthSettings,
    resource_name: str | None = None,
    dcr_per_ip_per_minute: int = 10,
    dcr_global_per_minute: int = 60,
) -> str:
    """Mount OAuth 2.1 + RFC 9728 + ``/oauth/callback`` routes on the root FastAPI app.

    Returns the ``resource_metadata_url`` string for ``WWW-Authenticate`` headers.
    """
    auth_routes = create_auth_routes(
        provider=provider,
        issuer_url=auth_settings.issuer_url,
        service_documentation_url=auth_settings.service_documentation_url,
        client_registration_options=auth_settings.client_registration_options,
        revocation_options=auth_settings.revocation_options,
        identity_assertion_enabled=False,
    )
    assert auth_settings.resource_server_url is not None
    prm_routes = create_protected_resource_routes(
        resource_url=auth_settings.resource_server_url,
        authorization_servers=[auth_settings.issuer_url],
        scopes_supported=list(ALL_SCOPES),
        resource_name=resource_name,
    )
    for route in (*auth_routes, *prm_routes):
        if isinstance(route, Route) and route.path == REGISTRATION_PATH:
            route.app = _DcrRateLimitASGI(
                route.app,
                per_ip_per_minute=dcr_per_ip_per_minute,
                global_per_minute=dcr_global_per_minute,
            )
        app.router.routes.append(route)

    @app.get("/oauth/callback", include_in_schema=False, response_model=None)
    async def oauth_callback(
        code: str | None = Query(None),
        state: str | None = Query(None),
        error: str | None = Query(None),
    ) -> RedirectResponse | JSONResponse:
        result = await provider.handle_callback(code=code, state=state, error=error)
        if result.redirect_url is not None:
            return RedirectResponse(url=result.redirect_url, status_code=302)
        return JSONResponse(
            status_code=result.error_status or 400,
            content={"error": "access_denied", "detail": result.error_message or "OAuth failed"},
        )

    return str(build_resource_metadata_url(auth_settings.resource_server_url))
