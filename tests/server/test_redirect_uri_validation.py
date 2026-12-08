"""Dedicated adversarial test suite for DCR redirect_uri validation (B5)."""

from __future__ import annotations

import pytest

from sci_rag.server.oauth_redirect import RedirectUriError, validate_redirect_uri

ALLOWED_LOOPBACK_URIS = [
    "http://127.0.0.1/callback",
    "http://127.0.0.1:8080/callback",
    "http://127.0.0.1:54321/oauth/cb?foo=bar",
    "http://localhost/cb",
    "http://localhost:3000/callback",
    "http://LOCALHOST:8765/cb",
    "http://[::1]/callback",
    "http://[::1]:8080/callback",
]

REJECTED_ADVERSARIAL_URIS = [
    # Subdomain / suffix lookalikes
    "http://localhost.evil.com/cb",
    "http://127.0.0.1.evil.com/cb",
    "http://evil-localhost/cb",
    "http://sub.localhost/cb",
    # Trailing dot host
    "http://localhost./cb",
    "http://localhost.:8080/cb",
    # Non-canonical decimal / octal / hex loopback IPs
    "http://2130706433/cb",
    "http://0177.0.0.1/cb",
    "http://0x7f000001/cb",
    "http://127.1/cb",
    "http://0.0.0.0:8080/cb",
    # Userinfo / embedded credentials tricks
    "http://localhost@evil.com/cb",
    "http://127.0.0.1@evil.com/cb",
    "http://user:pass@127.0.0.1:8080/cb",
    "http://user@localhost/cb",
    # Unexpected or dangerous schemes
    "javascript:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "https://127.0.0.1:8080/cb",
    "https://claude.ai/api/mcp/auth_callback",  # rejected unless explicitly opted in
    "ftp://127.0.0.1/cb",
    # Fragment / whitespace / malformed or unicode-digit ports / DEL char
    "http://127.0.0.1:8080/cb#frag",
    "http://127.0.0.1:99999/cb",
    "http://127.0.0.1:0/cb",
    "http://127.0.0.1:abc/cb",
    "http://127.0.0.1:\u00b2/cb",
    "http://127.0.0.1:\uff18\uff10/cb",
    "http://localhost:80:80/cb",
    "http://[::1]x/cb",
    "http://127.0.0.1:8080/\x7fcb",
    " http://127.0.0.1:8080/cb",
    "",
]


@pytest.mark.parametrize("uri", ALLOWED_LOOPBACK_URIS)
def test_canonical_loopback_uris_accepted(uri: str) -> None:
    assert validate_redirect_uri(uri) == uri


@pytest.mark.parametrize("uri", REJECTED_ADVERSARIAL_URIS)
def test_adversarial_redirect_uris_rejected(uri: str) -> None:
    with pytest.raises(RedirectUriError):
        validate_redirect_uri(uri)


def test_explicit_remote_https_opt_in_is_exact_match_only() -> None:
    allowed = ("https://claude.ai/api/mcp/auth_callback",)
    assert (
        validate_redirect_uri(
            "https://claude.ai/api/mcp/auth_callback", allowed_remote_uris=allowed
        )
        == "https://claude.ai/api/mcp/auth_callback"
    )
    # Prefix / query / different path on the same origin must still be rejected.
    with pytest.raises(RedirectUriError):
        validate_redirect_uri(
            "https://claude.ai/api/mcp/auth_callback?next=evil",
            allowed_remote_uris=allowed,
        )
    with pytest.raises(RedirectUriError):
        validate_redirect_uri(
            "https://claude.ai/other",
            allowed_remote_uris=allowed,
        )
    # Non-https remote opt-in is refused even if listed.
    with pytest.raises(RedirectUriError):
        validate_redirect_uri(
            "http://example.com/cb",
            allowed_remote_uris=("http://example.com/cb",),
        )
