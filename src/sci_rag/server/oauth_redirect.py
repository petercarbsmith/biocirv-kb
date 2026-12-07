"""Strict redirect_uri validation for MCP Dynamic Client Registration (DCR).

``mcp==2.3.0`` only parses ``redirect_uris`` as Pydantic ``AnyUrl`` with no
scheme, host, or loopback restriction. This module is the primary defense
against DCR-based open-redirect phishing:

- Default mode allows **loopback HTTP only** (``http://127.0.0.1[:port]/...``,
  ``http://localhost[:port]/...``, ``http://[::1][:port]/...``).
- Rejects userinfo (``http://localhost@evil.com/``), subdomain lookalikes
  (``http://localhost.evil.com``), trailing dots (``localhost.``), non-canonical
  numeric IP encodings (``2130706433``, ``0177.0.0.1``, ``0x7f000001``),
  fragments, control characters, and non-HTTP schemes (``javascript:``, ``data:``).
- Optional remote ``https://`` redirect URIs (e.g., for hosted web connectors)
  must match an explicit exact-string allowlist configured by the operator.
"""

from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import urlsplit

_CANONICAL_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class RedirectUriError(ValueError):
    """Raised when a DCR redirect_uri fails allowlist validation."""


def _parse_raw_host_and_port(netloc: str) -> tuple[str, int | None]:
    """Extract raw host (without normalizing octal/decimal IPs) and optional port."""
    if "@" in netloc:
        raise RedirectUriError("redirect_uri must not contain userinfo")
    if netloc.startswith("["):
        end_bracket = netloc.find("]")
        if end_bracket == -1:
            raise RedirectUriError("Malformed IPv6 host in redirect_uri")
        host = netloc[1:end_bracket]
        rest = netloc[end_bracket + 1 :]
        if not rest:
            return host, None
        if not rest.startswith(":"):
            raise RedirectUriError("Malformed IPv6 port in redirect_uri")
        port_str = rest[1:]
    else:
        if netloc.count(":") > 1:
            raise RedirectUriError("Unbracketed IPv6 or malformed port in redirect_uri")
        if ":" in netloc:
            host, port_str = netloc.rsplit(":", 1)
        else:
            return netloc, None

    if not port_str or not (port_str.isascii() and port_str.isdigit()):
        raise RedirectUriError("Invalid port in redirect_uri")
    port = int(port_str)
    if port < 1 or port > 65535:
        raise RedirectUriError("Port out of range in redirect_uri")
    return host, port


def _strip_single_trailing_slash(uri: str) -> str:
    return uri[:-1] if uri.endswith("/") else uri


def validate_redirect_uri(
    uri: str,
    *,
    allowed_remote_uris: Sequence[str] = (),
) -> str:
    """Validate ``uri`` against loopback-only default + explicit remote https allowlist."""
    if not uri or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in uri):
        raise RedirectUriError("redirect_uri must be a non-empty URI without whitespace")

    try:
        parsed = urlsplit(uri)
    except ValueError as exc:
        raise RedirectUriError(f"Malformed redirect_uri: {exc}") from exc
    if parsed.fragment:
        raise RedirectUriError("redirect_uri must not contain a fragment")
    if parsed.username is not None or parsed.password is not None:
        raise RedirectUriError("redirect_uri must not contain userinfo")

    scheme = parsed.scheme.lower()

    # Exact-match opt-in for operator-configured remote https:// connectors
    # (normalizing at most one trailing slash so Pydantic AnyUrl serialization matches).
    normalized_remote = {
        _strip_single_trailing_slash(u.strip()) for u in allowed_remote_uris if u and u.strip()
    }
    if _strip_single_trailing_slash(uri) in normalized_remote:
        if scheme != "https" or not parsed.netloc:
            raise RedirectUriError("Explicit remote redirect_uri must use https://")
        return uri

    # Default policy: loopback HTTP only (RFC 8252 §7.3).
    if scheme != "http":
        raise RedirectUriError(
            "Only http:// loopback redirect URIs are allowed by default "
            "(configure SCI_RAG_OAUTH_ALLOWED_REDIRECT_URIS for remote https:// clients)"
        )
    if not parsed.netloc:
        raise RedirectUriError("redirect_uri missing host")

    raw_host, _port = _parse_raw_host_and_port(parsed.netloc)
    lowered_host = raw_host.lower()
    if lowered_host not in _CANONICAL_LOOPBACK_HOSTS:
        raise RedirectUriError(
            f"redirect_uri host {raw_host!r} is not an allowed canonical loopback host"
        )
    return uri
