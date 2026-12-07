"""Add OAuth 2.1 multi-replica persistence tables for MCP authorization.

Stores dynamically registered clients, short-lived OIDC authorization states,
single-use authorization codes (with PKCE challenges), and hashed refresh
tokens with family-based reuse detection.

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-07
"""

from __future__ import annotations

from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS oauth_clients (
            client_id TEXT PRIMARY KEY,
            client_metadata JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            expires_at TIMESTAMPTZ NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS ix_oauth_clients_expires ON oauth_clients (expires_at)")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS oauth_auth_states (
            state TEXT PRIMARY KEY,
            client_id TEXT NOT NULL,
            redirect_uri TEXT NOT NULL,
            redirect_uri_provided_explicitly BOOLEAN NOT NULL DEFAULT TRUE,
            code_challenge TEXT NOT NULL,
            scopes JSONB NOT NULL,
            client_state TEXT,
            resource TEXT,
            nonce TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            expires_at TIMESTAMPTZ NOT NULL
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_oauth_auth_states_expires ON oauth_auth_states (expires_at)"
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS oauth_auth_codes (
            code_hash VARCHAR(64) PRIMARY KEY,
            client_id TEXT NOT NULL,
            redirect_uri TEXT NOT NULL,
            redirect_uri_provided_explicitly BOOLEAN NOT NULL DEFAULT TRUE,
            code_challenge TEXT NOT NULL,
            scopes JSONB NOT NULL,
            resource TEXT,
            user_email TEXT NOT NULL,
            user_hd TEXT,
            grant_snapshot JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            expires_at TIMESTAMPTZ NOT NULL,
            consumed_at TIMESTAMPTZ
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_oauth_auth_codes_expires ON oauth_auth_codes (expires_at)"
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS oauth_refresh_tokens (
            token_hash VARCHAR(64) PRIMARY KEY,
            family_id VARCHAR(64) NOT NULL,
            client_id TEXT NOT NULL,
            scopes JSONB NOT NULL,
            resource TEXT,
            user_email TEXT NOT NULL,
            user_hd TEXT,
            grant_snapshot JSONB NOT NULL,
            replaced_by_hash VARCHAR(64),
            revoked_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            expires_at TIMESTAMPTZ NOT NULL
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_oauth_refresh_tokens_family ON oauth_refresh_tokens (family_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_oauth_refresh_tokens_expires ON oauth_refresh_tokens (expires_at)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS oauth_refresh_tokens")
    op.execute("DROP TABLE IF EXISTS oauth_auth_codes")
    op.execute("DROP TABLE IF EXISTS oauth_auth_states")
    op.execute("DROP TABLE IF EXISTS oauth_clients")
