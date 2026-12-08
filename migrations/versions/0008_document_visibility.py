"""Give documents an orthogonal visibility column for internal vs. external access.

``IF NOT EXISTS`` keeps this a no-op on fresh databases, where ``create_all``
already creates the column and index from the current ORM models.

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-07
"""

from __future__ import annotations

from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS visibility TEXT NOT NULL DEFAULT 'external'"
    )
    op.execute("CREATE INDEX IF NOT EXISTS ix_documents_visibility ON documents (visibility)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_documents_visibility")
    op.execute("ALTER TABLE documents DROP COLUMN IF EXISTS visibility")
