"""Give documents a first-class theme column and index it for corpus browsing.

``IF NOT EXISTS`` keeps this a no-op on fresh databases, where ``create_all``
already creates the column and index from the current ORM models.

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-03
"""

from __future__ import annotations

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS theme TEXT")
    op.execute("CREATE INDEX IF NOT EXISTS ix_documents_theme ON documents (theme)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_documents_theme")
    op.execute("ALTER TABLE documents DROP COLUMN IF EXISTS theme")
