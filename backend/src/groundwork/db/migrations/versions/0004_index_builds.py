"""What the chunking lab needs (M6).

- indexes.build_stats: what building the index took (chunks, documents, seconds, chunking and
  context cost, embedding seconds), written when the build finishes.
- indexes.error: why a build failed; status 'failed' for such an index.
- chunks.cut_distance: the cosine distance a semantic chunk was cut at; NULL for window chunks.

Revision ID: 0004
Revises: 0003
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    ALTER TABLE indexes
        ADD COLUMN build_stats jsonb NOT NULL DEFAULT '{}',
        ADD COLUMN error text,
        DROP CONSTRAINT indexes_status_check,
        ADD CONSTRAINT indexes_status_check
            CHECK (status IN ('building', 'ready', 'retired', 'failed'));
    ALTER TABLE chunks ADD COLUMN cut_distance real;
    """)


def downgrade() -> None:
    op.execute("""
    ALTER TABLE chunks DROP COLUMN cut_distance;
    UPDATE indexes SET status = 'retired' WHERE status = 'failed';
    ALTER TABLE indexes
        DROP CONSTRAINT indexes_status_check,
        ADD CONSTRAINT indexes_status_check
            CHECK (status IN ('building', 'ready', 'retired')),
        DROP COLUMN error,
        DROP COLUMN build_stats;
    """)
