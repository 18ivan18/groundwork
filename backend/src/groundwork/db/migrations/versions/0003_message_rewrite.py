"""What conversations need (M5).

- messages.rewrite: the standalone question a follow-up was rewritten to; NULL when it was not.
- An index for a user's conversation list and one for a conversation's messages.

Revision ID: 0003
Revises: 0002
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    ALTER TABLE messages ADD COLUMN rewrite text;
    CREATE INDEX conversations_user ON conversations (user_id, created_at DESC);
    CREATE INDEX messages_conversation ON messages (conversation_id, id);
    """)


def downgrade() -> None:
    op.execute("""
    DROP INDEX messages_conversation, conversations_user;
    ALTER TABLE messages DROP COLUMN rewrite;
    """)
