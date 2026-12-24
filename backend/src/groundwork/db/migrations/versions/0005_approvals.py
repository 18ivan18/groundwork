"""What the agent needs to pause, act and remember (M9).

- approvals: what a paused run asked to do, who decided and why. It keeps rejected drafts, so
  `tickets` holds only what a person approved: approved_by and approval_id are now required, and
  one approval creates at most one ticket.
- user_memories: the vector it is found by, with the model that made it, and its approval.
- mcp_tokens: the bearer token of each user of the MCP server, as a hash.

Nothing wrote to tickets or user_memories before this migration. LangGraph creates its own
checkpoint tables (agent/graph/checkpoints.py).

Revision ID: 0005
Revises: 0004
"""

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    CREATE TABLE approvals (
        id bigserial PRIMARY KEY,
        thread_id text NOT NULL,
        kind text NOT NULL CHECK (kind IN ('ticket', 'memory')),
        user_id text NOT NULL,
        conversation_id uuid REFERENCES conversations ON DELETE SET NULL,
        message_id bigint REFERENCES messages ON DELETE SET NULL,
        draft jsonb NOT NULL,
        status text NOT NULL DEFAULT 'pending'
            CHECK (status IN ('pending', 'approved', 'rejected')),
        reason text,
        decided_by text,
        decided_at timestamptz,
        created_at timestamptz NOT NULL DEFAULT now(),
        CHECK ((status = 'pending') = (decided_by IS NULL)),
        CHECK ((status = 'pending') = (decided_at IS NULL))
    );
    -- A run waits for one decision at a time.
    CREATE UNIQUE INDEX approvals_pending_thread ON approvals (thread_id) WHERE status = 'pending';
    CREATE INDEX approvals_user ON approvals (user_id, created_at DESC);
    CREATE INDEX approvals_conversation ON approvals (conversation_id);

    ALTER TABLE tickets
        ADD COLUMN approval_id bigint NOT NULL UNIQUE REFERENCES approvals,
        ALTER COLUMN approved_by SET NOT NULL,
        ALTER COLUMN created_by SET NOT NULL;

    ALTER TABLE user_memories
        ADD COLUMN approval_id bigint NOT NULL UNIQUE REFERENCES approvals,
        ADD COLUMN embedding vector NOT NULL,
        ADD COLUMN embedder_model text NOT NULL;
    CREATE INDEX user_memories_user ON user_memories (user_id);

    CREATE TABLE mcp_tokens (
        user_id text PRIMARY KEY,
        token_sha256 text NOT NULL UNIQUE,
        created_at timestamptz NOT NULL DEFAULT now()
    );
    """)


def downgrade() -> None:
    op.execute("""
    DROP TABLE mcp_tokens;
    DROP INDEX user_memories_user;
    ALTER TABLE user_memories
        DROP COLUMN embedder_model, DROP COLUMN embedding, DROP COLUMN approval_id;
    ALTER TABLE tickets
        ALTER COLUMN created_by DROP NOT NULL,
        ALTER COLUMN approved_by DROP NOT NULL,
        DROP COLUMN approval_id;
    DROP TABLE approvals;
    """)
