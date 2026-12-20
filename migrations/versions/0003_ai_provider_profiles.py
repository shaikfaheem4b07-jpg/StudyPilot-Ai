"""per-user AI provider profiles (encrypted keys) + embedding space on documents

Revision ID: 0003
Revises: 0002
"""
import sqlalchemy as sa
from alembic import op

revision, down_revision, branch_labels, depends_on = "0003", "0002", None, None


def upgrade() -> None:
    op.create_table("ai_provider_profiles", sa.Column("id", sa.Uuid(), primary_key=True),
                    sa.Column("owner_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
                    sa.Column("label", sa.String(80), nullable=False), sa.Column("adapter", sa.String(30), nullable=False),
                    sa.Column("base_url", sa.String(300)), sa.Column("chat_model", sa.String(120)), sa.Column("embedding_model", sa.String(120)),
                    sa.Column("key_ciphertext", sa.Text()), sa.Column("key_last4", sa.String(4)),
                    sa.Column("is_default_chat", sa.Boolean(), nullable=False), sa.Column("is_default_embedding", sa.Boolean(), nullable=False),
                    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
                    sa.UniqueConstraint("owner_id", "label", name="uq_ai_profile_label"))
    with op.batch_alter_table("documents") as b:
        b.add_column(sa.Column("embedding_model", sa.String(160)))
    op.execute("UPDATE documents SET embedding_model = 'local-hash:768' WHERE status = 'ready'")   # everything so far used the local embedder


def downgrade() -> None:
    with op.batch_alter_table("documents") as b:
        b.drop_column("embedding_model")
    op.drop_table("ai_provider_profiles")
