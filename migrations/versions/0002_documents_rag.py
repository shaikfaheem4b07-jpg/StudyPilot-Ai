"""documents, pages, chunks, jobs, conversation scope, message citations (+ pgvector when available)

Revision ID: 0002
Revises: 0001
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision, down_revision, branch_labels, depends_on = "0002", "0001", None, None
JSONT = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def _id():
    return sa.Column("id", sa.Uuid(), primary_key=True)


def _fk(name, table, ondelete="CASCADE", nullable=False):
    return sa.Column(name, sa.Uuid(), sa.ForeignKey(f"{table}.id", ondelete=ondelete), nullable=nullable, index=True)


def upgrade() -> None:
    bind = op.get_bind()
    with op.batch_alter_table("documents") as b:
        for c in (sa.Column("title", sa.String(255)), sa.Column("error", sa.Text()), sa.Column("summary", sa.Text()),
                  sa.Column("summary_model", sa.String(60)), sa.Column("summary_pages", JSONT),
                  sa.Column("processed_at", sa.DateTime(timezone=True)),
                  sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0"),
                  sa.Column("progress", sa.Integer(), nullable=False, server_default="0"),
                  sa.Column("empty_pages", sa.Integer(), nullable=False, server_default="0")):
            b.add_column(c)
    with op.batch_alter_table("messages") as b:
        b.add_column(sa.Column("citations", JSONT, nullable=False, server_default=sa.text("'[]'")))
        b.add_column(sa.Column("status", sa.String(10), nullable=False, server_default="complete"))
        b.create_check_constraint("ck_messages_status", "status IN ('complete', 'error')")
    op.create_table("document_pages", _id(), _fk("document_id", "documents"),
                    sa.Column("page_number", sa.Integer(), nullable=False), sa.Column("text", sa.Text(), nullable=False),
                    sa.Column("char_count", sa.Integer(), nullable=False), sa.UniqueConstraint("document_id", "page_number", name="uq_page_doc_num"))
    op.create_table("document_chunks", _id(), _fk("document_id", "documents"), _fk("owner_id", "users"),
                    sa.Column("chunk_index", sa.Integer(), nullable=False), sa.Column("page_number", sa.Integer(), nullable=False),
                    sa.Column("text", sa.Text(), nullable=False), sa.Column("token_estimate", sa.Integer(), nullable=False),
                    sa.Column("embedding", JSONT), sa.UniqueConstraint("document_id", "chunk_index", name="uq_chunk_doc_idx"))
    op.create_table("processing_jobs", _id(), _fk("document_id", "documents"), sa.Column("kind", sa.String(20), nullable=False),
                    sa.Column("status", sa.String(10), nullable=False, index=True), sa.Column("attempts", sa.Integer(), nullable=False),
                    sa.Column("error", sa.Text()), sa.Column("locked_at", sa.DateTime(timezone=True)),
                    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("finished_at", sa.DateTime(timezone=True)),
                    sa.CheckConstraint("status IN ('queued', 'running', 'done', 'failed')", name="ck_jobs_status"))
    op.create_table("conversation_documents", _id(), _fk("conversation_id", "conversations"), _fk("document_id", "documents"),
                    sa.UniqueConstraint("conversation_id", "document_id", name="uq_conv_doc"))
    if bind.dialect.name == "postgresql" and bind.execute(sa.text("select 1 from pg_available_extensions where name='vector'")).scalar():
        try:                                                    # pgvector where available; otherwise JSON + Python search
            with bind.begin_nested():
                bind.execute(sa.text("CREATE EXTENSION IF NOT EXISTS vector"))
                bind.execute(sa.text("ALTER TABLE document_chunks ADD COLUMN embedding_vec vector(768)"))
                bind.execute(sa.text("CREATE INDEX ix_document_chunks_vec ON document_chunks USING hnsw (embedding_vec vector_cosine_ops)"))
        except Exception:
            pass


def downgrade() -> None:
    for t in ("conversation_documents", "processing_jobs", "document_chunks", "document_pages"):
        op.drop_table(t)
    with op.batch_alter_table("messages") as b:
        b.drop_constraint("ck_messages_status", type_="check")
        b.drop_column("status")
        b.drop_column("citations")
    with op.batch_alter_table("documents") as b:
        for c in ("empty_pages", "progress", "chunk_count", "processed_at", "summary_pages", "summary_model", "summary", "error", "title"):
            b.drop_column(c)
