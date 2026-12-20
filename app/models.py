import uuid
from datetime import date, datetime, timezone

from sqlalchemy import (JSON, BigInteger, Boolean, CheckConstraint, Date, DateTime, Float,
                        ForeignKey, Integer, String, Text, UniqueConstraint, Uuid)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

JSONType = JSON().with_variant(JSONB(), "postgresql")
NullableJSON = JSON(none_as_null=True).with_variant(JSONB(none_as_null=True), "postgresql")   # None -> SQL NULL, not JSON null


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


def pk():
    return mapped_column(Uuid, primary_key=True, default=uuid.uuid4)


def fk(table: str, *, nullable=False, ondelete="CASCADE", **kw):
    # every foreign key is indexed (Postgres does not do this automatically)
    return mapped_column(Uuid, ForeignKey(f"{table}.id", ondelete=ondelete), nullable=nullable, index=True, **kw)


class TS:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


def one_of(col: str, values: tuple, name: str):
    return CheckConstraint(f"{col} IN ({', '.join(repr(v) for v in values)})", name=name)


# ---------------- identity ----------------
class User(TS, Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = pk()
    email: Mapped[str] = mapped_column(String(320), unique=True)   # stored lower-case
    password_hash: Mapped[str] = mapped_column(String(255))        # argon2id, never the password
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    email_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Profile(TS, Base):
    __tablename__ = "profiles"
    id: Mapped[uuid.UUID] = pk()
    user_id: Mapped[uuid.UUID] = fk("users", unique=True)
    display_name: Mapped[str] = mapped_column(String(80))
    bio: Mapped[str | None] = mapped_column(String(500))
    institution: Mapped[str | None] = mapped_column(String(120))
    timezone: Mapped[str] = mapped_column(String(64), default="UTC")
    theme: Mapped[str] = mapped_column(String(10), default="dark")
    __table_args__ = (one_of("theme", ("dark", "light", "system"), "ck_profiles_theme"),)


class AuthSession(Base):
    """Server-side session. Only the SHA-256 of the cookie token is stored."""
    __tablename__ = "sessions"
    id: Mapped[uuid.UUID] = pk()
    user_id: Mapped[uuid.UUID] = fk("users")
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ip: Mapped[str | None] = mapped_column(String(45))
    user_agent: Mapped[str | None] = mapped_column(String(300))


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[uuid.UUID] = pk()
    user_id: Mapped[uuid.UUID | None] = fk("users", nullable=True, ondelete="SET NULL")
    action: Mapped[str] = mapped_column(String(50), index=True)
    ip: Mapped[str | None] = mapped_column(String(45))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


# ---------------- learning data (all owner-scoped) ----------------
class Subject(TS, Base):
    __tablename__ = "subjects"
    id: Mapped[uuid.UUID] = pk()
    owner_id: Mapped[uuid.UUID] = fk("users")
    name: Mapped[str] = mapped_column(String(120))
    code: Mapped[str | None] = mapped_column(String(30))
    __table_args__ = (UniqueConstraint("owner_id", "name", name="uq_subjects_owner_name"),)


class Document(TS, Base):
    __tablename__ = "documents"
    id: Mapped[uuid.UUID] = pk()
    owner_id: Mapped[uuid.UUID] = fk("users")
    subject_id: Mapped[uuid.UUID | None] = fk("subjects", nullable=True, ondelete="SET NULL")
    filename: Mapped[str] = mapped_column(String(255))
    mime_type: Mapped[str] = mapped_column(String(100))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))
    storage_key: Mapped[str] = mapped_column(String(512))   # private object-store key, never a public URL
    status: Mapped[str] = mapped_column(String(12), default="uploaded")
    page_count: Mapped[int | None] = mapped_column(Integer)
    title: Mapped[str | None] = mapped_column(String(255))
    error: Mapped[str | None] = mapped_column(Text)               # why processing failed (shown to the user)
    summary: Mapped[str | None] = mapped_column(Text)
    summary_model: Mapped[str | None] = mapped_column(String(60))
    summary_pages: Mapped[list | None] = mapped_column(JSONType)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    progress: Mapped[int] = mapped_column(Integer, default=0)
    empty_pages: Mapped[int] = mapped_column(Integer, default=0)  # pages with no extractable text
    embedding_model: Mapped[str | None] = mapped_column(String(160))   # embedding space the chunks live in (provider:model:dim)
    __table_args__ = (UniqueConstraint("owner_id", "sha256", name="uq_documents_owner_sha"),
                      one_of("status", ("uploaded", "processing", "ready", "failed"), "ck_documents_status"),
                      CheckConstraint("size_bytes >= 0", name="ck_documents_size"))


class Conversation(TS, Base):
    __tablename__ = "conversations"
    id: Mapped[uuid.UUID] = pk()
    owner_id: Mapped[uuid.UUID] = fk("users")
    subject_id: Mapped[uuid.UUID | None] = fk("subjects", nullable=True, ondelete="SET NULL")
    title: Mapped[str] = mapped_column(String(200), default="New conversation")
    mode: Mapped[str] = mapped_column(String(10), default="tutor")
    __table_args__ = (one_of("mode", ("tutor", "cram", "code", "rag"), "ck_conversations_mode"),)


class Message(Base):
    __tablename__ = "messages"
    id: Mapped[uuid.UUID] = pk()
    conversation_id: Mapped[uuid.UUID] = fk("conversations")
    role: Mapped[str] = mapped_column(String(10))
    content: Mapped[str] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(String(60))
    token_count: Mapped[int | None] = mapped_column(Integer)
    citations: Mapped[list] = mapped_column(JSONType, default=list)   # built from retrieved chunks only
    status: Mapped[str] = mapped_column(String(10), default="complete")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    __table_args__ = (one_of("role", ("user", "assistant", "system"), "ck_messages_role"),
                      one_of("status", ("complete", "error"), "ck_messages_status"))


class Quiz(TS, Base):
    __tablename__ = "quizzes"
    id: Mapped[uuid.UUID] = pk()
    owner_id: Mapped[uuid.UUID] = fk("users")
    subject_id: Mapped[uuid.UUID | None] = fk("subjects", nullable=True, ondelete="SET NULL")
    topic: Mapped[str] = mapped_column(String(200))
    difficulty: Mapped[str | None] = mapped_column(String(40))
    questions: Mapped[list] = mapped_column(JSONType, default=list)
    score: Mapped[int | None] = mapped_column(Integer)
    total: Mapped[int | None] = mapped_column(Integer)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Note(TS, Base):
    __tablename__ = "notes"
    id: Mapped[uuid.UUID] = pk()
    owner_id: Mapped[uuid.UUID] = fk("users")
    subject_id: Mapped[uuid.UUID | None] = fk("subjects", nullable=True, ondelete="SET NULL")
    title: Mapped[str] = mapped_column(String(200))
    body: Mapped[str] = mapped_column(Text, default="")


class Flashcard(TS, Base):
    __tablename__ = "flashcards"
    id: Mapped[uuid.UUID] = pk()
    owner_id: Mapped[uuid.UUID] = fk("users")
    subject_id: Mapped[uuid.UUID | None] = fk("subjects", nullable=True, ondelete="SET NULL")
    document_id: Mapped[uuid.UUID | None] = fk("documents", nullable=True, ondelete="SET NULL")
    front: Mapped[str] = mapped_column(Text)
    back: Mapped[str] = mapped_column(Text)
    ease: Mapped[float] = mapped_column(Float, default=2.5)          # SM-2 fields, scheduler comes later
    interval_days: Mapped[int] = mapped_column(Integer, default=0)
    repetitions: Mapped[int] = mapped_column(Integer, default=0)
    due_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class StudyPlan(TS, Base):
    __tablename__ = "study_plans"
    id: Mapped[uuid.UUID] = pk()
    owner_id: Mapped[uuid.UUID] = fk("users")
    subject_id: Mapped[uuid.UUID | None] = fk("subjects", nullable=True, ondelete="SET NULL")
    title: Mapped[str] = mapped_column(String(200))
    goal: Mapped[str | None] = mapped_column(Text)
    starts_on: Mapped[date | None] = mapped_column(Date)
    ends_on: Mapped[date | None] = mapped_column(Date)
    tasks: Mapped[list] = mapped_column(JSONType, default=list)
    __table_args__ = (CheckConstraint("ends_on IS NULL OR starts_on IS NULL OR ends_on >= starts_on", name="ck_plans_dates"),)


class Achievement(Base):
    """Catalog of achievements (not user-owned)."""
    __tablename__ = "achievements"
    id: Mapped[uuid.UUID] = pk()
    code: Mapped[str] = mapped_column(String(50), unique=True)
    title: Mapped[str] = mapped_column(String(120))
    description: Mapped[str | None] = mapped_column(String(300))
    xp: Mapped[int] = mapped_column(Integer, default=0)


class UserAchievement(Base):
    __tablename__ = "user_achievements"
    id: Mapped[uuid.UUID] = pk()
    user_id: Mapped[uuid.UUID] = fk("users")
    achievement_id: Mapped[uuid.UUID] = fk("achievements")
    awarded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    __table_args__ = (UniqueConstraint("user_id", "achievement_id", name="uq_user_achievement"),)  # no duplicate awards


class StudyRoom(TS, Base):
    __tablename__ = "study_rooms"
    id: Mapped[uuid.UUID] = pk()
    owner_id: Mapped[uuid.UUID] = fk("users")
    name: Mapped[str] = mapped_column(String(120))
    visibility: Mapped[str] = mapped_column(String(10), default="private")
    __table_args__ = (one_of("visibility", ("public", "private"), "ck_rooms_visibility"),)


class RoomMember(Base):
    __tablename__ = "room_members"
    id: Mapped[uuid.UUID] = pk()
    room_id: Mapped[uuid.UUID] = fk("study_rooms")
    user_id: Mapped[uuid.UUID] = fk("users")
    role: Mapped[str] = mapped_column(String(10), default="member")
    joined_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    __table_args__ = (UniqueConstraint("room_id", "user_id", name="uq_room_member"),
                      one_of("role", ("owner", "member"), "ck_room_member_role"))


class DocumentPage(Base):
    __tablename__ = "document_pages"
    id: Mapped[uuid.UUID] = pk()
    document_id: Mapped[uuid.UUID] = fk("documents")
    page_number: Mapped[int] = mapped_column(Integer)          # 1-based, exactly as in the PDF
    text: Mapped[str] = mapped_column(Text, default="")
    char_count: Mapped[int] = mapped_column(Integer, default=0)
    __table_args__ = (UniqueConstraint("document_id", "page_number", name="uq_page_doc_num"),)


class DocumentChunk(Base):
    """A passage that lives on exactly one page, so every citation is page-accurate.
    Postgres+pgvector keeps vectors in the extra `embedding_vec` column (added by migration 0002);
    otherwise they are kept in `embedding` (JSON) and searched in Python."""
    __tablename__ = "document_chunks"
    id: Mapped[uuid.UUID] = pk()
    document_id: Mapped[uuid.UUID] = fk("documents")
    owner_id: Mapped[uuid.UUID] = fk("users")                  # denormalised: vector search is always owner-scoped
    chunk_index: Mapped[int] = mapped_column(Integer)
    page_number: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    token_estimate: Mapped[int] = mapped_column(Integer, default=0)
    embedding: Mapped[list | None] = mapped_column(NullableJSON)
    __table_args__ = (UniqueConstraint("document_id", "chunk_index", name="uq_chunk_doc_idx"),)


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"
    id: Mapped[uuid.UUID] = pk()
    document_id: Mapped[uuid.UUID] = fk("documents")
    kind: Mapped[str] = mapped_column(String(20), default="process")
    status: Mapped[str] = mapped_column(String(10), default="queued", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (one_of("status", ("queued", "running", "done", "failed"), "ck_jobs_status"),)


class ConversationDocument(Base):
    __tablename__ = "conversation_documents"
    id: Mapped[uuid.UUID] = pk()
    conversation_id: Mapped[uuid.UUID] = fk("conversations")
    document_id: Mapped[uuid.UUID] = fk("documents")
    __table_args__ = (UniqueConstraint("conversation_id", "document_id", name="uq_conv_doc"),)


class AIProviderProfile(TS, Base):
    """A user's own AI provider + API key. The key is stored encrypted and is never returned by the API."""
    __tablename__ = "ai_provider_profiles"
    id: Mapped[uuid.UUID] = pk()
    owner_id: Mapped[uuid.UUID] = fk("users")
    label: Mapped[str] = mapped_column(String(80))
    adapter: Mapped[str] = mapped_column(String(30))
    base_url: Mapped[str | None] = mapped_column(String(300))
    chat_model: Mapped[str | None] = mapped_column(String(120))
    embedding_model: Mapped[str | None] = mapped_column(String(120))
    key_ciphertext: Mapped[str | None] = mapped_column(Text)
    key_last4: Mapped[str | None] = mapped_column(String(4))
    is_default_chat: Mapped[bool] = mapped_column(Boolean, default=False)
    is_default_embedding: Mapped[bool] = mapped_column(Boolean, default=False)
    __table_args__ = (UniqueConstraint("owner_id", "label", name="uq_ai_profile_label"),)
