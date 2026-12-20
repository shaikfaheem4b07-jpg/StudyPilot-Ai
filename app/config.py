from functools import lru_cache
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "sqlite:///./studypilot.db"
    cookie_name: str = "sp_session"
    cookie_secure: bool = True          # keep True in production (HTTPS only)
    session_ttl_hours: int = 336        # absolute session lifetime (14 days)
    cors_origins: list[str] = ["http://localhost:5173"]
    login_max_attempts: int = 5
    login_window_seconds: int = 900
    # --- documents / RAG ---
    storage_dir: str = "./storage"          # private; swap LocalStorage for S3 later
    max_upload_mb: int = 25
    max_pages: int = 500
    max_files_per_upload: int = 10
    chunk_chars: int = 1000
    chunk_overlap: int = 150
    top_k: int = 6
    candidates: int = 40
    min_relevance: float = 0.12             # cosine gate; tune per embedding provider
    history_turns: int = 6
    max_answer_tokens: int = 1024
    use_pgvector: bool | None = None        # None = auto-detect
    job_runner: str = "thread"              # thread | manual (tests) | external (python -m app.worker)
    job_poll_seconds: float = 1.0
    stale_job_minutes: int = 15
    # --- AI provider (server-side only; never sent to the browser) ---
    ai_provider: str = "local"              # local | openai_compatible | anthropic | gemini
    ai_api_key: str = ""
    ai_base_url: str = ""
    ai_chat_model: str = ""
    ai_embedding_model: str = ""
    encryption_keys: str = ""               # Fernet keys, comma separated (first encrypts, all decrypt)
    allow_private_provider_urls: bool = False   # True only for local Ollama / LM Studio in development

    @field_validator("database_url")
    @classmethod
    def _use_psycopg3(cls, v: str) -> str:
        # Hosts (Render, Railway, Neon...) hand out postgres:// or postgresql:// URLs; this app needs the psycopg3 driver.
        for old in ("postgres://", "postgresql://"):
            if v.startswith(old):
                return "postgresql+psycopg://" + v[len(old):]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
