"""Pick the AI provider for a user: their own profile, else the deployment default, else local mode."""
from dataclasses import dataclass

from sqlalchemy import select

from . import crypto, netguard
from .ai import ProviderError, make_adapter
from .models import AIProviderProfile


@dataclass
class Resolved:
    chat: object
    embedder: object
    chat_source: str
    embed_source: str


def adapter_for(app, p: AIProviderProfile):
    s = app.state.settings
    try:
        key = crypto.decrypt(app, p.key_ciphertext) if p.key_ciphertext else ""
        base = netguard.check_url(p.base_url, s.allow_private_provider_urls) if p.base_url else None   # re-checked on every use
    except crypto.NoEncryptionKey:
        raise ProviderError("The server has no ENCRYPTION_KEYS configured, so saved API keys cannot be used") from None
    except ValueError as e:
        raise ProviderError(str(e)) from None
    if p.adapter == "openai_compatible" and not base:
        raise ProviderError("This provider needs a base URL")
    factory = getattr(app.state, "http_factory", None)
    return make_adapter(p.adapter, key, base, p.chat_model, p.embedding_model, factory() if factory else None)


def resolve(app, db, user_id) -> Resolved:
    s = app.state.settings
    dep = "deployment" if s.ai_provider != "local" else "local"
    chat, emb, cs, es = app.state.chat, app.state.embedder, dep, dep
    pc = db.scalar(select(AIProviderProfile).where(AIProviderProfile.owner_id == user_id, AIProviderProfile.is_default_chat.is_(True)))
    if pc:
        chat, cs = adapter_for(app, pc), f"profile:{pc.label}"
    pe = db.scalar(select(AIProviderProfile).where(AIProviderProfile.owner_id == user_id, AIProviderProfile.is_default_embedding.is_(True)))
    if pe:
        emb, es = adapter_for(app, pe), f"profile:{pe.label}"
    return Resolved(chat, emb, cs, es)
