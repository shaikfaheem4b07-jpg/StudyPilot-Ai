import time
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, SecretStr, model_validator
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import crypto, jobs, netguard, providers
from .ai import ADAPTERS, PRESETS, ProviderError
from .models import AIProviderProfile
from .routes import Auth, audit, current_auth, get_db, owned_or_404

router = APIRouter(prefix="/api/v1/ai")
Adapter = Literal["openai_compatible", "anthropic", "gemini"]


class ProfileIn(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    adapter: Adapter
    base_url: str | None = Field(default=None, max_length=300)
    chat_model: str | None = Field(default=None, max_length=120)
    embedding_model: str | None = Field(default=None, max_length=120)
    api_key: SecretStr | None = None
    is_default_chat: bool = False
    is_default_embedding: bool = False


class ProfilePatch(BaseModel):
    label: str | None = Field(default=None, min_length=1, max_length=80)
    base_url: str | None = Field(default=None, max_length=300)
    chat_model: str | None = Field(default=None, max_length=120)
    embedding_model: str | None = Field(default=None, max_length=120)
    api_key: SecretStr | None = None
    is_default_chat: bool | None = None
    is_default_embedding: bool | None = None


def out(p: AIProviderProfile) -> dict:                 # the key (and its ciphertext) are never serialised
    return {"id": str(p.id), "label": p.label, "adapter": p.adapter, "base_url": p.base_url, "chat_model": p.chat_model,
            "embedding_model": p.embedding_model, "has_key": bool(p.key_ciphertext), "key_last4": p.key_last4,
            "is_default_chat": p.is_default_chat, "is_default_embedding": p.is_default_embedding, "created_at": p.created_at}


def _validate(app, adapter, base_url, chat_model, embedding_model, defaults):
    if adapter == "anthropic" and embedding_model:
        raise HTTPException(400, "Anthropic has no embeddings API. Use a different profile for embeddings.")
    if adapter == "openai_compatible" and not base_url:
        raise HTTPException(400, "OpenAI-compatible providers need a base URL (for example https://api.openai.com/v1)")
    if not chat_model and not embedding_model:
        raise HTTPException(400, "Set a chat model, an embedding model, or both")
    if defaults[0] and not chat_model or defaults[1] and not embedding_model:
        raise HTTPException(400, "A default needs the matching model to be set")
    if base_url:
        try:
            return netguard.check_url(base_url, app.state.settings.allow_private_provider_urls)
        except ValueError as e:
            raise HTTPException(400, str(e))
    return None


def _encrypt(app, key: SecretStr):
    k = key.get_secret_value().strip()
    try:
        return crypto.encrypt(app, k), (k[-4:] if len(k) >= 8 else "****")
    except crypto.NoEncryptionKey:
        raise HTTPException(503, "The server has no ENCRYPTION_KEYS configured, so API keys cannot be stored safely. Ask the administrator.")


def _set_defaults(db, owner_id, p):
    if p.is_default_chat:
        db.execute(update(AIProviderProfile).where(AIProviderProfile.owner_id == owner_id, AIProviderProfile.id != p.id).values(is_default_chat=False))
    if p.is_default_embedding:
        db.execute(update(AIProviderProfile).where(AIProviderProfile.owner_id == owner_id, AIProviderProfile.id != p.id).values(is_default_embedding=False))


@router.get("/adapters")
def adapters(request: Request, a: Auth = Depends(current_auth)):
    return {"adapters": ADAPTERS, "presets": PRESETS, "dimensions": 768,
            "encryption_configured": bool(request.app.state.settings.encryption_keys.strip()),
            "note": "Base URLs and embedding support are starting points; check your provider's documentation."}


@router.post("/profiles", status_code=201)
def create(body: ProfileIn, request: Request, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    app = request.app
    base = _validate(app, body.adapter, body.base_url, body.chat_model, body.embedding_model, (body.is_default_chat, body.is_default_embedding))
    ct, last4 = _encrypt(app, body.api_key) if body.api_key and body.api_key.get_secret_value().strip() else (None, None)
    p = AIProviderProfile(owner_id=a.user.id, label=body.label.strip(), adapter=body.adapter, base_url=base, chat_model=body.chat_model,
                          embedding_model=body.embedding_model, key_ciphertext=ct, key_last4=last4,
                          is_default_chat=body.is_default_chat, is_default_embedding=body.is_default_embedding)
    db.add(p)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "You already have a provider profile with this label")
    _set_defaults(db, a.user.id, p)
    audit(db, request, "ai_profile_create", a.user.id)
    db.commit()
    return out(p)


@router.get("/profiles")
def list_(a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    return [out(p) for p in db.scalars(select(AIProviderProfile).where(AIProviderProfile.owner_id == a.user.id).order_by(AIProviderProfile.created_at))]


@router.patch("/profiles/{pid}")
def patch(pid: uuid.UUID, body: ProfilePatch, request: Request, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    p = owned_or_404(db, AIProviderProfile, pid, a.user)
    f = body.model_fields_set
    new = dict(base_url=body.base_url if "base_url" in f else p.base_url, chat_model=body.chat_model if "chat_model" in f else p.chat_model,
               embedding_model=body.embedding_model if "embedding_model" in f else p.embedding_model)
    dc = body.is_default_chat if body.is_default_chat is not None else p.is_default_chat
    de = body.is_default_embedding if body.is_default_embedding is not None else p.is_default_embedding
    p.base_url = _validate(request.app, p.adapter, new["base_url"], new["chat_model"], new["embedding_model"], (dc, de))
    p.chat_model, p.embedding_model, p.is_default_chat, p.is_default_embedding = new["chat_model"], new["embedding_model"], dc, de
    if body.label:
        p.label = body.label.strip()
    if body.api_key and body.api_key.get_secret_value().strip():          # key rotation
        p.key_ciphertext, p.key_last4 = _encrypt(request.app, body.api_key)
    _set_defaults(db, a.user.id, p)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "You already have a provider profile with this label")
    return out(p)


@router.delete("/profiles/{pid}", status_code=204)
def delete(pid: uuid.UUID, response: Response, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    db.delete(owned_or_404(db, AIProviderProfile, pid, a.user))
    db.commit()
    response.status_code = 204
    return response


def _safe(e):
    return str(e) if isinstance(e, ProviderError) else f"Unexpected error ({type(e).__name__})"


@router.post("/profiles/{pid}/test")
def test(pid: uuid.UUID, request: Request, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    p = owned_or_404(db, AIProviderProfile, pid, a.user)
    res = {"chat": {"skipped": True}, "embedding": {"skipped": True}}
    try:
        ad = providers.adapter_for(request.app, p)
    except Exception as e:
        err = {"ok": False, "error": _safe(e)}
        return {"chat": err if p.chat_model else res["chat"], "embedding": err if p.embedding_model else res["embedding"]}
    if p.chat_model:
        t0 = time.monotonic()
        try:
            sample = "".join(ad.stream("Reply with the single word OK.", [{"role": "user", "content": "ping"}], max_tokens=16)).strip()
            res["chat"] = {"ok": bool(sample), "latency_ms": int((time.monotonic() - t0) * 1000), "sample": sample[:60],
                           **({} if sample else {"error": "The model returned an empty reply"})}
        except Exception as e:
            res["chat"] = {"ok": False, "error": _safe(e)}
    if p.embedding_model:
        t0 = time.monotonic()
        try:
            v = ad.embed(["test"], "query")
            res["embedding"] = {"ok": True, "dim": len(v[0]), "latency_ms": int((time.monotonic() - t0) * 1000), "space": ad.label}
        except Exception as e:
            res["embedding"] = {"ok": False, "error": _safe(e)}
    return res
