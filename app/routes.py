import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, EmailStr, Field, field_validator, model_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .models import AuditLog, AuthSession, Document, Profile, Subject, User, utcnow
from .security import (DUMMY_HASH, hash_password, hash_token, needs_rehash, new_token,
                       verify_password)

api = APIRouter(prefix="/api/v1")


# ---------------- dependencies ----------------
def get_db(request: Request):
    db = request.app.state.sessionmaker()
    try:
        yield db
    finally:
        db.close()


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@dataclass
class Auth:
    user: User
    session: AuthSession


def current_auth(request: Request, db: Session = Depends(get_db)) -> Auth:
    token = request.cookies.get(request.app.state.settings.cookie_name)
    sess = db.scalar(select(AuthSession).where(AuthSession.token_hash == hash_token(token))) if token else None
    if not sess or sess.revoked_at or _aware(sess.expires_at) <= utcnow():
        raise HTTPException(401, "Not authenticated")
    user = db.get(User, sess.user_id)
    if not user or not user.is_active:
        raise HTTPException(401, "Not authenticated")
    return Auth(user, sess)


def audit(db: Session, request: Request, action: str, user_id=None):
    db.add(AuditLog(user_id=user_id, action=action, ip=request.client.host if request.client else None))


# ---------------- schemas ----------------
class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    display_name: str | None = Field(default=None, max_length=80)

    @model_validator(mode="after")
    def _pw(self):
        if self.password.lower() == str(self.email).lower():
            raise ValueError("Password must not equal your email")
        return self


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(max_length=128)


class ProfilePatch(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=80)
    bio: str | None = Field(default=None, max_length=500)
    institution: str | None = Field(default=None, max_length=120)
    timezone: str | None = Field(default=None, max_length=64)
    theme: str | None = None

    @field_validator("theme")
    @classmethod
    def _theme(cls, v):
        if v is not None and v not in ("dark", "light", "system"):
            raise ValueError("theme must be dark, light or system")
        return v


class PasswordChange(BaseModel):
    current_password: str = Field(max_length=128)
    new_password: str = Field(min_length=10, max_length=128)


class PasswordConfirm(BaseModel):
    password: str = Field(max_length=128)


class SubjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    code: str | None = Field(default=None, max_length=30)


def user_out(db: Session, user: User) -> dict:
    p = db.scalar(select(Profile).where(Profile.user_id == user.id))
    return {"id": str(user.id), "email": user.email, "email_verified": user.email_verified,
            "created_at": user.created_at,
            "profile": {"display_name": p.display_name, "bio": p.bio, "institution": p.institution,
                        "timezone": p.timezone, "theme": p.theme} if p else None}


def start_session(db: Session, request: Request, response: Response, user: User):
    """Always issues a NEW token (prevents session fixation); only its hash is stored."""
    s = request.app.state.settings
    token = new_token()
    db.add(AuthSession(user_id=user.id, token_hash=hash_token(token),
                       expires_at=utcnow() + timedelta(hours=s.session_ttl_hours),
                       ip=request.client.host if request.client else None,
                       user_agent=(request.headers.get("user-agent") or "")[:300]))
    response.set_cookie(s.cookie_name, token, max_age=s.session_ttl_hours * 3600, httponly=True,
                        secure=s.cookie_secure, samesite="lax", path="/")


# ---------------- auth ----------------
@api.post("/auth/register", status_code=201)
def register(body: RegisterIn, request: Request, response: Response, db: Session = Depends(get_db)):
    email = str(body.email).lower()
    user = User(email=email, password_hash=hash_password(body.password))
    db.add(user)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "An account with this email already exists")
    db.add(Profile(user_id=user.id, display_name=body.display_name or email.split("@")[0]))
    audit(db, request, "register", user.id)
    start_session(db, request, response, user)
    db.commit()
    return user_out(db, user)


@api.post("/auth/login")
def login(body: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    email = str(body.email).lower()
    key = f"{request.client.host if request.client else '?'}|{email}"
    limiter = request.app.state.limiter
    if limiter.blocked(key):
        raise HTTPException(429, "Too many failed attempts. Try again later.")
    user = db.scalar(select(User).where(User.email == email))
    ok = verify_password(user.password_hash if user else DUMMY_HASH, body.password)
    if not (user and ok and user.is_active):
        limiter.fail(key)
        audit(db, request, "login_failed", user.id if user else None)
        db.commit()
        raise HTTPException(401, "Invalid email or password")   # same message for unknown email / wrong password
    limiter.clear(key)
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(body.password)
    user.last_login_at = utcnow()
    audit(db, request, "login", user.id)
    start_session(db, request, response, user)
    db.commit()
    return user_out(db, user)


@api.post("/auth/logout", status_code=204)
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    s = request.app.state.settings
    token = request.cookies.get(s.cookie_name)
    sess = db.scalar(select(AuthSession).where(AuthSession.token_hash == hash_token(token))) if token else None
    if sess and not sess.revoked_at:
        sess.revoked_at = utcnow()
        audit(db, request, "logout", sess.user_id)
        db.commit()
    response.delete_cookie(s.cookie_name, path="/")
    response.status_code = 204
    return response


@api.post("/auth/logout-all", status_code=204)
def logout_all(request: Request, response: Response, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    _revoke_sessions(db, a.user.id)
    audit(db, request, "logout_all", a.user.id)
    db.commit()
    response.delete_cookie(request.app.state.settings.cookie_name, path="/")
    response.status_code = 204
    return response


@api.get("/auth/me")
def me(a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    return user_out(db, a.user)


def _revoke_sessions(db: Session, user_id, keep=None):
    for s in db.scalars(select(AuthSession).where(AuthSession.user_id == user_id, AuthSession.revoked_at.is_(None))):
        if keep is None or s.id != keep:
            s.revoked_at = utcnow()


# ---------------- profile & account ----------------
@api.get("/profile")
def get_profile(a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    return user_out(db, a.user)["profile"]


@api.patch("/profile")
def patch_profile(body: ProfilePatch, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    p = db.scalar(select(Profile).where(Profile.user_id == a.user.id))
    for k, v in body.model_dump(exclude_unset=True).items():
        if v is not None or k in ("bio", "institution"):
            setattr(p, k, v)
    db.commit()
    return user_out(db, a.user)["profile"]


@api.post("/account/password", status_code=204)
def change_password(body: PasswordChange, request: Request, response: Response,
                    a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    if not verify_password(a.user.password_hash, body.current_password):
        raise HTTPException(403, "Current password is incorrect")
    a.user.password_hash = hash_password(body.new_password)
    _revoke_sessions(db, a.user.id, keep=a.session.id)   # every other device is signed out
    audit(db, request, "password_change", a.user.id)
    db.commit()
    response.status_code = 204
    return response


@api.delete("/account", status_code=204)
def delete_account(body: PasswordConfirm, request: Request, response: Response,
                   a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    if not verify_password(a.user.password_hash, body.password):
        raise HTTPException(403, "Password is incorrect")
    keys = list(db.scalars(select(Document.storage_key).where(Document.owner_id == a.user.id)))
    db.delete(a.user)               # FK ON DELETE CASCADE removes profile, sessions and all owned data
    db.flush()
    audit(db, request, "account_deleted", None)
    db.commit()
    for k in keys:                      # uploaded PDFs are deleted with the account
        request.app.state.storage.delete(k)
    response.delete_cookie(request.app.state.settings.cookie_name, path="/")
    response.status_code = 204
    return response


# ---------------- subjects: reference implementation of owner-scoped authorization ----------------
def owned_or_404(db: Session, model, obj_id: uuid.UUID, user: User):
    obj = db.scalar(select(model).where(model.id == obj_id, model.owner_id == user.id))
    if not obj:
        raise HTTPException(404, "Not found")       # 404, not 403: never reveal that another user's record exists
    return obj


@api.get("/subjects")
def list_subjects(limit: int = 50, offset: int = 0, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    rows = db.scalars(select(Subject).where(Subject.owner_id == a.user.id).order_by(Subject.created_at)
                      .limit(min(max(limit, 1), 100)).offset(max(offset, 0)))
    return [{"id": str(s.id), "name": s.name, "code": s.code} for s in rows]


@api.post("/subjects", status_code=201)
def create_subject(body: SubjectIn, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    s = Subject(owner_id=a.user.id, name=body.name.strip(), code=body.code)
    db.add(s)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "You already have a subject with this name")
    return {"id": str(s.id), "name": s.name, "code": s.code}


@api.delete("/subjects/{subject_id}", status_code=204)
def delete_subject(subject_id: uuid.UUID, response: Response, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    db.delete(owned_or_404(db, Subject, subject_id, a.user))
    db.commit()
    response.status_code = 204
    return response
