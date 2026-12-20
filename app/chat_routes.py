import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import providers, rag
from .models import Conversation, ConversationDocument, Document, Message
from .routes import Auth, current_auth, get_db, owned_or_404

router = APIRouter(prefix="/api/v1/chat")


class ConvIn(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    document_ids: list[uuid.UUID] = Field(min_length=1, max_length=20)


class ConvPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    document_ids: list[uuid.UUID] | None = Field(default=None, min_length=1, max_length=20)


class MsgIn(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    stream: bool = False


def _owned_ready_docs(db, user, ids, require_ready=True):
    ids = list(dict.fromkeys(ids))
    docs = list(db.scalars(select(Document).where(Document.owner_id == user.id, Document.id.in_(ids))))
    if len(docs) != len(ids):
        raise HTTPException(404, "Not found")                    # includes other users' documents: indistinguishable from missing
    bad = [d.title or d.filename for d in docs if d.status != "ready"]
    if require_ready and bad:
        raise HTTPException(409, "These documents are not ready to chat with: " + ", ".join(bad))
    return docs


def _conv_out(db, c, messages=False):
    docs = db.execute(select(Document.id, Document.title, Document.filename, Document.status).join(
        ConversationDocument, ConversationDocument.document_id == Document.id).where(ConversationDocument.conversation_id == c.id)).all()
    o = {"id": str(c.id), "title": c.title, "created_at": c.created_at, "updated_at": c.updated_at,
         "documents": [{"id": str(i), "title": t or f, "status": st} for i, t, f, st in docs]}
    if messages:
        o["messages"] = [{"id": str(m.id), "role": m.role, "content": m.content, "citations": m.citations, "status": m.status,
                          "created_at": m.created_at} for m in db.scalars(select(Message).where(
                              Message.conversation_id == c.id).order_by(Message.created_at))]
    return o


@router.post("/conversations", status_code=201)
def create(body: ConvIn, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    docs = _owned_ready_docs(db, a.user, body.document_ids)
    c = Conversation(owner_id=a.user.id, title=(body.title or "New conversation").strip(), mode="rag")
    db.add(c)
    db.flush()
    db.add_all(ConversationDocument(conversation_id=c.id, document_id=d.id) for d in docs)
    db.commit()
    return _conv_out(db, c)


@router.get("/conversations")
def list_(limit: int = 30, offset: int = 0, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    rows = db.scalars(select(Conversation).where(Conversation.owner_id == a.user.id).order_by(Conversation.updated_at.desc())
                      .limit(min(max(limit, 1), 100)).offset(max(offset, 0)))
    return {"total": db.scalar(select(func.count()).select_from(Conversation).where(Conversation.owner_id == a.user.id)),
            "items": [_conv_out(db, c) for c in rows]}


@router.get("/conversations/{cid}")
def get(cid: uuid.UUID, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    return _conv_out(db, owned_or_404(db, Conversation, cid, a.user), messages=True)


@router.patch("/conversations/{cid}")
def patch(cid: uuid.UUID, body: ConvPatch, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    c = owned_or_404(db, Conversation, cid, a.user)
    if body.title:
        c.title = body.title.strip()
    if body.document_ids:
        docs = _owned_ready_docs(db, a.user, body.document_ids)
        db.query(ConversationDocument).filter(ConversationDocument.conversation_id == c.id).delete()
        db.add_all(ConversationDocument(conversation_id=c.id, document_id=d.id) for d in docs)
    db.commit()
    return _conv_out(db, c)


@router.delete("/conversations/{cid}", status_code=204)
def delete(cid: uuid.UUID, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    db.delete(owned_or_404(db, Conversation, cid, a.user))      # messages + document links cascade
    db.commit()


def _sse(events):
    try:
        for e in events:
            yield f"event: {e['event']}\ndata: {json.dumps(e['data'], default=str)}\n\n"
    except Exception as ex:
        yield f"event: error\ndata: {json.dumps({'message': f'Unexpected error: {type(ex).__name__}'})}\n\n"


@router.post("/conversations/{cid}/messages")
def send(cid: uuid.UUID, body: MsgIn, request: Request, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    c = owned_or_404(db, Conversation, cid, a.user)
    rows = db.execute(select(Document.id, Document.title, Document.embedding_model).join(ConversationDocument, ConversationDocument.document_id == Document.id).where(
        ConversationDocument.conversation_id == c.id, Document.owner_id == a.user.id, Document.status == "ready")).all()
    if not rows:
        raise HTTPException(409, "This conversation has no processed documents left")
    try:
        res = providers.resolve(request.app, db, a.user.id)
    except Exception as e:
        raise HTTPException(502, str(e))
    ready, skipped = rag.usable_docs(rows, res.embedder.label)
    if not ready:
        raise HTTPException(409, "These documents were indexed with a different embedding model than your current one (" + ", ".join(skipped)
                            + "). Re-process them (POST /documents/{id}/reprocess) or switch your embedding provider back.")
    n = request.app.state.settings.history_turns * 2
    history = list(reversed(list(db.scalars(select(Message).where(Message.conversation_id == c.id, Message.status == "complete")
                                            .order_by(Message.created_at.desc()).limit(n)))))
    db.add(Message(conversation_id=c.id, role="user", content=body.content.strip()))
    if c.title == "New conversation":
        c.title = body.content.strip()[:60]
    c.updated_at = rag.utcnow()
    db.commit()
    events = rag.run_chat(request.app, a.user.id, c.id, ready, body.content.strip(), history, chat=res.chat, emb=res.embedder, skipped=skipped)
    if body.stream:
        return StreamingResponse(_sse(events), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
    out = list(events)
    last = out[-1]
    if last["event"] == "error":
        raise HTTPException(502, last["data"]["message"])
    return {**last["data"], "sources": out[0]["data"]["sources"]}
