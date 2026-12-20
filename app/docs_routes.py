import hashlib
import os
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from . import jobs, providers, rag
from .models import Document, DocumentPage, Subject
from .routes import Auth, audit, current_auth, get_db, owned_or_404

router = APIRouter(prefix="/api/v1")
MB = 1024 * 1024


def doc_out(d: Document, full=False) -> dict:
    o = {"id": str(d.id), "title": d.title or d.filename, "filename": d.filename, "subject_id": str(d.subject_id) if d.subject_id else None,
         "status": d.status, "progress": d.progress, "error": d.error, "page_count": d.page_count, "chunk_count": d.chunk_count,
         "empty_pages": d.empty_pages, "size_bytes": d.size_bytes, "created_at": d.created_at, "processed_at": d.processed_at,
         "has_summary": bool(d.summary)}
    if full:
        o.update(summary=d.summary, summary_model=d.summary_model, summary_pages=d.summary_pages)
    return o


def _read_limited(f: UploadFile, limit: int):
    buf = bytearray()
    while True:
        part = f.file.read(1024 * 1024)
        if not part:
            return bytes(buf)
        buf += part
        if len(buf) > limit:
            return None


@router.post("/documents")
def upload(request: Request, files: list[UploadFile] = File(...), subject_id: uuid.UUID | None = Form(None),
           a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    s, storage = request.app.state.settings, request.app.state.storage
    if len(files) > s.max_files_per_upload:
        raise HTTPException(400, f"Upload at most {s.max_files_per_upload} files at a time")
    if subject_id:
        owned_or_404(db, Subject, subject_id, a.user)
    results = []
    for f in files:
        name = os.path.basename((f.filename or "document.pdf").replace("\\", "/"))[:255] or "document.pdf"
        data = _read_limited(f, s.max_upload_mb * MB)
        if data is None:
            results.append({"filename": name, "status": "rejected", "error": f"File is larger than {s.max_upload_mb} MB"})
        elif not data:
            results.append({"filename": name, "status": "rejected", "error": "File is empty"})
        elif not data.startswith(b"%PDF-"):                      # content sniffing: the extension/content-type is not trusted
            results.append({"filename": name, "status": "rejected", "error": "Not a PDF file"})
        else:
            sha = hashlib.sha256(data).hexdigest()
            dup = db.scalar(select(Document).where(Document.owner_id == a.user.id, Document.sha256 == sha))
            if dup:
                results.append({"filename": name, "status": "duplicate", "document": doc_out(dup)})
                continue
            did = uuid.uuid4()
            doc = Document(id=did, owner_id=a.user.id, subject_id=subject_id, filename=name, title=os.path.splitext(name)[0][:255],
                           mime_type="application/pdf", size_bytes=len(data), sha256=sha, storage_key=f"{a.user.id}/{did}.pdf",
                           status="uploaded", progress=0)
            storage.put(doc.storage_key, data)
            try:
                db.add(doc)
                jobs.enqueue(db, doc)
                audit(db, request, "document_upload", a.user.id)
                db.commit()
            except Exception:
                db.rollback()
                storage.delete(doc.storage_key)
                raise
            results.append({"filename": name, "status": "accepted", "document": doc_out(doc)})
    return {"results": results}


@router.get("/documents")
def list_documents(q: str | None = None, subject_id: uuid.UUID | None = None, status: str | None = None,
                   sort: str = "created_at", order: str = "desc", limit: int = 50, offset: int = 0,
                   a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    cond = [Document.owner_id == a.user.id]
    if q:
        like = f"%{q.strip().lower().replace('%', '').replace('_', '')}%"
        cond.append(or_(func.lower(Document.title).like(like), func.lower(Document.filename).like(like)))
    if subject_id:
        cond.append(Document.subject_id == subject_id)
    if status:
        cond.append(Document.status == status)
    col = {"created_at": Document.created_at, "title": func.lower(Document.title), "size": Document.size_bytes}.get(sort, Document.created_at)
    rows = db.scalars(select(Document).where(*cond).order_by(col.asc() if order == "asc" else col.desc())
                      .limit(min(max(limit, 1), 100)).offset(max(offset, 0)))
    return {"total": db.scalar(select(func.count()).select_from(Document).where(*cond)), "items": [doc_out(d) for d in rows]}


@router.get("/documents/{doc_id}")
def get_document(doc_id: uuid.UUID, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    return doc_out(owned_or_404(db, Document, doc_id, a.user), full=True)


class DocPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=255)
    subject_id: uuid.UUID | None = None


@router.patch("/documents/{doc_id}")
def patch_document(doc_id: uuid.UUID, body: DocPatch, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    d = owned_or_404(db, Document, doc_id, a.user)
    if body.title is not None:
        d.title = body.title.strip()
    if "subject_id" in body.model_fields_set:
        if body.subject_id:
            owned_or_404(db, Subject, body.subject_id, a.user)
        d.subject_id = body.subject_id
    db.commit()
    return doc_out(d)


@router.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: uuid.UUID, request: Request, response: Response, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    d = owned_or_404(db, Document, doc_id, a.user)
    key = d.storage_key
    db.delete(d)                                                # pages, chunks, jobs, conversation links cascade in the DB
    audit(db, request, "document_delete", a.user.id)
    db.commit()
    request.app.state.storage.delete(key)
    response.status_code = 204
    return response


@router.post("/documents/{doc_id}/reprocess", status_code=202)
def reprocess(doc_id: uuid.UUID, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    d = owned_or_404(db, Document, doc_id, a.user)
    if d.status in ("uploaded", "processing"):
        raise HTTPException(409, "This document is already queued or processing")
    d.status, d.progress, d.error = "uploaded", 0, None
    jobs.enqueue(db, d)
    db.commit()
    return doc_out(d)


@router.get("/documents/{doc_id}/file")
def download(doc_id: uuid.UUID, request: Request, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    d = owned_or_404(db, Document, doc_id, a.user)
    return FileResponse(request.app.state.storage.path(d.storage_key), media_type="application/pdf", filename=d.filename,
                        content_disposition_type="inline", headers={"Cache-Control": "private, no-store"})


@router.get("/documents/{doc_id}/pages/{page}")
def get_page(doc_id: uuid.UUID, page: int, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    owned_or_404(db, Document, doc_id, a.user)
    p = db.scalar(select(DocumentPage).where(DocumentPage.document_id == doc_id, DocumentPage.page_number == page))
    if not p:
        raise HTTPException(404, "Not found")
    return {"document_id": str(doc_id), "page": p.page_number, "text": p.text, "empty": not p.text}


@router.post("/documents/{doc_id}/summary")
def summary(doc_id: uuid.UUID, request: Request, refresh: bool = False, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    d = owned_or_404(db, Document, doc_id, a.user)
    if d.status != "ready":
        raise HTTPException(409, f"The document is {d.status}; a summary needs a processed document")
    if not d.summary or refresh:
        try:
            d.summary, d.summary_model, d.summary_pages = rag.summarize(request.app, d.id, chat=providers.resolve(request.app, db, a.user.id).chat)
        except Exception as e:
            raise HTTPException(502, f"The summary could not be generated: {e}")
        db.commit()
    return {"summary": d.summary, "model": d.summary_model, "pages_used": d.summary_pages}


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    document_ids: list[uuid.UUID] | None = None
    limit: int = Field(default=10, ge=1, le=20)


@router.post("/search")
def search(body: SearchIn, request: Request, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    q = select(Document.id, Document.title, Document.embedding_model).where(Document.owner_id == a.user.id, Document.status == "ready")
    if body.document_ids:
        q = q.where(Document.id.in_(body.document_ids))
    try:
        res = providers.resolve(request.app, db, a.user.id)
        ids, skipped = rag.usable_docs(db.execute(q).all(), res.embedder.label)
        hits = rag.retrieve(request.app, a.user.id, ids, body.query, k=body.limit, emb=res.embedder)
    except Exception as e:
        raise HTTPException(502, f"Search failed: {e}")
    return {"skipped_documents": skipped, "results": [{"document_id": str(h["document_id"]), "title": h["title"], "page": h["page"], "score": round(h["score"], 3),
                         "snippet": h["text"][:300], "chunk_id": str(h["id"])} for h in hits]}


@router.get("/ai/status")
def ai_status(request: Request, a: Auth = Depends(current_auth), db: Session = Depends(get_db)):
    app = request.app
    try:
        r = providers.resolve(app, db, a.user.id)
    except Exception as e:
        raise HTTPException(502, str(e))
    return {"embeddings": r.embedder.name, "embedding_space": r.embedder.label, "embeddings_source": r.embed_source,
            "chat": getattr(r.chat, "name", "unknown"), "chat_source": r.chat_source,
            "semantic_search": bool(r.embedder.semantic), "vector_store": "pgvector" if jobs.pgvector_enabled(app) else "python-fallback",
            "note": None if r.embedder.semantic else "Local mode: keyword-style search and extractive answers. Add an AI provider in Settings for a language model."}
