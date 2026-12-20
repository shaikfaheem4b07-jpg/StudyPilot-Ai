"""DB-backed job queue + document processing. Run inline (tests), in a thread, or as `python -m app.worker`."""
import threading
from datetime import timedelta

from sqlalchemy import delete, select, text, update

from . import providers
from .ai import DIM, ProviderError
from .models import Document, DocumentChunk, DocumentPage, ProcessingJob, utcnow
from .pdf import ProcessingError, chunk_page, extract_pages


def pgvector_enabled(app) -> bool:
    if app.state.pgvector is None:
        s, ok = app.state.settings, False
        if app.state.engine.dialect.name == "postgresql" and s.use_pgvector is not False:
            with app.state.engine.connect() as c:
                ok = bool(c.execute(text("select 1 from information_schema.columns where table_name='document_chunks' "
                                         "and column_name='embedding_vec'")).scalar())
        app.state.pgvector = ok
    return app.state.pgvector


def vec_literal(v) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"      # numbers only: safe to embed in SQL


def enqueue(db, doc):
    db.add(ProcessingJob(document_id=doc.id, kind="process", status="queued"))


def claim(app):
    s = app.state.settings
    with app.state.sessionmaker() as db:
        db.execute(update(ProcessingJob).where(ProcessingJob.status == "running",
                   ProcessingJob.locked_at < utcnow() - timedelta(minutes=s.stale_job_minutes)).values(status="queued"))
        job = db.scalar(select(ProcessingJob).where(ProcessingJob.status == "queued")
                        .order_by(ProcessingJob.created_at).limit(1).with_for_update(skip_locked=True))
        if not job:
            db.commit()
            return None
        job.status, job.locked_at, job.attempts = "running", utcnow(), job.attempts + 1
        db.commit()
        return job.id, job.document_id


def process_document(app, doc_id):
    s, SM = app.state.settings, app.state.sessionmaker

    def setp(**kw):
        with SM() as db:
            db.execute(update(Document).where(Document.id == doc_id).values(**kw))
            db.commit()

    with SM() as db:
        doc = db.get(Document, doc_id)
        if not doc:
            return
        key, owner = doc.storage_key, doc.owner_id
        emb = providers.resolve(app, db, owner).embedder          # the document owner's own provider/key
    setp(status="processing", progress=5, error=None)
    data = app.state.storage.read(key)
    pages = extract_pages(data, s.max_pages, lambda f: setp(progress=5 + int(f * 35)))
    setp(progress=45)
    chunks, idx = [], 0
    for pno, t in enumerate(pages, 1):
        for c in chunk_page(t, s.chunk_chars, s.chunk_overlap):
            chunks.append((idx, pno, c))
            idx += 1
    vecs = []
    for i in range(0, len(chunks), 64):                       # embed in batches; a provider failure fails the document
        vecs += emb.embed([c[2] for c in chunks[i:i + 64]], "document")
        setp(progress=45 + int(50 * (i + 64) / max(1, len(chunks))) if i + 64 < len(chunks) else 95)
    if any(len(v) != DIM for v in vecs):
        raise ProcessingError(f"The embedding model did not return {DIM}-dimension vectors")
    use_vec = pgvector_enabled(app)
    with SM() as db:
        db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc_id))   # idempotent re-runs
        db.execute(delete(DocumentPage).where(DocumentPage.document_id == doc_id))
        for pno, t in enumerate(pages, 1):
            db.add(DocumentPage(document_id=doc_id, page_number=pno, text=t, char_count=len(t)))
        rows = []
        for (i, pno, c), v in zip(chunks, vecs):
            ch = DocumentChunk(document_id=doc_id, owner_id=owner, chunk_index=i, page_number=pno, text=c,
                               token_estimate=len(c) // 4, embedding=None if use_vec else v)
            db.add(ch)
            rows.append((ch, v))
        db.flush()
        if use_vec:
            db.execute(text("UPDATE document_chunks SET embedding_vec = CAST(:v AS vector) WHERE id = :id"),
                       [{"v": vec_literal(v), "id": ch.id} for ch, v in rows])
        db.execute(update(Document).where(Document.id == doc_id).values(
            status="ready", progress=100, page_count=len(pages), chunk_count=len(chunks), error=None,
            empty_pages=sum(1 for p in pages if not p), processed_at=utcnow(), embedding_model=emb.label))
        db.commit()


def run_one(app) -> bool:
    got = claim(app)
    if not got:
        return False
    job_id, doc_id = got
    err = None
    try:
        process_document(app, doc_id)
    except ProcessingError as e:
        err = str(e)
    except ProviderError as e:
        err = f"AI provider error: {e}"
    except Exception as e:                                    # never leave a document looking fine after a crash
        err = f"Processing failed: {type(e).__name__}" + (f" ({e})" if str(e) and len(str(e)) < 160 else "")
    with app.state.sessionmaker() as db:
        db.execute(update(ProcessingJob).where(ProcessingJob.id == job_id).values(
            status="failed" if err else "done", error=err, finished_at=utcnow()))
        if err:
            db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc_id))
            db.execute(delete(DocumentPage).where(DocumentPage.document_id == doc_id))
            db.execute(update(Document).where(Document.id == doc_id).values(
                status="failed", error=err, progress=0, page_count=None, chunk_count=0))
        db.commit()
    return True


def run_all(app, limit=1000):
    n = 0
    while n < limit and run_one(app):
        n += 1
    return n


def worker_loop(app, stop: threading.Event):
    while not stop.is_set():
        try:
            if not run_one(app):
                stop.wait(app.state.settings.job_poll_seconds)
        except Exception:
            stop.wait(2)
