import io
import json
import os
import uuid

import httpx
import pytest
from pypdf import PdfWriter
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas
from sqlalchemy import Uuid, bindparam, text

from app import jobs
from app import ai as ai_mod
from app.ai import GeminiProvider, HashingEmbedder, ProviderError
from app.main import create_app
from fastapi.testclient import TestClient

from .conftest import PW, register

A = "/api/v1"
NOANS = "I couldn't find anything relevant to that in the selected documents."
AI_PAGES = ["Introduction to search. Uninformed search explores the state space without guidance. Breadth-first search expands the shallowest node first. Depth-first search expands the deepest node first.",
            "Alpha-beta pruning is an optimisation of minimax that skips branches which cannot influence the final decision. It keeps two values called alpha and beta. When beta is less than or equal to alpha the remaining children are pruned.",
            "A star search combines path cost and a heuristic. An admissible heuristic never overestimates the true cost to the goal, which guarantees that A star finds an optimal path."]
BIO_PAGES = ["Photosynthesis converts light energy into chemical energy inside the chloroplast. Chlorophyll absorbs red and blue light.",
             "The Calvin cycle fixes carbon dioxide into sugars using ATP and NADPH produced by the light reactions."]


def pdf(pages):
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for t in pages:
        y = 780
        for line in simpleSplit(t, "Helvetica", 11, 480):
            c.setFont("Helvetica", 11)
            c.drawString(50, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


def blank_pdf():
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.rect(50, 50, 200, 200)
    c.showPage()
    c.save()
    return buf.getvalue()


def encrypted_pdf():
    w = PdfWriter()
    w.append(io.BytesIO(pdf(["secret text on a protected page, long enough to matter"])))
    w.encrypt("pw")
    out = io.BytesIO()
    w.write(out)
    return out.getvalue()


AI, BIO = pdf(AI_PAGES), pdf(BIO_PAGES)


def up(c, *files, **data):
    return c.post(f"{A}/documents", files=[("files", (n, d, "application/pdf")) for n, d in files], data=data)


def run(c):
    return jobs.run_all(c.app)


def ready(c, *files):
    r = up(c, *files).json()["results"]
    run(c)
    return [x["document"]["id"] for x in r]


def rows(c, sql, **p):
    q = text(sql).bindparams(*[bindparam(k, type_=Uuid) if isinstance(v, uuid.UUID) else bindparam(k) for k, v in p.items()])
    with c.app.state.engine.connect() as k:
        return k.execute(q, p).fetchall()


def sse(body):
    out = []
    for block in body.strip().split("\n\n"):
        name = data = None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:]
            if line.startswith("data: "):
                data = json.loads(line[6:])
        out.append((name, data))
    return out


class FakeChat:
    name = "fake-llm"

    def __init__(self, reply="Alpha-beta pruning skips branches [1]."):
        self.reply, self.calls = reply, []

    def stream(self, system, messages, max_tokens=0):
        self.calls.append(messages)
        for i in range(0, len(self.reply), 7):
            yield self.reply[i:i + 7]


class BoomChat:
    name = "boom"

    def stream(self, *a, **k):
        raise ProviderError("Gemini request failed (503)")
        yield


class FlakyEmbedder(HashingEmbedder):
    fail = True

    def embed(self, texts, kind="document"):
        if self.fail:
            raise ProviderError("embedding service unavailable")
        return super().embed(texts, kind)


@pytest.fixture
def build(settings):
    made = []

    def _b(chat=None, embedder=None, **over):
        c = TestClient(create_app(settings.model_copy(update=over), chat=chat, embedder=embedder))
        made.append(c)
        return c
    yield _b
    for c in made:
        c.close()


@pytest.fixture
def c(build):
    cl = build()
    register(cl)
    return cl


# ---------------- upload & processing ----------------
def test_upload_extracts_pages_and_chunks(c):
    r = up(c, ("ai-notes.pdf", AI), ("biology.pdf", BIO))
    assert [x["status"] for x in r.json()["results"]] == ["accepted", "accepted"]
    assert all(x["document"]["status"] == "uploaded" for x in r.json()["results"])
    assert run(c) == 2
    items = {d["title"]: d for d in c.get(f"{A}/documents").json()["items"]}
    assert items["ai-notes"]["status"] == "ready" and items["ai-notes"]["page_count"] == 3 and items["ai-notes"]["chunk_count"] >= 3
    assert items["biology"]["page_count"] == 2 and items["ai-notes"]["progress"] == 100
    did = items["ai-notes"]["id"]
    assert "Alpha-beta pruning" in c.get(f"{A}/documents/{did}/pages/2").json()["text"]
    assert c.get(f"{A}/documents/{did}/pages/4").status_code == 404
    assert [r[0] for r in rows(c, "select page_number from document_pages where document_id=:d order by page_number", d=uuid.UUID(did))] == [1, 2, 3]
    assert "storage_key" not in json.dumps(items) and "sha256" not in json.dumps(items)


def test_duplicate_and_invalid_uploads(build):
    c = build(max_upload_mb=1, max_files_per_upload=3)
    register(c)
    first = up(c, ("a.pdf", AI)).json()["results"][0]
    again = up(c, ("copy-of-a.pdf", AI)).json()["results"][0]
    assert again["status"] == "duplicate" and again["document"]["id"] == first["document"]["id"]
    res = up(c, ("fake.pdf", b"MZ not a pdf at all"), ("empty.pdf", b""), ("huge.pdf", b"%PDF-" + b"0" * (1024 * 1024 + 10))).json()["results"]
    assert [r["status"] for r in res] == ["rejected"] * 3
    assert res[0]["error"] == "Not a PDF file" and res[1]["error"] == "File is empty" and "larger" in res[2]["error"]
    assert up(c, *[(f"{i}.pdf", pdf([f"page {i}"])) for i in range(4)]).status_code == 400
    assert c.get(f"{A}/documents").json()["total"] == 1


def test_filenames_cannot_escape_storage(c):
    r = up(c, ("../../etc/passwd.pdf", pdf(["some harmless text for the passwd test document here"]))).json()["results"][0]
    key = rows(c, "select storage_key from documents")[0][0]
    assert r["document"]["filename"] == "passwd.pdf" and ".." not in key and key.endswith(".pdf")
    assert os.path.exists(c.app.state.storage.path(key))


def test_failed_documents_say_so_and_are_never_usable(c):
    ids = {n: up(c, (n, d)).json()["results"][0]["document"]["id"] for n, d in
           [("scan.pdf", blank_pdf()), ("locked.pdf", encrypted_pdf()), ("broken.pdf", b"%PDF-1.4\nthis is garbage")]}
    run(c)
    got = {n: c.get(f"{A}/documents/{i}").json() for n, i in ids.items()}
    assert all(d["status"] == "failed" and d["page_count"] is None and d["chunk_count"] == 0 for d in got.values())
    assert "No extractable text" in got["scan.pdf"]["error"] and "OCR is not enabled" in got["scan.pdf"]["error"]
    assert "password-protected" in got["locked.pdf"]["error"] and "could not be read" in got["broken.pdf"]["error"]
    assert rows(c, "select count(*) from document_chunks")[0][0] == 0 and rows(c, "select count(*) from document_pages")[0][0] == 0
    sid = ids["scan.pdf"]
    assert c.post(f"{A}/chat/conversations", json={"document_ids": [sid]}).status_code == 409
    assert c.post(f"{A}/documents/{sid}/summary").status_code == 409
    assert c.post(f"{A}/documents/{sid}/reprocess").status_code == 202 and run(c) == 1
    assert c.get(f"{A}/documents/{sid}").json()["status"] == "failed"


def test_embedding_outage_fails_the_document_then_recovers(build):
    emb = FlakyEmbedder()
    c = build(embedder=emb)
    register(c)
    did = up(c, ("ai.pdf", AI)).json()["results"][0]["document"]["id"]
    run(c)
    d = c.get(f"{A}/documents/{did}").json()
    assert d["status"] == "failed" and "embedding service unavailable" in d["error"] and d["chunk_count"] == 0
    emb.fail = False
    assert c.post(f"{A}/documents/{did}/reprocess").status_code == 202
    run(c)
    assert c.get(f"{A}/documents/{did}").json()["status"] == "ready"


def test_reprocessing_is_idempotent_and_stale_jobs_recover(c):
    did = ready(c, ("ai.pdf", AI))[0]
    n = rows(c, "select count(*) from document_chunks")[0][0]
    jobs.process_document(c.app, __import__("uuid").UUID(did))
    assert rows(c, "select count(*) from document_chunks")[0][0] == n
    with c.app.state.engine.begin() as k:
        k.execute(text("update processing_jobs set status='running', locked_at='2000-01-01 00:00:00'"))
    assert run(c) == 1 and rows(c, "select status from processing_jobs")[0][0] == "done"


# ---------------- search & organise ----------------
def test_search_rename_organise(c):
    ai, bio = ready(c, ("ai-notes.pdf", AI), ("biology.pdf", BIO))
    sid = c.post(f"{A}/subjects", json={"name": "AI"}).json()["id"]
    assert c.patch(f"{A}/documents/{ai}", json={"title": "AI Lecture 4", "subject_id": sid}).json()["subject_id"] == sid
    assert [d["title"] for d in c.get(f"{A}/documents", params={"q": "lecture"}).json()["items"]] == ["AI Lecture 4"]
    assert [d["id"] for d in c.get(f"{A}/documents", params={"subject_id": sid}).json()["items"]] == [ai]
    assert [d["title"] for d in c.get(f"{A}/documents", params={"sort": "title", "order": "asc"}).json()["items"]] == ["AI Lecture 4", "biology"]
    assert c.get(f"{A}/documents", params={"status": "failed"}).json()["total"] == 0
    assert c.patch(f"{A}/documents/{ai}", json={"subject_id": None}).json()["subject_id"] is None
    assert c.patch(f"{A}/documents/{ai}", json={"title": ""}).status_code == 422
    hits = c.post(f"{A}/search", json={"query": "alpha beta pruning"}).json()["results"]
    assert hits[0]["document_id"] == ai and hits[0]["page"] == 2
    assert c.post(f"{A}/search", json={"query": "alpha beta pruning", "document_ids": [bio]}).json()["results"] == []
    assert c.post(f"{A}/search", json={"query": "quantum chromodynamics gluon"}).json()["results"] == []


# ---------------- RAG chat ----------------
def new_conv(c, ids):
    return c.post(f"{A}/chat/conversations", json={"document_ids": ids}).json()["id"]


def test_answers_cite_the_right_document_and_page(c):
    ai, bio = ready(c, ("ai-notes.pdf", AI), ("biology.pdf", BIO))
    cid = new_conv(c, [ai, bio])
    r = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "How does alpha-beta pruning work?"}).json()
    assert r["grounded"] and r["citations"] and r["citations"][0]["document_id"] == ai and r["citations"][0]["page"] == 2
    for ct in r["citations"]:                                   # every citation points at a real chunk on that exact page
        assert ct["snippet"][:60] in c.get(f"{A}/documents/{ct['document_id']}/pages/{ct['page']}").json()["text"]
        assert rows(c, "select page_number from document_chunks where id=:i", i=uuid.UUID(ct["chunk_id"]))[0][0] == ct["page"]
    assert "[1]" in r["content"] or "[2]" in r["content"]
    b = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "What does chlorophyll absorb?"}).json()
    assert b["citations"][0]["document_id"] == bio and b["citations"][0]["page"] == 1
    hist = c.get(f"{A}/chat/conversations/{cid}").json()
    assert [m["role"] for m in hist["messages"]] == ["user", "assistant", "user", "assistant"] and hist["messages"][1]["citations"] == r["citations"]


def test_no_relevant_evidence_means_no_model_call_and_no_citations(build):
    chat = FakeChat()
    c = build(chat=chat)
    register(c)
    cid = new_conv(c, ready(c, ("ai.pdf", AI)))
    r = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "Explain quantum chromodynamics gluon confinement"}).json()
    assert r["content"] == NOANS and r["citations"] == [] and r["grounded"] is False and chat.calls == []


def test_invalid_or_missing_citations_are_stripped_and_flagged(build):
    chat = FakeChat("Alpha-beta pruning skips branches [1]. A made-up claim [7]. Another [99].")
    c = build(chat=chat)
    register(c)
    cid = new_conv(c, ready(c, ("ai.pdf", AI)))
    r = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "alpha beta pruning"}).json()
    assert [x["n"] for x in r["citations"]] == [1] and "[7]" not in r["content"] and "[99]" not in r["content"]
    assert any("Removed 2 citation" in w for w in r["warnings"]) and r["grounded"]
    chat.reply = "Pruning is great."
    r2 = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "alpha beta pruning again"}).json()
    assert r2["grounded"] is False and r2["citations"] == [] and any("does not cite" in w for w in r2["warnings"])


def test_provider_outage_is_reported_not_faked(build):
    c = build(chat=BoomChat())
    register(c)
    cid = new_conv(c, ready(c, ("ai.pdf", AI)))
    r = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "alpha beta pruning"})
    assert r.status_code == 502 and "could not be generated" in r.json()["detail"]
    m = c.get(f"{A}/chat/conversations/{cid}").json()["messages"][-1]
    assert m["status"] == "error" and m["citations"] == [] and "pruning skips" not in m["content"]
    s = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "alpha beta pruning", "stream": True}).text
    assert sse(s)[-1][0] == "error"


def test_streaming_sse(build):
    c = build(chat=FakeChat("Alpha-beta pruning skips branches [1]."))
    register(c)
    cid = new_conv(c, ready(c, ("ai.pdf", AI)))
    r = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "alpha beta pruning", "stream": True})
    assert r.headers["content-type"].startswith("text/event-stream")
    ev = sse(r.text)
    assert ev[0][0] == "meta" and ev[-1][0] == "done" and all(n == "token" for n, _ in ev[1:-1]) and len(ev) > 4
    assert "".join(d["text"] for n, d in ev if n == "token") == "Alpha-beta pruning skips branches [1]."
    saved = c.get(f"{A}/chat/conversations/{cid}").json()["messages"][-1]
    assert ev[-1][1]["content"] == saved["content"] and ev[-1][1]["citations"] == saved["citations"] and ev[-1][1]["citations"][0]["page"] == 2


def test_history_followups_rename_delete(build):
    chat = FakeChat("It skips branches [1].")
    c = build(chat=chat)
    register(c)
    cid = new_conv(c, ready(c, ("ai.pdf", AI)))
    c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "How does alpha-beta pruning work?"})
    r = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "why?"}).json()
    assert len(chat.calls[1]) == 3 and chat.calls[1][0]["content"].startswith("Sources:") is False       # previous turn is sent to the model
    assert r["citations"] and r["citations"][0]["page"] == 2                                              # short follow-up still retrieves
    assert c.get(f"{A}/chat/conversations").json()["items"][0]["title"].startswith("How does alpha-beta")
    assert c.patch(f"{A}/chat/conversations/{cid}", json={"title": "Pruning chat"}).json()["title"] == "Pruning chat"
    assert c.delete(f"{A}/chat/conversations/{cid}").status_code == 204
    assert c.get(f"{A}/chat/conversations/{cid}").status_code == 404 and rows(c, "select count(*) from messages")[0][0] == 0


def test_summary_is_page_referenced_and_cached(build):
    chat = FakeChat("Covers search [p.1] and pruning [p.2] and nonsense [p.99].")
    c = build(chat=chat)
    register(c)
    did = ready(c, ("ai.pdf", AI))[0]
    s = c.post(f"{A}/documents/{did}/summary").json()
    assert "[p.2]" in s["summary"] and "[p.99]" not in s["summary"] and s["pages_used"] == [1, 2, 3]
    c.post(f"{A}/documents/{did}/summary")
    assert len(chat.calls) == 1
    c.post(f"{A}/documents/{did}/summary", params={"refresh": True})
    assert len(chat.calls) == 2 and c.get(f"{A}/documents/{did}").json()["has_summary"]


def test_local_mode_is_labelled_and_file_roundtrips(c):
    did = ready(c, ("ai.pdf", AI))[0]
    assert "Extractive summary" in c.post(f"{A}/documents/{did}/summary").json()["summary"]
    f = c.get(f"{A}/documents/{did}/file")
    assert f.content == AI and f.headers["content-type"] == "application/pdf" and "inline" in f.headers["content-disposition"]
    st = c.get(f"{A}/ai/status").json()
    assert st["embeddings"] == "local-hash" and st["semantic_search"] is False and "key" not in json.dumps(st).lower().replace("keyword", "")


# ---------------- security ----------------
def test_users_cannot_touch_each_others_documents_or_chats(build, settings):
    a = build()
    b = build()
    register(a, "a@univ.edu")
    register(b, "b@univ.edu")
    ai = ready(a, ("ai.pdf", AI))[0]
    cid = new_conv(a, [ai])
    a.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "alpha beta pruning"})
    probes = [("get", f"/documents/{ai}"), ("get", f"/documents/{ai}/file"), ("get", f"/documents/{ai}/pages/1"), ("post", f"/documents/{ai}/summary"),
              ("post", f"/documents/{ai}/reprocess"), ("delete", f"/documents/{ai}"), ("get", f"/chat/conversations/{cid}"), ("delete", f"/chat/conversations/{cid}")]
    for m, path in probes:
        assert getattr(b, m)(A + path).status_code == 404, path
    assert b.patch(f"{A}/documents/{ai}", json={"title": "pwned"}).status_code == 404
    assert b.patch(f"{A}/chat/conversations/{cid}", json={"title": "pwned"}).status_code == 404
    assert b.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "hi"}).status_code == 404
    assert b.post(f"{A}/chat/conversations", json={"document_ids": [ai]}).status_code == 404
    assert b.get(f"{A}/documents").json()["total"] == 0 and b.get(f"{A}/chat/conversations").json()["total"] == 0
    assert b.post(f"{A}/search", json={"query": "alpha beta pruning"}).json()["results"] == []
    bd = ready(b, ("mine.pdf", AI))[0]                           # same bytes, different owner: independent copy, not a duplicate
    assert bd != ai
    bc = new_conv(b, [bd])
    r = b.post(f"{A}/chat/conversations/{bc}/messages", json={"content": "alpha beta pruning"}).json()
    assert r["citations"] and all(x["document_id"] == bd for x in r["citations"])
    assert a.get(f"{A}/documents/{ai}").json()["status"] == "ready" and a.get(f"{A}/documents/{ai}/file").content == AI
    anon = build()
    for m, path in [("get", "/documents"), ("post", "/documents"), ("get", f"/documents/{ai}/file"), ("get", "/chat/conversations"), ("post", "/search"), ("get", "/ai/status")]:
        assert getattr(anon, m)(A + path).status_code == 401, path


def test_deleting_documents_and_accounts_removes_everything(c):
    ai, bio = ready(c, ("ai.pdf", AI), ("bio.pdf", BIO))
    key = {str(r[0]): r[1] for r in rows(c, "select id, storage_key from documents")}
    key = {k.replace("-", ""): v for k, v in key.items()}
    cid = new_conv(c, [ai, bio])
    bio_path = c.app.state.storage.path(key[bio.replace("-", "")])
    assert bio_path.exists()
    assert c.delete(f"{A}/documents/{bio}").status_code == 204
    assert not bio_path.exists()
    assert rows(c, "select count(*) from document_chunks where document_id=:d", d=uuid.UUID(bio))[0][0] == 0
    assert rows(c, "select count(*) from conversation_documents where document_id=:d", d=uuid.UUID(bio))[0][0] == 0
    assert c.get(f"{A}/documents/{bio}").status_code == 404
    r = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "alpha beta pruning"}).json()
    assert r["citations"][0]["document_id"] == ai                                    # still answers from the remaining document
    assert c.delete(f"{A}/documents/{ai}").status_code == 204
    assert c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "alpha beta pruning"}).status_code == 409
    ready(c, ("again.pdf", AI))
    path = c.app.state.storage.path(rows(c, "select storage_key from documents")[0][0])
    assert path.exists()
    assert c.request("DELETE", f"{A}/account", json={"password": PW}).status_code == 204
    assert not path.exists()
    for t in ("documents", "document_pages", "document_chunks", "processing_jobs", "conversation_documents", "conversations", "messages"):
        assert rows(c, f"select count(*) from {t}")[0][0] == 0, t


# ---------------- vectors & providers ----------------
def test_python_fallback_store_works_anywhere(build):
    c = build(use_pgvector=False)
    register(c)
    ai = ready(c, ("ai.pdf", AI))[0]
    assert c.app.state.pgvector is False
    assert rows(c, "select count(*) from document_chunks where embedding is not null")[0][0] >= 3
    assert c.post(f"{A}/search", json={"query": "admissible heuristic"}).json()["results"][0]["page"] == 3
    assert c.get(f"{A}/ai/status").json()["vector_store"] == "python-fallback"


def test_pgvector_store_when_available(build):
    c = build()
    register(c)
    if c.app.state.engine.dialect.name != "postgresql" or not jobs.pgvector_enabled(c.app):
        pytest.skip("pgvector not available on this database")
    ai, bio = ready(c, ("ai.pdf", AI), ("bio.pdf", BIO))
    assert rows(c, "select count(*) from document_chunks where embedding_vec is not null")[0][0] >= 5
    assert rows(c, "select count(*) from document_chunks where embedding is not null")[0][0] == 0
    assert rows(c, "select count(*) from pg_indexes where indexname='ix_document_chunks_vec'")[0][0] == 1
    top = c.post(f"{A}/search", json={"query": "admissible heuristic"}).json()["results"][0]
    assert top["document_id"] == ai and top["page"] == 3
    assert c.post(f"{A}/search", json={"query": "calvin cycle sugars"}).json()["results"][0]["document_id"] == bio
    assert c.get(f"{A}/ai/status").json()["vector_store"] == "pgvector"


def test_gemini_adapter_requests_and_errors():
    seen = []

    def handler(req: httpx.Request):
        seen.append(req)
        if req.url.path.endswith("batchEmbedContents"):
            n = len(json.loads(req.content)["requests"])
            return httpx.Response(200, json={"embeddings": [{"values": [3.0, 4.0] + [0.0] * 766} for _ in range(n)]})
        if req.url.path.endswith("streamGenerateContent"):
            body = 'data: {"candidates":[{"content":{"parts":[{"text":"Hello "}]}}]}\n\ndata: {"candidates":[{"content":{"parts":[{"text":"world [1]"}]}}]}\n\n'
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        return httpx.Response(500, text="boom SECRET-KEY-123")
    g = GeminiProvider("SECRET-KEY-123", "gemini-x", "embed-y", client=httpx.Client(transport=httpx.MockTransport(handler)))
    v = g.embed(["a", "b"], "query")
    assert len(v) == 2 and len(v[0]) == 768 and abs(v[0][0] - 0.6) < 1e-9 and abs(v[0][1] - 0.8) < 1e-9
    body = json.loads(seen[0].content)["requests"][0]
    assert body["taskType"] == "RETRIEVAL_QUERY" and body["outputDimensionality"] == 768 and seen[0].headers["x-goog-api-key"] == "SECRET-KEY-123"
    assert "".join(g.stream("sys", [{"role": "user", "content": "q"}])) == "Hello world [1]"
    sent = json.loads(seen[1].content)
    assert sent["systemInstruction"]["parts"][0]["text"] == "sys" and sent["contents"][0]["role"] == "user"
    for r in seen:                                                           # the key travels only in a header, for every request type
        assert "SECRET-KEY-123" not in str(r.url) and "SECRET-KEY-123" not in r.content.decode() and r.headers["x-goog-api-key"] == "SECRET-KEY-123"
    g.base = "https://x/v1beta/other"
    g.client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500, text="boom SECRET-KEY-123")))
    with pytest.raises(ProviderError) as e:
        g.embed(["a"])
    assert "SECRET-KEY-123" not in str(e.value) and "500" in str(e.value)


def test_gemini_requires_a_server_side_key(settings):
    with pytest.raises(RuntimeError):
        create_app(settings.model_copy(update={"ai_provider": "gemini", "ai_api_key": ""}))
