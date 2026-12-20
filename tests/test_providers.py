import json
import logging
import uuid

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlalchemy import Uuid, bindparam, text

from app import ai as ai_mod
from app import crypto, jobs, netguard
from app.ai import AnthropicProvider, HashingEmbedder, OpenAICompatible, ProviderError, build_providers
from app.main import create_app

from .conftest import PW, register
from .test_docs_rag import AI, A, BIO, new_conv, rows, run, up

KEY = "sk-test-SECRETKEY1234"
URL = "https://llm.example.com/v1"
ANSWER = "Alpha-beta pruning skips branches that cannot change the result [1]."


class Upstream:
    """Mock OpenAI-compatible server: real (hash) vectors so processing and retrieval genuinely work."""

    def __init__(self, dim=768, answer=ANSWER, key=KEY):
        self.calls, self.dim, self.answer, self.key, self.fail_n = [], dim, answer, key, 0

    def __call__(self, req: httpx.Request):
        self.calls.append(req)
        if self.fail_n > 0:
            self.fail_n -= 1
            return httpx.Response(503, text="try later")
        if self.key and req.headers.get("authorization") != f"Bearer {self.key}":
            return httpx.Response(401, text=f"bad key (echo: {req.headers.get('authorization')})")
        body = json.loads(req.content)
        if req.url.path.endswith("/embeddings"):
            vecs = HashingEmbedder().embed(body["input"]) if self.dim == 768 else [[1.0] * self.dim for _ in body["input"]]
            return httpx.Response(200, json={"data": [{"index": i, "embedding": v} for i, v in reversed(list(enumerate(vecs)))]})
        if req.url.path.endswith("/chat/completions"):
            t = self.answer
            sse = "".join("data: " + json.dumps({"choices": [{"delta": {"content": t[i:i + 9]}}]}) + "\n\n" for i in range(0, len(t), 9))
            return httpx.Response(200, text=": keepalive\n\n" + sse + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"})
        return httpx.Response(404)


@pytest.fixture(autouse=True)
def dns(monkeypatch):
    table = {"localhost": ["127.0.0.1"], "rebind.example": ["10.1.2.3"], "gone.example": None}
    def fake(host):
        r = table.get(host, ["93.184.216.34"])
        if r is None:
            raise OSError("no such host")
        return r
    monkeypatch.setattr(netguard, "resolve_host", fake)
    monkeypatch.setattr(ai_mod, "BACKOFF", 0)
    return table


@pytest.fixture
def pbuild(settings):
    made = []
    enc = Fernet.generate_key().decode()

    def _b(upstream=None, **over):
        s = settings.model_copy(update={"encryption_keys": enc, **over})
        app = create_app(s)
        if upstream is not None:
            app.state.http_factory = lambda: httpx.Client(transport=httpx.MockTransport(upstream), follow_redirects=False)
        cl = TestClient(app)
        made.append(cl)
        return cl
    _b.enc = enc
    yield _b
    for c in made:
        c.close()


def mk(c, **kw):
    body = {"label": "mine", "adapter": "openai_compatible", "base_url": URL, "chat_model": "chat-m", "embedding_model": "emb-model",
            "api_key": KEY, "is_default_chat": True, "is_default_embedding": True, **kw}
    return c.post(f"{A}/ai/profiles", json=body)


# ---------------- key handling ----------------
def test_adapters_and_presets_need_login_and_list_providers(pbuild):
    c = pbuild()
    assert c.get(f"{A}/ai/adapters").status_code == 401
    register(c)
    j = c.get(f"{A}/ai/adapters").json()
    assert set(j["adapters"]) == {"openai_compatible", "anthropic", "gemini"} and j["encryption_configured"] and j["dimensions"] == 768
    assert {"openai", "openrouter", "groq", "ollama", "anthropic", "gemini"} <= {p["id"] for p in j["presets"]}


def test_api_key_is_encrypted_and_never_returned(pbuild, caplog):
    caplog.set_level(logging.DEBUG)
    c = pbuild()
    register(c)
    r = mk(c)
    assert r.status_code == 201 and r.json()["has_key"] and r.json()["key_last4"] == "1234"
    pid = r.json()["id"]
    dump = r.text + c.get(f"{A}/ai/profiles").text + c.get(f"{A}/ai/status").text
    c.patch(f"{A}/ai/profiles/{pid}", json={"api_key": "sk-rotated-NEWKEY9999"})
    dump += c.get(f"{A}/ai/profiles").text
    ct = rows(c, "select key_ciphertext from ai_provider_profiles")[0][0]
    assert KEY not in dump and "SECRETKEY" not in dump and "NEWKEY" not in dump
    assert ct not in dump and "ciphertext" not in dump                       # not even the encrypted form is ever serialised
    assert c.get(f"{A}/ai/profiles").json()[0]["key_last4"] == "9999"
    assert "NEWKEY" not in ct and crypto.decrypt(c.app, ct) == "sk-rotated-NEWKEY9999"
    assert KEY not in caplog.text and "NEWKEY" not in caplog.text
    assert "SECRETKEY" not in " ".join(str(x[0]) for x in rows(c, "select action from audit_logs"))


def test_keys_cannot_be_stored_without_server_encryption(pbuild):
    c = pbuild(encryption_keys="")
    register(c)
    assert mk(c).status_code == 503 and "ENCRYPTION_KEYS" in mk(c).json()["detail"]
    assert mk(c, label="keyless", api_key=None).status_code == 201          # keyless providers (e.g. local Ollama) still work


def test_key_rotation(pbuild, settings):
    old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
    up1 = Upstream()
    c1 = pbuild(up1, encryption_keys=old)
    register(c1)
    pid = mk(c1).json()["id"]
    c2 = pbuild(up1, encryption_keys=f"{new},{old}")                         # rotated: new key first, old still decrypts
    assert c2.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": PW}).status_code == 200
    assert c2.post(f"{A}/ai/profiles/{pid}/test").json()["chat"]["ok"] is True
    c3 = pbuild(up1, encryption_keys=new)                                    # old key retired without re-entering the API key
    c3.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": PW})
    t = c3.post(f"{A}/ai/profiles/{pid}/test").json()
    assert t["chat"]["ok"] is False and "could not be decrypted" in t["chat"]["error"]


# ---------------- SSRF ----------------
@pytest.mark.parametrize("url", ["http://llm.example.com/v1", "https://127.0.0.1/v1", "https://169.254.169.254/latest/meta-data", "https://10.0.0.5/v1",
                                 "https://192.168.1.10/v1", "https://[::1]/v1", "https://0.0.0.0/v1", "file:///etc/passwd", "ftp://llm.example.com",
                                 "https://user:pw@llm.example.com/v1", "https://rebind.example/v1", "https://gone.example/v1", "not a url", ""])
def test_unsafe_provider_urls_are_rejected(pbuild, url):
    c = pbuild()
    register(c)
    r = mk(c, base_url=url)
    assert r.status_code == 400 and KEY not in r.text, url


def test_private_urls_need_an_explicit_admin_flag_and_dns_rebinding_is_caught(pbuild, dns):
    c = pbuild(allow_private_provider_urls=True)
    register(c)
    assert mk(c, base_url="http://localhost:11434/v1", api_key=None).status_code == 201
    c2 = pbuild()
    c2.post(f"{A}/auth/register", json={"email": "z@univ.edu", "password": PW})
    pid = mk(c2).json()["id"]                                                # public when saved...
    dns["llm.example.com"] = ["10.9.9.9"]                                   # ...then re-pointed at an internal host
    t = c2.post(f"{A}/ai/profiles/{pid}/test").json()
    assert t["chat"]["ok"] is False and "not allowed" in t["chat"]["error"]


def test_adapters_default_to_no_redirects():
    from app.ai import GeminiProvider
    for a in (OpenAICompatible(KEY, URL, "c"), AnthropicProvider(KEY, "c"), GeminiProvider(KEY, "c", "e")):
        assert a.client.follow_redirects is False, a.adapter                 # a redirect could otherwise bypass the SSRF check
    hits = []
    def h(req):
        hits.append(str(req.url))
        return httpx.Response(302, headers={"location": "http://169.254.169.254/latest"})
    a = OpenAICompatible(KEY, URL, "c")
    a.client = httpx.Client(transport=httpx.MockTransport(h), follow_redirects=a.client.follow_redirects)   # keep the adapter's own default
    with pytest.raises(ProviderError):
        list(a.stream("s", [{"role": "user", "content": "q"}]))
    assert hits == [f"{URL}/chat/completions"]


def test_redirects_are_not_followed(pbuild):
    hits = []
    def h(req):
        hits.append(str(req.url))
        return httpx.Response(302, headers={"location": "http://169.254.169.254/latest"})
    c = pbuild(h)
    register(c)
    pid = mk(c).json()["id"]
    t = c.post(f"{A}/ai/profiles/{pid}/test").json()
    assert t["chat"]["ok"] is False and len(set(hits)) == len(hits) and not any("169.254" in x for x in hits)


# ---------------- profile rules ----------------
def test_profile_validation_defaults_and_ownership(pbuild):
    a, b = pbuild(), pbuild()
    register(a, "a@univ.edu")
    register(b, "b@univ.edu")
    assert mk(a, adapter="anthropic", base_url=None, embedding_model="x").status_code == 400
    assert mk(a, chat_model=None, embedding_model=None).status_code == 400
    assert mk(a, chat_model=None, is_default_chat=True).status_code == 400
    assert mk(a, adapter="nonsense").status_code == 422
    assert mk(a, base_url=None).status_code == 400
    p1 = mk(a, label="one").json()
    p2 = mk(a, label="two").json()
    assert mk(a, label="two").status_code == 409
    assert [p["is_default_chat"] for p in a.get(f"{A}/ai/profiles").json()] == [False, True]     # only one default per user
    assert b.get(f"{A}/ai/profiles").json() == []
    assert b.patch(f"{A}/ai/profiles/{p1['id']}", json={"label": "x"}).status_code == 404
    assert b.post(f"{A}/ai/profiles/{p1['id']}/test").status_code == 404
    assert b.delete(f"{A}/ai/profiles/{p1['id']}").status_code == 404
    assert a.delete(f"{A}/ai/profiles/{p1['id']}").status_code == 204 and len(a.get(f"{A}/ai/profiles").json()) == 1


def test_connection_test_reports_capabilities_and_safe_errors(pbuild):
    up_ = Upstream()
    c = pbuild(up_)
    register(c)
    pid = mk(c).json()["id"]
    t = c.post(f"{A}/ai/profiles/{pid}/test").json()
    assert t["chat"]["ok"] and t["chat"]["sample"].startswith("Alpha-beta") and t["embedding"] == {**t["embedding"], "ok": True, "dim": 768, "space": "openai_compatible:emb-model:768"}
    up_.dim = 1536
    t = c.post(f"{A}/ai/profiles/{pid}/test").json()
    assert t["embedding"]["ok"] is False and "1536" in t["embedding"]["error"] and t["chat"]["ok"]
    up_.key = "a-different-key"                                             # provider rejects ours
    t = c.post(f"{A}/ai/profiles/{pid}/test")
    assert "rejected the API key" in t.json()["chat"]["error"] and KEY not in t.text and "different-key" not in t.text
    up_.key, up_.fail_n, n = KEY, 1, len(up_.calls)                          # one transient 503, then success: retried automatically
    assert c.post(f"{A}/ai/profiles/{pid}/test").json()["chat"]["ok"] is True and len(up_.calls) > n + 2


# ---------------- adapter conformance ----------------
def client_for(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def test_openai_adapter_conformance():
    seen = []
    def h(req):
        seen.append(req)
        if req.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"index": 1, "embedding": [0.0, 1.0] + [0.0] * 766}, {"index": 0, "embedding": [1.0, 0.0] + [0.0] * 766}]})
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Hi "}}]}\n\ndata: not-json\n\ndata: {"choices":[{"delta":{}}]}\n\n'
                                        'data: {"choices":[{"delta":{"content":"there"}}]}\n\ndata: [DONE]\n\n')
    o = OpenAICompatible(KEY, URL + "/", "chat-m", "text-embedding-3-small", client_for(h))
    v = o.embed(["first", "second"], "document")
    assert v[0][0] == 1.0 and v[1][1] == 1.0                                # re-ordered by "index"
    body = json.loads(seen[0].content)
    assert body["dimensions"] == 768 and seen[0].headers["authorization"] == f"Bearer {KEY}" and KEY not in str(seen[0].url) and KEY not in seen[0].content.decode()
    assert str(seen[0].url) == f"{URL}/embeddings"
    OpenAICompatible(KEY, URL, "c", "nomic-embed", client_for(lambda r: seen.append(r) or httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0] * 768}]}))).embed(["x"])
    assert "dimensions" not in json.loads(seen[-1].content)                 # only models that support it get the 'dimensions' option
    assert "".join(o.stream("sys", [{"role": "user", "content": "q"}])) == "Hi there"
    sent = json.loads(seen[-1].content)
    assert sent["messages"][0] == {"role": "system", "content": "sys"} and sent["stream"] is True
    with pytest.raises(ProviderError, match="No chat model"):
        list(OpenAICompatible(KEY, URL, None, "e", client_for(h)).stream("s", []))


def test_adapter_retry_and_error_hygiene():
    n = {"c": 0}
    def flaky(req):
        n["c"] += 1
        return httpx.Response(503) if n["c"] < 3 else httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0] * 768}]})
    assert OpenAICompatible(KEY, URL, "c", "e", client_for(flaky)).embed(["x"]) and n["c"] == 3
    n["c"] = 0
    def denied(req):
        n["c"] += 1
        return httpx.Response(401, text=f"invalid key {KEY}")
    with pytest.raises(ProviderError) as e:
        OpenAICompatible(KEY, URL, "c", "e", client_for(denied)).embed(["x"])
    assert n["c"] == 1 and KEY not in str(e.value) and "401" in str(e.value)       # auth errors are not retried
    def down(req):
        raise httpx.ConnectError(f"cannot connect with {KEY}")
    with pytest.raises(ProviderError) as e:
        list(OpenAICompatible(KEY, URL, "c", "e", client_for(down)).stream("s", [{"role": "user", "content": "q"}]))
    assert KEY not in str(e.value) and "Could not reach" in str(e.value)


def test_anthropic_adapter_conformance():
    seen = []
    def h(req):
        seen.append(req)
        sse = ('event: message_start\ndata: {"type":"message_start"}\n\n'
               'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Claude says "}}\n\n'
               'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi [1]"}}\n\n'
               'event: message_stop\ndata: {"type":"message_stop"}\n\n')
        return httpx.Response(200, text=sse)
    a = AnthropicProvider(KEY, "claude-x", client_for(h))
    assert "".join(a.stream("be brief", [{"role": "user", "content": "q"}], max_tokens=50)) == "Claude says hi [1]"
    r = seen[0]
    body = json.loads(r.content)
    assert r.headers["x-api-key"] == KEY and r.headers["anthropic-version"] == "2023-06-01" and KEY not in str(r.url) and KEY not in r.content.decode()
    assert body["system"] == "be brief" and body["messages"] == [{"role": "user", "content": "q"}] and body["max_tokens"] == 50 and body["stream"] is True
    with pytest.raises(ProviderError, match="no embeddings"):
        a.embed(["x"])
    err = AnthropicProvider(KEY, "m", client_for(lambda r: httpx.Response(200, text='data: {"type":"error","error":{"message":"overloaded"}}\n\n')))
    with pytest.raises(ProviderError):
        list(err.stream("s", []))


# ---------------- end to end with the user's own provider ----------------
def test_documents_and_chat_run_on_the_users_own_provider(pbuild):
    up_ = Upstream()
    c = pbuild(up_)
    register(c, "a@univ.edu")
    assert c.get(f"{A}/ai/status").json()["chat_source"] == "local"
    mk(c)
    st = c.get(f"{A}/ai/status").json()
    assert st["chat_source"] == "profile:mine" and st["embedding_space"] == "openai_compatible:emb-model:768" and st["semantic_search"] is True
    did = up(c, ("ai.pdf", AI)).json()["results"][0]["document"]["id"]
    run(c)
    d = c.get(f"{A}/documents/{did}").json()
    assert d["status"] == "ready"
    assert rows(c, "select embedding_model from documents")[0][0] == "openai_compatible:emb-model:768"
    cid = new_conv(c, [did])
    r = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "How does alpha-beta pruning work?"}).json()
    assert r["content"] == ANSWER and r["citations"][0]["page"] == 2 and r["grounded"]
    assert all(q.headers["authorization"] == f"Bearer {KEY}" for q in up_.calls) and len(up_.calls) >= 3
    assert any(json.loads(q.content).get("model") == "chat-m" for q in up_.calls if q.url.path.endswith("completions"))
    assert KEY not in json.dumps(r) and KEY not in c.get(f"{A}/chat/conversations/{cid}").text
    s = c.post(f"{A}/documents/{did}/summary").json()
    assert s["model"] == "openai_compatible:chat-m"
    before = len(up_.calls)
    b = pbuild(up_)                                                          # another user: no profile -> local mode, unaffected
    register(b, "b@univ.edu")
    bd = up(b, ("ai.pdf", AI)).json()["results"][0]["document"]["id"]
    run(b)
    bc = new_conv(b, [bd])
    rb = b.post(f"{A}/chat/conversations/{bc}/messages", json={"content": "How does alpha-beta pruning work?"}).json()
    assert rb["content"].startswith("From your documents") and rows(b, "select embedding_model from documents where id=:i", i=uuid.UUID(bd))[0][0] == "local-hash:768"
    assert b.get(f"{A}/ai/profiles").json() == [] and len(up_.calls) == before     # user B never touched A's provider or key


def test_switching_embedding_model_never_mixes_vector_spaces(pbuild):
    c = pbuild(Upstream())
    register(c)
    did = up(c, ("ai.pdf", AI)).json()["results"][0]["document"]["id"]
    run(c)                                                                   # indexed with the local embedder
    cid = new_conv(c, [did])
    assert c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "alpha beta pruning"}).json()["citations"]
    mk(c, chat_model=None, label="emb-only", is_default_chat=False)          # now the user's embedding space changes
    r = c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "alpha beta pruning"})
    assert r.status_code == 409 and "different embedding model" in r.json()["detail"] and "ai" in r.json()["detail"]
    s = c.post(f"{A}/search", json={"query": "alpha beta pruning"}).json()
    assert s["results"] == [] and s["skipped_documents"] == ["ai"]
    assert c.post(f"{A}/documents/{did}/reprocess").status_code == 202
    run(c)
    assert rows(c, "select embedding_model from documents")[0][0] == "openai_compatible:emb-model:768"
    assert c.post(f"{A}/chat/conversations/{cid}/messages", json={"content": "alpha beta pruning"}).json()["citations"][0]["page"] == 2
    assert c.post(f"{A}/search", json={"query": "alpha beta pruning"}).json()["results"][0]["page"] == 2


def test_processing_failure_with_a_bad_key_is_reported_honestly(pbuild):
    up_ = Upstream(key="the-real-key")
    c = pbuild(up_)
    register(c)
    mk(c)                                                                    # saved key is wrong for this upstream
    did = up(c, ("ai.pdf", AI)).json()["results"][0]["document"]["id"]
    run(c)
    d = c.get(f"{A}/documents/{did}").json()
    assert d["status"] == "failed" and "rejected the API key" in d["error"] and d["chunk_count"] == 0 and KEY not in json.dumps(d)


def test_deployment_defaults_from_environment(pbuild):
    from app.config import Settings
    s = Settings(_env_file=None, ai_provider="openai_compatible", ai_api_key=KEY, ai_base_url=URL, ai_chat_model="c", ai_embedding_model="e")
    emb, chat = build_providers(s)
    assert isinstance(chat, OpenAICompatible) and emb is chat and chat.label == "openai_compatible:e:768"
    emb, chat = build_providers(Settings(_env_file=None, ai_provider="anthropic", ai_api_key=KEY, ai_chat_model="claude-x"))
    assert isinstance(chat, AnthropicProvider) and isinstance(emb, HashingEmbedder)           # honest fallback: Claude has no embeddings
    emb, chat = build_providers(Settings(_env_file=None))
    assert chat.name == "local-extractive"
    c = pbuild(ai_provider="gemini", ai_api_key=KEY, ai_chat_model="g", ai_embedding_model="ge")
    register(c)
    st = c.get(f"{A}/ai/status")
    assert st.json()["chat_source"] == "deployment" and KEY not in st.text
