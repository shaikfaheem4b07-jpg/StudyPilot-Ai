"""Replaceable AI providers. The app only ever needs `embed()` and `stream()`; each adapter is one class."""
import hashlib
import json
import math
import re
import time
from collections import Counter

import httpx

DIM = 768                 # fixed vector size (pgvector column width); embedding models must output exactly this
RETRIES, BACKOFF = 3, 0.5  # transient failures only (429/5xx/network), and only before any output has been produced
TRANSIENT = {429, 500, 502, 503, 504}
STOP = set("a an the of and or to in on for with is are was were be been it its this that these those as at by from "
           "what which who how why when where do does did can could should would about into than then so if not no".split())


class ProviderError(Exception):
    """Safe to show to users: never contains keys, URLs with credentials, request bodies or raw upstream text."""


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):                 # light suffix stripping: absorb/absorbs, prune/pruned/pruning
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]
    return w


def tokens(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


def _norm(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _fail(e):
    code = getattr(getattr(e, "response", None), "status_code", None)
    if code in (401, 403):
        msg = f"The provider rejected the API key ({code})"
    elif code == 429:
        msg = "The provider is rate limiting requests (429); try again shortly"
    elif code == 404:
        msg = "The provider returned 404; check the base URL and model name"
    elif code == 400:
        msg = "The provider rejected the request (400); check the model name and settings"
    elif code and code >= 500:
        msg = f"The provider is unavailable ({code})"
    elif isinstance(e, httpx.TransportError):
        msg = "Could not reach the provider"
    else:
        msg = "Unexpected response from the provider"
    raise ProviderError(msg) from None


def _transient(e) -> bool:
    code = getattr(getattr(e, "response", None), "status_code", None)
    return isinstance(e, httpx.TransportError) or code in TRANSIENT


class HashingEmbedder:
    """Local, offline, deterministic. Lexical (word + bigram overlap), NOT semantic: fine for dev and tests."""
    name, semantic, label = "local-hash", False, f"local-hash:{DIM}"

    def embed(self, texts, kind="document"):
        out = []
        for t in texts:
            w = tokens(t)
            feats = Counter(w)
            feats.update(a + "_" + b for a, b in zip(w, w[1:]))
            v = [0.0] * DIM
            for f, c in feats.items():
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
                v[h % DIM] += (1 if (h >> 40) & 1 else -1) * (1 + math.log(c))
            out.append(_norm(v))
        return out


class ExtractiveProvider:
    """No language model configured: answer by quoting the best-matching sentences. Honest, never invents text."""
    name = "local-extractive"

    def stream(self, system, messages, max_tokens=700):
        user = messages[-1]["content"]
        q = set(tokens(user.rsplit("Question:", 1)[-1]))
        srcs = re.findall(r"\[\[(\d+)\]\][^\n]*\n(.*?)(?=\n\n\[\[\d+\]\]|\n\nQuestion:|\Z)", user, re.S)
        scored = []
        for n, body in srcs:
            for s in re.split(r"(?<=[.!?])\s+", body.strip()):
                score = len(set(tokens(s)) & q)
                if score:
                    scored.append((score, int(n), s.strip()))
        top = sorted(scored, key=lambda x: -x[0])[:3]
        if not top:
            text = "I could not find a passage that answers this in the selected documents."
        else:
            text = "From your documents (extractive mode: no language model is configured):\n" + "\n".join(
                f"- {s} [{n}]" for _, n, s in sorted(top, key=lambda x: x[1]))
        words = text.split(" ")
        for i in range(0, len(words), 5):
            yield " ".join(words[i:i + 5]) + (" " if i + 5 < len(words) else "")


class _Http:
    """Shared plumbing: auth headers only (never URLs), no redirects, retries before first output, safe errors."""
    adapter, semantic = "?", True

    def __init__(self, key, client=None):
        self.key = key
        self.client = client or httpx.Client(timeout=120, follow_redirects=False)   # redirects could bypass the SSRF check

    def _h(self):
        raise NotImplementedError

    def _post(self, url, body):
        for i in range(RETRIES):
            try:
                r = self.client.post(url, headers=self._h(), json=body)
                r.raise_for_status()
                return r.json()
            except (httpx.HTTPError, ValueError) as e:
                if i < RETRIES - 1 and _transient(e):
                    time.sleep(BACKOFF * 2 ** i)
                    continue
                _fail(e)

    def _lines(self, url, body):
        for i in range(RETRIES):
            started = False
            try:
                with self.client.stream("POST", url, headers=self._h(), json=body) as r:
                    r.raise_for_status()
                    for line in r.iter_lines():
                        started = True
                        yield line
                    return
            except (httpx.HTTPError, ValueError) as e:
                if not started and i < RETRIES - 1 and _transient(e):
                    time.sleep(BACKOFF * 2 ** i)
                    continue
                _fail(e)

    def _check_dim(self, vecs):
        for v in vecs:
            if len(v) != DIM:
                raise ProviderError(f"The embedding model returns {len(v)}-dimension vectors but StudyPilot stores {DIM}. "
                                    "Choose a model that supports a 768 'dimensions' option.")
        return [_norm(v) for v in vecs]

    @property
    def label(self):
        return f"{self.adapter}:{getattr(self, 'embed_model', '')}:{DIM}"


class OpenAICompatible(_Http):
    """OpenAI, OpenRouter, Groq, Together, Mistral, DeepSeek, Ollama, LM Studio, vLLM, any /v1 endpoint."""
    adapter = "openai_compatible"

    def __init__(self, key, base_url, chat_model=None, embed_model=None, client=None, send_dimensions=None):
        super().__init__(key, client)
        self.base, self.chat_model, self.embed_model = base_url.rstrip("/"), chat_model, embed_model
        self.send_dimensions = send_dimensions if send_dimensions is not None else bool(embed_model and "text-embedding-3" in embed_model)
        self.name = f"openai_compatible:{chat_model}"

    def _h(self):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        return h

    def embed(self, texts, kind="document"):
        if not self.embed_model:
            raise ProviderError("No embedding model is configured for this provider")
        out = []
        for i in range(0, len(texts), 64):
            body = {"model": self.embed_model, "input": texts[i:i + 64]}
            if self.send_dimensions:
                body["dimensions"] = DIM
            data = self._post(f"{self.base}/embeddings", body)
            try:
                out += [d["embedding"] for d in sorted(data["data"], key=lambda d: d.get("index", 0))]
            except (KeyError, TypeError):
                raise ProviderError("Unexpected response from the provider") from None
        return self._check_dim(out)

    def stream(self, system, messages, max_tokens=1024):
        if not self.chat_model:
            raise ProviderError("No chat model is configured for this provider")
        body = {"model": self.chat_model, "stream": True, "max_tokens": max_tokens, "temperature": 0.2,
                "messages": [{"role": "system", "content": system}] + messages}
        for line in self._lines(f"{self.base}/chat/completions", body):
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                try:
                    for c in json.loads(line[5:]).get("choices", [])[:1]:
                        t = (c.get("delta") or {}).get("content")
                        if t:
                            yield t
                except ValueError:
                    continue


class AnthropicProvider(_Http):
    adapter, semantic = "anthropic", True
    embed_model = None

    def __init__(self, key, chat_model=None, client=None, base="https://api.anthropic.com"):
        super().__init__(key, client)
        self.chat_model, self.base = chat_model, base.rstrip("/")
        self.name = f"anthropic:{chat_model}"

    def _h(self):
        return {"x-api-key": self.key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}

    def embed(self, texts, kind="document"):
        raise ProviderError("Anthropic has no embeddings API; choose another provider for embeddings")

    def stream(self, system, messages, max_tokens=1024):
        if not self.chat_model:
            raise ProviderError("No chat model is configured for this provider")
        body = {"model": self.chat_model, "max_tokens": max_tokens, "stream": True, "system": system, "messages": messages, "temperature": 0.2}
        for line in self._lines(f"{self.base}/v1/messages", body):
            if line.startswith("data:"):
                try:
                    d = json.loads(line[5:])
                except ValueError:
                    continue
                if d.get("type") == "error":
                    raise ProviderError("The provider reported an error while generating")
                if d.get("type") == "content_block_delta" and d.get("delta", {}).get("type") == "text_delta":
                    yield d["delta"]["text"]


class GeminiProvider(_Http):
    adapter = "gemini"

    def __init__(self, key, chat_model=None, embed_model=None, client=None, base="https://generativelanguage.googleapis.com/v1beta"):
        super().__init__(key, client)
        self.chat_model, self.embed_model, self.base = chat_model, embed_model, base.rstrip("/")
        self.name = f"gemini:{chat_model}"

    def _h(self):
        return {"x-goog-api-key": self.key, "Content-Type": "application/json"}      # header, never the URL

    def embed(self, texts, kind="document"):
        if not self.embed_model:
            raise ProviderError("No embedding model is configured for this provider")
        task = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
        out = []
        for i in range(0, len(texts), 64):
            reqs = [{"model": f"models/{self.embed_model}", "content": {"parts": [{"text": t}]}, "taskType": task,
                     "outputDimensionality": DIM} for t in texts[i:i + 64]]
            data = self._post(f"{self.base}/models/{self.embed_model}:batchEmbedContents", {"requests": reqs})
            try:
                out += [e["values"] for e in data["embeddings"]]
            except (KeyError, TypeError):
                raise ProviderError("Unexpected response from the provider") from None
        return self._check_dim(out)

    def stream(self, system, messages, max_tokens=1024):
        if not self.chat_model:
            raise ProviderError("No chat model is configured for this provider")
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in messages],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": max_tokens}}
        for line in self._lines(f"{self.base}/models/{self.chat_model}:streamGenerateContent?alt=sse", body):
            if line.startswith("data:"):
                try:
                    for c in json.loads(line[5:]).get("candidates", [])[:1]:
                        for p in c.get("content", {}).get("parts", []):
                            if p.get("text"):
                                yield p["text"]
                except ValueError:
                    continue


ADAPTERS = {"openai_compatible": "OpenAI-compatible (OpenAI, OpenRouter, Groq, Together, Mistral, DeepSeek, Ollama, LM Studio, vLLM...)",
            "anthropic": "Anthropic (Claude), chat only", "gemini": "Google Gemini"}
PRESETS = [
    {"id": "openai", "label": "OpenAI", "adapter": "openai_compatible", "base_url": "https://api.openai.com/v1", "embeddings": True},
    {"id": "openrouter", "label": "OpenRouter", "adapter": "openai_compatible", "base_url": "https://openrouter.ai/api/v1", "embeddings": False},
    {"id": "groq", "label": "Groq", "adapter": "openai_compatible", "base_url": "https://api.groq.com/openai/v1", "embeddings": False},
    {"id": "together", "label": "Together AI", "adapter": "openai_compatible", "base_url": "https://api.together.xyz/v1", "embeddings": True},
    {"id": "mistral", "label": "Mistral", "adapter": "openai_compatible", "base_url": "https://api.mistral.ai/v1", "embeddings": True},
    {"id": "deepseek", "label": "DeepSeek", "adapter": "openai_compatible", "base_url": "https://api.deepseek.com/v1", "embeddings": False},
    {"id": "ollama", "label": "Ollama (local; needs ALLOW_PRIVATE_PROVIDER_URLS)", "adapter": "openai_compatible", "base_url": "http://localhost:11434/v1", "embeddings": True},
    {"id": "anthropic", "label": "Anthropic", "adapter": "anthropic", "base_url": "https://api.anthropic.com", "embeddings": False},
    {"id": "gemini", "label": "Google Gemini", "adapter": "gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta", "embeddings": True},
]   # base URLs and embedding support are starting points: verify against each provider's current documentation


def make_adapter(kind, key, base_url, chat_model, embed_model, client=None):
    if kind == "openai_compatible":
        return OpenAICompatible(key, base_url, chat_model, embed_model, client)
    if kind == "anthropic":
        return AnthropicProvider(key, chat_model, client, base_url or "https://api.anthropic.com")
    if kind == "gemini":
        return GeminiProvider(key, chat_model, embed_model, client, base_url or "https://generativelanguage.googleapis.com/v1beta")
    raise ValueError(f"Unknown adapter '{kind}'")


def build_providers(s):
    """Deployment-wide default from environment. Users may override with their own encrypted profiles."""
    if s.ai_provider == "local":
        return HashingEmbedder(), ExtractiveProvider()
    if not s.ai_api_key and s.ai_provider != "openai_compatible":
        raise RuntimeError(f"AI_PROVIDER={s.ai_provider} requires AI_API_KEY on the server")
    a = make_adapter(s.ai_provider, s.ai_api_key, s.ai_base_url, s.ai_chat_model, s.ai_embedding_model)
    can_embed = bool(s.ai_embedding_model) and s.ai_provider != "anthropic"
    return (a if can_embed else HashingEmbedder()), a
