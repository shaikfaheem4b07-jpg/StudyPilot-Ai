# StudyPilot API

FastAPI · SQLAlchemy 2.0 · Alembic · PostgreSQL + pgvector (SQLite for dev) · Argon2id · any AI provider

## Run
```bash
pip install -r requirements-dev.txt
cp .env.example .env              # set DATABASE_URL and ENCRYPTION_KEYS
docker compose up -d db           # optional: Postgres with pgvector
alembic upgrade head
uvicorn app.main:create_app --factory --reload      # docs at /api/docs
python -m app.worker              # only if JOB_RUNNER=external
```
Deploying: see **DEPLOY.md** (Docker image + Netlify proxy).

## Test
```bash
pytest -q                                                         # SQLite
TEST_DATABASE_URL=postgresql+psycopg://user:pw@host/db pytest -q  # PostgreSQL (the DB is wiped!)
```
Create a **UTF-8** PostgreSQL database; a SQL_ASCII cluster makes psycopg return bytes.

## Use any AI provider
Each user adds their own provider under `POST /api/v1/ai/profiles` (key is encrypted, never returned). Adapters:
`openai_compatible` (OpenAI, OpenRouter, Groq, Together, Mistral, DeepSeek, Ollama, LM Studio, vLLM...), `anthropic` (chat only), `gemini`.
Chat and embeddings can come from different profiles (Claude has no embeddings API).
Resolution per request: user's default profile, then the deployment default (`AI_*` env), then local extractive mode.
`POST /ai/profiles/{id}/test` checks the key, models and the embedding dimension.

**Embedding dimension:** vectors are stored as 768 dimensions. Use a model that supports it (OpenAI `text-embedding-3-*` is sent `dimensions=768`; Gemini uses `outputDimensionality`; many local models such as nomic-embed are 768). A model returning another size is refused with a clear message.
**Switching embedding models** never mixes vector spaces: each document records its space; documents from a different space are skipped (and listed) until re-processed with `POST /documents/{id}/reprocess`.

## Endpoints (`/api/v1`)
Auth: `/auth/register|login|logout|logout-all|me` · Account: `/profile`, `/account/password`, `DELETE /account` · `/subjects`
Documents: `POST /documents` (multi-file) · `GET /documents?q=&subject_id=&status=&sort=` · `GET|PATCH|DELETE /documents/{id}` · `/documents/{id}/file|pages/{n}|summary|reprocess` · `POST /search`
Chat: `/chat/conversations` (CRUD) · `POST /chat/conversations/{id}/messages` (`"stream": true` for Server-Sent Events: `meta`, `token`, `done`, `error`)
AI: `/ai/adapters` · `/ai/profiles` (CRUD) · `/ai/profiles/{id}/test` · `/ai/status`

## Security model
Argon2id passwords; hashed server-side sessions in HttpOnly cookies; Origin checks; every query owner-scoped (other users' records are 404); uploads validated by content, stored under server-generated keys; provider keys AES-encrypted (Fernet, rotatable), never in responses, URLs or logs; provider URLs checked against SSRF (private/loopback/metadata addresses blocked, re-checked on every call, redirects never followed); document text is treated as untrusted data.
Cookies are first-party only when the API shares the site's domain. Proxy `/api/*` through Netlify (`[[redirects]] from="/api/*" to="https://YOUR-API/api/:splat" status=200 force=true`).

## Honest limits
- Local mode is keyword search + extractive answers, not semantic. Connect a provider for real answers.
- Scanned PDFs fail with an explicit message (no OCR yet). Citations are page-level.
- Not yet built: usage/cost tracking, spend caps, circuit breaker, Azure OpenAI adapter, S3 storage, email verification, password reset, the frontend wiring.
- The Gemini, OpenAI-compatible and Anthropic adapters are tested against mocked HTTP, **not** against the live services here. Run a real `POST /ai/profiles/{id}/test` with your key before relying on them.
