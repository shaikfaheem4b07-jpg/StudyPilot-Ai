# Deploying StudyPilot (Netlify frontend + container backend)

**Why two places?** Netlify serves static sites and short serverless functions. This backend needs a long-running process
(background PDF worker, streamed answers), a persistent file store and PostgreSQL, so it runs on a container host
(Render, Railway, Fly.io or similar; check their current pricing and limits). Netlify forwards `/api/*` to it.

## 1. Database
PostgreSQL 14+ with the **pgvector** extension and **UTF-8** encoding (Neon, Supabase, Railway, Render and others offer it).
The migration enables pgvector if it is allowed; otherwise StudyPilot still works using a slower Python search.

## 2. Backend (any host that runs a Dockerfile)
Build from this folder's `Dockerfile`. Set environment variables:

| Variable | Value |
|---|---|
| `DATABASE_URL` | `postgresql+psycopg://USER:PASSWORD@HOST:5432/DBNAME` |
| `ENCRYPTION_KEYS` | `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"` (keep it; losing it makes saved user API keys unreadable) |
| `CORS_ORIGINS` | `["https://YOUR-FRONTEND-ORIGIN"]` (exact origin, JSON list; add the preview and production origins) |
| `COOKIE_SECURE` | `true` |
| `AI_PROVIDER` etc. | optional deployment-wide AI; users can add their own keys in the app |

**Mount a persistent disk at `/data`.** Uploaded PDFs live in `/data/storage`; on hosts without a disk they disappear on every
redeploy. (An S3 storage adapter is not built yet.) Run **one** instance: the login throttle and background worker are per-process.

Check: `https://YOUR-BACKEND-HOST/health` returns `{"status":"ok"}`, and `/api/docs` shows the API.

## 3. Frontend on Netlify
Copy `netlify.toml` into the frontend repo, replace `YOUR-BACKEND-HOST`, redeploy. The frontend must call **relative** URLs
(`/api/v1/...`) with `credentials: "include"` (or same-origin default), and send `Content-Type: application/json`.

Netlify proxy rewrites have time and size limits I could not verify. If long streamed answers or large PDF uploads are cut off,
use a custom domain instead: frontend at `app.yourdomain.com`, API at `api.yourdomain.com` (same registrable domain, so
cookies stay same-site), and set `CORS_ORIGINS` to the app origin. `*.netlify.app` and similar preview domains count as
separate sites, so they cannot share cookies without the proxy.

## 4. Before real users
Back up the database and `/data`; keep `ENCRYPTION_KEYS` in your host's secret store; rotate keys by putting the new key
first (`NEW,OLD`); never expose the database publicly; enable HTTPS only (hosts do this); test with two accounts that
neither can open the other's documents.
