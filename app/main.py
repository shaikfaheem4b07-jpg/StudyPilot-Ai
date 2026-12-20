import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from . import jobs
from .ai import build_providers
from .ai_routes import router as ai_router
from .chat_routes import router as chat_router
from .config import Settings, get_settings
from .docs_routes import router as docs_router
from .routes import api
from .security import LoginLimiter
from .storage import LocalStorage

UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}


def create_app(settings: Settings | None = None, *, chat=None, embedder=None) -> FastAPI:
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(a):
        stop = threading.Event()
        t = None
        if s.job_runner == "thread":                       # background worker for large PDFs
            t = threading.Thread(target=jobs.worker_loop, args=(a, stop), daemon=True)
            t.start()
        yield
        stop.set()

    app = FastAPI(title="StudyPilot API", docs_url="/api/docs", openapi_url="/api/openapi.json", lifespan=lifespan)
    engine = create_engine(s.database_url, pool_pre_ping=True)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", lambda c, _: c.execute("PRAGMA foreign_keys=ON"))
    emb, ch = build_providers(s)
    app.state.settings, app.state.engine = s, engine
    app.state.sessionmaker = sessionmaker(engine, expire_on_commit=False)
    app.state.limiter = LoginLimiter(s.login_max_attempts, s.login_window_seconds)
    app.state.embedder, app.state.chat = embedder or emb, chat or ch
    app.state.storage, app.state.pgvector = LocalStorage(s.storage_dir), None
    app.state.http_factory = None            # tests inject a mock transport here

    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Content-Type"])

    @app.middleware("http")
    async def guards(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method in UNSAFE and origin:
            own = f"{request.url.scheme}://{request.headers.get('host', '')}"
            if origin not in s.cors_origins and origin != own:
                return JSONResponse({"detail": "Cross-origin request blocked"}, status_code=403)
        resp = await call_next(request)
        resp.headers.update({"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer"})
        if request.url.path.startswith("/api/") and "cache-control" not in resp.headers:
            resp.headers["Cache-Control"] = "no-store"
        if s.cookie_secure:
            resp.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return resp

    for r in (api, docs_router, chat_router, ai_router):
        app.include_router(r)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app
