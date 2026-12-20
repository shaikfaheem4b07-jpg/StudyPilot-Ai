import os

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.config import Settings
from app.main import create_app

PW = "correct-horse-battery"


def alembic_cfg(url):
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


@pytest.fixture
def db_url(tmp_path):
    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 't.db'}"
    if url.startswith("postgresql"):
        e = create_engine(url)
        with e.begin() as c:
            c.execute(text("DROP SCHEMA public CASCADE"))
            c.execute(text("CREATE SCHEMA public"))
        e.dispose()
    os.environ.pop("DATABASE_URL", None)
    command.upgrade(alembic_cfg(url), "head")       # tests run on the real migrations
    return url


@pytest.fixture
def settings(db_url, tmp_path):
    return Settings(database_url=db_url, cookie_secure=False, cors_origins=["http://localhost:5173"], _env_file=None,
                    storage_dir=str(tmp_path / "storage"), job_runner="manual")


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def make_client(settings):
    made = []

    def _make():
        c = TestClient(create_app(settings))
        made.append(c)
        return c
    yield _make
    for c in made:
        c.close()


def register(c, email="ada@univ.edu", pw=PW, **kw):
    return c.post("/api/v1/auth/register", json={"email": email, "password": pw, **kw})
