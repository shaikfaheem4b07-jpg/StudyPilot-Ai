import pytest
from alembic import command
from sqlalchemy import create_engine, inspect, text

from .conftest import PW, alembic_cfg, register

A = "/api/v1"


def rows(url, sql, **p):
    e = create_engine(url)
    with e.connect() as c:
        out = c.execute(text(sql), p).fetchall()
    e.dispose()
    return out


# ---------- registration ----------
def test_register_creates_user_profile_and_session(client, db_url):
    r = register(client, display_name="Ada")
    assert r.status_code == 201
    j = r.json()
    assert j["email"] == "ada@univ.edu" and j["profile"]["display_name"] == "Ada"
    set_cookie = r.headers["set-cookie"].lower()
    assert "httponly" in set_cookie and "samesite=lax" in set_cookie
    assert client.get(f"{A}/auth/me").status_code == 200       # logged in straight away
    assert rows(db_url, "select count(*) from profiles")[0][0] == 1


def test_email_is_case_insensitive_and_unique(client):
    assert register(client, "Ada@Univ.edu").status_code == 201
    assert register(client, "ada@univ.EDU").status_code == 409


@pytest.mark.parametrize("pw", ["short", "x" * 129])
def test_weak_or_oversized_password_rejected(client, pw):
    assert register(client, pw=pw).status_code == 422


def test_password_cannot_equal_email(client):
    assert register(client, "longemail@univ.edu", "longemail@univ.edu").status_code == 422


def test_password_and_token_are_never_stored_in_plaintext(client, db_url):
    r = register(client)
    token = client.cookies.get("sp_session")
    h = rows(db_url, "select password_hash from users")[0][0]
    assert h.startswith("$argon2id$") and PW not in h
    stored = rows(db_url, "select token_hash from sessions")[0][0]
    assert stored != token and len(stored) == 64               # only a SHA-256 of the cookie is kept
    for body in (r.text, client.get(f"{A}/auth/me").text, client.get(f"{A}/profile").text):
        assert "argon2" not in body and "password" not in body.lower() and "token_hash" not in body


# ---------- login / logout ----------
def test_login_success_and_wrong_password(client):
    register(client)
    client.post(f"{A}/auth/logout")
    assert client.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": "nope-nope-nope"}).status_code == 401
    ok = client.post(f"{A}/auth/login", json={"email": "ADA@univ.edu", "password": PW})
    assert ok.status_code == 200 and client.get(f"{A}/auth/me").status_code == 200


def test_unknown_email_and_wrong_password_look_identical(client):
    register(client)
    a = client.post(f"{A}/auth/login", json={"email": "ghost@univ.edu", "password": PW})
    b = client.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": "wrong-wrong-1"})
    assert a.status_code == b.status_code == 401 and a.json() == b.json()


def test_login_rate_limit(client):
    register(client)
    client.post(f"{A}/auth/logout")
    for _ in range(5):
        assert client.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": "bad-bad-bad-1"}).status_code == 401
    assert client.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": PW}).status_code == 429


def test_logout_revokes_server_side_even_if_cookie_is_replayed(client, db_url):
    register(client)
    stolen = client.cookies.get("sp_session")
    assert client.post(f"{A}/auth/logout").status_code == 204
    assert client.get(f"{A}/auth/me").status_code == 401
    client.cookies.set("sp_session", stolen)                  # attacker replays the old cookie
    assert client.get(f"{A}/auth/me").status_code == 401
    assert rows(db_url, "select count(*) from sessions where revoked_at is not null")[0][0] == 1


def test_login_issues_a_fresh_token_each_time(client):
    register(client)
    first = client.cookies.get("sp_session")
    client.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": PW})
    assert client.cookies.get("sp_session") != first


# ---------- sessions ----------
def test_expired_session_is_rejected(client, db_url):
    register(client)
    e = create_engine(db_url)
    with e.begin() as c:
        c.execute(text("update sessions set expires_at = '2000-01-01 00:00:00'"))
    e.dispose()
    assert client.get(f"{A}/auth/me").status_code == 401


def test_logout_all_signs_out_every_device(make_client):
    a, b = make_client(), make_client()
    register(a)
    b.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": PW})
    assert b.get(f"{A}/auth/me").status_code == 200
    assert a.post(f"{A}/auth/logout-all").status_code == 204
    assert b.get(f"{A}/auth/me").status_code == 401


def test_password_change_keeps_this_session_and_revokes_others(make_client):
    a, b = make_client(), make_client()
    register(a)
    b.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": PW})
    assert a.post(f"{A}/account/password", json={"current_password": "wrong-wrong-1", "new_password": "brand-new-passw0rd"}).status_code == 403
    assert a.post(f"{A}/account/password", json={"current_password": PW, "new_password": "brand-new-passw0rd"}).status_code == 204
    assert a.get(f"{A}/auth/me").status_code == 200 and b.get(f"{A}/auth/me").status_code == 401
    a.post(f"{A}/auth/logout")
    assert a.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": PW}).status_code == 401
    assert a.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": "brand-new-passw0rd"}).status_code == 200


# ---------- protection & authorization ----------
@pytest.mark.parametrize("method,path", [("get", "/auth/me"), ("get", "/profile"), ("patch", "/profile"),
                                         ("get", "/subjects"), ("post", "/subjects"), ("post", "/auth/logout-all"),
                                         ("post", "/account/password"), ("delete", "/subjects/00000000-0000-0000-0000-000000000000")])
def test_private_routes_require_login(client, method, path):
    assert getattr(client, method)(A + path).status_code == 401 or getattr(client, method)(A + path, json={}).status_code == 401


def test_users_cannot_see_or_delete_each_others_data(make_client):
    a, b = make_client(), make_client()
    register(a, "a@univ.edu")
    register(b, "b@univ.edu")
    sid = a.post(f"{A}/subjects", json={"name": "AI"}).json()["id"]
    assert b.get(f"{A}/subjects").json() == []                          # not listed
    assert b.delete(f"{A}/subjects/{sid}").status_code == 404           # existence not revealed
    assert [s["id"] for s in a.get(f"{A}/subjects").json()] == [sid]    # untouched
    assert b.post(f"{A}/subjects", json={"name": "AI"}).status_code == 201   # same name allowed per user
    assert a.post(f"{A}/subjects", json={"name": "AI"}).status_code == 409   # but unique within a user


def test_profile_update_persists_and_validates(client):
    register(client)
    r = client.patch(f"{A}/profile", json={"display_name": "Ada L.", "institution": "UoL", "theme": "light"})
    assert r.status_code == 200 and client.get(f"{A}/profile").json()["theme"] == "light"
    assert client.patch(f"{A}/profile", json={"theme": "neon"}).status_code == 422


def test_cross_origin_writes_are_blocked(client):
    r = client.post(f"{A}/auth/register", json={"email": "x@univ.edu", "password": PW}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    ok = client.post(f"{A}/auth/register", json={"email": "x@univ.edu", "password": PW}, headers={"Origin": "http://localhost:5173"})
    assert ok.status_code == 201


def test_security_headers(client):
    r = client.get(f"{A}/auth/me")
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-store"


# ---------- persistence & account deletion ----------
def test_data_survives_an_app_restart(make_client):
    a = make_client()
    register(a)
    a.post(f"{A}/subjects", json={"name": "Algorithms", "code": "25CS301"})
    a.patch(f"{A}/profile", json={"bio": "hello"})
    b = make_client()                      # brand-new app + engine on the same database
    assert b.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": PW}).status_code == 200
    assert b.get(f"{A}/subjects").json()[0]["code"] == "25CS301"
    assert b.get(f"{A}/profile").json()["bio"] == "hello"
    assert a.get(f"{A}/auth/me").status_code == 200       # the first session is still valid after "restart"


def test_delete_account_cascades_everything(client, db_url):
    register(client)
    client.post(f"{A}/subjects", json={"name": "AI"})
    assert client.request("DELETE", f"{A}/account", json={"password": "wrong-wrong-1"}).status_code == 403
    assert client.request("DELETE", f"{A}/account", json={"password": PW}).status_code == 204
    for t in ("users", "profiles", "sessions", "subjects"):
        assert rows(db_url, f"select count(*) from {t}")[0][0] == 0, t
    assert client.post(f"{A}/auth/login", json={"email": "ada@univ.edu", "password": PW}).status_code == 401


# ---------- schema ----------
WANTED = {"users", "profiles", "sessions", "subjects", "documents", "conversations", "messages", "quizzes",
          "notes", "flashcards", "study_plans", "achievements", "user_achievements", "study_rooms", "room_members", "audit_logs",
          "document_pages", "document_chunks", "processing_jobs", "conversation_documents", "ai_provider_profiles"}


def test_schema_has_required_entities_and_every_foreign_key_is_indexed(db_url):
    insp = inspect(create_engine(db_url))
    assert WANTED <= set(insp.get_table_names())
    missing = []
    for t in WANTED:
        idx = [i["column_names"][0] for i in insp.get_indexes(t)]
        idx += [u["column_names"][0] for u in insp.get_unique_constraints(t)]
        idx += insp.get_pk_constraint(t)["constrained_columns"][:1]
        for fkey in insp.get_foreign_keys(t):
            assert fkey["options"].get("ondelete") in ("CASCADE", "SET NULL"), (t, fkey)
            if fkey["constrained_columns"][0] not in idx:
                missing.append((t, fkey["constrained_columns"]))
    assert not missing


def test_migrations_downgrade_and_upgrade_cleanly(db_url):
    cfg = alembic_cfg(db_url)
    command.downgrade(cfg, "base")
    assert not (WANTED & set(inspect(create_engine(db_url)).get_table_names()))
    command.upgrade(cfg, "head")
    assert WANTED <= set(inspect(create_engine(db_url)).get_table_names())


def test_database_url_gets_psycopg_driver():
    from app.config import Settings
    assert Settings(database_url="postgres://u:p@h/db").database_url == "postgresql+psycopg://u:p@h/db"
    assert Settings(database_url="postgresql://u:p@h/db").database_url == "postgresql+psycopg://u:p@h/db"
    assert Settings(database_url="postgresql+psycopg://u:p@h/db").database_url == "postgresql+psycopg://u:p@h/db"
    assert Settings(database_url="sqlite:///x.db").database_url == "sqlite:///x.db"
