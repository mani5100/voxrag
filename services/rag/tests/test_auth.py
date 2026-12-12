"""Accounts and access tokens, offline: in-memory users, the real routers."""

import time

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import auth
from app.api.routes import public, router
from app.config import Settings
from app.core.auth import TokenIssuer, hash_password
from app.core.users import InMemoryUserStore

SECRET = "test-secret-" + "x" * 40


def make_app(**settings) -> FastAPI:
    app = FastAPI()
    app.include_router(public)
    app.include_router(auth.router)
    app.include_router(router)
    app.state.settings = Settings(openai_api_key="test", **settings)
    app.state.users = InMemoryUserStore()
    app.state.tokens = TokenIssuer(SECRET, minutes=60)
    app.state.store = PingStub()
    return app


class PingStub:
    async def ping(self):
        return True


@pytest.fixture
def client():
    with TestClient(make_app()) as c:
        yield c


def register(client, email="ana@example.com", password="correct horse"):
    return client.post("/auth/register", json={"email": email, "password": password})


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_register_signs_in_and_me_returns_the_account(client):
    response = register(client, email="  Ana@Example.COM ")
    assert response.status_code == 201
    body = response.json()
    assert body["token_type"] == "bearer" and body["expires_in"] == 3600
    assert body["user"]["email"] == "ana@example.com" and body["user"]["role"] == "user"
    me = client.get("/auth/me", headers=bearer(body["access_token"]))
    assert me.status_code == 200 and me.json()["id"] == body["user"]["id"]
    assert "password" not in str(me.json())


def test_register_rejects_duplicates_short_passwords_and_bad_emails(client):
    assert register(client).status_code == 201
    taken = register(client, email="ANA@example.com")
    assert taken.status_code == 409 and "already exists" in taken.json()["detail"]
    assert register(client, email="b@example.com", password="short").status_code == 422
    assert register(client, email="not-an-email").status_code == 422


def test_login(client):
    register(client)
    ok = client.post("/auth/login", json={"email": "ANA@example.com", "password": "correct horse"})
    assert ok.status_code == 200 and ok.json()["access_token"]
    for email, password in [("ana@example.com", "wrong password"), ("nobody@example.com", "correct horse")]:
        bad = client.post("/auth/login", json={"email": email, "password": password})
        # Same answer for a wrong password and an unknown email: nothing reveals who has an account.
        assert bad.status_code == 401 and bad.json()["detail"] == "Email or password is incorrect"


def test_every_route_but_health_and_auth_needs_a_token(client):
    assert client.get("/health").status_code == 200
    for method, path in [("get", "/conversations"), ("get", "/documents"), ("delete", "/documents/x"),
                         ("post", "/query"), ("get", "/conversations/abc")]:
        response = getattr(client, method)(path)
        assert response.status_code == 401, path
        assert response.headers["www-authenticate"] == "Bearer"


def test_bad_expired_and_orphaned_tokens_are_rejected(client):
    user = register(client).json()["user"]
    assert client.get("/auth/me", headers=bearer("not-a-token")).status_code == 401
    forged = jwt.encode({"sub": user["id"], "exp": time.time() + 60}, "another-secret-" + "y" * 40, "HS256")
    assert client.get("/auth/me", headers=bearer(forged)).status_code == 401
    expired = jwt.encode({"sub": user["id"], "exp": time.time() - 1}, SECRET, "HS256")
    response = client.get("/auth/me", headers=bearer(expired))
    assert response.status_code == 401 and "expired" in response.json()["detail"]
    no_expiry = jwt.encode({"sub": user["id"]}, SECRET, "HS256")
    assert client.get("/auth/me", headers=bearer(no_expiry)).status_code == 401


async def test_deleted_account_token_stops_working():
    app = make_app()
    with TestClient(app) as client:
        body = register(client).json()
        await app.state.users.delete(body["user"]["id"])
        response = client.get("/auth/me", headers=bearer(body["access_token"]))
        assert response.status_code == 401 and "no longer exists" in response.json()["detail"]


async def test_admin_dependency():
    app = make_app()
    users = app.state.users
    plain = await users.create("u@example.com", hash_password("password1"))
    admin = await users.create("a@example.com", hash_password("password1"), role="admin")
    with pytest.raises(Exception) as refused:
        await auth.admin_user(plain)
    assert refused.value.status_code == 403
    assert await auth.admin_user(admin) is admin


def test_registration_can_be_turned_off():
    with TestClient(make_app(allow_registration=False)) as client:
        response = register(client)
        assert response.status_code == 403
