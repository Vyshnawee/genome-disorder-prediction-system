"""Authentication flow integration tests using real Argon2 password hashing and PyJWT verification."""

from datetime import datetime, timezone
import jwt
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.security import decode_access_token
from app.database.session import get_db
from app.models.user import User


def get_verified_token_payload(token: str):
    settings = get_settings()
    return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])


def test_register_success(client: TestClient):
    response = client.post(
        "/api/auth/register",
        json={"full_name": "Test User", "email": "test@example.com", "password": "Password123!"},
    )
    assert response.status_code == 201
    data = response.json()
    assert "access_token" in data

    db_session_gen = client.app.dependency_overrides.get(get_db)
    assert db_session_gen is not None, "DB dependency not overridden"
    db_session = next(db_session_gen())
    try:
        db_user = db_session.query(User).filter(User.email == "test@example.com").first()
        assert db_user is not None, "User not found in DB"
        assert db_user.password_hash != "Password123!"
        assert db_user.password_hash.startswith("$argon2")
    finally:
        db_session.close()


def test_register_duplicate_email(client: TestClient):
    first = client.post(
        "/api/auth/register",
        json={"full_name": "Dup User", "email": "dup@example.com", "password": "Password123!"},
    )
    assert first.status_code == 201

    dup_resp = client.post(
        "/api/auth/register",
        json={"full_name": "Dup User2", "email": "dup@example.com", "password": "AnotherPass!"},
    )
    assert dup_resp.status_code == 409


def test_login_success_and_jwt(client: TestClient):
    client.post(
        "/api/auth/register",
        json={"full_name": "Login User", "email": "login@example.com", "password": "SecurePass1!"},
    )
    resp = client.post(
        "/api/auth/login",
        json={"email": "login@example.com", "password": "SecurePass1!"},
    )
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    payload = get_verified_token_payload(token)
    assert payload["sub"] is not None
    assert payload["email"] == "login@example.com"


def test_login_wrong_password(client: TestClient):
    client.post(
        "/api/auth/register",
        json={"full_name": "Wrong Pass", "email": "wrong@example.com", "password": "RightPass1!"},
    )
    resp = client.post(
        "/api/auth/login",
        json={"email": "wrong@example.com", "password": "Incorrect!"},
    )
    assert resp.status_code == 401


def test_login_unregistered_email(client: TestClient):
    resp = client.post(
        "/api/auth/login",
        json={"email": "nosuch@example.com", "password": "DoesntMatter1!"},
    )
    assert resp.status_code == 401


def test_me_endpoint_with_valid_token(client: TestClient):
    reg = client.post(
        "/api/auth/register",
        json={"full_name": "Me User", "email": "me@example.com", "password": "Password123!"},
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    me_resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == "me@example.com"


def test_protected_endpoint_without_token(client: TestClient):
    resp = client.get("/api/predictions")
    assert resp.status_code == 401


def test_protected_endpoint_invalid_token(client: TestClient):
    resp = client.get("/api/auth/me", headers={"Authorization": "Bearer invalidtoken"})
    assert resp.status_code == 401


def test_token_expiration(client: TestClient, monkeypatch):
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "-1")
    get_settings.cache_clear()
    try:
        reg = client.post(
            "/api/auth/register",
            json={"full_name": "Exp User", "email": "exp@example.com", "password": "Password123!"},
        )
        assert reg.status_code == 201
        token = reg.json()["access_token"]

        with pytest.raises(jwt.ExpiredSignatureError):
            decode_access_token(token)

        unverified = jwt.decode(token, options={"verify_signature": False})
        assert unverified["exp"] < int(datetime.now(timezone.utc).timestamp())

        me_resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me_resp.status_code == 401
    finally:
        monkeypatch.delenv("ACCESS_TOKEN_EXPIRE_MINUTES", raising=False)
        get_settings.cache_clear()
