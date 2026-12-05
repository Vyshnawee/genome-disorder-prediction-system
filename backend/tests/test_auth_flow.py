import pytest
from fastapi.testclient import TestClient
from jwt import decode as jwt_decode
from app.core.security import decode_access_token
from app.models.user import User
from app.database.session import get_db

# Helper to extract token payload
def get_token_payload(token: str):
    # decode without verification for testing (settings secret is known via env)
    return jwt_decode(token, options={"verify_signature": False})

def test_register_success(client: TestClient):
    response = client.post(
        "/api/auth/register",
        json={"full_name": "Test User", "email": "test@example.com", "password": "Password123!"},
    )
    assert response.status_code == 201
    data = response.json()
    assert "access_token" in data
    # Verify password not stored in plain text
    # Obtain a fresh DB session from the overridden dependency
    db_session_gen = client.app.dependency_overrides.get(get_db)
    assert db_session_gen is not None, "DB dependency not overridden"
    db_session = next(db_session_gen())
    try:
        db_user = db_session.query(User).filter(User.email == "test@example.com").first()
        # password_hash should not equal the raw password
        assert db_user is not None, "User not found in DB"
        assert db_user.password_hash != "Password123!"
    finally:
        db_session.close()

def test_register_duplicate_email(client: TestClient):
    # First registration
    client.post(
        "/api/auth/register",
        json={"full_name": "Dup User", "email": "dup@example.com", "password": "Password123!"},
    )
    # Attempt duplicate
    dup_resp = client.post(
        "/api/auth/register",
        json={"full_name": "Dup User2", "email": "dup@example.com", "password": "AnotherPass!"},
    )
    assert dup_resp.status_code == 409

def test_login_success_and_jwt(client: TestClient):
    # Register first
    client.post(
        "/api/auth/register",
        json={"full_name": "Login User", "email": "login@example.com", "password": "SecurePass1!"},
    )
    # Login
    resp = client.post(
        "/api/auth/login",
        json={"email": "login@example.com", "password": "SecurePass1!"},
    )
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    payload = get_token_payload(token)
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
        json={"full_name": "Me User", "email": "me@example.com", "password": "Pass123!"},
    )
    token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    me_resp = client.get("/api/auth/me", headers=headers)
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == "me@example.com"

def test_protected_endpoint_without_token(client: TestClient):
    # /api/predictions is protected; expect 401
    resp = client.get("/api/predictions")
    assert resp.status_code == 401

def test_protected_endpoint_invalid_token(client: TestClient):
    headers = {"Authorization": "Bearer invalidtoken"}
    resp = client.get("/api/auth/me", headers=headers)
    assert resp.status_code == 401

def test_token_expiration(client: TestClient, monkeypatch):
    # Monkeypatch settings to a short expiry
    from backend.app.core import config
    monkeypatch.setattr(config.get_settings().__class__, "ACCESS_TOKEN_EXPIRE_MINUTES", 0)
    reg = client.post(
        "/api/auth/register",
        json={"full_name": "Exp User", "email": "exp@example.com", "password": "Pass123!"},
    )
    token = reg.json()["access_token"]
    # Token should be already expired
    payload = decode_access_token(token)
    # "exp" should be <= now
    from datetime import datetime, timezone
    now_ts = int(datetime.now(timezone.utc).timestamp())
    assert payload["exp"] <= now_ts
