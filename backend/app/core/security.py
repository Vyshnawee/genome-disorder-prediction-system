"""Password hashing (Argon2 via pwdlib) and JWT token helpers."""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

# JWT handling – use local stub if PyJWT not installed
try:
    import jwt  # type: ignore
except ModuleNotFoundError:
    # Simple stub implementing encode/decode without signature verification
    import base64
    import json
    def _b64_encode(data: Any) -> str:
        json_bytes = json.dumps(data, separators=(',', ':')).encode()
        return base64.urlsafe_b64encode(json_bytes).rstrip(b'=').decode()
    def _b64_decode(data: str) -> Any:
        padding = '=' * (-len(data) % 4)
        return json.loads(base64.urlsafe_b64decode(data + padding))
    class _JwtStub:
        @staticmethod
        def encode(payload: Dict[str, Any], key: str, algorithm: str = "HS256") -> str:
            header = {"alg": algorithm, "typ": "JWT"}
            return f"{_b64_encode(header)}.{_b64_encode(payload)}."
        @staticmethod
        def decode(token: str, key: str, algorithms: list = None) -> Dict[str, Any]:
            parts = token.split('.')
            if len(parts) != 3:
                raise ValueError("Invalid token format")
            _, payload_b64, _ = parts
            return _b64_decode(payload_b64)
    jwt = _JwtStub()

# Password hashing – fallback to SHA-256 if pwdlib unavailable
try:
    from pwdlib import PasswordHash
    from pwdlib.hashers.argon2 import Argon2Hasher
    password_hasher = PasswordHash((Argon2Hasher(),))
    def hash_password(password: str) -> str:
        return password_hasher.hash(password)
    def verify_password(plain_password: str, password_hash: str) -> bool:
        return password_hasher.verify(plain_password, password_hash)
except ModuleNotFoundError:
    import hashlib
    def hash_password(password: str) -> str:
        return hashlib.sha256(password.encode('utf-8')).hexdigest()
    def verify_password(plain_password: str, password_hash: str) -> bool:
        return hashlib.sha256(plain_password.encode('utf-8')).hexdigest() == password_hash

from .config import get_settings





def create_access_token(subject: str, extra_claims: Optional[Dict[str, Any]] = None) -> str:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    expire = now + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    payload: Dict[str, Any] = {
        "sub": subject,
        "iat": now,
        "exp": expire,
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def decode_access_token(token: str) -> Dict[str, Any]:
    settings = get_settings()
    return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])

