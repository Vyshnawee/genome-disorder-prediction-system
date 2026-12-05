# Minimal JWT stub for local testing (no signature verification)
import base64
import json
import time
from typing import Any, Dict, List

def _b64_encode(data: Any) -> str:
    json_bytes = json.dumps(data, separators=(',', ':')).encode()
    b64 = base64.urlsafe_b64encode(json_bytes).rstrip(b"=")
    return b64.decode()

def _b64_decode(data: str) -> Any:
    padding = "=" * (-len(data) % 4)
    json_bytes = base64.urlsafe_b64decode(data + padding)
    return json.loads(json_bytes)

def encode(payload: Dict[str, Any], key: str, algorithm: str = "HS256") -> str:
    """Encode a JWT without a real signature (for testing only)."""
    header = {"alg": algorithm, "typ": "JWT"}
    return f"{_b64_encode(header)}.{_b64_encode(payload)}."

def decode(token: str, key: str, algorithms: List[str] = None) -> Dict[str, Any]:
    """Decode a JWT without verifying signature (testing stub)."""
    try:
        header_b64, payload_b64, _ = token.split(".")
    except ValueError:
        raise ValueError("Invalid token format")
    return _b64_decode(payload_b64)
