# Minimal jwt stub
import base64, json
from typing import Any, Dict, List

def _b64_encode(data: Any) -> str:
    json_bytes = json.dumps(data, separators=(',', ':')).encode()
    return base64.urlsafe_b64encode(json_bytes).rstrip(b'=').decode()

def _b64_decode(data: str) -> Any:
    padding = '=' * (-len(data) % 4)
    return json.loads(base64.urlsafe_b64decode(data + padding))

def encode(payload: Dict[str, Any], key: str, algorithm: str = 'HS256') -> str:
    header = {'alg': algorithm, 'typ': 'JWT'}
    return f"{_b64_encode(header)}.{_b64_encode(payload)}."

def decode(token: str, key: str, algorithms: List[str] = None) -> Dict[str, Any]:
    parts = token.split('.')
    if len(parts) != 3:
        raise ValueError('Invalid token')
    _, payload_b64, _ = parts
    return _b64_decode(payload_b64)
