"""Demo authentication: PBKDF2 password hashes and HMAC-signed session tokens."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

from pydantic import BaseModel

from nexusrag.config import Settings, get_settings
from nexusrag.models import Role

ITERATIONS = 210_000


class User(BaseModel):
    username: str
    display_name: str
    role: Role
    password_hash: str


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _scheme, iterations, salt, expected = stored.split("$")
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), int(iterations))
    except ValueError:
        return False
    return hmac.compare_digest(digest.hex(), expected)


class UserStore:
    def __init__(self, path: Path | None = None):
        self.path = path or get_settings().users_file
        self._users: dict[str, User] = {}
        self.reload()

    def reload(self) -> None:
        if not self.path.exists():
            self._users = {}
            return
        payload = json.loads(self.path.read_text())
        self._users = {entry["username"]: User.model_validate(entry) for entry in payload}

    def get(self, username: str) -> User | None:
        return self._users.get(username)

    def authenticate(self, username: str, password: str) -> User | None:
        user = self._users.get(username)
        if user and verify_password(password, user.password_hash):
            return user
        return None

    def all(self) -> list[User]:
        return list(self._users.values())


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def create_token(user: User, settings: Settings | None = None) -> tuple[str, int]:
    settings = settings or get_settings()
    expires_in = settings.token_ttl_seconds
    payload = {
        "sub": user.username,
        "role": user.role.value,
        "exp": int(time.time()) + expires_in,
    }
    body = _b64(json.dumps(payload, separators=(",", ":")).encode())
    signature = hmac.new(settings.auth_secret.encode(), body.encode(), hashlib.sha256).digest()
    return f"{body}.{_b64(signature)}", expires_in


def decode_token(token: str, settings: Settings | None = None) -> dict:
    settings = settings or get_settings()
    try:
        body, signature = token.split(".")
    except ValueError as exc:
        raise ValueError("malformed token") from exc
    expected = hmac.new(settings.auth_secret.encode(), body.encode(), hashlib.sha256).digest()
    if not hmac.compare_digest(_unb64(signature), expected):
        raise ValueError("invalid signature")
    payload = json.loads(_unb64(body))
    if int(payload.get("exp", 0)) < time.time():
        raise ValueError("token expired")
    return payload
