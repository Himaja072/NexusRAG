import time

import pytest

from nexusrag.auth import User, UserStore, create_token, decode_token, hash_password, verify_password
from nexusrag.models import Role


def test_password_hash_roundtrip():
    stored = hash_password("correct horse battery staple")
    assert stored.startswith("pbkdf2_sha256$")
    assert verify_password("correct horse battery staple", stored)
    assert not verify_password("wrong", stored)


def test_hashes_are_salted():
    assert hash_password("same") != hash_password("same")


def test_malformed_hash_is_rejected():
    assert not verify_password("x", "not-a-hash")


def test_token_roundtrip(settings):
    user = User(username="alice", display_name="Alice", role=Role.EMPLOYEE, password_hash="x")
    token, ttl = create_token(user, settings)
    payload = decode_token(token, settings)
    assert payload["sub"] == "alice"
    assert payload["role"] == "employee"
    assert ttl == settings.token_ttl_seconds


def test_tampered_token_is_rejected(settings):
    user = User(username="alice", display_name="Alice", role=Role.EMPLOYEE, password_hash="x")
    token, _ = create_token(user, settings)
    body, signature = token.split(".")
    with pytest.raises(ValueError):
        decode_token(f"{body}.{signature[:-2]}AA", settings)


def test_expired_token_is_rejected(settings):
    short = settings.model_copy(update={"token_ttl_seconds": 1})
    user = User(username="alice", display_name="Alice", role=Role.EMPLOYEE, password_hash="x")
    token, _ = create_token(user, short)
    time.sleep(1.1)
    with pytest.raises(ValueError, match="expired"):
        decode_token(token, short)


def test_store_authenticates_demo_users(settings):
    store = UserStore(settings.users_file)
    user = store.authenticate("alice", "employee-demo")
    assert user is not None
    assert user.role == Role.EMPLOYEE
    assert store.authenticate("alice", "nope") is None
    assert store.authenticate("nobody", "employee-demo") is None
