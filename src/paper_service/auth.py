"""Authentication helpers: password hashing (stdlib), tokens, FastAPI dependency.

No external deps — uses hashlib.pbkdf2_hmac for hashing and secrets for tokens.
"""

from __future__ import annotations

import hashlib
import secrets

from fastapi import Depends, Header, HTTPException, status

from . import storage

_ITER = 200_000


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    """Return (hash_hex, salt_hex). Pass salt=None to generate a new salt."""
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), _ITER)
    return dk.hex(), salt


def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    dk, _ = hash_password(password, salt)
    return secrets.compare_digest(dk, stored_hash)


def new_token() -> str:
    return secrets.token_hex(24)


def authenticate(token: str | None) -> dict:
    """Resolve a bearer token to a user dict, or raise 401."""
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未登录或令牌缺失",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = storage.get_user_by_token(token)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="令牌无效或已过期，请重新登录",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_user(authorization: str | None = Header(default=None)) -> dict:
    """FastAPI dependency: extracts the bearer token from the Authorization header."""
    token = None
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer" and value:
            token = value.strip()
    return authenticate(token)


def register(username: str, password: str) -> dict:
    """Create a user + token. Raises HTTPException on conflict / bad input."""
    username = (username or "").strip()
    if not (3 <= len(username) <= 32) or not username.replace("_", "").isalnum():
        raise HTTPException(400, "用户名需为 3-32 位字母/数字/下划线")
    if len(password) < 6:
        raise HTTPException(400, "密码至少 6 位")
    if storage.get_user_by_username(username):
        raise HTTPException(409, "用户名已存在")

    pw_hash, salt = hash_password(password)
    token = new_token()
    uid = storage.create_user(username, pw_hash, salt, token)
    return {"id": uid, "username": username, "token": token}


def login(username: str, password: str) -> dict:
    user = storage.get_user_by_username((username or "").strip())
    if not user or not verify_password(password, user["password_hash"], user["salt"]):
        raise HTTPException(401, "用户名或密码错误")
    token = new_token()
    storage.update_token(user["id"], token)
    return {"id": user["id"], "username": user["username"], "token": token}
