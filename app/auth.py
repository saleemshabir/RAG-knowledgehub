import os
import sqlite3
import time
from contextvars import ContextVar
from pathlib import Path

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

ROOT = Path(__file__).resolve().parent.parent
for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines() if (ROOT / ".env").exists() else []:
    if line.strip() and not line.lstrip().startswith("#") and "=" in line:
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
SECRET = os.environ.get("KNOWLEDGEHUB_SECRET_KEY")
if not SECRET:
    raise RuntimeError("Set KNOWLEDGEHUB_SECRET_KEY in .env")
TOKEN_MINUTES = int(os.environ.get("KNOWLEDGEHUB_TOKEN_EXPIRE_MINUTES", "60"))
if TOKEN_MINUTES <= 0:
    raise RuntimeError("KNOWLEDGEHUB_TOKEN_EXPIRE_MINUTES must be positive")
DB_PATH = Path(os.environ.get("KNOWLEDGEHUB_DATABASE_PATH", Path(os.environ.get("KNOWLEDGEHUB_DATA_DIR", ROOT / "data/workspace")) / "knowledgehub.sqlite3"))
CURRENT_USER_ID = ContextVar("current_user_id", default=None)
BEARER = HTTPBearer(auto_error=False)


def user_folder():
    uid = CURRENT_USER_ID.get()
    if not uid:
        raise HTTPException(status_code=401, detail="Authentication required.")
    path = ROOT / "data" / "users" / uid
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_token(uid):
    return jwt.encode(
        {"sub": uid, "exp": int(time.time()) + TOKEN_MINUTES * 60},
        SECRET,
        algorithm="HS256",
    )


def decode_token(token):
    try:
        return jwt.decode(token, SECRET, algorithms=["HS256"], options={"require": ["sub", "exp"]})
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired bearer token.") from exc


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(BEARER)):
    if not credentials:
        raise HTTPException(status_code=401, detail="Bearer token required.", headers={"WWW-Authenticate": "Bearer"})
    uid = decode_token(credentials.credentials)["sub"]
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT id,name,email FROM users WHERE id=?", (uid,)).fetchone()
    finally:
        conn.close()
    if not row:
        raise HTTPException(status_code=401, detail="Invalid or expired bearer token.")
    return dict(row)
