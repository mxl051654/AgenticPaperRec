"""SQLite-backed persistence for users, sessions, messages, and profiles.

Uses only the stdlib (sqlite3) — no new dependencies. Thread-safe per-call
connections (FastAPI runs the agent in background threads, and the event loop
calls DB helpers directly), so we open a fresh connection per operation with
`check_same_thread=False` semantics avoided by short-lived connections.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .personalization import coerce_config, coerce_profile

# DB path: <repo>/data/paper_service.db (overridable via env)
_DB_DIR = Path(os.environ.get(
    "PAPER_SERVICE_DATA_DIR",
    str(Path(__file__).resolve().parent.parent.parent / "data"),
))
_DB_PATH = _DB_DIR / "paper_service.db"
_write_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _conn():
    """Yield a short-lived connection. Creates the DB dir on first use."""
    _DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if they don't exist. Idempotent."""
    with _conn() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt          TEXT NOT NULL,
                token         TEXT UNIQUE,
                created_at    TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id         TEXT PRIMARY KEY,
                user_id    INTEGER NOT NULL,
                title      TEXT NOT NULL DEFAULT '新会话',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS messages (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                meta       TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id    INTEGER PRIMARY KEY,
                profile    TEXT NOT NULL,
                config     TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )


# ── Users ────────────────────────────────────────────────────────────────────

def get_user_by_username(username: str) -> dict | None:
    with _conn() as c:
        row = c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        return dict(row) if row else None


def get_user_by_token(token: str) -> dict | None:
    if not token:
        return None
    with _conn() as c:
        row = c.execute("SELECT * FROM users WHERE token=?", (token,)).fetchone()
        return dict(row) if row else None


def get_user(user_id: int) -> dict | None:
    with _conn() as c:
        row = c.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        return dict(row) if row else None


def create_user(username: str, password_hash: str, salt: str, token: str) -> int:
    with _write_lock, _conn() as c:
        cur = c.execute(
            "INSERT INTO users(username, password_hash, salt, token, created_at) "
            "VALUES(?,?,?,?,?)",
            (username, password_hash, salt, token, _now()),
        )
        uid = cur.lastrowid
        # seed default profile + config
        c.execute(
            "INSERT INTO user_profiles(user_id, profile, config, updated_at) "
            "VALUES(?,?,?,?)",
            (uid, json.dumps(coerce_profile(None), ensure_ascii=False),
             json.dumps(coerce_config(None), ensure_ascii=False), _now()),
        )
        return uid


def update_token(user_id: int, token: str) -> None:
    with _write_lock, _conn() as c:
        c.execute("UPDATE users SET token=? WHERE id=?", (token, user_id))


# ── Sessions & messages ──────────────────────────────────────────────────────

def list_sessions(user_id: int) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT id, title, created_at, updated_at, "
            "(SELECT COUNT(*) FROM messages m WHERE m.session_id=s.id) AS msg_count "
            "FROM sessions s WHERE user_id=? ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def create_session(user_id: int, title: str = "新会话") -> dict:
    sid = uuid.uuid4().hex[:12]
    now = _now()
    with _write_lock, _conn() as c:
        c.execute(
            "INSERT INTO sessions(id, user_id, title, created_at, updated_at) "
            "VALUES(?,?,?,?,?)",
            (sid, user_id, title, now, now),
        )
    return {"id": sid, "title": title, "created_at": now, "updated_at": now, "msg_count": 0}


def get_session(user_id: int, session_id: str) -> dict | None:
    with _conn() as c:
        row = c.execute(
            "SELECT * FROM sessions WHERE id=? AND user_id=?",
            (session_id, user_id),
        ).fetchone()
        return dict(row) if row else None


def rename_session(user_id: int, session_id: str, title: str) -> bool:
    with _write_lock, _conn() as c:
        cur = c.execute(
            "UPDATE sessions SET title=?, updated_at=? WHERE id=? AND user_id=?",
            (title, _now(), session_id, user_id),
        )
        return cur.rowcount > 0


def touch_session(session_id: str) -> None:
    with _write_lock, _conn() as c:
        c.execute("UPDATE sessions SET updated_at=? WHERE id=?", (_now(), session_id))


def delete_session(user_id: int, session_id: str) -> bool:
    with _write_lock, _conn() as c:
        cur = c.execute(
            "DELETE FROM sessions WHERE id=? AND user_id=?",
            (session_id, user_id),
        )
        return cur.rowcount > 0


def add_message(session_id: str, role: str, content: str, meta: dict | None = None) -> int:
    with _write_lock, _conn() as c:
        cur = c.execute(
            "INSERT INTO messages(session_id, role, content, meta, created_at) "
            "VALUES(?,?,?,?,?)",
            (session_id, role, content,
             json.dumps(meta, ensure_ascii=False) if meta else None, _now()),
        )
        c.execute("UPDATE sessions SET updated_at=? WHERE id=?", (_now(), session_id))
        return cur.lastrowid


def list_messages(session_id: str) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT id, role, content, meta, created_at FROM messages "
            "WHERE session_id=? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["meta"] = json.loads(d["meta"]) if d.get("meta") else None
            out.append(d)
        return out


# ── Profile & config ─────────────────────────────────────────────────────────

def get_profile(user_id: int) -> tuple[dict, dict]:
    """Return (user_profile, personalization_config). Seeds defaults if missing.

    Stored rows are re-coerced on read: fields added after the row was first
    saved (e.g. preferred_collection) would otherwise be missing, so the server
    never saw the user's preference. coerce_profile merges defaults onto the
    stored data, backfilling only absent keys.
    """
    with _conn() as c:
        row = c.execute(
            "SELECT profile, config FROM user_profiles WHERE user_id=?", (user_id,)
        ).fetchone()
        if row:
            prof, cfg = json.loads(row["profile"]), json.loads(row["config"])
            return coerce_profile(prof), coerce_config(cfg)
    # seed
    prof, cfg = coerce_profile(None), coerce_config(None)
    save_profile(user_id, prof, cfg)
    return prof, cfg


def save_profile(user_id: int, profile: dict | None, config: dict | None) -> None:
    """Upsert profile/config (None ⇒ keep existing). Coerces via personalization."""
    with _write_lock, _conn() as c:
        row = c.execute(
            "SELECT profile, config FROM user_profiles WHERE user_id=?", (user_id,)
        ).fetchone()
        cur_prof = json.loads(row["profile"]) if row else coerce_profile(None)
        cur_cfg = json.loads(row["config"]) if row else coerce_config(None)
        new_prof = coerce_profile(profile) if profile is not None else cur_prof
        new_cfg = coerce_config(config) if config is not None else cur_cfg
        if row:
            c.execute(
                "UPDATE user_profiles SET profile=?, config=?, updated_at=? WHERE user_id=?",
                (json.dumps(new_prof, ensure_ascii=False),
                 json.dumps(new_cfg, ensure_ascii=False), _now(), user_id),
            )
        else:
            c.execute(
                "INSERT INTO user_profiles(user_id, profile, config, updated_at) "
                "VALUES(?,?,?,?)",
                (user_id, json.dumps(new_prof, ensure_ascii=False),
                 json.dumps(new_cfg, ensure_ascii=False), _now()),
            )


def gather_dialogue_history(user_id: int, session_id: str, limit: int = 10) -> list[dict]:
    """Recent (role, content) pairs from a session, for personalization input.

    Returns oldest-first, capped at `limit` most recent pairs.
    """
    msgs = list_messages(session_id)
    # Take last `limit` messages, keep only user/assistant turns with text
    recent = [m for m in msgs if m["role"] in ("user", "assistant")][-limit:]
    return [{"role": m["role"], "content": (m["content"] or "")[:600]} for m in recent]
