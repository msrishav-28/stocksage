"""A private, single-host queue. One connection per short transaction."""

import os
import sqlite3
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from argon2 import PasswordHasher

HASHER = PasswordHasher()
SESSION_SECONDS = 8 * 3600


def home() -> Path:
    return Path(os.getenv("STOCKSAGE_HOME", "state")).resolve()


def digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


@contextmanager
def db():
    conn = sqlite3.connect(home() / "jobs.sqlite", timeout=5)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init():
    home().mkdir(mode=0o700, parents=True, exist_ok=True)
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, owner TEXT NOT NULL, expires REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS limits (bucket TEXT PRIMARY KEY, hits INTEGER NOT NULL, expires REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS submissions (owner TEXT, token TEXT, payload TEXT NOT NULL, run_id TEXT NOT NULL, PRIMARY KEY(owner,token));
        CREATE TABLE IF NOT EXISTS jobs (
            run_id TEXT PRIMARY KEY, owner TEXT NOT NULL, created_at TEXT NOT NULL,
            request TEXT NOT NULL, status TEXT NOT NULL, error TEXT, hashes TEXT
        );
        CREATE INDEX IF NOT EXISTS history ON jobs(owner,created_at DESC);
        CREATE INDEX IF NOT EXISTS queue ON jobs(status,created_at);
        CREATE TABLE IF NOT EXISTS heartbeat (id INTEGER PRIMARY KEY, worker TEXT, seen REAL);
        """)


def allowed(bucket: str, maximum: int, seconds: int) -> bool:
    now = time.time()
    with db() as c:
        c.execute("DELETE FROM limits WHERE expires<=?", (now,))
        row = c.execute(
            """INSERT INTO limits VALUES(?,1,?) ON CONFLICT(bucket)
            DO UPDATE SET hits=hits+1 RETURNING hits""",
            (digest(bucket), now + seconds),
        ).fetchone()
        return row[0] <= maximum


def ready(c):
    return bool(
        c.execute("SELECT 1 FROM heartbeat WHERE id=1 AND seen>?", (time.time() - 30,)).fetchone()
    )
