"""User accounts and login sessions, stored in one SQLite file."""

import os
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import bcrypt

NAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]{3,32}")
MIN_PASSWORD = 8
MAX_PASSWORD_BYTES = 72  # bcrypt limit: longer passwords are refused, never cut
MAX_FAILURES = 5
LOCK_SECONDS = 300
SESSION_SECONDS = 7 * 86400

# compared when the name is unknown, so that the answer takes as long as for a real account
_DUMMY_HASH = bcrypt.hashpw(b"dummy password", bcrypt.gensalt())


def _password_bytes(password: str) -> Optional[bytes]:
    """The password as bcrypt wants it, or None if bcrypt cannot take it."""
    data = password.encode("utf-8")
    return None if len(data) > MAX_PASSWORD_BYTES or b"\x00" in data else data


class _Connection:
    """sqlite3 connection that commits on success and always closes (``with`` alone does not close)."""

    def __init__(self, path: Path):
        self._db = sqlite3.connect(path, timeout=10)

    def __enter__(self) -> sqlite3.Connection:
        return self._db

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if exc_type is None:
                self._db.commit()
            else:
                self._db.rollback()
        finally:
            self._db.close()


class Accounts:
    """Users, sessions and the limit on failed logins."""

    def __init__(self, db_path: str, clock: Callable[[], float] = time.time):
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._clock = clock
        self._failures: Dict[str, List[float]] = {}  # in memory: reset when the app restarts
        self._lock = threading.Lock()
        with self._connect() as db:
            db.executescript(
                "CREATE TABLE IF NOT EXISTS users ("
                " id INTEGER PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE NOT NULL,"
                " password_hash BLOB NOT NULL, created REAL NOT NULL);"
                "CREATE TABLE IF NOT EXISTS sessions ("
                " token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires REAL NOT NULL);"
            )
        try:
            os.chmod(self._path, 0o600)  # password hashes and live sessions: owner only (Linux, macOS)
        except OSError:
            pass

    def _connect(self) -> _Connection:
        return _Connection(self._path)

    def create_user(self, name: str, password: str) -> int:
        """Create an account. Raises ``ValueError`` with a message for the user."""
        if not NAME_PATTERN.fullmatch(name or ""):
            raise ValueError("Le nom doit avoir 3 à 32 caractères : lettres, chiffres, _ . -")
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"Le mot de passe doit avoir au moins {MIN_PASSWORD} caractères.")
        data = _password_bytes(password)
        if data is None:
            raise ValueError(f"Le mot de passe ne doit pas dépasser {MAX_PASSWORD_BYTES} octets.")
        hashed = bcrypt.hashpw(data, bcrypt.gensalt())
        try:
            with self._connect() as db:
                cursor = db.execute(
                    "INSERT INTO users (name, password_hash, created) VALUES (?, ?, ?)",
                    (name, hashed, self._clock()),
                )
                return cursor.lastrowid
        except sqlite3.IntegrityError:
            raise ValueError("Ce nom est déjà pris.") from None

    def user_id(self, name: str) -> Optional[int]:
        with self._connect() as db:
            row = db.execute("SELECT id FROM users WHERE name = ?", (name,)).fetchone()
        return row[0] if row else None

    def verify(self, name: str, password: str) -> Optional[int]:
        """User id if the name and password match, else None (also while the name is locked)."""
        key = (name or "").lower()
        # The attempt is counted before the slow password check, so that many parallel guesses
        # cannot all pass the limit. A success takes the attempt back below.
        if not self._reserve(key):
            return None
        with self._connect() as db:
            row = db.execute(
                "SELECT id, password_hash FROM users WHERE name = ?", (name,)
            ).fetchone()
        data = _password_bytes(password or "")
        hashed = row[1] if row else _DUMMY_HASH
        matches = bcrypt.checkpw(data if data is not None else b"x", hashed) and data is not None
        if row and matches:
            with self._lock:
                self._failures.pop(key, None)
            return row[0]
        return None  # the reserved attempt stays counted as a failure

    def _reserve(self, key: str) -> bool:
        """Count one attempt for this name. False if the name already had too many in the last 5 minutes."""
        with self._lock:
            now = self._clock()
            recent = [t for t in self._failures.get(key, []) if now - t < LOCK_SECONDS]
            if len(recent) >= MAX_FAILURES:
                self._failures[key] = recent
                return False
            self._failures[key] = recent + [now]
            return True

    def open_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = self._clock()
        with self._connect() as db:
            db.execute("DELETE FROM sessions WHERE expires <= ?", (now,))
            db.execute(
                "INSERT INTO sessions (token, user_id, expires) VALUES (?, ?, ?)",
                (token, user_id, now + SESSION_SECONDS),
            )
        return token

    def session_user(self, token: Optional[str]) -> Optional[int]:
        if not token:
            return None
        with self._connect() as db:
            row = db.execute(
                "SELECT user_id FROM sessions WHERE token = ? AND expires > ?",
                (token, self._clock()),
            ).fetchone()
        return row[0] if row else None

    def close_session(self, token: Optional[str]) -> None:
        if token:
            with self._connect() as db:
                db.execute("DELETE FROM sessions WHERE token = ?", (token,))
