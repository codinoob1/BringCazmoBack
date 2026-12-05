"""Cazmo's local memory: one SQLite file, safe to use from any thread.

    from DB.database import get_db, Ev

    db = get_db()
    db.add_exchange("how are you", "Doing great!", source="gemini")
    db.log_event(Ev.TOOL_CALL, "open_app", {"name": "firefox", "ok": True})
    db.remember("exam_day", "friday")
    db.set_setting("muted", True)

Design rules:
  * The voice loop, the Qt thread and the agent all write, so there is ONE
    connection guarded by a lock (WAL mode keeps readers fast).
  * Logging must never break Cazmo: write helpers swallow database errors and
    log a warning instead of raising.
  * The file lives in DB/Cazmo.db beside this module. It contains what you say,
    so treat it as personal data.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).with_name("Cazmo.db")
SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = 1

# Future schema changes go here: {new_version: "SQL that upgrades from the previous one"}
MIGRATIONS: dict[int, str] = {}


class Event:
    """Event type names, so typos don't create new event types."""

    START = "start"
    WAKE = "wake"
    HEARD = "heard"
    COMMAND = "command"
    TOOL_CALL = "tool_call"
    FALLBACK = "fallback"
    ERROR = "error"
    MUTE = "mute"


# Short alias used by the examples and by future callers.
Ev = Event


def _now() -> str:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def _cutoff(seconds: float) -> str:
    now = datetime.now(timezone.utc) - timedelta(seconds=seconds)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def _safe_fallback(default=None):
    """Database problems must never crash the voice loop or the UI."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            try:
                return fn(self, *args, **kwargs)
            except sqlite3.Error as exc:
                log.warning("database error in %s: %s", fn.__name__, exc)
                return default() if callable(default) else default

        return wrapper

    return deco


class Database:
    """A simple SQLite database for storing Cazmo's state and history.

    This class is thread-safe, but not process-safe. If you need to access the
    database from multiple processes, use a separate connection in each process.
    """

    def __init__(self, path: str | os.PathLike | None = None) -> None:
        raw = str(path or os.getenv("CAZMO_DB") or DEFAULT_DB_PATH)
        self.path = raw
        if raw != ":memory:":
            Path(raw).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(raw, check_same_thread=False, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._migrate()

    # ------------------------------------------------------------ setup

    def _migrate(self) -> None:
        current = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if current < SCHEMA_VERSION:
            self._conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
            current = SCHEMA_VERSION

        for version in sorted(MIGRATIONS):
            if version > current:
                self._conn.executescript(MIGRATIONS[version])
                current = version

        self._conn.execute(f"PRAGMA user_version={max(current, SCHEMA_VERSION)}")
        self._conn.commit()

    def close(self) -> None:
        """Fold the WAL back into the main file and close the connection."""
        with self._lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
            self._conn.close()

    def _write(self, sql: str, params=()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def _read(self, sql: str, params=()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    # ------------------------------------------------------------ conversations

    @_safe_fallback(None)
    def add_exchange(
        self,
        user_text: str,
        reply_text: str = "",
        source: str = "voice",
    ) -> int | None:
        cur = self._write(
            "INSERT INTO conversations (ts, user_text, reply_text, source) VALUES (?,?,?,?)",
            (_now(), user_text, reply_text, source),
        )
        return cur.lastrowid

    @_safe_fallback(list)
    def recent_exchanges(self, limit: int = 8) -> list[dict]:
        """The last ``limit`` exchanges, oldest first."""
        rows = self._read(
            "SELECT ts, user_text, reply_text, source FROM conversations "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [dict(row) for row in reversed(rows)]

    def history_messages(self, limit: int = 8) -> list[dict]:
        """Recent chat as role/text messages, ready to seed the brain.

        Fast-path and command exchanges are skipped on purpose: the model never
        saw them, and "Opening Firefox" is not conversation.
        """
        messages: list[dict] = []
        for exchange in self.recent_exchanges(limit * 3):
            if exchange["source"] not in ("gemini", "local"):
                continue
            if not exchange["reply_text"]:
                continue
            messages.append({"role": "user", "text": exchange["user_text"]})
            messages.append({"role": "assistant", "text": exchange["reply_text"]})
        return messages[-limit * 2 :]

    # ------------------------------------------------------------ memories

    @_safe_fallback(None)
    def remember(self, key: str, value: str) -> None:
        key = key.strip().lower()
        now = _now()
        self._write(
            "INSERT INTO memories (key, value, created_at, updated_at) VALUES (?,?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, value, now, now),
        )

    @_safe_fallback(None)
    def recall(self, key: str, default=None):
        rows = self._read(
            "SELECT value FROM memories WHERE key=?",
            (key.strip().lower(),),
        )
        return rows[0]["value"] if rows else default

    @_safe_fallback(False)
    def forget(self, key: str) -> bool:
        return (
            self._write(
                "DELETE FROM memories WHERE key=?",
                (key.strip().lower(),),
            ).rowcount
            > 0
        )

    @_safe_fallback(dict)
    def memories(self) -> dict[str, str]:
        return {
            row["key"]: row["value"]
            for row in self._read("SELECT key, value FROM memories ORDER BY key")
        }

    # ------------------------------------------------------------ settings

    @_safe_fallback(None)
    def get_setting(self, key: str, default=None):
        rows = self._read("SELECT value FROM settings WHERE key=?", (key,))
        if not rows:
            return default
        try:
            return json.loads(rows[0]["value"])
        except ValueError:
            return default

    @_safe_fallback(None)
    def set_setting(self, key: str, value) -> None:
        self._write(
            "INSERT INTO settings (key, value, updated_at) VALUES (?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, json.dumps(value), _now()),
        )

    # ------------------------------------------------------------ events

    @_safe_fallback(None)
    def log_event(self, type: str, detail: str = "", data: dict | None = None) -> None:
        payload = json.dumps(data, default=str) if data is not None else None
        self._write(
            "INSERT INTO events (ts, type, detail, data) VALUES (?,?,?,?)",
            (_now(), type, detail, payload),
        )

    @_safe_fallback(list)
    def recent_events(
        self,
        type: str | None = None,
        since_s: float | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """Newest first. Filter by type and/or "within the last N seconds"."""
        where: list[str] = []
        params: list = []
        if type:
            where.append("type=?")
            params.append(type)
        if since_s is not None:
            where.append("ts>=?")
            params.append(_cutoff(since_s))

        sql = "SELECT id, ts, type, detail, data FROM events"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC LIMIT ?"

        events = []
        for row in self._read(sql, (*params, limit)):
            event = dict(row)
            if event["data"]:
                try:
                    event["data"] = json.loads(event["data"])
                except ValueError:
                    event["data"] = None
            else:
                event["data"] = None
            events.append(event)
        return events

    @_safe_fallback(0)
    def count_events(self, type: str, since_s: float) -> int:
        rows = self._read(
            "SELECT COUNT(*) AS n FROM events WHERE type=? AND ts>=?",
            (type, _cutoff(since_s)),
        )
        return rows[0]["n"]

    # ------------------------------------------------------------ housekeeping

    @_safe_fallback(None)
    def prune(self, keep_exchanges: int = 2000, keep_event_days: int = 30) -> None:
        """Keep the file small. Memories and settings are never pruned."""
        self._write(
            "DELETE FROM conversations WHERE id <= "
            "(SELECT COALESCE(MAX(id), 0) - ? FROM conversations)",
            (keep_exchanges,),
        )
        self._write(
            "DELETE FROM events WHERE ts < ?",
            (_cutoff(keep_event_days * 86400),),
        )


# ---------------------------------------------------------------- shared instance

_db: Database | None = None
_db_lock = threading.Lock()


def get_db() -> Database:
    """One shared Database for the whole app (any thread may call this)."""
    global _db
    with _db_lock:
        if _db is None:
            _db = Database()
        return _db


__all__ = [
    "DEFAULT_DB_PATH",
    "Database",
    "Ev",
    "Event",
    "SCHEMA_PATH",
    "SCHEMA_VERSION",
    "get_db",
]
