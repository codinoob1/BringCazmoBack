"""Database tests that use an in-memory SQLite file."""

import os
from contextlib import contextmanager
from pathlib import Path

from DB import database
from DB.database import Event


@contextmanager
def open_db():
    db = database.Database(":memory:")
    try:
        yield db
    finally:
        db.close()


def test_default_path_is_in_the_db_folder():
    assert Path(database.DEFAULT_DB_PATH).name == "Cazmo.db"
    assert Path(database.DEFAULT_DB_PATH).parent.name == "DB"
    assert Path(database.SCHEMA_PATH).name == "schema.sql"
    assert database.Ev is Event


def test_schema_is_created_once():
    with open_db() as db:
        tables = {
            row["name"]
            for row in db._read(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        version = db._conn.execute("PRAGMA user_version").fetchone()[0]

    assert {"conversations", "memories", "events", "settings"} <= tables
    assert version == database.SCHEMA_VERSION


def test_exchanges_are_returned_oldest_first():
    with open_db() as db:
        db.add_exchange("one", "1", source="gemini")
        db.add_exchange("two", "2", source="local")
        db.add_exchange("three", "3", source="command")

        recent = db.recent_exchanges(2)

    assert [row["user_text"] for row in recent] == ["two", "three"]
    assert recent[0]["source"] == "local"


def test_history_messages_skip_commands_and_fast_paths():
    with open_db() as db:
        db.add_exchange("hello", "hi", source="gemini")
        db.add_exchange("open firefox", "Opening Firefox.", source="command")
        db.add_exchange("how are you", "Doing great.", source="local")
        db.add_exchange("go to sleep", "Okay.", source="fast_path")

        history = db.history_messages(5)

    assert history == [
        {"role": "user", "text": "hello"},
        {"role": "assistant", "text": "hi"},
        {"role": "user", "text": "how are you"},
        {"role": "assistant", "text": "Doing great."},
    ]


def test_memories_can_be_saved_recalled_and_forgotten():
    with open_db() as db:
        db.remember("Exam_Day", "friday")
        db.remember("exam_day", "saturday")

        assert db.recall("exam_day") == "saturday"
        assert db.memories() == {"exam_day": "saturday"}
        assert db.forget("exam_day") is True
        assert db.recall("exam_day", "missing") == "missing"


def test_settings_round_trip_as_json():
    with open_db() as db:
        db.set_setting("muted", True)
        db.set_setting("volume", 0.5)
        db.set_setting("profile", {"name": "Sahil"})

        assert db.get_setting("muted") is True
        assert db.get_setting("volume") == 0.5
        assert db.get_setting("profile") == {"name": "Sahil"}
        assert db.get_setting("missing", "fallback") == "fallback"


def test_events_round_trip_and_count():
    with open_db() as db:
        db.log_event(Event.TOOL_CALL, "open_app", {"name": "firefox", "ok": True})
        db.log_event(Event.ERROR, "something failed")

        events = db.recent_events(type=Event.TOOL_CALL)
        tool_count = db.count_events(Event.TOOL_CALL, 300)
        wake_count = db.count_events(Event.WAKE, 300)

    assert len(events) == 1
    assert events[0]["detail"] == "open_app"
    assert events[0]["data"] == {"name": "firefox", "ok": True}
    assert tool_count == 1
    assert wake_count == 0


def test_prune_keeps_recent_exchanges_and_events():
    with open_db() as db:
        for index in range(5):
            db.add_exchange(f"user {index}", f"reply {index}")

        db._write(
            "INSERT INTO events (ts, type, detail, data) VALUES (?,?,?,?)",
            ("2000-01-01T00:00:00.000Z", Event.START, "old event", None),
        )
        db.log_event(Event.START, "new event")

        db.prune(keep_exchanges=2, keep_event_days=30)

        exchanges = db.recent_exchanges(10)
        events = db.recent_events()

    assert [row["user_text"] for row in exchanges] == ["user 3", "user 4"]
    assert len(events) == 1
    assert events[0]["detail"] == "new event"


def test_database_errors_do_not_raise():
    db = database.Database(":memory:")
    db.close()

    assert db.add_exchange("hello", "hi") is None
    assert db.memories() == {}
    assert db.recent_events() == []
    assert db.count_events(Event.ERROR, 300) == 0


def test_get_db_returns_one_shared_instance():
    old_env = os.environ.get("CAZMO_DB")
    old_db = database._db
    os.environ["CAZMO_DB"] = ":memory:"
    database._db = None

    try:
        first = database.get_db()
        second = database.get_db()
        assert first is second
    finally:
        if database._db is not None:
            database._db.close()
        database._db = old_db
        if old_env is None:
            os.environ.pop("CAZMO_DB", None)
        else:
            os.environ["CAZMO_DB"] = old_env
