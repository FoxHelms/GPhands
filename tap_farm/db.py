"""SQLite persistence for clicker game save data."""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "clicker.db")


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS save_data (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            tap_count INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.commit()
    return conn


def load_tap_count() -> int | None:
    conn = _connect()
    row = conn.execute("SELECT tap_count FROM save_data WHERE id = 1").fetchone()
    conn.close()
    return row[0] if row else None


def save_tap_count(count: int):
    conn = _connect()
    conn.execute(
        """
        INSERT INTO save_data (id, tap_count) VALUES (1, ?)
        ON CONFLICT(id) DO UPDATE SET tap_count = excluded.tap_count
        """,
        (count,),
    )
    conn.commit()
    conn.close()


def delete_save():
    conn = _connect()
    conn.execute("DELETE FROM save_data WHERE id = 1")
    conn.commit()
    conn.close()
