
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

DB_PATH = ROOT / "data" / "processed" / "battery.db"

SCHEMA_PATH = ROOT / "database" / "schema.sql"


def get_connection() -> sqlite3.Connection:

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def initialize_database() -> None:

    conn = get_connection()

    try:
        schema = SCHEMA_PATH.read_text(
            encoding="utf-8"
        )

        conn.executescript(schema)

        conn.commit()

        print("Database initialized successfully")
        print("Database path:", DB_PATH)

    finally:
        conn.close()


if __name__ == "__main__":
    initialize_database()

