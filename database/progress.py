
import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path("data/progress.db")


def get_connection():
    """Create the database connection and ensure its directory exists."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the quiz results table if it doesn't exist."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS quiz_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                score INTEGER NOT NULL,
                total INTEGER NOT NULL,
                percentage REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


def save_quiz_result(topic, score, total):
    """Save a completed quiz attempt and commit it to the database."""
    if total <= 0:
        raise ValueError("Total questions must be greater than zero.")

    if score < 0 or score > total:
        raise ValueError("Score must be between zero and total questions.")

    topic = str(topic).strip() or "General"
    percentage = round((score / total) * 100, 2)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO quiz_results
                (topic, score, total, percentage, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (topic, score, total, percentage, created_at))

        conn.commit()
        return cursor.lastrowid


def get_progress(limit=100):
    """Return the most recent quiz attempts as a list of dictionaries."""
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT id, topic, score, total, percentage, created_at
            FROM quiz_results
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


def clear_progress():
    """Delete all saved quiz results."""
    with get_connection() as conn:
        conn.execute("DELETE FROM quiz_results")
        conn.commit()
