import sqlite3
from pathlib import Path
from datetime import datetime
from contextlib import closing

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database" / "irisvision.db"


def get_connection():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    return conn


def initialize_database():

    with closing(get_connection()) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                sepal_length REAL NOT NULL,
                sepal_width REAL NOT NULL,
                petal_length REAL NOT NULL,
                petal_width REAL NOT NULL,
                predicted_species TEXT NOT NULL,
                confidence REAL NOT NULL,
                model_name TEXT NOT NULL
            )
        """)

        conn.commit()


def save_prediction(
    sepal_length,
    sepal_width,
    petal_length,
    petal_width,
    predicted_species,
    confidence,
    model_name
):

    with closing(get_connection()) as conn:

        conn.execute("""
            INSERT INTO prediction_history (
                created_at,
                sepal_length,
                sepal_width,
                petal_length,
                petal_width,
                predicted_species,
                confidence,
                model_name
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(
                sep=" ",
                timespec="seconds"
            ),
            sepal_length,
            sepal_width,
            petal_length,
            petal_width,
            predicted_species,
            confidence,
            model_name
        ))

        conn.commit()


def get_history():

    with closing(get_connection()) as conn:

        records = conn.execute("""
            SELECT *
            FROM prediction_history
            ORDER BY id DESC
        """).fetchall()

        return [
            dict(record)
            for record in records
        ]


def delete_prediction(record_id):

    with closing(get_connection()) as conn:

        conn.execute("""
            DELETE FROM prediction_history
            WHERE id = ?
        """, (record_id,))

        conn.commit()


def clear_history():

    with closing(get_connection()) as conn:

        conn.execute("""
            DELETE FROM prediction_history
        """)

        conn.commit()
