"""
database.py
-----------
SQLite persistence layer for logging plant disease predictions and querying
history and dashboard analytics.
"""

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import tempfile

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "predictions.db"


def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=10.0)
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "plant_disease_predictions.db"
        conn = sqlite3.connect(str(fallback), timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Creates the predictions table if it does not already exist."""
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    raw_label TEXT NOT NULL,
                    plant TEXT NOT NULL,
                    condition TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    is_healthy INTEGER NOT NULL,
                    is_uncertain INTEGER NOT NULL
                )
                """
            )


def log_prediction(
    filename: str,
    raw_label: str,
    plant: str,
    condition: str,
    confidence: float,
    is_healthy: bool,
    is_uncertain: bool,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Inserts a single prediction record and returns its row ID."""
    init_db(db_path)
    ts = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    with closing(_connect(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    timestamp, filename, raw_label, plant, condition,
                    confidence, is_healthy, is_uncertain
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    filename,
                    raw_label,
                    plant,
                    condition,
                    round(float(confidence), 2),
                    int(bool(is_healthy)),
                    int(bool(is_uncertain)),
                ),
            )
            return int(cursor.lastrowid)


def fetch_history(limit: int = 200, db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Returns recent prediction records ordered newest first."""
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, filename, raw_label, plant, condition,
                   confidence, is_healthy, is_uncertain
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def clear_history(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Deletes all saved prediction records."""
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute("DELETE FROM predictions")


def get_analytics_summary(db_path: Path = DEFAULT_DB_PATH) -> dict:
    """Computes aggregate counts and breakdowns for Dashboard Analytics."""
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                COALESCE(SUM(CASE WHEN is_healthy = 1 AND is_uncertain = 0 THEN 1 ELSE 0 END), 0) AS healthy_count,
                COALESCE(SUM(CASE WHEN is_healthy = 0 AND is_uncertain = 0 THEN 1 ELSE 0 END), 0) AS diseased_count,
                COALESCE(SUM(CASE WHEN is_uncertain = 1 THEN 1 ELSE 0 END), 0) AS uncertain_count,
                COALESCE(AVG(confidence), 0.0) AS avg_confidence
            FROM predictions
            """
        ).fetchone()

        top_conditions = conn.execute(
            """
            SELECT condition, COUNT(*) AS count
            FROM predictions
            GROUP BY condition
            ORDER BY count DESC
            LIMIT 10
            """
        ).fetchall()

        by_plant = conn.execute(
            """
            SELECT plant, COUNT(*) AS count
            FROM predictions
            GROUP BY plant
            ORDER BY count DESC
            """
        ).fetchall()

    return {
        "total_scans": int(agg["total_scans"]),
        "healthy_count": int(agg["healthy_count"]),
        "diseased_count": int(agg["diseased_count"]),
        "uncertain_count": int(agg["uncertain_count"]),
        "avg_confidence": float(agg["avg_confidence"]),
        "top_conditions": {row["condition"]: int(row["count"]) for row in top_conditions},
        "by_plant": {row["plant"]: int(row["count"]) for row in by_plant},
    }
