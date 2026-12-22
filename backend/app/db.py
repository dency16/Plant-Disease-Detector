"""
SQLite Database Layer for PlantCare AI (Users & Prediction History).
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional, Tuple

from app.config import settings


def _resolve_db_path(db_path: Optional[Path] = None) -> Path:
    return Path(db_path) if db_path is not None else settings.resolved_database_path


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """Create `users` and `prediction_history` tables if they do not yet exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                plant TEXT NOT NULL,
                plant_confidence REAL,
                disease TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence REAL NOT NULL,
                severity TEXT NOT NULL,
                is_low_confidence INTEGER NOT NULL DEFAULT 0,
                language TEXT NOT NULL DEFAULT 'en',
                result_json TEXT NOT NULL,
                image_thumbnail_b64 TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_history_user_created
            ON prediction_history (user_id, created_at DESC, id DESC);
            """
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_user(
    name: str,
    email: str,
    password_hash: str,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    created_at = _utc_now_iso()
    normalized_email = email.strip().lower()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO users (name, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (name.strip(), normalized_email, password_hash, created_at),
        )
        user_id = int(cursor.lastrowid)
    return {
        "id": user_id,
        "name": name.strip(),
        "email": normalized_email,
        "created_at": created_at,
    }


def get_user_by_email(email: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    normalized_email = email.strip().lower()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash, created_at FROM users WHERE email = ?",
            (normalized_email,),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, name, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def save_prediction_record(
    user_id: int,
    prediction_result: Dict[str, Any],
    language: str = "en",
    thumbnail_b64: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    created_at = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_history (
                user_id, filename, plant, plant_confidence, disease, predicted_class,
                status, confidence, severity, is_low_confidence, language,
                result_json, image_thumbnail_b64, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                prediction_result.get("filename", "uploaded_leaf.jpg"),
                prediction_result.get("plant", "Unknown"),
                prediction_result.get("plant_confidence"),
                prediction_result.get("disease", "Unknown"),
                prediction_result.get("predicted_class", "Unknown"),
                prediction_result.get("status", "Uncertain"),
                float(prediction_result.get("confidence", 0.0)),
                prediction_result.get("severity", "Moderate"),
                1 if prediction_result.get("is_low_confidence") else 0,
                language,
                json.dumps(prediction_result, ensure_ascii=False),
                thumbnail_b64,
                created_at,
            ),
        )
        return int(cursor.lastrowid)


def _row_to_history_dict(row: sqlite3.Row) -> Dict[str, Any]:
    parsed_result = json.loads(row["result_json"])
    return {
        "id": int(row["id"]),
        "filename": row["filename"],
        "plant": row["plant"],
        "plant_confidence": row["plant_confidence"],
        "disease": row["disease"],
        "predicted_class": row["predicted_class"],
        "status": row["status"],
        "confidence": float(row["confidence"]),
        "severity": row["severity"],
        "is_low_confidence": bool(row["is_low_confidence"]),
        "language": row["language"],
        "image_thumbnail_b64": row["image_thumbnail_b64"],
        "created_at": row["created_at"],
        "result": parsed_result,
    }


def list_user_history(
    user_id: int,
    limit: int = 50,
    offset: int = 0,
    db_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    with get_connection(db_path) as conn:
        total_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM prediction_history WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        total = int(total_row["cnt"]) if total_row else 0

        rows = conn.execute(
            """
            SELECT * FROM prediction_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            (user_id, limit, offset),
        ).fetchall()

    return [_row_to_history_dict(r) for r in rows], total


def get_user_history_item(
    user_id: int,
    record_id: int,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM prediction_history WHERE id = ? AND user_id = ?",
            (record_id, user_id),
        ).fetchone()
    return _row_to_history_dict(row) if row else None


def delete_user_history_item(
    user_id: int,
    record_id: int,
    db_path: Optional[Path] = None,
) -> bool:
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM prediction_history WHERE id = ? AND user_id = ?",
            (record_id, user_id),
        )
        return cursor.rowcount > 0


def clear_user_history(user_id: int, db_path: Optional[Path] = None) -> int:
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM prediction_history WHERE user_id = ?",
            (user_id,),
        )
        return int(cursor.rowcount)
