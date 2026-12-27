"""SQLite persistence layer for storing resume analyses, history, and comparisons."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator
from werkzeug.security import check_password_hash, generate_password_hash

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "resume_analyzer.db",
)


@contextmanager
def _get_connection(db_path: str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Create the users and analyses tables if they don't exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                provider TEXT NOT NULL DEFAULT 'local',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                candidate_name TEXT NOT NULL,
                filename TEXT NOT NULL,
                job_title TEXT NOT NULL,
                has_jd INTEGER NOT NULL DEFAULT 0,
                overall_score REAL NOT NULL,
                jd_match_score REAL,
                grade TEXT NOT NULL,
                total_skills INTEGER NOT NULL DEFAULT 0,
                word_count INTEGER NOT NULL DEFAULT 0,
                result_json TEXT NOT NULL,
                job_description TEXT DEFAULT '',
                resume_excerpt TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        existing_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(analyses)").fetchall()
        }
        if "user_id" not in existing_columns:
            conn.execute("ALTER TABLE analyses ADD COLUMN user_id INTEGER")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses(created_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_overall_score ON analyses(overall_score DESC)"
        )
        conn.commit()


def ensure_default_admin(db_path: str = DEFAULT_DB_PATH, email: str = "admin@resume.local") -> None:
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _get_connection(db_path) as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email.lower(),)).fetchone()
        if not existing:
            conn.execute(
                """
                INSERT INTO users (name, email, password_hash, role, provider, created_at)
                VALUES (?, ?, ?, 'admin', 'local', ?)
                """,
                ("Administrator", email.lower(), generate_password_hash("Admin@123"), created_at),
            )
            conn.commit()


def create_user(name: str, email: str, password: str, db_path: str = DEFAULT_DB_PATH) -> tuple[dict[str, Any] | None, str]:
    email = email.strip().lower()
    name = name.strip()
    if not name or not email or not password:
        return None, "Name, email, and password are required."
    if len(password) < 8:
        return None, "Password must be at least 8 characters."
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _get_connection(db_path) as conn:
        if conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone():
            return None, "An account with this email already exists."
        cur = conn.execute(
            """
            INSERT INTO users (name, email, password_hash, role, provider, created_at)
            VALUES (?, ?, ?, 'user', 'local', ?)
            """,
            (name, email, generate_password_hash(password), created_at),
        )
        conn.commit()
        user_id = int(cur.lastrowid)
    return {"id": user_id, "name": name, "email": email, "role": "user"}, ""


def authenticate_user(email: str, password: str, db_path: str = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash, role FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
    if not row or not check_password_hash(row["password_hash"], password):
        return None
    return {"id": row["id"], "name": row["name"], "email": row["email"], "role": row["role"]}


def get_or_create_oauth_user(name: str, email: str, db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    email = email.strip().lower()
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, name, email, role FROM users WHERE email = ?", (email,)
        ).fetchone()
        if not row:
            created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            cur = conn.execute(
                """
                INSERT INTO users (name, email, password_hash, role, provider, created_at)
                VALUES (?, ?, ?, 'user', 'google', ?)
                """,
                (name or email.split("@")[0], email, generate_password_hash(__import__("secrets").token_urlsafe(32)), created_at),
            )
            conn.commit()
            return {"id": int(cur.lastrowid), "name": name or email.split("@")[0], "email": email, "role": "user"}
    return {"id": row["id"], "name": row["name"], "email": row["email"], "role": row["role"]}


def _row_to_summary(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "candidate_name": row["candidate_name"],
        "filename": row["filename"],
        "job_title": row["job_title"],
        "has_jd": bool(row["has_jd"]),
        "overall_score": row["overall_score"],
        "jd_match_score": row["jd_match_score"],
        "grade": row["grade"],
        "total_skills": row["total_skills"],
        "word_count": row["word_count"],
        "created_at": row["created_at"],
    }


def _row_to_full(row: sqlite3.Row) -> dict[str, Any]:
    payload = json.loads(row["result_json"])
    payload["id"] = row["id"]
    payload["created_at"] = row["created_at"]
    payload["job_description"] = row["job_description"] or ""
    payload["resume_excerpt"] = row["resume_excerpt"] or ""
    return payload


def save_analysis(
    result: dict[str, Any],
    job_description: str = "",
    resume_text: str = "",
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Persist a single analysis result and return it with database id and timestamp."""
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    excerpt = (resume_text or "").strip()[:500]
    jd_match = result["scores"].get("jd_match")

    with _get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO analyses (
                user_id, candidate_name, filename, job_title, has_jd,
                overall_score, jd_match_score, grade,
                total_skills, word_count, result_json,
                job_description, resume_excerpt, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                result["candidate_name"],
                result["filename"],
                result["job_title"],
                1 if result["has_jd"] else 0,
                float(result["overall_score"]),
                float(jd_match) if jd_match is not None else None,
                result["grade"],
                int(result["skills"]["total_count"]),
                int(result["readability"]["word_count"]),
                json.dumps(result),
                (job_description or "").strip(),
                excerpt,
                created_at,
            ),
        )
        conn.commit()
        new_id = int(cur.lastrowid)

    saved = dict(result)
    saved["id"] = new_id
    saved["created_at"] = created_at
    saved["job_description"] = (job_description or "").strip()
    saved["resume_excerpt"] = excerpt
    return saved


def list_analyses(
    search: str = "",
    grade: str = "",
    jd_filter: str = "",
    sort: str = "newest",
    limit: int = 100,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """List analysis summaries with optional search, filters, and sorting."""
    clauses: list[str] = []
    params: list[Any] = []

    if user_id is not None:
        clauses.append("user_id = ?")
        params.append(user_id)

    if search.strip():
        q = f"%{search.strip()}%"
        clauses.append("(candidate_name LIKE ? OR filename LIKE ? OR job_title LIKE ?)")
        params.extend([q, q, q])

    if grade.strip():
        clauses.append("grade = ?")
        params.append(grade.strip())

    if jd_filter == "with_jd":
        clauses.append("has_jd = 1")
    elif jd_filter == "general":
        clauses.append("has_jd = 0")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sort_map = {
        "newest": "created_at DESC, id DESC",
        "oldest": "created_at ASC, id ASC",
        "highest": "overall_score DESC, id DESC",
        "lowest": "overall_score ASC, id DESC",
        "jd_match": "COALESCE(jd_match_score, -1) DESC, overall_score DESC",
    }
    order_sql = sort_map.get(sort, sort_map["newest"])
    safe_limit = max(1, min(int(limit), 500))

    with _get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, candidate_name, filename, job_title, has_jd,
                   overall_score, jd_match_score, grade, total_skills,
                   word_count, created_at
            FROM analyses
            {where_sql}
            ORDER BY {order_sql}
            LIMIT ?
            """,
            [*params, safe_limit],
        ).fetchall()

    return [_row_to_summary(row) for row in rows]


def get_analysis(analysis_id: int, db_path: str = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
    return _row_to_full(row) if row else None


def get_analyses_by_ids(analysis_ids: list[int], db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    if not analysis_ids:
        return []
    placeholders = ",".join("?" for _ in analysis_ids)
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM analyses WHERE id IN ({placeholders})",
            analysis_ids,
        ).fetchall()
    by_id = {row["id"]: _row_to_full(row) for row in rows}
    return [by_id[i] for i in analysis_ids if i in by_id]


def delete_analysis(
    analysis_id: int,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> bool:
    with _get_connection(db_path) as conn:
        if user_id is None:
            cur = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        else:
            cur = conn.execute(
                "DELETE FROM analyses WHERE id = ? AND user_id = ?",
                (analysis_id, user_id),
            )
        conn.commit()
        return cur.rowcount > 0


def clear_analyses(user_id: int | None = None, db_path: str = DEFAULT_DB_PATH) -> int:
    with _get_connection(db_path) as conn:
        if user_id is None:
            cur = conn.execute("DELETE FROM analyses")
        else:
            cur = conn.execute("DELETE FROM analyses WHERE user_id = ?", (user_id,))
        conn.commit()
        return cur.rowcount


def get_stats(db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                ROUND(AVG(overall_score), 1) AS avg_score,
                ROUND(MAX(overall_score), 1) AS best_score,
                SUM(CASE WHEN has_jd = 1 THEN 1 ELSE 0 END) AS with_jd_count
            FROM analyses
            """
        ).fetchone()
    return {
        "total": int(row["total"] or 0),
        "avg_score": float(row["avg_score"] or 0.0),
        "best_score": float(row["best_score"] or 0.0),
        "with_jd_count": int(row["with_jd_count"] or 0),
    }


def list_users(db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT u.id, u.name, u.email, u.role, u.provider, u.created_at,
                   COUNT(a.id) AS analysis_count
            FROM users u
            LEFT JOIN analyses a ON a.user_id = u.id
            GROUP BY u.id
            ORDER BY u.created_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]
