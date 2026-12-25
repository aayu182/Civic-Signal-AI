"""
database.py
-----------
All database logic for CivicSignal AI.

Uses stdlib sqlite3 only — no ML or Streamlit imports.
Creates civic_signal.db in the project root directory.

Tables
------
  complaints   : individual citizen complaint records
  issue_groups : grouped common issues (linked to multiple complaints)

All public functions accept an optional db_path parameter so tests can
pass an in-memory or temp path without modifying the global default.
"""

import os
import sqlite3
import uuid
from datetime import datetime

import numpy as np
import pandas as pd

# ── Default database location ─────────────────────────────────────────────────
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Keep the original database file so all pre-existing complaint records remain
# available. (A later phase had briefly repointed this at 'complaints.db',
# which orphaned the original data and was not covered by .gitignore.)
DB_PATH = os.path.join(_BASE_DIR, 'civic_signal.db')


# ── Schema ────────────────────────────────────────────────────────────────────

_DDL_COMPLAINTS = """
CREATE TABLE IF NOT EXISTS complaints (
    complaint_id    TEXT PRIMARY KEY,
    citizen_name    TEXT NOT NULL,
    title           TEXT NOT NULL,
    description     TEXT NOT NULL,
    location        TEXT NOT NULL,
    department      TEXT,
    urgency         TEXT DEFAULT 'Low',
    status          TEXT DEFAULT 'Pending',
    group_id        TEXT,
    similarity_score REAL DEFAULT 0.0,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

_DDL_ISSUE_GROUPS = """
CREATE TABLE IF NOT EXISTS issue_groups (
    group_id        TEXT PRIMARY KEY,
    issue_title     TEXT NOT NULL,
    location        TEXT NOT NULL,
    department      TEXT,
    total_reports   INTEGER DEFAULT 1,
    urgency         TEXT DEFAULT 'Low',
    status          TEXT DEFAULT 'Pending',
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _connect(db_path: str = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def _safe_add_column(conn, table: str, column: str, col_type: str) -> None:
    """Add a column to an existing table only if it does not already exist."""
    cursor = conn.execute(f"PRAGMA table_info({table})")
    existing = [row[1] for row in cursor.fetchall()]
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")


# ── Public API ────────────────────────────────────────────────────────────────

def init_db(db_path: str = None) -> None:
    """Create tables if they do not already exist and add new columns safely."""
    with _connect(db_path) as conn:
        conn.execute(_DDL_COMPLAINTS)
        conn.execute(_DDL_ISSUE_GROUPS)
        # Safe migrations — _safe_add_column checks PRAGMA table_info before ALTER TABLE,
        # so these are idempotent and will not fail if the column already exists.
        _safe_add_column(conn, 'complaints', 'embedding', 'BLOB')
        _safe_add_column(conn, 'complaints', 'duplicate_status', "TEXT DEFAULT 'not_duplicate'")
        _safe_add_column(conn, 'complaints', 'category', 'TEXT')
        _safe_add_column(conn, 'complaints', 'urgency_score', 'REAL')
        _safe_add_column(conn, 'complaints', 'urgency_explanation', 'TEXT')
        _safe_add_column(conn, 'complaints', 'category_group_id', 'TEXT')
        conn.commit()


def add_complaint(
    complaint_id: str,
    description: str,
    location: str,
    department: str = '',
    urgency: str = 'LOW',
    citizen_name: str = '',
    title: str = '',
    status: str = 'Pending',
    group_id: str = None,
    similarity_score: float = 0.0,
    db_path: str = None
) -> None:
    """Insert a new complaint record.

    Positional signature: (complaint_id, description, location, department,
                            urgency, citizen_name)
    All remaining parameters have defaults and may be passed as keyword args.

    # Rerun guard: callers must check whether complaint_id already exists in the
    # database before calling this function.  Streamlit reruns the script on every
    # widget interaction; inserting without the guard causes duplicate-key errors
    # and double-counts in statistics.  Example check:
    #   if get_complaint_by_id(complaint_id) is None:
    #       add_complaint(complaint_id, ...)
    """
    sql = """
        INSERT INTO complaints
            (complaint_id, citizen_name, title, description, location,
             department, urgency, status, group_id, similarity_score, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    created_at = datetime.now().isoformat(sep=' ', timespec='seconds')
    _group_id = group_id or ('GRP-' + uuid.uuid4().hex[:8].upper())
    with _connect(db_path) as conn:
        conn.execute(sql, (
            complaint_id, citizen_name, title or description[:50], description, location,
            department, urgency, status, _group_id,
            float(similarity_score), created_at
        ))
        conn.commit()


def get_all_complaints(db_path: str = None) -> pd.DataFrame:
    """Return all complaints as a DataFrame."""
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM complaints ORDER BY created_at DESC",
            conn
        )
    return df


def get_complaint_by_id(complaint_id: str, db_path: str = None) -> dict | None:
    """Return a single complaint as a dict, or None if not found."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM complaints WHERE complaint_id = ?",
            (complaint_id,)
        ).fetchone()
    return dict(row) if row else None


def update_complaint_status(complaint_id: str, new_status: str, db_path: str = None) -> None:
    """Update the status field of a complaint."""
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE complaints SET status = ? WHERE complaint_id = ?",
            (new_status, complaint_id)
        )
        conn.commit()


def get_all_groups(db_path: str = None) -> pd.DataFrame:
    """Return all issue groups as a DataFrame."""
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM issue_groups ORDER BY total_reports DESC",
            conn
        )
    return df


def get_group_by_id(group_id: str, db_path: str = None) -> dict | None:
    """Return a single group as a dict, or None if not found."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM issue_groups WHERE group_id = ?",
            (group_id,)
        ).fetchone()
    return dict(row) if row else None


def update_group_count(group_id: str, db_path: str = None) -> None:
    """Increment total_reports by 1 for the given group."""
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE issue_groups SET total_reports = total_reports + 1 WHERE group_id = ?",
            (group_id,)
        )
        conn.commit()


def update_group_urgency(group_id: str, urgency: str, db_path: str = None) -> None:
    """Update the urgency field of an issue group."""
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE issue_groups SET urgency = ? WHERE group_id = ?",
            (urgency, group_id)
        )
        conn.commit()


def add_group(
    group_id: str,
    issue_title: str,
    location: str,
    department: str,
    urgency: str,
    db_path: str = None
) -> None:
    """Insert a new issue group with total_reports=1 and status='Pending'."""
    sql = """
        INSERT INTO issue_groups
            (group_id, issue_title, location, department,
             total_reports, urgency, status, created_at)
        VALUES (?, ?, ?, ?, 1, ?, 'Pending', ?)
    """
    created_at = datetime.now().isoformat(sep=' ', timespec='seconds')
    with _connect(db_path) as conn:
        conn.execute(sql, (group_id, issue_title, location, department, urgency, created_at))
        conn.commit()


def search_complaints(
    query: str = '',
    department: str = '',
    urgency: str = '',
    status: str = '',
    db_path: str = None
) -> pd.DataFrame:
    """
    Search and filter complaints.

    Parameters
    ----------
    query      : str  Searches complaint_id, title, description, citizen_name (LIKE).
    department : str  Exact match filter ('All' or empty → no filter).
    urgency    : str  Exact match filter.
    status     : str  Exact match filter.
    """
    conditions = []
    params = []

    if query and query.strip():
        q = f'%{query.strip()}%'
        conditions.append(
            "(complaint_id LIKE ? OR title LIKE ? OR description LIKE ? OR citizen_name LIKE ?)"
        )
        params.extend([q, q, q, q])

    if department and department not in ('All', ''):
        conditions.append("department = ?")
        params.append(department)

    if urgency and urgency not in ('All', ''):
        conditions.append("urgency = ?")
        params.append(urgency)

    if status and status not in ('All', ''):
        conditions.append("status = ?")
        params.append(status)

    where_clause = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    sql = f"SELECT * FROM complaints {where_clause} ORDER BY created_at DESC"

    with _connect(db_path) as conn:
        df = pd.read_sql_query(sql, conn, params=params)
    return df


def get_stats(db_path: str = None) -> dict:
    """
    Return dashboard statistics as a dict.

    Keys
    ----
    total_complaints  : int   Total complaints in the DB.
    total_groups      : int   Total unique issue groups.
    duplicate_complaints : int  Complaints linked to a group that has > 1 report
                                (i.e. similarity_score > 0).
    high_priority     : int   Complaints where urgency = 'High'.
    pending           : int   Complaints where status = 'Pending'.
    resolved          : int   Complaints where status = 'Resolved'.
    """
    with _connect(db_path) as conn:
        total_complaints = conn.execute(
            "SELECT COUNT(*) FROM complaints"
        ).fetchone()[0]

        total_groups = conn.execute(
            "SELECT COUNT(*) FROM issue_groups"
        ).fetchone()[0]

        duplicate_complaints = conn.execute(
            "SELECT COUNT(*) FROM complaints WHERE similarity_score > 0"
        ).fetchone()[0]

        high_priority = conn.execute(
            "SELECT COUNT(*) FROM complaints WHERE urgency = 'High'"
        ).fetchone()[0]

        pending = conn.execute(
            "SELECT COUNT(*) FROM complaints WHERE status = 'Pending'"
        ).fetchone()[0]

        resolved = conn.execute(
            "SELECT COUNT(*) FROM complaints WHERE status = 'Resolved'"
        ).fetchone()[0]

    return {
        'total_complaints': total_complaints,
        'total_groups': total_groups,
        'duplicate_complaints': duplicate_complaints,
        'high_priority': high_priority,
        'pending': pending,
        'resolved': resolved,
    }


def save_embedding(complaint_id: str, embedding_array: np.ndarray, db_path: str = None) -> None:
    """Serialise a float32 numpy array to bytes and store it in the complaints table.

    # Uses UPDATE — row must exist before calling this function.
    """
    blob = embedding_array.astype('float32').tobytes()
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE complaints SET embedding = ? WHERE complaint_id = ?",
            (blob, complaint_id)
        )
        conn.commit()


def get_embedding(complaint_id: str, db_path: str = None) -> np.ndarray | None:
    """Retrieve and deserialise the embedding for a complaint. Returns None if not stored."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT embedding FROM complaints WHERE complaint_id = ?",
            (complaint_id,)
        ).fetchone()
    if row is None or row[0] is None:
        return None
    return np.frombuffer(row[0], dtype='float32')


def get_all_embeddings(db_path: str = None) -> dict:
    """Return {complaint_id: np.ndarray} for all complaints that have a stored embedding."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT complaint_id, embedding FROM complaints WHERE embedding IS NOT NULL"
        ).fetchall()
    result = {}
    for row in rows:
        result[row[0]] = np.frombuffer(row[1], dtype='float32')
    return result


def update_duplicate_status(complaint_id: str, status: str, db_path: str = None) -> None:
    """Update the duplicate_status field of a complaint.

    # Uses UPDATE — row must exist before calling this function.
    """
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE complaints SET duplicate_status = ? WHERE complaint_id = ?",
            (status, complaint_id)
        )
        conn.commit()


def get_pending_review_complaints(db_path: str = None) -> pd.DataFrame:
    """Return all complaints flagged for admin review (duplicate_status = 'pending_review')."""
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM complaints WHERE duplicate_status = 'pending_review' ORDER BY created_at DESC",
            conn
        )
    return df


def get_complaints_with_embedding(db_path: str = None) -> pd.DataFrame:
    """Return complaint_id, description, location, department, group_id for complaints that have an embedding."""
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT complaint_id, description, location, department, group_id "
            "FROM complaints WHERE embedding IS NOT NULL",
            conn
        )
    return df


# ── New functions ─────────────────────────────────────────────────────────────

def update_complaint_category(complaint_id: str, category: str, db_path: str = None) -> None:
    """Set the category for a complaint.

    # Uses UPDATE — row must exist before calling this function.
    """
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE complaints SET category = ? WHERE complaint_id = ?",
            (category, complaint_id)
        )
        conn.commit()


def get_complaints_by_category(category: str, db_path: str = None) -> pd.DataFrame:
    """Return all complaints matching the given category as a DataFrame."""
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM complaints WHERE category = ? ORDER BY created_at DESC",
            conn,
            params=(category,)
        )
    return df


def get_category_group_stats(db_path: str = None) -> dict:
    """Return {category: count} for all non-null categories, queried live from the DB."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT category, COUNT(*) AS cnt FROM complaints "
            "WHERE category IS NOT NULL GROUP BY category ORDER BY cnt DESC"
        ).fetchall()
    return {row[0]: row[1] for row in rows}


def update_urgency_details(
    complaint_id: str,
    urgency: str,
    urgency_score: float,
    urgency_explanation: str,
    db_path: str = None
) -> None:
    """Update urgency, urgency_score and urgency_explanation for a complaint.

    # Uses UPDATE — row must exist before calling this function.
    """
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE complaints SET urgency = ?, urgency_score = ?, urgency_explanation = ? "
            "WHERE complaint_id = ?",
            (urgency, urgency_score, urgency_explanation, complaint_id)
        )
        conn.commit()


if __name__ == '__main__':
    init_db()
    print("DB OK — tables created.")
    print("Stats:", get_stats())
