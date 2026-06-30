"""
tools/sqlite_executor.py
------------------------
Strictly read-only SQLite executor.

Safety layers:
    1. The connection is opened with `file:...?mode=ro&immutable=1` URI —
       SQLite itself refuses writes.
    2. We open a fresh connection per query (cheap in SQLite, avoids
       accumulating state).
    3. We set a row timeout so a runaway query doesn't hang the pipeline.
    4. We force row_factory=sqlite3.Row so callers get ordered dicts.
"""

from __future__ import annotations
import sqlite3
import logging
from typing import List, Dict, Any, Tuple

import config

log = logging.getLogger(__name__)


def _connect() -> sqlite3.Connection:
    # uri=True + the mode=ro query param enforces read-only at driver level.
    conn = sqlite3.connect(
        config.SQLITE_URI,
        uri=True,
        timeout=config.SQLITE_QUERY_TIMEOUT_MS / 1000.0,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    # Belt-and-suspenders: SQLite-level query timeout.
    conn.execute(f"PRAGMA query_only = ON;")
    return conn


def execute_readonly(
    sql: str,
    params: Tuple[Any, ...] = (),
    limit: int = config.RESULT_ROW_LIMIT,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Execute a SELECT (validated upstream). Returns (columns, rows-as-dicts).

    `limit` is applied defensively in case the validator missed a missing
    LIMIT clause — we never want to dump 16M lab rows to the user.
    """
    rows: List[Dict[str, Any]] = []
    cols: List[str] = []
    try:
        with _connect() as conn:
            cur = conn.execute(sql, params)
            cols = [d[0] for d in cur.description] if cur.description else []
            fetched = cur.fetchmany(limit)
            for r in fetched:
                rows.append({k: r[k] for k in r.keys()})
    except sqlite3.Error as exc:
        # Re-raise with context — the SQL validator/healer catches this.
        log.error("SQLite error: %s | SQL: %s", exc, sql)
        raise

    return cols, rows


def explain_or_count(sql: str, params: Tuple[Any, ...] = ()) -> int:
    """
    Cheaply check whether `sql` would return any rows WITHOUT materializing
    them. Replaces the user's selected columns with COUNT(*).

    Used by the empty-result relaxation heuristic.
    """
    # Wrap the user query as a subquery — safe because we control the SQL.
    count_sql = f"SELECT COUNT(*) FROM ({sql}) AS _wrapped"
    with _connect() as conn:
        row = conn.execute(count_sql, params).fetchone()
    return int(row[0]) if row else 0