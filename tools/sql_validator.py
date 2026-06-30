"""
tools/sql_validator.py
----------------------
Static, pre-execution SQL validator.

Responsibilities:
    • Reject any statement that isn't a single SELECT.
    • Reject forbidden keywords (INSERT/UPDATE/DROP/PRAGMA/...).
    • Reject references to tables not in the whitelist.
    • Confirm a LIMIT clause is present (else inject LIMIT 10).
    • Light syntactic sanity check (balanced parens, trailing semicolon).

This is NOT a SQL parser — it's a fast, defensive gate before we hand
the string to SQLite. SQLite's own parser does the final correctness
check, and the self-healer reacts to its error messages.
"""

from __future__ import annotations
import re
import logging
from dataclasses import dataclass
from typing import Tuple, List

import config

log = logging.getLogger(__name__)

_FORBIDDEN_RE = re.compile(
    r"\b(" + "|".join(config.FORBIDDEN_KEYWORDS) + r")\b",
    re.IGNORECASE,
)
_TABLE_REF_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)", re.IGNORECASE
)
_LIMIT_RE = re.compile(r"\bLIMIT\s+\d+", re.IGNORECASE)


@dataclass
class ValidationResult:
    ok: bool
    sql: str                  # possibly mutated (e.g. LIMIT appended)
    errors: List[str]


def validate_sql(sql: str) -> ValidationResult:
    """
    Returns ValidationResult. `sql` may be normalized (whitespace trimmed,
    trailing semicolon stripped, LIMIT appended).
    """
    errors: List[str] = []
    original = sql
    sql = sql.strip().rstrip(";").strip()

    if not sql:
        return ValidationResult(False, sql, ["Empty SQL"])

    # 1) Single-statement SELECT only.
    #    The first non-whitespace token MUST be SELECT (case-insensitive).
    first_token = sql.split(None, 1)[0].upper()
    if first_token != "SELECT":
        errors.append(
            f"Only SELECT statements are allowed; got '{first_token}'."
        )

    # 2) Forbidden keyword scan (covers INSERT INTO ... SELECT, PRAGMA, etc.)
    matches = _FORBIDDEN_RE.findall(sql)
    if matches:
        bad = sorted({m.upper() for m in matches})
        errors.append(f"Forbidden keyword(s) detected: {', '.join(bad)}")

    # 3) Table whitelist.
    referenced = {m.lower() for m in _TABLE_REF_RE.findall(sql)}
    unknown = referenced - set(config.ALLOWED_TABLES)
    if unknown:
        errors.append(f"References unknown table(s): {sorted(unknown)}")

    # 4) Balanced parens.
    if sql.count("(") != sql.count(")"):
        errors.append("Unbalanced parentheses in SQL.")

    # 5) LIMIT enforcement.
    if not _LIMIT_RE.search(sql):
        sql = f"{sql} LIMIT {config.RESULT_ROW_LIMIT}"
        log.info("Injected LIMIT %d into SQL", config.RESULT_ROW_LIMIT)

    if errors:
        log.warning("SQL validation failed: %s | SQL: %s", errors, original)
        return ValidationResult(False, sql, errors)

    return ValidationResult(True, sql, [])