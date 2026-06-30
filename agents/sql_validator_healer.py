"""
agents/sql_validator_healer.py
------------------------------
Two-phase gate:

  Phase A — static validation (tools.sql_validator.validate_sql).
  Phase B — execute against read-only SQLite.

If either phase fails:
    • Append the error to state.sql_errors.
    • If retry_count < MAX_SQL_RETRIES, route back to the SQL Specialist
      (the graph handles the conditional edge).
    • Otherwise, give up gracefully with a user-facing message.
"""

from __future__ import annotations
import logging
from typing import Dict, Any

import config
from tools.sql_validator import validate_sql
from tools.sqlite_executor import execute_readonly
from state import GraphState

log = logging.getLogger(__name__)

def sql_validator_healer_node(state: GraphState) -> Dict[str, Any]:
    log.info("## SQL Validator & Healer Node")
    
    sql = state.get("generated_sql", "")
    params = state.get("_sql_params", []) or []
    errors: list[str] = list(state.get("sql_errors", []))

    if not sql:
        log.error("No SQL to validate.")
        return {"validation_passed": False, "error_message": "No SQL to validate."}

    vr = validate_sql(sql)
    if not vr.ok:
        errors.extend(vr.errors)
        log.warning(f"**Static Validation Failed:**\n```\n" + "\n".join(vr.errors) + "\n```")
        return {
            "generated_sql": vr.sql,
            "sql_errors": errors,
            "validation_passed": False,
            "retry_count": state.get("retry_count", 0) + 1,
        }

    sql = vr.sql
    try:
        cols, rows = execute_readonly(sql, tuple(params))
        log.info(f"**Execution Successful.** Rows: {len(rows)}, Cols: {cols}")
        return {
            "generated_sql": sql,
            "validation_passed": True,
            "sql_errors": [],
            "result_columns": cols,
            "result_rows": rows,
            "retry_count": 0,
        }
    except Exception as exc:
        log.warning(f"**SQLite Execution Failed:**\n```\n{exc}\n```")
        errors.append(f"SQLite execution error: {exc}")
        return {
            "generated_sql": sql,
            "sql_errors": errors,
            "validation_passed": False,
            "retry_count": state.get("retry_count", 0) + 1,
        }