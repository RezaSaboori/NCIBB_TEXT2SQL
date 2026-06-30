"""
agents/orchestrator.py
----------------------
Entry & exit node. Responsibilities:

    • Initialize state from the user query.
    • Track the global step budget (raise error if exceeded).
    • Assemble the final answer from result_rows + the formatter's prose.
    • On unrecoverable failure, emit a clean user-facing message and never
      expose SQL / stack traces (unless DEBUG is on).
"""

from __future__ import annotations
import logging
from typing import Dict, Any

import config
from state import GraphState

log = logging.getLogger(__name__)


def orchestrator_entry(state: GraphState) -> Dict[str, Any]:
    """Initialize counters before routing."""
    log.info("── New pipeline run ──  query=%r", state.get("user_query", ""))
    return {
        "step_count": 0,
        "retry_count": 0,
        "sql_errors": [],
        "relaxation_attempts": 0,
        "validation_passed": False,
        "result_rows": [],
        "result_columns": [],
        "debug": config.DEBUG,
    }


def orchestrator_exit(state: GraphState) -> Dict[str, Any]:
    """
    Final assembly. If we got here with rows, the formatter already wrote
    final_answer. If we got here on error, produce a clean message.
    """
    if state.get("final_answer"):
        return {}

    err = state.get("error_message", "")
    if err:
        return {"final_answer": f"I'm sorry, I couldn't complete that request. {err}"}

    if not state.get("result_rows"):
        return {"final_answer": "No matching patients were found for your request."}

    # Fallback formatter if the formatter node didn't run.
    rows = state["result_rows"][: config.RESULT_ROW_LIMIT]
    lines = [f"Found {len(rows)} matching patients (showing top {len(rows)}):"]
    for i, r in enumerate(rows, 1):
        lines.append(f"  {i}. {r}")
    return {"final_answer": "\n".join(lines)}