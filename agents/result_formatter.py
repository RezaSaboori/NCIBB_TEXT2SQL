"""
agents/result_formatter.py
--------------------------
Converts the top-10 result rows into a clean, non-technical response.

Rules:
  • Never expose SQL or internal reasoning to the user (unless DEBUG).
  • Replace long pseudonym hashes with shortened forms (PT-…abcd).
  • Round numeric measurements sensibly (2 dp).
  • Always state the row count and the LIMIT applied.
  • If the result set is empty, hand control back to the Medical Specialist
    for one relaxation attempt (handled in graph.py via conditional edge).
"""

from __future__ import annotations
import logging
from typing import Dict, Any, List

import config
from state import GraphState

log = logging.getLogger(__name__)


def _shorten_hash(h: str | None) -> str:
    if not h or not isinstance(h, str):
        return "—"
    return f"PT-…{h[-6:]}" if len(h) > 10 else h


def _fmt_cell(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.2f}"
    if isinstance(v, str) and len(v) > 40:
        return _shorten_hash(v)
    return str(v)


def _humanize_col(col: str) -> str:
    return col.replace("_", " ").title()


def result_formatter_node(state: GraphState) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = state.get("result_rows", []) or []
    cols: List[str] = state.get("result_columns", []) or []

    if not rows:
        # Empty result — signal the graph to attempt one relaxation pass.
        return {"final_answer": ""}

    n = len(rows)
    header = " | ".join(_humanize_col(c) for c in cols)
    sep = "-+-".join("-" * max(len(_humanize_col(c)), 6) for c in cols)
    lines = [header, sep]
    for r in rows:
        lines.append(" | ".join(_fmt_cell(r.get(c)) for c in cols))

    summary = (
        f"Here are the top {n} matching patient{'s' if n != 1 else ''} "
        f"(limited to {config.RESULT_ROW_LIMIT}):\n\n```\n"
        + "\n".join(lines)
        + "\n```"
    )

    if state.get("debug"):
        summary += f"\n\n_(debug) SQL:\n```sql\n{state.get('generated_sql','')}\n```"

    return {"final_answer": summary}