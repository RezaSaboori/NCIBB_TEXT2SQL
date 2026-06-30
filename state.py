"""
state.py
--------
Typed LangGraph state shared across all agents.

Every agent reads from and writes to this dict. Keeping the schema explicit
lets LangGraph verify state transitions and prevents silent typos.
"""

from __future__ import annotations
from typing import TypedDict, Any, List, Dict, Optional, Literal


class ClinicalTarget(TypedDict):
    """
    One concrete clinical condition extracted from the user query.

    Example:
        {
          "concept": "anemia",
          "loinc_codes": ["718-7"],
          "predicate": "value_as_number < range_min",   # loose description
          "band_filter": {                                # exact SQL predicate pieces
             "range_basis": "universal",
             "sex_filter": None,
             "use_band_label": "normal",
             "comparison": "below_lower"
          },
          "demographic_filters": {}
        }
    """
    concept: str
    loinc_codes: List[str]
    band_label: Optional[str]
    comparison: Literal["below_lower", "above_upper", "within", "outside", "qualitative"]
    demographic_filters: Dict[str, Any]


class ClinicalPlan(TypedDict):
    """Structured plan emitted by the Medical Specialist."""
    conditions: List[ClinicalTarget]            # each must be satisfied
    boolean_op: Literal["AND", "OR"]            # how conditions combine
    temporal: Optional[Dict[str, Any]]          # e.g. {"type": "same_encounter"}
    demographics: Dict[str, Any]                # e.g. {"sex": "female", "min_age_yrs": 18}
    output: Literal["patients", "encounters", "measurements"]


class GraphState(TypedDict):
    # ── Input ────────────────────────────────────────────────────────────
    user_query: str
    debug: bool

    # ── Router output ───────────────────────────────────────────────────
    intent: Literal[
        "single_condition_lookup",
        "multi_condition_and",
        "multi_condition_or",
        "aggregation",
        "temporal",
        "demographic",
        "out_of_scope",
        "ambiguous",
    ]
    intent_notes: str

    # ── Medical Specialist output ───────────────────────────────────────
    clinical_plan: Optional[ClinicalPlan]
    relaxation_attempts: int

    # ── Schema Retriever output ────────────────────────────────────────
    retrieved_schema: List[Dict[str, Any]]
    schema_context_md: str        # rendered markdown for the SQL agent's prompt

    # ── SQL Specialist / Validator ─────────────────────────────────────
    generated_sql: str
    sql_errors: List[str]
    validation_passed: bool
    result_rows: List[Dict[str, Any]]
    result_columns: List[str]

    # ── Control flow ────────────────────────────────────────────────────
    retry_count: int
    step_count: int
    final_answer: str
    error_message: str            # surfaced to user on hard failure