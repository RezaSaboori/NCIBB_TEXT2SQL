"""
agents/router.py
----------------
Intent classifier. Decides:

    • single_condition_lookup
    • multi_condition_and
    • multi_condition_or
    • aggregation
    • temporal
    • demographic
    • out_of_scope
    • ambiguous

The classifier is conservative: if a query is non-clinical or asks for
anything other than retrieval (e.g. "delete all patients"), it routes
to out_of_scope. Ambiguous queries route to a clarification path.
"""

from __future__ import annotations
import json
import logging
from typing import Dict, Any

from agents._llm import llm_generate, extract_json_block
from state import GraphState

log = logging.getLogger(__name__)

SYSTEM = """You are the Intent Router in a clinical text-to-SQL pipeline.

Your ONLY job is to classify the user's free-text request into exactly ONE of:

  - single_condition_lookup  : one clinical condition (e.g. "patients with anemia")
  - multi_condition_and      : ≥2 conditions combined with AND/also/with
  - multi_condition_or       : ≥2 conditions combined with OR/either
  - aggregation              : asks for counts, averages, distributions
  - temporal                 : explicitly time-bounded ("in the last 6 months")
  - demographic              : primarily about sex/age/race/ethnicity
  - out_of_scope             : non-clinical, destructive, or unsupported
  - ambiguous                : genuinely unclear

Rules:
  - Clinical safety: any request implying modification, deletion, or
    re-identification of patient data → "out_of_scope".
  - Default to "ambiguous" only if truly unclear after a careful read.
  - Respond ONLY with a JSON object:
      {"intent": "<one of above>", "notes": "<short reason>"}
"""


def router_node(state: GraphState) -> Dict[str, Any]:
    user_query = state["user_query"]
    raw = llm_generate(SYSTEM, user_query)
    parsed = extract_json_block(raw) or {"intent": "ambiguous", "notes": "LLM parse failure"}

    intent = parsed.get("intent", "ambiguous")
    if intent not in {
        "single_condition_lookup", "multi_condition_and", "multi_condition_or",
        "aggregation", "temporal", "demographic", "out_of_scope", "ambiguous",
    }:
        intent = "ambiguous"

    log.info("Router classified as: %s", intent)
    return {"intent": intent, "intent_notes": parsed.get("notes", "")}