"""
agents/medical_specialist.py
----------------------------
Translates clinical terminology into a structured ClinicalPlan.

Examples of the mapping we perform:
    anemia                  → Hemoglobin (LOINC 718-7) below the lower
                              reference band (range_basis 'universal',
                              band_label 'normal').
    hypercholesterolemia    → Total Cholesterol (LOINC 2093-3) above
                              the upper reference band; OR LDL (LOINC
                              13457-7) above 'borderline_high'.
    hypokalemia             → Potassium (LOINC 2823-3) below lower band.

The Medical Specialist is GROUNDED by RAG over concept_lookup and
lab_test_reference — it must NOT invent LOINC codes or thresholds.
If a concept can't be resolved, the plan records it as "unresolved"
and the orchestrator routes to a clarification message.
"""

from __future__ import annotations
import json
import logging
from typing import Dict, Any, List

from agents._llm import llm_generate, extract_json_block
from tools.qdrant_search import get_searcher
from state import GraphState

log = logging.getLogger(__name__)


SYSTEM = """You are the Medical Specialist in a clinical text-to-SQL pipeline.

Inputs you receive:
  - user_query: the patient's plain-language question.
  - grounded_concepts: a JSON list of concept_lookup rows + lab_test_reference
    rows retrieved from the warehouse data dictionary. These are GROUND TRUTH;
    do not invent LOINC codes, thresholds, or column names that don't appear
    here.

Your job:
  1. Identify every clinical condition in the user_query.
  2. For each, find the matching LOINC code(s) and the relevant reference
     band in grounded_concepts.
  3. Decide the predicate direction:
        "below_lower"  → value_as_number < range_min (anemia, hypokalemia…)
        "above_upper"  → value_as_number > range_max (hypercholesterolemia…)
        "within"       → range_min ≤ value_as_number ≤ range_max
        "outside"      → NOT within
        "qualitative"  → use value_as_string against qualitative_normal_value
  4. Capture demographic filters (sex, age range) that affect which
     reference band applies (range_basis values: universal, sex_based,
     age_based, age_sex_based, medication_based, qualitative).
  5. Decide boolean operator (AND/OR) between conditions.
  6. Choose output target: "patients", "encounters", or "measurements".

Output ONLY a JSON object with this exact shape:
{
  "conditions": [
    {
      "concept": "anemia",
      "loinc_codes": ["718-7"],
      "band_label": "normal",
      "comparison": "below_lower",
      "demographic_filters": {}
    }
  ],
  "boolean_op": "AND",
  "temporal": null,
  "demographics": {},
  "output": "patients",
  "unresolved": []
}

If any concept cannot be matched in grounded_concepts, add it to "unresolved"
and leave it out of "conditions".
"""


def _gather_grounding(user_query: str) -> List[Dict[str, Any]]:
    """
    Pull semantically related concept_lookup and lab_test_reference rows
    from Qdrant. We issue two searches:
        • node_type=value (stored_value entries — the dictionary rows)
        • node_type=entity (LOINC test entities with band metadata)
    Both sets are merged and deduped.
    """
    searcher = get_searcher()
    out: List[Dict[str, Any]] = []

    # 1) Value-level entries (concept_lookup stored values, band rows).
    for nt in ("value", "entity"):
        hits = searcher.search(user_query, top_k=15, node_type=nt)
        for h in hits:
            out.append(h)

    # Dedupe by node_id.
    seen = set()
    deduped = []
    for h in out:
        nid = h.get("node_id")
        if nid and nid in seen:
            continue
        if nid:
            seen.add(nid)
        deduped.append(h)
    return deduped


def _render_grounding(hits: List[Dict[str, Any]]) -> str:
    """Render Qdrant hits into a compact JSON block for the LLM prompt."""
    compact = []
    for h in hits:
        compact.append({
            "node_type": h.get("node_type"),
            "table_name": h.get("table_name"),
            "column_name": h.get("column_name"),
            "name": h.get("name"),
            "text_representation": h.get("text_representation"),
            "concept_lookup": h.get("concept_lookup"),
            "relationships": h.get("relationships"),
        })
    return json.dumps(compact, ensure_ascii=False, indent=2)[:12000]


def medical_specialist_node(state: GraphState) -> Dict[str, Any]:
    user_query = state["user_query"]
    log.info("## Medical Specialist Node")
    
    hits = _gather_grounding(user_query)
    grounding_md = _render_grounding(hits)
    log.info(f"**Retrieved Grounding from Qdrant:**\n```json\n{grounding_md}\n```")

    user_prompt = f"""user_query:
    {user_query}

    grounded_concepts:
    {grounding_md}
    """
    raw = llm_generate(SYSTEM, user_prompt)
    plan = extract_json_block(raw)

    if not plan or not isinstance(plan, dict):
        log.error("Medical Specialist produced no parseable plan.")
        return {
            "clinical_plan": None,
            "error_message": "I couldn't translate that request into a clinical query.",
        }

    plan["_grounding"] = hits
    log.info(f"**Clinical Plan Output:**\n```json\n{json.dumps(plan, indent=2, ensure_ascii=False)}\n```")

    if plan.get("unresolved"):
        log.warning(f"Unresolved concepts: {plan['unresolved']}")

    return {"clinical_plan": plan}