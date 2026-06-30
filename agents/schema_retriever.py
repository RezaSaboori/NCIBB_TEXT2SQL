"""
agents/schema_retriever.py
--------------------------
RAG over the warehouse schema. Given the clinical plan, retrieves the
minimal set of table/column/value nodes from Qdrant that the SQL agent
needs to construct a correct query.

We deliberately run TWO queries:
    1. Plan-level (natural-language description of the plan).
       → retrieves table & column nodes.
    2. Per-LOINC (e.g. "718-7 Hemoglobin").
       → retrieves value nodes carrying reference-band metadata.

We also include a hardcoded DDL cheat-sheet for the four most-used tables
as a deterministic fallback when Qdrant is unavailable.
"""

from __future__ import annotations
import json
import logging
from typing import Dict, Any, List

import config
from tools.qdrant_search import get_searcher
from state import GraphState

log = logging.getLogger(__name__)


# Deterministic fallback when Qdrant is down.
FALLBACK_DDL = """
TABLE person (person_id INTEGER PK, patient_pseudonym_id TEXT UNIQUE,
              location_id INTEGER FK→location, birth_date TEXT (YYYY-MM-DD),
              sex TEXT ('male'|'female'|'unknown'),
              race TEXT, ethnicity TEXT,
              is_deceased INTEGER (0|1), death_date TEXT)

TABLE encounter (encounter_id TEXT PK, source_id INTEGER FK→data_source,
                 person_id INTEGER FK→person, care_site_id INTEGER FK→care_site,
                 provider_id INTEGER FK→provider,
                 encounter_class TEXT ('inpatient'|'outpatient'|'emergency'|'telehealth'),
                 encounter_start_datetime TEXT, encounter_end_datetime TEXT,
                 discharge_disposition TEXT)

TABLE lab_test_measurement (measurement_id INTEGER PK,
                 person_id INTEGER FK→person, encounter_id TEXT FK→encounter,
                 loinc_code TEXT, order_datetime TEXT, result_datetime TEXT,
                 value_as_number NUMERIC, value_as_string TEXT,
                 value_as_concept_code TEXT, operator TEXT,
                 unit TEXT, specimen_type TEXT,
                 source_id INTEGER FK→data_source, is_ai_extracted INTEGER)

TABLE lab_test_reference (band_id INTEGER PK,
                 loinc_code TEXT, test_name TEXT,
                 range_basis TEXT ('universal'|'sex_based'|'age_based'|
                                   'age_sex_based'|'medication_based'|'qualitative'),
                 band_label TEXT, sex_filter TEXT ('MALE'|'FEMALE'|NULL),
                 age_min_days INTEGER, age_max_days INTEGER,
                 range_min REAL, range_max REAL,
                 is_range_min_inclusive INTEGER (0|1),
                 is_range_max_inclusive INTEGER (0|1),
                 range_unit TEXT, qualitative_normal_value TEXT)
"""


def _plan_to_text(plan: dict) -> str:
    """Flatten the clinical plan into a query-friendly string."""
    parts = []
    for c in plan.get("conditions", []):
        parts.append(
            f"{c.get('concept')} LOINC {c.get('loinc_codes')} "
            f"band={c.get('band_label')} comparison={c.get('comparison')}"
        )
    if plan.get("demographics"):
        parts.append(f"demographics={plan['demographics']}")
    return " | ".join(parts) or "clinical lab measurements"


def schema_retriever_node(state: GraphState) -> Dict[str, Any]:
    plan = state.get("clinical_plan") or {}
    searcher = get_searcher()

    plan_text = _plan_to_text(plan)
    log.info("Schema retriever query: %s", plan_text)

    # ── Search 1: plan-level — retrieve table & column nodes ─────────────
    table_hits = searcher.search(plan_text, top_k=8, node_type="table")
    column_hits = searcher.search(plan_text, top_k=12, node_type="column")

    # ── Search 2: per-LOINC — retrieve value nodes (band metadata) ───────
    value_hits: List[Dict[str, Any]] = []
    for c in plan.get("conditions", []):
        for loinc in c.get("loinc_codes", []):
            q = f"LOINC {loinc} reference range band"
            value_hits.extend(searcher.search(q, top_k=5, node_type="value"))

    # Dedupe by node_id.
    seen, all_hits = set(), []
    for h in table_hits + column_hits + value_hits:
        nid = h.get("node_id")
        if nid and nid in seen:
            continue
        if nid:
            seen.add(nid)
        all_hits.append(h)

    # ── Build the markdown context for the SQL agent ─────────────────────
    md_lines: List[str] = []
    if all_hits:
        md_lines.append("## Retrieved schema (Qdrant)\n")
        for h in all_hits:
            md_lines.append(
                f"- **{h.get('node_type')}** `{h.get('table_name')}."
                f"{h.get('column_name') or ''}` — {h.get('name','')}: "
                f"{h.get('text_representation','')}"
            )
    else:
        log.warning("Qdrant returned nothing — using fallback DDL cheat-sheet.")

    md_lines.append("\n## DDL cheat-sheet (deterministic fallback)\n")
    md_lines.append(FALLBACK_DDL)

    md = "\n".join(md_lines)
    return {
        "retrieved_schema": all_hits,
        "schema_context_md": md,
    }