"""
agents/sql_specialist.py
------------------------
Generates SQLite SQL from:
    • the structured clinical plan (LOINC codes, bands, comparison direction)
    • the retrieved schema (tables, columns, FKs, value metadata)

Hard rules baked into the system prompt and verified downstream:
    • Read-only SELECT.
    • Always join lab_test_measurement → person on person_id.
    • Always join lab_test_reference ON loinc_code to obtain the band.
    • Age must be DERIVED from person.birth_date
        (CAST(strftime('%Y', 'now') AS INT) - CAST(strftime('%Y', birth_date) AS INT))
        — DO NOT assume an age column exists.
    • Respect inclusivity flags:
          is_range_min_inclusive = 1  →  value_as_number >= range_min
          is_range_min_inclusive = 0  →  value_as_number >  range_min
          (and the same for max.)
    • Respect sex_filter / age band when range_basis is sex_based / age_based.
      For universal bands, omit those filters.
    • For AND conditions across LOINCs on the same patient, use EXISTS
      subqueries (one per condition) — this is the cleanest way to express
      "patient has at least one measurement satisfying band X AND at least
      one (possibly different) measurement satisfying band Y."
    • Always append `LIMIT 10`.
"""


from __future__ import annotations
import json
import logging
from typing import Dict, Any

from agents._llm import llm_generate, extract_json_block
from state import GraphState

log = logging.getLogger(__name__)


SYSTEM = """You are the SQL Specialist in a clinical text-to-SQL pipeline.

You receive:
  - clinical_plan: a JSON object describing conditions, LOINC codes,
                   reference bands, comparison direction, demographics.
  - schema_context: markdown describing the relevant tables, columns,
                    foreign keys, and reference-band semantics.

You produce ONE SQLite SELECT statement. Hard requirements:

  1. READ-ONLY. No INSERT/UPDATE/DELETE/DROP/PRAGMA/ATTACH/etc.
  2. Always LIMIT 10 on the outer query.
  3. Use only tables/columns present in schema_context.
  4. Age: DERIVE from person.birth_date using SQLite date functions. Example:
         CAST(strftime('%Y','now') AS INT) - CAST(strftime('%Y', birth_date) AS INT)
     Never reference a column named "age" — it does not exist.
  5. Reference bands: join lab_test_reference ON loinc_code.
     Apply inclusivity:
         is_range_min_inclusive = 1  →  value_as_number >= range_min
         is_range_min_inclusive = 0  →  value_as_number >  range_min
         (analogous for max with is_range_max_inclusive.)
     Apply sex/age filters ONLY when range_basis requires them:
         sex_based       → lab_test_reference.sex_filter = UPPER(person.sex)
         age_based       → age in [age_min_days/365, age_max_days/365]
         age_sex_based   → both
         universal       → no sex/age filter
         medication_based→ skip (no medication data in scope)
         qualitative     → compare value_as_string to qualitative_normal_value
  6. For AND across multiple LOINC codes on the same patient, use one
     EXISTS subquery per condition — this avoids accidental cross-product
     joins that mis-combine bands.
  7. Use parameterization markers (`?`) for any literal LOINC codes,
     thresholds, or demographic values. Provide a `params` list in the
     response.
  8. Output ONLY JSON:
        {"sql": "<single SELECT statement>", "params": [<...>], "notes": "..."}
"""


def _build_user_prompt(plan: dict, schema_md: str) -> str:
    return (
        f"clinical_plan:\n{json.dumps(plan, ensure_ascii=False, indent=2)}\n\n"
        f"schema_context:\n{schema_md}\n"
    )


def _maybe_inject_error_feedback(prev_sql: str, errors: list[str]) -> str:
    if not errors:
        return ""
    return (
        "\n\n--- PREVIOUS ATTEMPT FAILED ---\n"
        f"Previous SQL:\n{prev_sql}\n\n"
        f"Errors:\n- " + "\n- ".join(errors) + "\n"
        "Please regenerate, addressing every error. Keep the same JSON shape.\n"
    )


def sql_specialist_node(state: GraphState) -> Dict[str, Any]:
    plan = state.get("clinical_plan")
    log.info("## SQL Specialist Node")
    
    if not plan:
        log.error("No clinical plan available to translate to SQL.")
        return {"error_message": "No clinical plan available to translate to SQL."}

    schema_md = state.get("schema_context_md", "")
    user_prompt = _build_user_prompt(plan, schema_md)

    if state.get("generated_sql") and state.get("sql_errors"):
        user_prompt += _maybe_inject_error_feedback(
            state["generated_sql"], state["sql_errors"]
        )
        log.warning("**Self-Healing Mode Triggered:** Feeding previous errors back to LLM.")

    raw = llm_generate(SYSTEM, user_prompt)
    parsed = extract_json_block(raw) or {}

    sql = (parsed.get("sql") or "").strip()
    params = parsed.get("params") or []
    notes = parsed.get("notes", "")

    if not sql:
        log.error(f"SQL Specialist returned no SQL. Raw: {raw[:300]}")
        return {"generated_sql": "", "error_message": "Failed to generate SQL."}

    log.info(f"**Generated SQL:**\n```sql\n{sql}\n```")
    log.info(f"**Params:** `{params}`")
    log.info(f"**Notes:** {notes}")
    
    return {
        "generated_sql": sql,
        "_sql_params": params,
        "_sql_notes": notes,
    }