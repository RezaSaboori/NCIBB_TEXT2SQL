"""
graph.py
--------
LangGraph wiring.

Nodes:
    orchestrator_entry   (init)
    router
    medical_specialist
    schema_retriever
    sql_specialist
    sql_validator_healer
    result_formatter
    orchestrator_exit

Edges:
    entry → router
    router → medical_specialist          (if intent is answerable)
    router → orchestrator_exit           (if out_of_scope / ambiguous)
    medical_specialist → schema_retriever
    schema_retriever → sql_specialist
    sql_specialist → sql_validator_healer
    sql_validator_healer → result_formatter    (on success)
    sql_validator_healer → sql_specialist      (on retry-able failure, ≤ MAX_SQL_RETRIES)
    sql_validator_healer → orchestrator_exit   (on exhausted retries)
    result_formatter → orchestrator_exit       (has rows)
    result_formatter → medical_specialist      (empty rows, ≤ MAX_EMPTY_RETRIES — relaxation)
    result_formatter → orchestrator_exit       (empty rows, retries exhausted)
"""

from __future__ import annotations
import logging
from typing import Literal

from langgraph.graph import StateGraph, END

import config
from state import GraphState
from agents.orchestrator import orchestrator_entry, orchestrator_exit
from agents.router import router_node
from agents.medical_specialist import medical_specialist_node
from agents.schema_retriever import schema_retriever_node
from agents.sql_specialist import sql_specialist_node
from agents.sql_validator_healer import sql_validator_healer_node
from agents.result_formatter import result_formatter_node

log = logging.getLogger(__name__)


# ── Conditional routing functions ────────────────────────────────────────────

def route_after_router(state: GraphState) -> str:
    intent = state.get("intent", "ambiguous")
    if intent in ("out_of_scope", "ambiguous"):
        # Set a friendly message and short-circuit to exit.
        if intent == "out_of_scope":
            return "exit_out_of_scope"
        return "exit_ambiguous"
    return "medical_specialist"


def route_after_validator(state: GraphState) -> str:
    if state.get("validation_passed"):
        return "format"
    if state.get("retry_count", 0) >= config.MAX_SQL_RETRIES:
        log.error("SQL retries exhausted (%d).", state.get("retry_count"))
        return "exit_failed"
    return "retry_sql"


def route_after_formatter(state: GraphState) -> str:
    # Empty result → attempt one relaxation pass via the Medical Specialist.
    if not state.get("result_rows") and state.get("relaxation_attempts", 0) < config.MAX_EMPTY_RETRIES:
        return "relax"
    return "exit"


# ── Stub nodes for terminal clarification paths ──────────────────────────────

def _exit_out_of_scope(state: GraphState) -> dict:
    return {"final_answer": (
        "I can only help with read-only clinical questions about patients, "
        "encounters, and lab measurements in the data warehouse. "
        "Could you rephrase your request?"
    )}


def _exit_ambiguous(state: GraphState) -> dict:
    return {"final_answer": (
        "I'm not sure what you're asking for. Could you clarify which "
        "patients, conditions, or measurements you're interested in?"
    )}


def _exit_failed(state: GraphState) -> dict:
    errs = state.get("sql_errors", [])
    last = errs[-1] if errs else "unknown error"
    log.error("Pipeline failed terminally. Last error: %s", last)
    return {
        "final_answer": (
            "I'm sorry — I wasn't able to produce a valid query for your "
            "request after multiple attempts. Please try rephrasing."
        )
    }


def _bump_relaxation(state: GraphState) -> dict:
    """Increment relaxation counter before re-running the Medical Specialist."""
    return {"relaxation_attempts": state.get("relaxation_attempts", 0) + 1}


# ── Graph construction ───────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(GraphState)

    g.add_node("entry", orchestrator_entry)
    g.add_node("router", router_node)
    g.add_node("medical_specialist", medical_specialist_node)
    g.add_node("schema_retriever", schema_retriever_node)
    g.add_node("sql_specialist", sql_specialist_node)
    g.add_node("sql_validator", sql_validator_healer_node)
    g.add_node("formatter", result_formatter_node)
    g.add_node("bump_relaxation", _bump_relaxation)
    g.add_node("exit_out_of_scope", _exit_out_of_scope)
    g.add_node("exit_ambiguous", _exit_ambiguous)
    g.add_node("exit_failed", _exit_failed)
    g.add_node("exit", orchestrator_exit)

    g.set_entry_point("entry")
    g.add_edge("entry", "router")

    g.add_conditional_edges("router", route_after_router, {
        "medical_specialist": "medical_specialist",
        "exit_out_of_scope": "exit_out_of_scope",
        "exit_ambiguous": "exit_ambiguous",
    })

    g.add_edge("medical_specialist", "schema_retriever")
    g.add_edge("schema_retriever", "sql_specialist")
    g.add_edge("sql_specialist", "sql_validator")

    g.add_conditional_edges("sql_validator", route_after_validator, {
        "format": "formatter",
        "retry_sql": "sql_specialist",
        "exit_failed": "exit_failed",
    })

    g.add_conditional_edges("formatter", route_after_formatter, {
        "relax": "bump_relaxation",
        "exit": "exit",
    })
    g.add_edge("bump_relaxation", "medical_specialist")

    for n in ("exit_out_of_scope", "exit_ambiguous", "exit_failed", "exit"):
        g.add_edge(n, END)

    return g.compile()


# Compiled singleton
COMPILED_GRAPH = build_graph()