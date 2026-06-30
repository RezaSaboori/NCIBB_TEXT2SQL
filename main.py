"""
main.py
-------
CLI entry point.

Usage:
    python main.py "patients with anemia who also have hypercholesterolemia"
    python main.py --interactive
    python main.py --debug "..."     # exposes SQL in the final answer
"""

from __future__ import annotations
import argparse
import logging
import sys
import json

import config
from graph import COMPILED_GRAPH
from state import GraphState


def _setup_logging(debug: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stderr),
            logging.FileHandler(config.LOG_DIR / "pipeline.log"),
        ],
    )


def run_query(query: str, debug: bool = False) -> str:
    initial: GraphState = {
        "user_query": query,
        "debug": debug or config.DEBUG,
        "step_count": 0,
        "retry_count": 0,
        "relaxation_attempts": 0,
        "sql_errors": [],
        "result_rows": [],
        "result_columns": [],
        "validation_passed": False,
        "final_answer": "",
        "error_message": "",
        # Optional fields defaulted for type-safety:
        "intent": "ambiguous",
        "intent_notes": "",
        "clinical_plan": None,
        "retrieved_schema": [],
        "schema_context_md": "",
        "generated_sql": "",
    }

    # LangGraph supports a recursion_limit; we set it from config.
    final = COMPILED_GRAPH.invoke(
        initial,
        config={"recursion_limit": config.MAX_GLOBAL_STEPS},
    )
    return final.get("final_answer", "No answer produced.")


def main() -> int:
    p = argparse.ArgumentParser(description="Clinical text-to-SQL CLI.")
    p.add_argument("query", nargs="?", help="Free-text clinical query.")
    p.add_argument("--interactive", action="store_true",
                   help="Run an interactive REPL.")
    p.add_argument("--debug", action="store_true",
                   help="Expose SQL and internal context in the answer.")
    args = p.parse_args()

    _setup_logging(args.debug)

    if args.interactive:
        print("Clinical Text-to-SQL REPL. Type 'exit' to quit.")
        while True:
            try:
                q = input(">>> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if q.lower() in {"exit", "quit", ":q"}:
                break
            if not q:
                continue
            try:
                print("\n" + run_query(q, args.debug) + "\n")
            except Exception as exc:  # noqa: BLE001
                logging.exception("Run failed: %s", exc)
                print(f"[error] {exc}\n")
        return 0

    if not args.query:
        p.error("Provide a query or use --interactive.")

    answer = run_query(args.query, args.debug)
    print(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())