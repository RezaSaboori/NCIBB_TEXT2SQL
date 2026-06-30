
# 🏥 Clinical Text-to-SQL Multi-Agent Pipeline

A robust, production-grade multi-agent system that allows non-technical clinical users to query a Silver-layer medical data warehouse (OMOP-inspired) in plain English. Built with **LangGraph**, **LangChain**, **Ollama**, **Qdrant**, and **SQLite**.

Users can ask questions like *"patients with anemia who also have hypercholesterolemia"* and receive a clean, tabular answer. The system autonomously interprets clinical terminology, maps it to LOINC codes and reference ranges, generates and validates SQL, self-heals on errors, and **never exposes SQL or schema details to the end user**.

## ✨ Key Features

- **Multi-Agent Orchestration**: Built with LangGraph stateful graphs, featuring explicit nodes, conditional routing, and bounded retry loops.
- **Clinical Grounding**: Translates medical terms (e.g., *anemia*) into concrete data targets (LOINC codes, numeric thresholds) using Qdrant-backed RAG over `concept_lookup` and `lab_test_reference` tables. No hallucinated medical codes.
- **Self-Healing SQL**: Static validation + execution testing. If SQL fails (syntax error, schema mismatch), the error is fed back to the SQL Specialist LLM for correction (up to 3 retries).
- **Ironclad Safety**:
  - SQLite is opened strictly in read-only mode (`file:...?mode=ro&immutable=1`).
  - Static validator rejects `INSERT`, `UPDATE`, `DELETE`, `DROP`, `PRAGMA`, etc.
  - Parameterized queries prevent SQL injection.
  - Hard `LIMIT 10` enforced on all user-facing queries.
- **Markdown Audit Logging**: Every pipeline run generates a timestamped `logs/run_YYYYMMDD_HHMMSS.md` file capturing the exact LLM prompts, responses, routing decisions, and SQL execution results.

## 🏗️ Architecture

```text
                ┌─────────────┐
   user query → │ Orchestrator│
                └──────┬──────┘
                       ▼
                ┌─────────────┐
                │   Router    │── out_of_scope / ambiguous ──► exit
                └──────┬──────┘
                       ▼
              ┌──────────────────┐    Qdrant
              │ Medical Specialist│ ◄──────── (concept_lookup +
              │  (clinical plan)  │           lab_test_reference)
              └────────┬─────────┘
                       ▼
              ┌──────────────────┐
              │ Schema Retriever │ ◄── Qdrant (graph hierarchy)
              └────────┬─────────┘
                       ▼
              ┌──────────────────┐
              │  SQL Specialist  │
              └────────┬─────────┘
                       ▼
              ┌────────────────────┐    on error  ┌──────────────┐
              │ SQL Validator /    │─────────────►│ retry (≤ 3)  │
              │ Self-Healer        │              └──────────────┘
              └────────┬───────────┘
                       ▼
              ┌──────────────────┐    empty?  ┌─────────────────┐
              │ Result Formatter │──────────►│ relax (≤ 1)     │
              └────────┬─────────┘            └─────────────────┘
                       ▼
                ┌─────────────┐
                │ Orchestrator│ ── final answer ──► user
                │    Exit     │
                └─────────────┘
```

## 🛠️ Tech Stack

- **Orchestration**: LangGraph, LangChain
- **LLM Runtime**: Ollama (Local)
  - Reasoning/SQL: `gemma4:26b` (Configurable to `qwen3.6:27b`)
  - Embeddings: `qwen3-embedding:0.6b` (1024 dimensions)
- **Vector DB**: Qdrant (`clinical_graph_hierarchy` collection, cosine distance)
- **Relational DB**: SQLite (~4.9 GB, 10 tables, read-only access)

## ⚙️ Prerequisites

1. **Ollama** running locally (`http://localhost:11434`).
   Pull the required models:
   ```bash
   ollama pull gemma4:26b
   ollama pull qwen3-embedding:0.6b
   ```
2. **Qdrant** running on `localhost:6333`. You must have a collection named `clinical_graph_hierarchy` (1024-dim, cosine distance) populated with your embedded `concept_lookup` rows and graph-hierarchy nodes.
3. **SQLite Database** located at `/storage03/Saboori/NCIBB_services/lab/SilverDataLake.sqlite`.
4. Python 3.10+.

## 🚀 Setup & Installation

1. **Clone the repository:**

   ```bash
   git clone <your-repo-url>
   cd clinical_text2sql
   ```
2. **Create a virtual environment and install dependencies:**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Configure Environment Variables:**
   Create a `.env` file in the root directory (or copy from `.env.example`):

   ```env
   OLLAMA_BASE_URL=http://localhost:11434
   LLM_PRIMARY=gemma4:26b
   LLM_FALLBACK=gemma4:26b
   EMBEDDING_MODEL=qwen3-embedding:0.6b
   EMBEDDING_DIM=1024

   QDRANT_HOST=localhost
   QDRANT_PORT=6333
   QDRANT_COLLECTION=clinical_graph_hierarchy

   SQLITE_DB_PATH=/storage03/Saboori/NCIBB_services/lab/SilverDataLake.sqlite

   MAX_SQL_RETRIES=3
   MAX_EMPTY_RETRIES=1
   RESULT_ROW_LIMIT=10
   DEBUG=false
   LOG_LEVEL=INFO
   ```

## 💻 Usage

Run the pipeline via CLI. The system will print the final formatted answer to your terminal.

**One-shot query:**

```bash
python main.py "patients with anemia who also have hypercholesterolemia"
```

**Interactive REPL:**

```bash
python main.py --interactive
```

**Debug Mode (exposes SQL in the final output):**

```bash
python main.py --debug "female patients over 60 with hypokalemia"
```

## 📝 Logging & Auditing

Every execution generates a comprehensive, timestamped Markdown file in the `logs/` directory (e.g., `logs/run_20260630_105032.md`).

This file contains:

- The full LangGraph state transitions.
- The exact System and User prompts sent to the LLM.
- The raw LLM responses.
- Qdrant retrieval context.
- Generated SQL and execution errors (if any).

*Example log snippet:*

```markdown
ℹ️ **[INFO]** `agents._llm` (2026-06-30 10:55:11)

### LLM Call to `gemma4:26b` (Attempt 1)
**System Prompt:**
...
**User Prompt:**
...
**Response:**
...
```

## 🛡️ Safety & Correctness Guarantees

- **Read-Only DB Access**: SQLite is opened via URI `file:...?mode=ro&immutable=1`. The database file cannot be modified even if SQL injection somehow occurred.
- **Static SQL Validation**: A regex-based validator runs before execution. It rejects any statement containing `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `ATTACH`, `PRAGMA`, etc., and enforces the presence of `LIMIT 10`.
- **Schema Grounding**: The SQL Specialist LLM is strictly grounded by Qdrant-retrieved schema nodes. It is instructed to never invent table or column names.
- **Clinical Accuracy**: Medical terms are resolved via the `concept_lookup` and `lab_test_reference` tables. For example, "anemia" is mapped to Hemoglobin (LOINC `718-7`) with a predicate of `value_as_number < range_min`, respecting inclusivity flags and sex/age filters.

