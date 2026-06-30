"""
config.py
---------
Central configuration for the Clinical Text-to-SQL multi-agent pipeline.

All endpoints, model names, paths, and retry budgets live here.
Nothing in the agents/tools layer should hardcode these values.
"""

from __future__ import annotations
import os
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

# Load .env (if present) so deployments can override without editing code.
load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# LLM Runtime (Ollama, local)
# ─────────────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_URL: str = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_EMBED_URL: str = f"{OLLAMA_BASE_URL}/api/embed"

# Primary & fallback reasoning/SQL LLMs
LLM_PRIMARY: str = os.getenv("LLM_PRIMARY", "gemma4:26b")
LLM_FALLBACK: str = os.getenv("LLM_FALLBACK", "gemma4:26b")

# Embedding model — must produce 1024-dim vectors (matches Qdrant collection)
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b")
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "1024"))

# LLM sampling
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_NUM_PREDICT: int = int(os.getenv("LLM_NUM_PREDICT", "2048"))
LLM_REQUEST_TIMEOUT_S: int = int(os.getenv("LLM_REQUEST_TIMEOUT_S", "180"))

# ─────────────────────────────────────────────────────────────────────────────
# Qdrant (vector DB holding embedded concept_lookup & graph hierarchy)
# ─────────────────────────────────────────────────────────────────────────────
QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "clinical_graph_hierarchy")
QDRANT_DISTANCE: str = os.getenv("QDRANT_DISTANCE", "cosine")
QDRANT_TOP_K: int = int(os.getenv("QDRANT_TOP_K", "12"))

# ─────────────────────────────────────────────────────────────────────────────
# Relational DB (SQLite, strictly READ-ONLY)
# ─────────────────────────────────────────────────────────────────────────────
SQLITE_DB_PATH: str = os.getenv(
    "SQLITE_DB_PATH",
    "/storage03/Saboori/NCIBB_services/lab/SilverDataLake.sqlite",
)
# URI form forces read-only mode at the driver level — defense in depth.
SQLITE_URI: str = f"file:{SQLITE_DB_PATH}?mode=ro&immutable=1"
SQLITE_QUERY_TIMEOUT_MS: int = int(os.getenv("SQLITE_QUERY_TIMEOUT_MS", "30000"))

# ─────────────────────────────────────────────────────────────────────────────
# Pipeline control budgets
# ─────────────────────────────────────────────────────────────────────────────
# Maximum number of self-heal attempts on a single SQL error.
MAX_SQL_RETRIES: int = int(os.getenv("MAX_SQL_RETRIES", "3"))
# Maximum number of empty-result relaxation attempts.
MAX_EMPTY_RETRIES: int = int(os.getenv("MAX_EMPTY_RETRIES", "1"))
# Global cap on LangGraph iterations to prevent runaway loops.
MAX_GLOBAL_STEPS: int = int(os.getenv("MAX_GLOBAL_STEPS", "25"))

# Hard LIMIT applied to every user-facing SELECT.
RESULT_ROW_LIMIT: int = int(os.getenv("RESULT_ROW_LIMIT", "10"))

# Debug flag — when True, exposes internal SQL/plan to the user.
DEBUG: bool = os.getenv("DEBUG", "false").lower() in ("1", "true", "yes")

# ─────────────────────────────────────────────────────────────────────────────
# Whitelists for static SQL validation
# ─────────────────────────────────────────────────────────────────────────────
# Tables that may appear in generated SQL.
ALLOWED_TABLES: tuple[str, ...] = (
    "data_source",
    "location",
    "person",
    "provider",
    "care_site",
    "encounter",
    "lab_test_measurement",
    "ai_extraction_audit",
    "concept_lookup",
    "lab_test_reference",
)

# Tokens that must NEVER appear in generated SQL (read-only enforcement).
FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "ATTACH", "DETACH",
    "PRAGMA", "VACUUM", "REINDEX", "CREATE", "TRIGGER", "REPLACE",
    "GRANT", "REVOKE",
)

# ─────────────────────────────────────────────────────────────────────────────
# Logging (Markdown File)
# ─────────────────────────────────────────────────────────────────────────────
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_DIR: Path = Path(os.getenv("LOG_DIR", "./logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Generate a timestamped markdown filename
LOG_TIMESTAMP: str = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE_PATH: Path = LOG_DIR / f"run_{LOG_TIMESTAMP}.md"