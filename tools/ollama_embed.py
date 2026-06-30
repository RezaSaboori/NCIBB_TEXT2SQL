"""
tools/ollama_embed.py
---------------------
Wrapper around Ollama's /api/embed endpoint.

Spec from the user:
    POST http://localhost:11434/api/embed
    body: {"model": "qwen3-embedding:0.6b", "input": "<text>"}
    response: embeddings[0] is the 1024-dim vector.

We add:
    • Backoff/retry on transient failures (Ollama can be slow on cold models).
    • Input length guarding (chunk very long inputs defensively).
"""

from __future__ import annotations
import time
import logging
import requests
from typing import List

import config

log = logging.getLogger(__name__)


class OllamaEmbedder:
    def __init__(
        self,
        url: str = config.OLLAMA_EMBED_URL,
        model: str = config.EMBEDDING_MODEL,
        timeout_s: int = 60,
    ):
        self.url = url
        self.model = model
        self.timeout_s = timeout_s

    def embed(self, text: str) -> List[float]:
        """Return a 1024-dim embedding for `text`. Retries with backoff."""
        # Defensive truncation — embedding models degrade past ~2k tokens.
        # 8000 chars ≈ 2k tokens with a comfortable margin.
        if len(text) > 8000:
            log.warning("Truncating input of %d chars for embedding", len(text))
            text = text[:8000]

        payload = {"model": self.model, "input": text}

        last_err: Exception | None = None
        for attempt in range(1, 5):
            try:
                resp = requests.post(
                    self.url, json=payload, timeout=self.timeout_s
                )
                resp.raise_for_status()
                data = resp.json()
                vec = data["embeddings"][0]
                if len(vec) != config.EMBEDDING_DIM:
                    raise ValueError(
                        f"Embedding dim mismatch: got {len(vec)}, "
                        f"expected {config.EMBEDDING_DIM}"
                    )
                return vec
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                wait = 2 ** attempt
                log.warning(
                    "Embedding attempt %d failed: %s — retrying in %ds",
                    attempt, exc, wait,
                )
                time.sleep(wait)

        # Out of retries — bubble up so the orchestrator can handle gracefully.
        raise RuntimeError(f"Ollama embedding failed after retries: {last_err}")


# Module-level singleton (stateless; safe to share)
_embedder: OllamaEmbedder | None = None


def get_embedder() -> OllamaEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = OllamaEmbedder()
    return _embedder