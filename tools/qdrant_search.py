"""
tools/qdrant_search.py
----------------------
Semantic search over the `clinical_graph_hierarchy` Qdrant collection.

Each point's payload (per spec):
    node_id, node_type (database|table|column|value|entity|relationship),
    name, text_representation, parent_id, table_name, column_name,
    child_count, relationships, indexed_at,
    plus extras: row_count, column_count, foreign_keys, data_type,
                 distinct_count, concept_lookup.

We expose:
    search(text, top_k, node_type=None, table_name=None)
which embeds the text and runs a filtered cosine search.
"""

from __future__ import annotations
import logging
from typing import List, Dict, Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchValue, SearchRequest,
)

import config
from tools.ollama_embed import get_embedder

log = logging.getLogger(__name__)


class QdrantSearcher:
    def __init__(self):
        self.client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
        self.collection = config.QDRANT_COLLECTION
        self.embedder = get_embedder()

    def _build_filter(
        self,
        node_type: Optional[str],
        table_name: Optional[str],
    ) -> Optional[Filter]:
        must: List[FieldCondition] = []
        if node_type:
            must.append(FieldCondition(key="node_type", match=MatchValue(value=node_type)))
        if table_name:
            must.append(FieldCondition(key="table_name", match=MatchValue(value=table_name)))
        if not must:
            return None
        return Filter(must=must)

    def search(
        self,
        text: str,
        top_k: int = config.QDRANT_TOP_K,
        node_type: Optional[str] = None,
        table_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Embed `text`, run a filtered cosine search, return payload dicts
        sorted by relevance.

        Returns [] if Qdrant is unreachable — the orchestrator decides
        whether to proceed using the static DDL fallback.
        """
        try:
            vec = self.embedder.embed(text)
        except Exception as exc:  # noqa: BLE001
            log.error("Embedding failed; returning empty Qdrant result: %s", exc)
            return []

        flt = self._build_filter(node_type, table_name)

        try:
            hits = self.client.query_points(
                collection_name=self.collection,
                query=vec,
                query_filter=flt,
                limit=top_k,
                with_payload=True,
            ).points
        except Exception as exc:  # noqa: BLE001
            log.error("Qdrant query failed: %s", exc)
            return []

        results = []
        for h in hits:
            payload = h.payload or {}
            payload["_score"] = h.score
            results.append(payload)
        return results


# Singleton
_searcher: QdrantSearcher | None = None


def get_searcher() -> QdrantSearcher:
    global _searcher
    if _searcher is None:
        _searcher = QdrantSearcher()
    return _searcher