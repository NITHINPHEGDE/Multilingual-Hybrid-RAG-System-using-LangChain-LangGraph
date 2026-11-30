"""
Production Retriever (V5 — Best Strategy)
=========================================
Exposes the single highest-scoring retrieval strategy from the
Phase 6 benchmark (V5: Dense + BM25 + RRF + Cross-Encoder Reranking
+ Metadata Filtering):

  Recall@5    : 0.3446
  Precision@5 : 0.1046
  MRR         : 0.3292
  nDCG@5      : 0.4931

Use `ProductionRetriever` (or `get_best_retriever()`) everywhere in
production workflows instead of selecting among V1–V4 manually.
"""

from __future__ import annotations

import os
from typing import Optional

from app.retrieval.metadata_filter import FilteredRetriever, MetadataFilters
from app.retrieval.dense_search import RetrievalResult


DEFAULT_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))
DEFAULT_CANDIDATE_K = int(os.getenv("RERANK_CANDIDATE_K", "20"))


class ProductionRetriever(FilteredRetriever):
    """
    Single production retriever defaulting to the winning V5 pipeline
    (Metadata-Aware Hybrid RRF + BGE Cross-Encoder Reranking).
    """

    def __init__(
        self,
        top_k: int = DEFAULT_TOP_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        pre_filter: bool = True,
        **kwargs,
    ):
        super().__init__(
            top_k=top_k,
            candidate_k=candidate_k,
            pre_filter=pre_filter,
            **kwargs,
        )


def get_best_retriever(
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
) -> ProductionRetriever:
    """Return a configured instance of the best retrieval strategy (V5)."""
    return ProductionRetriever(top_k=top_k, candidate_k=candidate_k)


__all__ = [
    "ProductionRetriever",
    "MetadataFilters",
    "RetrievalResult",
    "get_best_retriever",
]
