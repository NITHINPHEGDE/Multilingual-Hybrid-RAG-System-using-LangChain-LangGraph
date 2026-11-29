"""
V4 — Cross-Encoder Reranking
==============================
Retrieves 20 candidates from V3 (Hybrid RRF) and reranks
them with BAAI/bge-reranker-v2-m3, a cross-encoder model that
evaluates query-document pairs jointly for superior relevance.

Bi-encoder vs Cross-encoder
----------------------------
Bi-encoder (V1-V3):
  - Embeds query and documents *independently*.
  - Fast at retrieval (pre-computed document embeddings).
  - Less accurate because it cannot attend across both texts.

Cross-encoder (V4):
  - Receives [query, document] *concatenated* as a pair.
  - Full mutual attention → better relevance signal.
  - Slower (runs at query time, no pre-computation).
  - Used as a reranker *on top of* fast first-stage retrieval.

Pipeline:
  1. Retrieve top-20 candidates from V3 (Hybrid RRF).
  2. Form (query, document) pairs for every candidate.
  3. Pass all pairs through the cross-encoder in one batch.
  4. Sort candidates by cross-encoder relevance score.
  5. Return the top-5 reranked results.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder

from app.retrieval.dense_search import RetrievalResult
from app.retrieval.fusion import HybridRetriever


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "BAAI/bge-reranker-v2-m3",
)

DEFAULT_CANDIDATE_K = 20    # candidates fetched before reranking
DEFAULT_TOP_K = 5           # results returned after reranking


# ==========================================================
# V4 — RERANKER
# ==========================================================

class Reranker:
    """
    Cross-encoder reranking on top of V3 Hybrid RRF retrieval.

    Parameters
    ----------
    top_k : int
        Final results to return after reranking (default 5).
    candidate_k : int
        Candidates to fetch from V3 before reranking (default 20).
    model_name : str
        HuggingFace model id of the cross-encoder.
    device : str | None
        "cuda" or "cpu" (auto-detected if omitted).
    hybrid_retriever : HybridRetriever | None
        Pre-built V3 retriever; created lazily if omitted.
    """

    def __init__(
        self,
        top_k: int = DEFAULT_TOP_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        model_name: str = RERANKER_MODEL,
        device: Optional[str] = None,
        hybrid_retriever: Optional[HybridRetriever] = None,
    ):
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._hybrid = hybrid_retriever
        self._model: Optional[CrossEncoder] = None

    # ------------------------------------------------------
    # LAZY INITIALISERS
    # ------------------------------------------------------

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            print(f"Loading cross-encoder: {self.model_name}")
            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=512,
            )
            print("Cross-encoder loaded.")
        return self._model

    @property
    def hybrid(self) -> HybridRetriever:
        if self._hybrid is None:
            self._hybrid = HybridRetriever(
                top_k=self.candidate_k,
                candidate_k=self.candidate_k,
            )
        return self._hybrid

    # ------------------------------------------------------
    # CORE SEARCH
    # ------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        candidate_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """
        Execute reranked hybrid retrieval for *query*.

        Parameters
        ----------
        query : str
            Natural-language question.
        top_k : int | None
            Override the instance-level top_k.
        candidate_k : int | None
            Override the number of candidates to rerank.

        Returns
        -------
        list[RetrievalResult]
            Up to top_k results, ordered by cross-encoder score.
        """

        k = top_k or self.top_k
        ck = candidate_k or self.candidate_k

        # Step 1: get candidates from V3 Hybrid RRF
        candidates: list[RetrievalResult] = self.hybrid.search(
            query,
            top_k=ck,
        )

        if not candidates:
            return []

        # Step 2: build query-document pairs
        pairs = [
            [query, r.content]
            for r in candidates
        ]

        # Step 3: score all pairs with the cross-encoder
        scores: list[float] = self.model.predict(
            pairs,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

        # Step 4: attach scores and sort descending
        scored = sorted(
            zip(scores, candidates),
            key=lambda x: x[0],
            reverse=True,
        )

        # Step 5: build result list with updated scores
        results: list[RetrievalResult] = []

        for score, r in scored[:k]:
            results.append(
                RetrievalResult(
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    content=r.content,
                    score=float(score),         # cross-encoder logit
                    authority=r.authority,
                    language=r.language,
                    issued_date=r.issued_date,
                    effective_date=r.effective_date,
                    page_number=r.page_number,
                    metadata=r.metadata,
                    retrieval_method="hybrid_reranked",
                )
            )

        return results

    # ------------------------------------------------------
    # DISPLAY HELPER
    # ------------------------------------------------------

    def print_results(self, results: list[RetrievalResult]) -> None:
        """Pretty-print results to stdout."""

        print(f"\n{'='*60}")
        print(
            f"V4 Hybrid + Cross-Encoder Reranking "
            f"— {len(results)} results"
        )
        print(f"{'='*60}")

        for rank, r in enumerate(results, start=1):
            print(f"\n[{rank}] reranker score={r.score:.4f}")
            print(f"    chunk_id   : {r.chunk_id}")
            print(f"    document   : {r.document_id}")
            print(f"    authority  : {r.authority}")
            print(f"    language   : {r.language}")
            print(f"    page       : {r.page_number}")
            print(f"    content    : {r.content[:300]!r}")

        print(f"\n{'='*60}\n")

    def compare_with_v3(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> None:
        """
        Show side-by-side how V3 and V4 rank the same candidates.
        Useful for understanding how reranking shifts positions.
        """

        k = top_k or self.top_k

        v3_results = self.hybrid.search(query, top_k=k)
        v4_results = self.search(query, top_k=k)

        v3_ids = [str(r.chunk_id) for r in v3_results]
        v4_ids = [str(r.chunk_id) for r in v4_results]

        print(f"\nRanking comparison for: {query!r}")
        print(f"{'Rank':<6} {'V3 (RRF)':<38} {'V4 (Reranked)':<38}")
        print("-" * 82)

        max_len = max(len(v3_ids), len(v4_ids))
        for i in range(max_len):
            v3_id = v3_ids[i][:35] + "…" if i < len(v3_ids) else "-"
            v4_id = v4_ids[i][:35] + "…" if i < len(v4_ids) else "-"
            print(f"{i+1:<6} {v3_id:<38} {v4_id:<38}")


# ==========================================================
# STANDALONE RUNNER
# ==========================================================

if __name__ == "__main__":

    TEST_QUERIES = [
        "What are the RBI guidelines for digital lending?",
        "SEBI LODR continuous disclosure obligations listed entities",
        "Income tax deduction under section 80C",
    ]

    reranker = Reranker(top_k=5, candidate_k=20)

    for query in TEST_QUERIES:
        print(f"\nQuery: {query!r}")
        results = reranker.search(query)
        reranker.print_results(results)
        reranker.compare_with_v3(query)
