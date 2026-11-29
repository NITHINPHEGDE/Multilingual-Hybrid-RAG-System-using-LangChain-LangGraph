"""
V3 — Hybrid Retrieval with Reciprocal Rank Fusion (RRF)
=========================================================
Combines dense vector results (V1) and BM25 results (V2)
using Reciprocal Rank Fusion to produce a single ranked list
that benefits from both semantic and keyword matching.

RRF formula
-----------
            1
RRF(d) = ∑ ─────────────
         r   60 + rank_r(d)

where r ranges over retrieval systems (dense, bm25) and
rank_r(d) is the 1-based position of document d in system r.

Pipeline:
  1. Execute dense retrieval (V1) for top-N candidates.
  2. Execute BM25 retrieval (V2) for top-N candidates.
  3. Combine both ranked lists.
  4. Calculate RRF scores for every unique chunk.
  5. Remove duplicate chunks (keep highest-scored copy).
  6. Return the highest-ranked results (default top 5).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

from app.retrieval.bm25_search import BM25Search
from app.retrieval.dense_search import DenseRetriever, RetrievalResult


# ==========================================================
# RRF CONSTANTS
# ==========================================================

RRF_K = 60          # standard constant; controls rank-score curve


# ==========================================================
# V3 — HYBRID RETRIEVER WITH RRF
# ==========================================================

class HybridRetriever:
    """
    Hybrid retrieval combining V1 (dense) and V2 (BM25) with
    Reciprocal Rank Fusion.

    Parameters
    ----------
    top_k : int
        Final number of results to return (default 5).
    candidate_k : int
        How many candidates each sub-retriever fetches before
        fusion (default 20 — more candidates = better fusion).
    dense_retriever : DenseRetriever | None
        Pre-built V1 retriever; created lazily if omitted.
    bm25_search : BM25Search | None
        Pre-built V2 retriever; created lazily if omitted.
    """

    def __init__(
        self,
        top_k: int = 5,
        candidate_k: int = 20,
        dense_retriever: Optional[DenseRetriever] = None,
        bm25_search: Optional[BM25Search] = None,
    ):
        self.top_k = top_k
        self.candidate_k = candidate_k
        self._dense = dense_retriever
        self._bm25 = bm25_search

    # ------------------------------------------------------
    # LAZY INITIALISERS
    # ------------------------------------------------------

    @property
    def dense(self) -> DenseRetriever:
        if self._dense is None:
            self._dense = DenseRetriever(top_k=self.candidate_k)
        return self._dense

    @property
    def bm25(self) -> BM25Search:
        if self._bm25 is None:
            self._bm25 = BM25Search(top_k=self.candidate_k)
        return self._bm25

    # ------------------------------------------------------
    # RRF FUSION
    # ------------------------------------------------------

    @staticmethod
    def _rrf_score(rank: int, k: int = RRF_K) -> float:
        """Return the RRF contribution for a single rank."""
        return 1.0 / (k + rank)

    def _fuse(
        self,
        dense_results: list[RetrievalResult],
        bm25_results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """
        Merge two ranked lists using RRF.

        1. Assign RRF scores from each list.
        2. Sum scores per unique chunk_id.
        3. Keep the RetrievalResult from whichever list it
           appeared in first (dense preferred on tie).
        4. Sort descending by total RRF score.
        """

        rrf_scores: dict[str, float] = defaultdict(float)
        result_store: dict[str, RetrievalResult] = {}

        # Dense list
        for rank, r in enumerate(dense_results, start=1):
            key = str(r.chunk_id)
            rrf_scores[key] += self._rrf_score(rank)
            if key not in result_store:
                result_store[key] = r

        # BM25 list
        for rank, r in enumerate(bm25_results, start=1):
            key = str(r.chunk_id)
            rrf_scores[key] += self._rrf_score(rank)
            if key not in result_store:
                result_store[key] = r

        # Build fused results with updated scores
        fused: list[RetrievalResult] = []

        for key, rrf in rrf_scores.items():
            r = result_store[key]
            fused.append(
                RetrievalResult(
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    content=r.content,
                    score=rrf,                   # RRF score
                    authority=r.authority,
                    language=r.language,
                    issued_date=r.issued_date,
                    effective_date=r.effective_date,
                    page_number=r.page_number,
                    metadata=r.metadata,
                    retrieval_method="hybrid_rrf",
                )
            )

        # Sort by RRF score descending
        fused.sort(key=lambda x: x.score, reverse=True)

        return fused

    # ------------------------------------------------------
    # CORE SEARCH
    # ------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """
        Execute hybrid retrieval for *query*.

        Parameters
        ----------
        query : str
            Natural-language question.
        top_k : int | None
            Override the instance-level top_k.

        Returns
        -------
        list[RetrievalResult]
            Up to top_k results, ranked by RRF score.
        """

        k = top_k or self.top_k

        # Step 1: dense retrieval
        dense_results = self.dense.search(
            query,
            top_k=self.candidate_k,
        )

        # Step 2: BM25 retrieval
        bm25_results = self.bm25.search(
            query,
            top_k=self.candidate_k,
        )

        # Steps 3-5: fuse and deduplicate
        fused = self._fuse(dense_results, bm25_results)

        # Step 6: return top-k
        return fused[:k]

    # ------------------------------------------------------
    # DISPLAY HELPERS
    # ------------------------------------------------------

    def print_results(self, results: list[RetrievalResult]) -> None:
        """Pretty-print results to stdout."""

        print(f"\n{'='*60}")
        print(f"V3 Hybrid Retrieval (RRF) — {len(results)} results")
        print(f"{'='*60}")

        for rank, r in enumerate(results, start=1):
            print(f"\n[{rank}] RRF score={r.score:.6f}")
            print(f"    chunk_id   : {r.chunk_id}")
            print(f"    document   : {r.document_id}")
            print(f"    authority  : {r.authority}")
            print(f"    language   : {r.language}")
            print(f"    page       : {r.page_number}")
            print(f"    content    : {r.content[:300]!r}")

        print(f"\n{'='*60}\n")

    def compare_sources(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> None:
        """
        Run dense, BM25, and hybrid side-by-side and show
        how many results each contributes to the final list.
        """

        k = top_k or self.top_k

        dense_results = self.dense.search(query, top_k=self.candidate_k)
        bm25_results = self.bm25.search(query, top_k=self.candidate_k)
        fused = self._fuse(dense_results, bm25_results)[:k]

        dense_ids = {str(r.chunk_id) for r in dense_results[:k]}
        bm25_ids = {str(r.chunk_id) for r in bm25_results[:k]}
        fused_ids = {str(r.chunk_id) for r in fused}

        print(f"\nSource analysis for: {query!r}")
        print(f"  Dense top-{k} : {len(dense_ids)}")
        print(f"  BM25  top-{k} : {len(bm25_ids)}")
        print(f"  Fused top-{k} : {len(fused_ids)}")
        print(f"  Dense-only  in fused : {len(fused_ids & dense_ids - bm25_ids)}")
        print(f"  BM25-only   in fused : {len(fused_ids & bm25_ids - dense_ids)}")
        print(f"  Shared      in fused : {len(fused_ids & dense_ids & bm25_ids)}")


# ==========================================================
# STANDALONE RUNNER
# ==========================================================

if __name__ == "__main__":

    TEST_QUERIES = [
        "What are the RBI guidelines for digital lending?",
        "SEBI LODR 2015 continuous disclosure obligations",
        "Section 10(23C) income tax exemption criteria",
    ]

    retriever = HybridRetriever(top_k=5, candidate_k=20)

    for query in TEST_QUERIES:
        print(f"\nQuery: {query!r}")
        results = retriever.search(query)
        retriever.print_results(results)
        retriever.compare_sources(query)
