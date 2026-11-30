"""
V5 — Metadata-Aware Retrieval (Hybrid + Reranking + Filters)
=============================================================
Applies structured metadata constraints before or after
running V4 (Hybrid + Reranking) to restrict results to chunks
that match the user's regulatory context.

Supported filters
-----------------
  authority       : str | list[str]  — "RBI", "SEBI", "CBIC", "INCOME_TAX"
  doc_type        : str | list[str]  — from metadata["doc_type"]
  language        : str | list[str]  — "en", "hi", "ta", …
  issued_after    : date             — issued_date >= this date
  issued_before   : date             — issued_date <= this date
  effective_after : date             — effective_date >= this date
  effective_before: date             — effective_date <= this date
  applicability   : str              — substring match in metadata["applicability"]

Pre-filtering vs Post-filtering
--------------------------------
Pre-filtering  → SQL WHERE clause added to the pgvector query in V1.
                 Faster; reduces the vector search space.
                 May miss relevant chunks if metadata is sparse.

Post-filtering → Run V4 normally, then discard non-matching results.
                 Slower; uses full corpus for retrieval.
                 More robust when metadata is incomplete.

This module supports both modes and defaults to pre-filtering.

Pipeline:
  1. Receive query + MetadataFilters object.
  2. Apply pre-filter SQL constraints to V1 dense search.
  3. Run BM25 (filtered in-memory).
  4. Fuse with RRF (V3).
  5. Rerank with cross-encoder (V4).
  6. (Optional) apply post-filter as a safety net.
  7. Return top-k relevant chunks.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal
from app.retrieval.bm25_search import BM25Search, _tokenize
from app.retrieval.dense_search import RetrievalResult, BGEEmbeddings
from app.retrieval.fusion import HybridRetriever, RRF_K
from app.retrieval.reranker import Reranker


# ==========================================================
# METADATA FILTER SPEC
# ==========================================================

@dataclass
class MetadataFilters:
    """
    Declarative filter spec passed to FilteredRetriever.

    All fields are optional.  Only set fields are applied.
    """

    # Regulatory bodies (single value or list for OR-match)
    authority: Optional[str | list[str]] = None

    # Document type stored in chunk_metadata["doc_type"]
    doc_type: Optional[str | list[str]] = None

    # Language code  ("en", "hi", "ta", "te", …)
    language: Optional[str | list[str]] = None

    # Date range on issued_date
    issued_after:  Optional[date] = None
    issued_before: Optional[date] = None

    # Date range on effective_date
    effective_after:  Optional[date] = None
    effective_before: Optional[date] = None

    # Free-text applicability evidence (substring, case-insensitive)
    applicability: Optional[str] = None

    def is_empty(self) -> bool:
        """Return True when no filter has been set."""
        return all(
            v is None for v in [
                self.authority,
                self.doc_type,
                self.language,
                self.issued_after,
                self.issued_before,
                self.effective_after,
                self.effective_before,
                self.applicability,
            ]
        )


# ==========================================================
# SQL FILTER BUILDER
# ==========================================================

def _build_sql_filters(
    filters: MetadataFilters,
) -> tuple[str, dict[str, Any]]:
    """
    Convert a MetadataFilters instance into a SQL WHERE
    fragment and a parameter dict for SQLAlchemy text().

    Returns
    -------
    (where_clause, params)
        where_clause : str  — e.g. "AND authority = :authority …"
        params       : dict — bind parameters
    """

    clauses: list[str] = []
    params: dict[str, Any] = {}

    # --- authority ---
    if filters.authority is not None:
        vals = (
            filters.authority
            if isinstance(filters.authority, list)
            else [filters.authority]
        )
        placeholders = ", ".join(
            f":authority_{i}" for i in range(len(vals))
        )
        clauses.append(f"LOWER(authority) IN ({placeholders})")
        for i, v in enumerate(vals):
            params[f"authority_{i}"] = str(v).lower()

    # --- language ---
    if filters.language is not None:
        vals = (
            filters.language
            if isinstance(filters.language, list)
            else [filters.language]
        )
        placeholders = ", ".join(
            f":language_{i}" for i in range(len(vals))
        )
        clauses.append(f"LOWER(language) IN ({placeholders})")
        for i, v in enumerate(vals):
            params[f"language_{i}"] = str(v).lower()

    # --- doc_type (stored in JSONB metadata column as document_type or doc_type) ---
    if filters.doc_type is not None:
        vals = (
            filters.doc_type
            if isinstance(filters.doc_type, list)
            else [filters.doc_type]
        )
        placeholders = ", ".join(
            f":doc_type_{i}" for i in range(len(vals))
        )
        clauses.append(
            f"LOWER(COALESCE(metadata->>'document_type', metadata->>'doc_type', '')) IN ({placeholders})"
        )
        for i, v in enumerate(vals):
            params[f"doc_type_{i}"] = str(v).lower()

    # --- issued_date range ---
    if filters.issued_after is not None:
        clauses.append("issued_date >= :issued_after")
        params["issued_after"] = filters.issued_after

    if filters.issued_before is not None:
        clauses.append("issued_date <= :issued_before")
        params["issued_before"] = filters.issued_before

    # --- effective_date range ---
    if filters.effective_after is not None:
        clauses.append("effective_date >= :effective_after")
        params["effective_after"] = filters.effective_after

    if filters.effective_before is not None:
        clauses.append("effective_date <= :effective_before")
        params["effective_before"] = filters.effective_before

    # --- applicability (JSONB substring) ---
    if filters.applicability is not None:
        clauses.append(
            "LOWER(metadata->>'applicability') "
            "LIKE LOWER(:applicability)"
        )
        params["applicability"] = f"%{filters.applicability}%"

    where = (
        "AND " + " AND ".join(clauses)
        if clauses else ""
    )

    return where, params


# ==========================================================
# FILTERED DENSE RETRIEVER (overrides V1 SQL)
# ==========================================================

class FilteredDenseRetriever:
    """
    V1-style dense retriever that injects SQL pre-filters.
    Used internally by FilteredRetriever.
    """

    def __init__(
        self,
        top_k: int = 20,
        embedder: Optional[BGEEmbeddings] = None,
        db: Optional[Session] = None,
    ):
        self.top_k = top_k
        self._embedder = embedder
        self._db = db

    @property
    def embedder(self) -> BGEEmbeddings:
        if self._embedder is None:
            self._embedder = BGEEmbeddings()
        return self._embedder

    @property
    def db(self) -> Session:
        if self._db is None:
            self._db = SessionLocal()
        return self._db

    def search(
        self,
        query: str,
        filters: MetadataFilters,
        top_k: Optional[int] = None,
    ) -> list[RetrievalResult]:

        k = top_k or self.top_k
        query_vector = self.embedder.embed_query(query)
        where_clause, params = _build_sql_filters(filters)

        sql = text(
            f"""
            SELECT
                id,
                document_id,
                content,
                authority,
                language,
                issued_date,
                effective_date,
                page_number,
                metadata,
                1 - (embedding <=> CAST(:vec AS vector)) AS similarity
            FROM chunks
            WHERE 1=1 {where_clause}
            ORDER BY embedding <=> CAST(:vec AS vector)
            LIMIT :k
            """
        )

        params["vec"] = str(query_vector)
        params["k"] = k

        rows = self.db.execute(sql, params).fetchall()

        return [
            RetrievalResult(
                chunk_id=row.id,
                document_id=row.document_id,
                content=row.content,
                score=float(row.similarity),
                authority=row.authority,
                language=row.language,
                issued_date=row.issued_date,
                effective_date=row.effective_date,
                page_number=row.page_number,
                metadata=row.metadata or {},
                retrieval_method="dense_filtered",
            )
            for row in rows
        ]


# ==========================================================
# POST-FILTER HELPER
# ==========================================================

def _as_date(value: Any) -> Optional[date]:
    if not value:
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        return None


def _post_filter(
    results: list[RetrievalResult],
    filters: MetadataFilters,
) -> list[RetrievalResult]:
    """
    Apply MetadataFilters to an already-retrieved list.
    Used as a safety net after pre-filtered retrieval, or
    as the sole filter when pre-filter mode is off.
    """

    out: list[RetrievalResult] = []

    for r in results:

        # authority
        if filters.authority is not None:
            allowed = {
                str(v).lower()
                for v in (
                    filters.authority
                    if isinstance(filters.authority, list)
                    else [filters.authority]
                )
            }
            if (r.authority or "").lower() not in allowed:
                continue

        # language
        if filters.language is not None:
            allowed = {
                str(v).lower()
                for v in (
                    filters.language
                    if isinstance(filters.language, list)
                    else [filters.language]
                )
            }
            if (r.language or "").lower() not in allowed:
                continue

        # doc_type
        if filters.doc_type is not None:
            allowed = {
                str(v).lower()
                for v in (
                    filters.doc_type
                    if isinstance(filters.doc_type, list)
                    else [filters.doc_type]
                )
            }
            actual_type = str(
                r.metadata.get("document_type") or r.metadata.get("doc_type") or ""
            ).lower()
            if actual_type not in allowed:
                continue

        # issued_date range
        r_issued = _as_date(r.issued_date)
        if filters.issued_after:
            if not r_issued or r_issued < filters.issued_after:
                continue
        if filters.issued_before:
            if not r_issued or r_issued > filters.issued_before:
                continue

        # effective_date range
        r_effective = _as_date(r.effective_date)
        if filters.effective_after:
            if not r_effective or r_effective < filters.effective_after:
                continue
        if filters.effective_before:
            if not r_effective or r_effective > filters.effective_before:
                continue

        # applicability substring
        if filters.applicability:
            applicability_text = str(
                r.metadata.get("applicability", "")
            ).lower()
            if filters.applicability.lower() not in applicability_text:
                continue

        out.append(r)

    return out


# ==========================================================
# V5 — FILTERED RETRIEVER
# ==========================================================

class FilteredRetriever:
    """
    V5: Hybrid + Reranking + Metadata Filtering.

    Parameters
    ----------
    top_k : int
        Final results to return (default 5).
    candidate_k : int
        Candidates fetched before reranking (default 20).
    pre_filter : bool
        If True  → apply filters as SQL WHERE (faster).
        If False → retrieve unfiltered, then post-filter.
    reranker : Reranker | None
        Pre-built V4 reranker; created lazily if omitted.
    embedder : BGEEmbeddings | None
        Shared embedding model; created lazily if omitted.
    """

    def __init__(
        self,
        top_k: int = 5,
        candidate_k: int = 20,
        pre_filter: bool = True,
        reranker: Optional[Reranker] = None,
        embedder: Optional[BGEEmbeddings] = None,
    ):
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.pre_filter = pre_filter
        self._reranker = reranker
        self._embedder = embedder
        self._bm25: Optional[BM25Search] = None

    # ------------------------------------------------------
    # LAZY INITIALISERS
    # ------------------------------------------------------

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker(
                top_k=self.candidate_k,
                candidate_k=self.candidate_k,
            )
        return self._reranker

    @property
    def embedder(self) -> BGEEmbeddings:
        if self._embedder is None:
            self._embedder = BGEEmbeddings()
        return self._embedder

    @property
    def bm25(self) -> BM25Search:
        if self._bm25 is None:
            self._bm25 = BM25Search(top_k=self.candidate_k)
        return self._bm25

    # ------------------------------------------------------
    # CORE SEARCH
    # ------------------------------------------------------

    def search(
        self,
        query: str,
        filters: Optional[MetadataFilters] = None,
        top_k: Optional[int] = None,
        pre_filter: Optional[bool] = None,
    ) -> list[RetrievalResult]:
        """
        Execute metadata-aware hybrid retrieval for *query*.

        Parameters
        ----------
        query : str
            Natural-language question.
        filters : MetadataFilters | None
            Metadata constraints to apply.  Pass None or an
            empty MetadataFilters() to run unfiltered (= V4).
        top_k : int | None
            Override the instance-level top_k.
        pre_filter : bool | None
            Override the instance-level pre_filter flag.

        Returns
        -------
        list[RetrievalResult]
            Up to top_k results, filtered and reranked.
        """

        k = top_k or self.top_k
        use_pre = pre_filter if pre_filter is not None else self.pre_filter
        f = filters or MetadataFilters()

        if f.is_empty():
            # No filters — fall back to plain V4
            candidates = self.reranker.search(query, top_k=k)
            return candidates

        if use_pre:
            # --- PRE-FILTER PATH ---
            # Dense: inject SQL WHERE filters
            filtered_dense = FilteredDenseRetriever(
                top_k=self.candidate_k,
                embedder=self.embedder,
            )
            dense_results = filtered_dense.search(
                query, f, top_k=self.candidate_k
            )

            # BM25: post-filter (no SQL available)
            all_bm25 = self.bm25.search(
                query, top_k=self.candidate_k
            )
            bm25_results = _post_filter(all_bm25, f)

        else:
            # --- POST-FILTER PATH ---
            # Run unfiltered retrieval, filter results afterwards
            from app.retrieval.dense_search import DenseRetriever
            dense_results = DenseRetriever(
                top_k=self.candidate_k,
                embedder=self.embedder,
            ).search(query, top_k=self.candidate_k)
            dense_results = _post_filter(dense_results, f)

            all_bm25 = self.bm25.search(
                query, top_k=self.candidate_k
            )
            bm25_results = _post_filter(all_bm25, f)

        # RRF fusion on filtered candidates
        fused = self._fuse(dense_results, bm25_results)

        if not fused:
            return []

        # Rerank the fused candidates
        query_doc_pairs = [[query, r.content] for r in fused]
        scores = self.reranker.model.predict(
            query_doc_pairs,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

        scored = sorted(
            zip(scores, fused),
            key=lambda x: x[0],
            reverse=True,
        )

        results: list[RetrievalResult] = []
        for score, r in scored[:k]:
            results.append(
                RetrievalResult(
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    content=r.content,
                    score=float(score),
                    authority=r.authority,
                    language=r.language,
                    issued_date=r.issued_date,
                    effective_date=r.effective_date,
                    page_number=r.page_number,
                    metadata=r.metadata,
                    retrieval_method="hybrid_reranked_filtered",
                )
            )

        return results

    # ------------------------------------------------------
    # INTERNAL RRF (copied from V3 to remain self-contained)
    # ------------------------------------------------------

    def _fuse(
        self,
        dense: list[RetrievalResult],
        bm25: list[RetrievalResult],
    ) -> list[RetrievalResult]:

        rrf_scores: dict[str, float] = defaultdict(float)
        store: dict[str, RetrievalResult] = {}

        for rank, r in enumerate(dense, start=1):
            key = str(r.chunk_id)
            rrf_scores[key] += 1.0 / (RRF_K + rank)
            if key not in store:
                store[key] = r

        for rank, r in enumerate(bm25, start=1):
            key = str(r.chunk_id)
            rrf_scores[key] += 1.0 / (RRF_K + rank)
            if key not in store:
                store[key] = r

        fused = [
            RetrievalResult(
                chunk_id=store[k].chunk_id,
                document_id=store[k].document_id,
                content=store[k].content,
                score=rrf,
                authority=store[k].authority,
                language=store[k].language,
                issued_date=store[k].issued_date,
                effective_date=store[k].effective_date,
                page_number=store[k].page_number,
                metadata=store[k].metadata,
                retrieval_method="hybrid_rrf_filtered",
            )
            for k, rrf in rrf_scores.items()
        ]

        fused.sort(key=lambda x: x.score, reverse=True)
        return fused

    # ------------------------------------------------------
    # DISPLAY HELPERS
    # ------------------------------------------------------

    def print_results(self, results: list[RetrievalResult]) -> None:

        print(f"\n{'='*60}")
        print(
            f"V5 Hybrid + Reranking + Metadata Filter "
            f"— {len(results)} results"
        )
        print(f"{'='*60}")

        for rank, r in enumerate(results, start=1):
            print(f"\n[{rank}] score={r.score:.4f}")
            print(f"    chunk_id   : {r.chunk_id}")
            print(f"    document   : {r.document_id}")
            print(f"    authority  : {r.authority}")
            print(f"    language   : {r.language}")
            print(f"    issued     : {r.issued_date}")
            print(f"    effective  : {r.effective_date}")
            print(f"    page       : {r.page_number}")
            print(f"    method     : {r.retrieval_method}")
            print(f"    content    : {r.content[:300]!r}")

        print(f"\n{'='*60}\n")

    def compare_prepost(
        self,
        query: str,
        filters: MetadataFilters,
        top_k: Optional[int] = None,
    ) -> None:
        """
        Run the same query with pre-filtering and post-filtering
        and report how many results each mode returns.
        """

        pre = self.search(query, filters, top_k=top_k, pre_filter=True)
        post = self.search(query, filters, top_k=top_k, pre_filter=False)

        print(f"\nPre/Post filter comparison for: {query!r}")
        print(f"  Pre-filter  results : {len(pre)}")
        print(f"  Post-filter results : {len(post)}")

        pre_ids = {str(r.chunk_id) for r in pre}
        post_ids = {str(r.chunk_id) for r in post}

        overlap = pre_ids & post_ids
        print(f"  Shared chunk_ids    : {len(overlap)}")
        print(
            f"  Pre-only            : {len(pre_ids - post_ids)}"
        )
        print(
            f"  Post-only           : {len(post_ids - pre_ids)}"
        )


# ==========================================================
# STANDALONE RUNNER
# ==========================================================

if __name__ == "__main__":

    from datetime import date

    retriever = FilteredRetriever(top_k=5, candidate_k=20)

    # Example 1: RBI-only, English
    print("\n--- Example 1: RBI English digital lending ---")
    f1 = MetadataFilters(
        authority="RBI",
        language="en",
    )
    results = retriever.search(
        "What are the guidelines for digital lending?",
        filters=f1,
    )
    retriever.print_results(results)

    # Example 2: SEBI circulars after 2022
    print("\n--- Example 2: SEBI after 2022 ---")
    f2 = MetadataFilters(
        authority="SEBI",
        issued_after=date(2022, 1, 1),
    )
    results = retriever.search(
        "SEBI obligations for listed entities",
        filters=f2,
    )
    retriever.print_results(results)

    # Example 3: Pre vs post filter comparison
    print("\n--- Example 3: Pre vs Post filter ---")
    f3 = MetadataFilters(authority=["RBI", "SEBI"])
    retriever.compare_prepost(
        "regulatory compliance for financial institutions",
        filters=f3,
    )
