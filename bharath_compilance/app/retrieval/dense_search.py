"""
V1 — Dense Vector Retrieval
============================
Uses BGE-M3 embeddings + pgvector cosine similarity search
to retrieve the top-k semantically relevant chunks.

Pipeline:
  1. Receive user query.
  2. Generate BGE-M3 query embedding.
  3. Search pgvector with cosine distance.
  4. Retrieve top-k chunks (default 5).
  5. Return content, metadata, and similarity scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal
from app.retrieval.embeddings import BGEEmbeddings


# ==========================================================
# RESULT DATACLASS
# ==========================================================

@dataclass
class RetrievalResult:
    """
    Uniform result object returned by every retrieval version
    (V1 – V5).  All five versions produce this same shape so
    they can be compared and composed without adaptation.
    """

    chunk_id: UUID
    document_id: str
    content: str
    score: float                        # higher = more relevant
    authority: Optional[str] = None
    language: Optional[str] = None
    issued_date: Optional[date] = None
    effective_date: Optional[date] = None
    page_number: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    retrieval_method: str = "dense"


# ==========================================================
# V1 — DENSE RETRIEVAL
# ==========================================================

class DenseRetriever:
    """
    Semantic retrieval via BGE-M3 embeddings and pgvector.

    Parameters
    ----------
    top_k : int
        Number of chunks to return (default 5).
    embedder : BGEEmbeddings | None
        Pre-loaded embedder; created on first use if omitted.
    db : Session | None
        SQLAlchemy session; a new one is opened if omitted.
    """

    def __init__(
        self,
        top_k: int = 5,
        embedder: Optional[BGEEmbeddings] = None,
        db: Optional[Session] = None,
    ):
        self.top_k = top_k
        self._embedder = embedder
        self._db = db

    # ------------------------------------------------------
    # LAZY INITIALISATION
    # ------------------------------------------------------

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

    # ------------------------------------------------------
    # CORE SEARCH
    # ------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """
        Execute dense retrieval for *query*.

        Parameters
        ----------
        query : str
            Natural-language question.
        top_k : int | None
            Override the instance-level top_k for this call.

        Returns
        -------
        list[RetrievalResult]
            Up to top_k results, ordered by similarity (desc).
        """

        k = top_k or self.top_k

        # Step 1-2: embed the query
        query_vector: list[float] = self.embedder.embed_query(query)

        # Step 3-4: cosine similarity search via pgvector
        # pgvector operator <=> = cosine *distance* (lower = closer).
        # We convert to similarity: score = 1 - distance.
        sql = text(
            """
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
            ORDER BY embedding <=> CAST(:vec AS vector)
            LIMIT :k
            """
        )

        rows = self.db.execute(
            sql,
            {
                "vec": str(query_vector),
                "k": k,
            },
        ).fetchall()

        # Step 5: build result objects
        results = [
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
                retrieval_method="dense",
            )
            for row in rows
        ]

        return results

    # ------------------------------------------------------
    # DISPLAY HELPER
    # ------------------------------------------------------

    def print_results(self, results: list[RetrievalResult]) -> None:
        """Pretty-print results to stdout."""

        print(f"\n{'='*60}")
        print(f"V1 Dense Retrieval — {len(results)} results")
        print(f"{'='*60}")

        for rank, r in enumerate(results, start=1):
            print(f"\n[{rank}] score={r.score:.4f}")
            print(f"    chunk_id   : {r.chunk_id}")
            print(f"    document   : {r.document_id}")
            print(f"    authority  : {r.authority}")
            print(f"    language   : {r.language}")
            print(f"    page       : {r.page_number}")
            print(f"    content    : {r.content[:300]!r}")

        print(f"\n{'='*60}\n")


# ==========================================================
# STANDALONE RUNNER
# ==========================================================

if __name__ == "__main__":

    TEST_QUERIES = [
        "What are the RBI guidelines for digital lending?",
        "SEBI regulations for mutual funds",
        "GST applicability on financial services",
    ]

    retriever = DenseRetriever(top_k=5)

    for query in TEST_QUERIES:
        print(f"\nQuery: {query!r}")
        results = retriever.search(query)
        retriever.print_results(results)
