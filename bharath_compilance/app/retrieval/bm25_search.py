"""
V2 — BM25 Keyword Retrieval
=============================
Uses LangChain BM25Retriever backed by rank_bm25 to perform
exact keyword / regulatory-identifier retrieval.

Pipeline:
  1. Load document chunks from the database.
  2. Build the BM25 index (tokenised on whitespace + lowercase).
  3. Tokenize the incoming query the same way.
  4. Retrieve the top-k relevant chunks.
  5. Return consistent RetrievalResult objects.

Best for:
  - Exact regulatory identifiers  (e.g. "Section 10(23C)")
  - Circular numbers              (e.g. "DBOD.No.BP.BC.42")
  - Specific act references       (e.g. "FEMA 1999 Schedule I")
"""

from __future__ import annotations

import re
from typing import Optional

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal
from app.database.models import Chunk
from app.retrieval.dense_search import RetrievalResult


# ==========================================================
# TOKENIZER
# ==========================================================

def _tokenize(text: str) -> list[str]:
    """
    Simple whitespace + punctuation tokenizer used for both
    indexing and query time so both sides match.
    Lower-cases and strips common punctuation.
    """
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    return tokens


# ==========================================================
# V2 — BM25 RETRIEVER
# ==========================================================

class BM25Search:
    """
    Keyword retrieval using the BM25 algorithm.

    Parameters
    ----------
    top_k : int
        Number of chunks to return (default 5).
    db : Session | None
        SQLAlchemy session; a fresh one is opened if omitted.

    Notes
    -----
    The BM25 index is built lazily on the first call to
    ``search()``.  Call ``build_index()`` explicitly if you
    want to pre-warm the index at startup.
    """

    def __init__(
        self,
        top_k: int = 5,
        db: Optional[Session] = None,
    ):
        self.top_k = top_k
        self._db = db
        self._retriever: Optional[BM25Retriever] = None
        self._chunk_map: dict[str, Chunk] = {}

    # ------------------------------------------------------
    # LAZY DB SESSION
    # ------------------------------------------------------

    @property
    def db(self) -> Session:
        if self._db is None:
            self._db = SessionLocal()
        return self._db

    # ------------------------------------------------------
    # INDEX BUILDER
    # ------------------------------------------------------

    def build_index(self) -> None:
        """
        Load all chunks from PostgreSQL and build the BM25
        index.  Safe to call multiple times — rebuilds each
        time, so call once and reuse the instance.
        """

        print("BM25: loading chunks from database …")

        chunks: list[Chunk] = self.db.query(Chunk).all()

        if not chunks:
            raise RuntimeError(
                "No chunks found in the database. "
                "Run the ingestion pipeline first."
            )

        # Build LangChain Document objects
        documents: list[Document] = []

        for chunk in chunks:
            doc = Document(
                page_content=chunk.content,
                metadata={
                    "chunk_id": str(chunk.id),
                    "document_id": chunk.document_id,
                    "authority": chunk.authority,
                    "language": chunk.language,
                    "issued_date": (
                        chunk.issued_date.isoformat()
                        if chunk.issued_date else None
                    ),
                    "effective_date": (
                        chunk.effective_date.isoformat()
                        if chunk.effective_date else None
                    ),
                    "page_number": chunk.page_number,
                    "extra": chunk.chunk_metadata,
                },
            )
            documents.append(doc)
            self._chunk_map[str(chunk.id)] = chunk

        # Build LangChain BM25Retriever with custom tokenizer
        self._retriever = BM25Retriever.from_documents(
            documents,
            preprocess_func=_tokenize,
        )
        self._retriever.k = self.top_k

        print(f"BM25: index built with {len(documents)} documents.")

    # ------------------------------------------------------
    # CORE SEARCH
    # ------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """
        Execute BM25 retrieval for *query*.

        Parameters
        ----------
        query : str
            Natural-language or keyword query.
        top_k : int | None
            Override the instance-level top_k.

        Returns
        -------
        list[RetrievalResult]
            Up to top_k results.  BM25 does not produce
            calibrated scores; we normalise them to [0, 1].
        """

        # Build index on first use
        if self._retriever is None:
            self.build_index()

        k = top_k or self.top_k
        self._retriever.k = k

        # Step 3-4: retrieve
        docs: list[Document] = self._retriever.invoke(query)

        # Step 5: convert to RetrievalResult
        # rank_bm25 scores are not stored in LangChain's BM25Retriever
        # so we assign descending pseudo-scores based on rank position.
        n = len(docs)
        results: list[RetrievalResult] = []

        for rank, doc in enumerate(docs):
            meta = doc.metadata
            # Pseudo-score: 1.0 for rank-1, decays linearly
            pseudo_score = (n - rank) / n if n > 0 else 0.0

            results.append(
                RetrievalResult(
                    chunk_id=meta.get("chunk_id", ""),
                    document_id=meta.get("document_id", ""),
                    content=doc.page_content,
                    score=pseudo_score,
                    authority=meta.get("authority"),
                    language=meta.get("language"),
                    issued_date=meta.get("issued_date"),
                    effective_date=meta.get("effective_date"),
                    page_number=meta.get("page_number"),
                    metadata=meta.get("extra") or {},
                    retrieval_method="bm25",
                )
            )

        return results

    # ------------------------------------------------------
    # DISPLAY HELPER
    # ------------------------------------------------------

    def print_results(self, results: list[RetrievalResult]) -> None:
        """Pretty-print results to stdout."""

        print(f"\n{'='*60}")
        print(f"V2 BM25 Retrieval — {len(results)} results")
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
        "Section 10(23C) income tax exemption",
        "DBOD.No.BP.BC digital lending circular",
        "FEMA 1999 Schedule I foreign exchange",
        "GST circular 2023 input tax credit",
    ]

    searcher = BM25Search(top_k=5)

    for query in TEST_QUERIES:
        print(f"\nQuery: {query!r}")
        results = searcher.search(query)
        searcher.print_results(results)
