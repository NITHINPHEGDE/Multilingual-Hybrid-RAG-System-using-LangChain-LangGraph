"""
Step 31 — FastAPI Routes
=========================
REST endpoints for Bharat Compliance Multilingual Hybrid RAG:

  GET  /health                     — Database, graph & LLM health check
  POST /ingest                     — Extract/chunk PDFs or load embeddings into DB
  POST /ask                        — Run full LangGraph RAG workflow
  POST /retrieve                   — Test V1–V5 retrieval versions directly
  POST /benchmark                  — Run retrieval evaluation benchmark
  GET  /documents                  — List registered regulatory documents
  GET  /relationships/{document_id}— Traverse 1-2 hop regulatory relationships
"""

from __future__ import annotations

import csv
import sqlite3
import time
from datetime import date
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.database.connection import SessionLocal, check_database_health
from app.database.repository import count_chunks, ingest_embeddings
from app.evaluation.dataset import load_dataset
from app.evaluation.metrics import compare_retrievers, evaluate_retriever
from app.graph.relationships import DocumentRelationship, extract_relationships_from_chunks
from app.graph.traversal import analyze_temporal_applicability, traverse_relationships
from app.rag.generator import get_groq_config
from app.retrieval.bm25_search import BM25Search
from app.retrieval.dense_search import DenseRetriever
from app.retrieval.fusion import HybridRetriever
from app.retrieval.metadata_filter import FilteredRetriever, MetadataFilters
from app.retrieval.reranker import Reranker


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DB = PROJECT_ROOT / "data" / "registry" / "documents.db"
REGISTRY_CSV = PROJECT_ROOT / "data" / "registry" / "documents_registry.csv"

router = APIRouter()


# ==========================================================
# REQUEST / RESPONSE SCHEMAS
# ==========================================================

class IngestRequest(BaseModel):
    mode: Literal["extract", "db_import", "relationships"] = Field(
        default="db_import",
        description="extract = PDFs to JSONL, db_import = embedded_chunks.jsonl to PostgreSQL, relationships = extract graph edges",
    )
    authority: Optional[str] = Field(default=None, description="Optional filter e.g. rbi, sebi, cbic")
    limit: Optional[int] = Field(default=None, ge=1, description="Optional max documents/chunks to process")
    batch_size: int = Field(default=100, ge=1, le=1000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Regulatory question in English, Hindi, or Kannada")
    requested_language: str = Field(default="auto", description="Target language code ('en', 'hi', 'kn', or 'auto')")
    as_of_date: Optional[str] = Field(default=None, description="Optional ISO date YYYY-MM-DD for temporal applicability")
    filters: dict[str, Any] = Field(default_factory=dict, description="Optional metadata filters")


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=2)
    version: Literal["v1", "v2", "v3", "v4", "v5"] = Field(
        default="v5",
        description="Defaults to v5 (best strategy: Hybrid RRF + Reranking + Metadata Filtering)",
    )
    top_k: int = Field(default=5, ge=1, le=50)
    filters: dict[str, Any] = Field(default_factory=dict)
    pre_filter: bool = Field(default=True)


class BenchmarkRequest(BaseModel):
    versions: list[Literal["v1", "v2", "v3", "v4", "v5"]] = Field(
        default=["v5"],
        description="Versions to evaluate (defaults to best strategy: v5)",
    )
    category: Optional[str] = Field(default=None)
    authority: Optional[str] = Field(default=None)
    language: Optional[str] = Field(default=None)
    k: int = Field(default=5, ge=1, le=20)
    limit: Optional[int] = Field(default=10, ge=1, le=65, description="Limit number of evaluation questions")


# ==========================================================
# SHARED RETRIEVER LAZY ACCESSORS FOR /retrieve & /benchmark
# ==========================================================

class _ApiRetrievers:
    v1: Optional[DenseRetriever] = None
    v2: Optional[BM25Search] = None
    v3: Optional[HybridRetriever] = None
    v4: Optional[Reranker] = None
    v5: Optional[FilteredRetriever] = None


_retrievers = _ApiRetrievers()


def _get_retriever(version: str, top_k: int = 5):
    if _retrievers.v1 is None:
        _retrievers.v1 = DenseRetriever(top_k=top_k)
    if _retrievers.v2 is None:
        _retrievers.v2 = BM25Search(top_k=top_k)
    if _retrievers.v3 is None:
        _retrievers.v3 = HybridRetriever(
            top_k=top_k,
            candidate_k=max(20, top_k * 2),
            dense_retriever=_retrievers.v1,
            bm25_search=_retrievers.v2,
        )
    if _retrievers.v4 is None:
        _retrievers.v4 = Reranker(
            top_k=top_k,
            candidate_k=max(20, top_k * 2),
            hybrid_retriever=_retrievers.v3,
        )
    if _retrievers.v5 is None:
        _retrievers.v5 = FilteredRetriever(
            top_k=top_k,
            candidate_k=max(20, top_k * 2),
            reranker=_retrievers.v4,
            embedder=_retrievers.v1.embedder,
        )
        _retrievers.v5._bm25 = _retrievers.v2

    mapping = {
        "v1": _retrievers.v1,
        "v2": _retrievers.v2,
        "v3": _retrievers.v3,
        "v4": _retrievers.v4,
        "v5": _retrievers.v5,
    }
    return mapping[version]


def _serialize_retrieval_result(r: Any) -> dict[str, Any]:
    return {
        "chunk_id": str(r.chunk_id),
        "document_id": r.document_id,
        "content": r.content,
        "score": float(r.score),
        "authority": r.authority,
        "language": r.language,
        "issued_date": str(r.issued_date) if r.issued_date else None,
        "effective_date": str(r.effective_date) if r.effective_date else None,
        "page_number": r.page_number,
        "metadata": r.metadata,
        "retrieval_method": r.retrieval_method,
    }


def _parse_metadata_filters(raw: dict[str, Any]) -> MetadataFilters:
    def _to_date(val: Any) -> Optional[date]:
        if not val:
            return None
        if isinstance(val, date):
            return val
        try:
            return date.fromisoformat(str(val)[:10])
        except ValueError:
            return None

    return MetadataFilters(
        authority=raw.get("authority"),
        doc_type=raw.get("doc_type"),
        language=raw.get("language"),
        issued_after=_to_date(raw.get("issued_after")),
        issued_before=_to_date(raw.get("issued_before")),
        effective_after=_to_date(raw.get("effective_after")),
        effective_before=_to_date(raw.get("effective_before")),
        applicability=raw.get("applicability"),
    )


# ==========================================================
# 1. GET /health
# ==========================================================

@router.get("/health", tags=["system"])
def health_check(request: Request) -> dict[str, Any]:
    """Return PostgreSQL, chunk count, relationship table, and Groq config health."""
    db_health = check_database_health()
    groq_cfg = get_groq_config()

    chunks_total: Optional[int] = None
    relationships_total: Optional[int] = None
    if db_health.get("status") == "healthy":
        try:
            chunks_total = count_chunks()
        except Exception:
            chunks_total = None
        try:
            with SessionLocal() as session:
                relationships_total = session.query(DocumentRelationship).count()
        except Exception:
            relationships_total = 0

    rag_ready = hasattr(request.app.state, "rag_app") and request.app.state.rag_app is not None

    return {
        "status": "ok" if db_health.get("status") == "healthy" else "degraded",
        "database": db_health,
        "chunks_count": chunks_total,
        "relationships_count": relationships_total,
        "langgraph_ready": rag_ready,
        "llm": {
            "provider": "groq",
            "model": groq_cfg["model"],
            "api_key_configured": bool(groq_cfg["api_key"]),
        },
    }


# ==========================================================
# 2. POST /ingest
# ==========================================================

@router.post("/ingest", tags=["ingestion"])
def ingest_endpoint(payload: IngestRequest) -> dict[str, Any]:
    """Trigger PDF chunk extraction, DB embedding import, or relationship extraction."""
    try:
        if payload.mode == "extract":
            from scripts.ingest import run_ingestion

            summary = run_ingestion(authority=payload.authority, limit=payload.limit)
            return {"mode": "extract", "status": "completed", "summary": summary}

        if payload.mode == "relationships":
            created = extract_relationships_from_chunks(limit=payload.limit)
            return {
                "mode": "relationships",
                "status": "completed",
                "relationships_created": created,
            }

        summary = ingest_embeddings(batch_size=payload.batch_size)
        return {"mode": "db_import", "status": "completed", "summary": summary}

    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


# ==========================================================
# 3. POST /ask
# ==========================================================

@router.post("/ask", tags=["rag"])
def ask_regulatory_question(payload: AskRequest, request: Request) -> dict[str, Any]:
    """
    Execute the compiled LangGraph RAG workflow for a regulatory question.
    """
    rag_graph = getattr(request.app.state, "rag_app", None)
    if rag_graph is None:
        from app.workflows.rag_graph import rag_app as default_rag_app

        rag_graph = default_rag_app

    t0 = time.perf_counter()
    initial_state = {
        "question": payload.question,
        "requested_language": payload.requested_language,
        "as_of_date": payload.as_of_date,
        "filters": payload.filters,
        "retrieved_documents": [],
        "reranked_documents": [],
        "context": "",
        "answer": "",
        "citations": [],
        "verification_status": "pending",
    }

    try:
        final_state = rag_graph.invoke(initial_state)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG workflow error: {exc}") from exc

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "question": final_state.get("question", payload.question),
        "requested_language": final_state.get("requested_language"),
        "detected_language": final_state.get("detected_language"),
        "query_type": final_state.get("query_type", "normal"),
        "as_of_date": final_state.get("as_of_date"),
        "filters": final_state.get("filters", {}),
        "answer": final_state.get("answer", ""),
        "citations": final_state.get("citations", []),
        "verification_status": final_state.get("verification_status"),
        "verification_reason": final_state.get("verification_reason"),
        "relationship_evidence": final_state.get("relationship_evidence", []),
        "temporal_summary": final_state.get("temporal_summary"),
        "retrieved_count": len(final_state.get("retrieved_documents", [])),
        "reranked_count": len(final_state.get("reranked_documents", [])),
        "latency_ms": latency_ms,
    }


# ==========================================================
# 4. POST /retrieve
# ==========================================================

@router.post("/retrieve", tags=["retrieval"])
def test_retrieval(payload: RetrieveRequest) -> dict[str, Any]:
    """Test any retrieval version (V1–V5) directly without LLM generation."""
    t0 = time.perf_counter()
    try:
        retriever = _get_retriever(payload.version, top_k=payload.top_k)
        if payload.version == "v5":
            mf = _parse_metadata_filters(payload.filters)
            results = retriever.search(
                payload.query,
                filters=mf,
                top_k=payload.top_k,
                pre_filter=payload.pre_filter,
            )
        else:
            results = retriever.search(payload.query, top_k=payload.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}") from exc

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "version": payload.version,
        "query": payload.query,
        "top_k": payload.top_k,
        "count": len(results),
        "latency_ms": latency_ms,
        "results": [_serialize_retrieval_result(r) for r in results],
    }


# ==========================================================
# 5. POST /benchmark
# ==========================================================

@router.post("/benchmark", tags=["evaluation"])
def run_benchmark(payload: BenchmarkRequest) -> dict[str, Any]:
    """Run retrieval evaluation metrics (Recall@k, Precision@k, MRR, nDCG@k, latency)."""
    questions = load_dataset(
        category=payload.category,
        authority=payload.authority,
        language=payload.language,
    )
    if payload.limit:
        questions = questions[: payload.limit]
    if not questions:
        raise HTTPException(status_code=404, detail="No evaluation questions match the given filters.")

    label_map = {
        "v1": "V1-Dense",
        "v2": "V2-BM25",
        "v3": "V3-Hybrid-RRF",
        "v4": "V4-Reranked",
        "v5": "V5-Filtered",
    }

    try:
        version_fns = {
            label_map[v]: (lambda ver: (lambda q: _get_retriever(ver, top_k=payload.k).search(q, top_k=payload.k)))(v)
            for v in payload.versions
        }
        if len(version_fns) == 1:
            lbl, fn = next(iter(version_fns.items()))
            rep = evaluate_retriever(fn, questions=questions, k=payload.k, label=lbl)
            reports_dict = {lbl: rep.to_dict()}
        else:
            reps = compare_retrievers(version_fns, questions=questions, k=payload.k)
            reports_dict = {lbl: rep.to_dict() for lbl, rep in reps.items()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {exc}") from exc

    return {
        "k": payload.k,
        "questions_evaluated": len(questions),
        "reports": reports_dict,
    }


# ==========================================================
# 6. GET /documents
# ==========================================================

@router.get("/documents", tags=["documents"])
def list_documents(
    authority: Optional[str] = Query(default=None),
    language: Optional[str] = Query(default=None),
    document_type: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """List registered regulatory documents with optional filtering."""
    items: list[dict[str, Any]] = []
    total = 0

    if REGISTRY_DB.exists():
        where_parts: list[str] = []
        params: list[Any] = []
        if authority:
            where_parts.append("LOWER(authority) = LOWER(?)")
            params.append(authority)
        if language:
            where_parts.append("LOWER(language) = LOWER(?)")
            params.append(language)
        if document_type:
            where_parts.append("LOWER(document_type) = LOWER(?)")
            params.append(document_type)

        where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
        with sqlite3.connect(REGISTRY_DB) as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM documents {where_sql}",
                params,
            ).fetchone()[0]
            cursor = conn.execute(
                f"""
                SELECT document_id, authority, title, document_type,
                       issued_date, effective_date, source_url, language, extraction_status
                FROM documents
                {where_sql}
                ORDER BY authority, issued_date DESC
                LIMIT ? OFFSET ?
                """,
                params + [limit, offset],
            )
            cols = [c[0] for c in cursor.description]
            items = [dict(zip(cols, row)) for row in cursor.fetchall()]

    elif REGISTRY_CSV.exists():
        with REGISTRY_CSV.open("r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if authority:
            rows = [r for r in rows if (r.get("authority") or "").lower() == authority.lower()]
        if language:
            rows = [r for r in rows if (r.get("language") or "").lower() == language.lower()]
        if document_type:
            rows = [r for r in rows if (r.get("document_type") or "").lower() == document_type.lower()]
        total = len(rows)
        items = rows[offset : offset + limit]
    else:
        raise HTTPException(status_code=404, detail="Document registry not found.")

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "documents": items,
    }


# ==========================================================
# 7. GET /relationships/{document_id}
# ==========================================================

@router.get("/relationships/{document_id}", tags=["graph"])
def get_document_relationships(
    document_id: str,
    max_hops: int = Query(default=2, ge=1, le=2),
    direction: Literal["both", "incoming", "outgoing"] = Query(default="both"),
    as_of_date: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    """
    Find 1-hop and 2-hop regulatory relationships and temporal applicability
    assessment for *document_id*.
    """
    try:
        traversal = traverse_relationships(
            document_id=document_id,
            max_hops=max_hops,
            direction=direction,
        )
        temporal = analyze_temporal_applicability(
            document_ids=[document_id],
            as_of_date=as_of_date,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Relationship lookup failed: {exc}") from exc

    return {
        "document_id": document_id,
        "max_hops": traversal["max_hops"],
        "direction": direction,
        "edges": traversal["edges"],
        "paths": traversal["paths"],
        "temporal_assessment": temporal["assessments"][0] if temporal["assessments"] else None,
    }
