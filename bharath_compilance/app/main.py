"""
Step 32 — FastAPI Application Entrypoint
=========================================
Exposes the compiled LangGraph RAG workflow (`rag_app`) and all
REST endpoints (`/health`, `/ingest`, `/ask`, `/retrieve`,
`/benchmark`, `/documents`, `/relationships/{document_id}`).

Run locally:
  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.graph.relationships import init_relationships_table
from app.workflows.rag_graph import rag_app


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ensure graph state and relationship storage are ready at startup."""
    app.state.rag_app = rag_app
    try:
        init_relationships_table()
    except Exception as exc:
        # Allow app startup even if DB is temporarily unreachable; /health reports status
        print(f"[WARN] Could not initialize document_relationships table at startup: {exc}")
    yield


def create_app() -> FastAPI:
    """Create and configure the Bharat Compliance FastAPI application."""
    application = FastAPI(
        title="Bharat Compliance — Multilingual Hybrid RAG API",
        description=(
            "Multilingual Indian Regulatory Compliance RAG system (RBI, SEBI, CBIC) "
            "using LangChain, LangGraph, pgvector (BGE-M3), BM25, Cross-Encoder Reranking, "
            "Citation Validation, and Temporal Relationship Graph."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.rag_app = rag_app
    application.include_router(router)
    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
