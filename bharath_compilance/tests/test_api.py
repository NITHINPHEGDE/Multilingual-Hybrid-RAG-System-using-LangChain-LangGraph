"""
API integration tests for Phase 9 FastAPI endpoints.
Verifies OpenAPI registration of all 7 routes and exercises endpoint
handlers with FastAPI Request/Pydantic models cleanly without requiring
live PostgreSQL or loopback socket pairs.
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

from app import main as app_main
from app.api import routes
from app.main import create_app
from app.retrieval.dense_search import RetrievalResult


class _FakeCompiledGraph:
    def invoke(self, state):
        return {
            **state,
            "detected_language": "en",
            "requested_language": "en",
            "query_type": "temporal" if state.get("as_of_date") else "normal",
            "answer": "RBI requires digital lending disclosures [doc_b4dea65449934dc69ff8, p. 4].",
            "citations": [
                {
                    "document_id": "doc_b4dea65449934dc69ff8",
                    "page_number": 4,
                    "source_url": "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/166MD.PDF",
                    "valid": True,
                }
            ],
            "verification_status": "valid",
            "verification_reason": "Grounded and cited.",
            "relationship_evidence": [],
            "temporal_summary": None,
            "retrieved_documents": [{"document_id": "doc_b4dea65449934dc69ff8"}],
            "reranked_documents": [{"document_id": "doc_b4dea65449934dc69ff8"}],
        }


def test_api_routes_registered_and_handlers_work(monkeypatch):
    monkeypatch.setattr(app_main, "init_relationships_table", lambda: None)
    monkeypatch.setattr(
        routes,
        "check_database_health",
        lambda: {"status": "healthy", "database": "PostgreSQL", "vector_extension": "configured"},
    )
    monkeypatch.setattr(routes, "count_chunks", lambda: 16190)

    class _DummySession:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def query(self, *args):
            class _Q:
                def count(self):
                    return 0
            return _Q()

    monkeypatch.setattr(routes, "SessionLocal", lambda: _DummySession())

    app = create_app()
    app.state.rag_app = _FakeCompiledGraph()
    fake_request = SimpleNamespace(app=app)

    # 1. Verify all 7 OpenAPI routes are mounted on the FastAPI app
    paths = set(app.openapi()["paths"].keys())
    expected = {
        "/health",
        "/ingest",
        "/ask",
        "/retrieve",
        "/benchmark",
        "/documents",
        "/relationships/{document_id}",
    }
    assert expected.issubset(paths)

    # 2. Test GET /health
    body_h = routes.health_check(fake_request)
    assert body_h["status"] == "ok"
    assert body_h["chunks_count"] == 16190
    assert body_h["langgraph_ready"] is True

    # 3. Test POST /ask
    body_a = routes.ask_regulatory_question(
        routes.AskRequest(question="What are RBI guidelines for digital lending?"),
        fake_request,
    )
    assert body_a["verification_status"] == "valid"
    assert body_a["query_type"] == "normal"
    assert len(body_a["citations"]) == 1

    # 4. Test GET /documents (against local SQLite registry)
    body_d = routes.list_documents(authority="rbi", language=None, document_type=None, limit=5, offset=0)
    assert "documents" in body_d
    assert body_d["limit"] == 5

    # 5. Test POST /retrieve defaulting to best strategy (v5)
    class _FakeBestRetriever:
        def search(self, query, filters=None, top_k=5, pre_filter=True):
            return [
                RetrievalResult(
                    chunk_id=uuid4(),
                    document_id="doc_b4dea65449934dc69ff8",
                    content="Digital lending directions.",
                    score=0.91,
                    authority="rbi",
                    language="en",
                    page_number=2,
                    retrieval_method="hybrid_reranked_filtered",
                )
            ]

    monkeypatch.setattr(routes, "_get_retriever", lambda version, top_k=5: _FakeBestRetriever())
    req_ret = routes.RetrieveRequest(query="digital lending")
    assert req_ret.version == "v5"
    body_r = routes.test_retrieval(req_ret)
    assert body_r["version"] == "v5"
    assert body_r["count"] == 1

    # 6. Test GET /relationships/{document_id}
    monkeypatch.setattr(
        routes,
        "traverse_relationships",
        lambda document_id, max_hops=2, direction="both": {
            "root_document_id": document_id,
            "max_hops": max_hops,
            "edges": [],
            "paths": [],
        },
    )
    monkeypatch.setattr(
        routes,
        "analyze_temporal_applicability",
        lambda document_ids, as_of_date=None: {
            "as_of_date": as_of_date or "2026-11-30",
            "assessments": [{"document_id": document_ids[0], "applicability_status": "undetermined"}],
            "relationship_evidence": [],
            "summary": "ok",
        },
    )
    body_rel = routes.get_document_relationships("doc_b4dea65449934dc69ff8", max_hops=2, direction="both", as_of_date=None)
    assert body_rel["document_id"] == "doc_b4dea65449934dc69ff8"
    assert body_rel["temporal_assessment"]["applicability_status"] == "undetermined"
