"""
Unit & integration tests for Phases 7 & 8:
  - Prompts & citation validation
  - Answer verification & retry/abstain flow
  - Regulatory relationship storage & 1-2 hop traversal
  - LangGraph workflow (normal branch & temporal branch)
"""

from __future__ import annotations

from datetime import date
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.graph.relationships import (
    DocumentRelationship,
    add_relationship,
    get_relationships_for_document,
)
from app.graph.traversal import analyze_temporal_applicability, traverse_relationships
from app.rag.citations import validate_citations
from app.rag.prompts import build_context_block, build_system_prompt
from app.rag.verifier import AnswerVerifier
from app.retrieval.dense_search import RetrievalResult
from app.workflows import nodes
from app.workflows.rag_graph import build_rag_graph


def _sample_results() -> list[RetrievalResult]:
    return [
        RetrievalResult(
            chunk_id=uuid4(),
            document_id="doc_b4dea65449934dc69ff8",
            content=(
                "Reserve Bank of India (Commercial Banks) Directions: "
                "Banks must maintain a minimum Capital to Risk-weighted Assets Ratio (CRAR) "
                "of 9 percent on an ongoing basis and verify digital lending service providers."
            ),
            score=0.92,
            authority="rbi",
            language="en",
            issued_date=date(2025, 3, 24),
            effective_date=date(2025, 4, 1),
            page_number=4,
            metadata={
                "title": "RBI Commercial Banks Directions 2025",
                "source_url": "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/166MD.PDF",
            },
            retrieval_method="hybrid_reranked",
        )
    ]


def test_prompts_enforce_language_and_rules():
    prompt_hi = build_system_prompt("hi")
    assert "Hindi (hi)" in prompt_hi
    assert "issued_date" in prompt_hi
    assert "effective_date" in prompt_hi

    ctx = build_context_block(_sample_results())
    assert "doc_b4dea65449934dc69ff8" in ctx
    assert "page_number: 4" in ctx


def test_citation_validation_accepts_grounded_and_rejects_hallucinated():
    docs = _sample_results()

    valid_answer = (
        "Commercial banks must maintain a minimum CRAR of 9 percent "
        "[doc_b4dea65449934dc69ff8, p. 4]."
    )
    rep_ok = validate_citations(valid_answer, docs)
    assert rep_ok.all_valid is True
    assert len(rep_ok.verified_citations) == 1
    assert rep_ok.verified_citations[0].source_url_available is True

    bad_answer = (
        "Banks need 15 percent CRAR [doc_fake_99999999, p. 99] "
        "and also wrong page [doc_b4dea65449934dc69ff8, p. 999]."
    )
    rep_bad = validate_citations(bad_answer, docs)
    assert rep_bad.all_valid is False
    assert len(rep_bad.verified_citations) == 0
    assert len(rep_bad.invalid_citations) == 2


def test_answer_verifier_retry_then_insufficient():
    docs = _sample_results()
    verifier = AnswerVerifier()

    # Valid grounded answer
    ok = verifier.verify(
        question="What is minimum CRAR?",
        answer="Commercial banks must maintain a minimum CRAR of 9 percent [doc_b4dea65449934dc69ff8, p. 4].",
        retrieved_documents=docs,
        retry_count=0,
    )
    assert ok.status == "valid"

    # Uncited answer triggers retry on first pass, insufficient on second
    r1 = verifier.verify(
        question="What is minimum CRAR?",
        answer="CRAR is 9 percent without any citation.",
        retrieved_documents=docs,
        retry_count=0,
    )
    assert r1.status == "retry"

    r2 = verifier.verify(
        question="What is minimum CRAR?",
        answer="CRAR is 9 percent without any citation.",
        retrieved_documents=docs,
        retry_count=1,
    )
    assert r2.status == "insufficient"


def test_relationship_storage_and_two_hop_traversal():
    # Use in-memory SQLite for fast isolated graph tests
    eng = create_engine("sqlite:///:memory:")
    DocumentRelationship.__table__.create(bind=eng)
    TestSession = sessionmaker(bind=eng)

    with TestSession() as db:
        add_relationship(
            source_document_id="doc_circular_c",
            target_document_id="doc_circular_b",
            relationship_type="AMENDS",
            evidence="Circular C amends clause 4 of Circular B.",
            confidence=0.9,
            source_page=2,
            db=db,
        )
        add_relationship(
            source_document_id="doc_circular_b",
            target_document_id="doc_circular_a",
            relationship_type="REFERENCES",
            evidence="Circular B refers to Circular A.",
            confidence=0.8,
            source_page=5,
            db=db,
        )
        add_relationship(
            source_document_id="doc_circular_d",
            target_document_id="doc_circular_a",
            relationship_type="SUPERSEDES",
            evidence="Circular D supersedes Circular A in full.",
            confidence=0.95,
            source_page=1,
            db=db,
        )
        db.commit()

        rels = get_relationships_for_document("doc_circular_b", db=db)
        assert len(rels) == 2

        trav = traverse_relationships("doc_circular_c", max_hops=2, direction="outgoing", db=db)
        summaries = [p["summary"] for p in trav["paths"]]
        assert any("doc_circular_c --[AMENDS]--> doc_circular_b --[REFERENCES]--> doc_circular_a" in s for s in summaries)

        temporal = analyze_temporal_applicability(
            document_ids=["doc_circular_a"],
            as_of_date="2026-01-01",
            doc_metadata_overrides={
                "doc_circular_a": {"issued_date": "2020-01-01", "effective_date": "2020-02-01"}
            },
            db=db,
        )
        assert temporal["assessments"][0]["applicability_status"] == "potentially_superseded_or_rescinded"


def test_langgraph_workflow_normal_and_temporal_branches(monkeypatch):
    docs = [_result_dict for _result_dict in [
        {
            "chunk_id": str(uuid4()),
            "document_id": "doc_b4dea65449934dc69ff8",
            "content": "RBI Commercial Banks Directions require 9 percent CRAR and digital lending disclosures.",
            "score": 0.95,
            "authority": "rbi",
            "language": "en",
            "issued_date": "2025-03-24",
            "effective_date": "2025-04-01",
            "page_number": 4,
            "metadata": {
                "title": "RBI Commercial Banks Directions",
                "source_url": "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/166MD.PDF",
            },
            "retrieval_method": "hybrid_reranked",
        }
    ]]

    class _FakeGenerator:
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return (
                "RBI Commercial Banks Directions require 9 percent CRAR and digital lending "
                "disclosures (issued 2025-03-24, effective 2025-04-01) "
                "[doc_b4dea65449934dc69ff8, p. 4]."
            )

    monkeypatch.setattr(
        nodes,
        "retriever_node",
        lambda state: {"retrieved_documents": docs},
    )
    monkeypatch.setattr(
        nodes,
        "reranker_node",
        lambda state: {"reranked_documents": docs},
    )
    monkeypatch.setattr(
        nodes,
        "temporal_traversal_node",
        lambda state: {
            "relationship_evidence": [],
            "temporal_summary": "Temporal evaluation as of 2026-01-01: effective_no_rescission_recorded",
        },
    )
    monkeypatch.setattr(nodes, "_get_generator", lambda: _FakeGenerator())

    graph = build_rag_graph()

    # Normal branch
    res_normal = graph.invoke(
        {
            "question": "What are RBI guidelines for digital lending and CRAR?",
            "requested_language": "auto",
            "as_of_date": None,
            "filters": {},
            "retrieved_documents": [],
            "reranked_documents": [],
            "context": "",
            "answer": "",
            "citations": [],
            "verification_status": "pending",
        }
    )
    assert res_normal["query_type"] == "normal"
    assert res_normal["verification_status"] == "valid"
    assert len(res_normal["citations"]) == 1

    # Temporal branch
    res_temporal = graph.invoke(
        {
            "question": "What RBI commercial bank directions were applicable as of 2026-01-01?",
            "requested_language": "en",
            "as_of_date": "2026-01-01",
            "filters": {},
            "retrieved_documents": [],
            "reranked_documents": [],
            "context": "",
            "answer": "",
            "citations": [],
            "verification_status": "pending",
        }
    )
    assert res_temporal["query_type"] == "temporal"
    assert "Temporal evaluation as of 2026-01-01" in res_temporal["context"]
    assert res_temporal["verification_status"] == "valid"

    # Retry once -> abstain branch when citations cannot be verified
    calls = {"retrieve": 0}

    def _counting_retriever(state):
        calls["retrieve"] += 1
        return {"retrieved_documents": docs}

    class _UncitedGenerator:
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return "Uncited statement without document reference."

    monkeypatch.setattr(nodes, "retriever_node", _counting_retriever)
    monkeypatch.setattr(nodes, "_get_generator", lambda: _UncitedGenerator())
    graph_retry = build_rag_graph()
    res_abstain = graph_retry.invoke(
        {
            "question": "What are RBI guidelines for digital lending?",
            "requested_language": "en",
            "as_of_date": None,
            "filters": {},
            "retrieved_documents": [],
            "reranked_documents": [],
            "context": "",
            "answer": "",
            "citations": [],
            "verification_status": "pending",
        }
    )
    assert calls["retrieve"] == 2
    assert res_abstain["verification_status"] == "insufficient"
    assert "Insufficient regulatory evidence" in res_abstain["answer"]
