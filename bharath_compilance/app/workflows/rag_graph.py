"""
Step 26 — LangGraph RAG Workflow Graph
======================================
Connects all RAG nodes into a compiled LangGraph `StateGraph` with
a dedicated branch for temporal / as-of-date regulatory queries and
a verification loop that retries once before abstaining.

Workflow topology:
  START
    |
    v
  query_processing
    |
    v
  language_detection
    |
    v
  metadata_extraction
    |
    v
  query_classification
    |
    +--- (normal)   ---> retrieval -> reranking ------------------------> context_building
    |
    +--- (temporal) ---> temporal_retrieval -> temporal_reranking -> temporal_traversal -> context_building
                                                                              |
                                                                              v
                                                                       llm_generation
                                                                              |
                                                                              v
                                                                     citation_validation
                                                                              |
                                                                              v
                                                                        verification
                                                                              |
                                                              +--- valid --------> END
                                                              |
                                                              +--- retry --------> retrieval / temporal_retrieval
                                                              |
                                                              +--- insufficient -> abstain -> END
"""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph

from app.workflows import nodes
from app.workflows.state import RAGState


# ==========================================================
# CONDITIONAL EDGE ROUTERS
# ==========================================================

def route_by_query_type(state: RAGState) -> Literal["normal", "temporal"]:
    """Route classified queries to either the standard or temporal branch."""
    if state.get("query_type") == "temporal":
        return "temporal"
    return "normal"


def route_after_verification(
    state: RAGState,
) -> Literal["valid", "retry_normal", "retry_temporal", "insufficient"]:
    """Route based on answer verification result and query branch."""
    status = state.get("verification_status", "insufficient")
    if status == "valid":
        return "valid"
    if status == "retry":
        if state.get("query_type") == "temporal":
            return "retry_temporal"
        return "retry_normal"
    return "insufficient"


# ==========================================================
# GRAPH BUILDER
# ==========================================================

def build_rag_graph():
    """Construct and compile the Bharat Compliance LangGraph workflow."""
    graph = StateGraph(RAGState)

    # Pre-retrieval analysis nodes
    graph.add_node("query_processing", nodes.query_processor_node)
    graph.add_node("language_detection", nodes.language_detector_node)
    graph.add_node("metadata_extraction", nodes.metadata_extractor_node)
    graph.add_node("query_classification", nodes.query_classifier_node)

    # Standard RAG branch
    graph.add_node("retrieval", nodes.retriever_node)
    graph.add_node("reranking", nodes.reranker_node)

    # Separate temporal RAG branch
    graph.add_node("temporal_retrieval", nodes.retriever_node)
    graph.add_node("temporal_reranking", nodes.reranker_node)
    graph.add_node("temporal_traversal", nodes.temporal_traversal_node)

    # Generation, citation validation, and verification
    graph.add_node("context_building", nodes.context_builder_node)
    graph.add_node("llm_generation", nodes.answer_generator_node)
    graph.add_node("citation_validation", nodes.citation_validator_node)
    graph.add_node("verification", nodes.verification_node)
    graph.add_node("abstain", nodes.abstain_node)

    # Linear entry pipeline
    graph.add_edge(START, "query_processing")
    graph.add_edge("query_processing", "language_detection")
    graph.add_edge("language_detection", "metadata_extraction")
    graph.add_edge("metadata_extraction", "query_classification")

    # Branch: normal vs temporal
    graph.add_conditional_edges(
        "query_classification",
        route_by_query_type,
        {
            "normal": "retrieval",
            "temporal": "temporal_retrieval",
        },
    )

    # Normal branch edges
    graph.add_edge("retrieval", "reranking")
    graph.add_edge("reranking", "context_building")

    # Temporal branch edges
    graph.add_edge("temporal_retrieval", "temporal_reranking")
    graph.add_edge("temporal_reranking", "temporal_traversal")
    graph.add_edge("temporal_traversal", "context_building")

    # Shared generation & validation pipeline
    graph.add_edge("context_building", "llm_generation")
    graph.add_edge("llm_generation", "citation_validation")
    graph.add_edge("citation_validation", "verification")

    # Verification decision
    graph.add_conditional_edges(
        "verification",
        route_after_verification,
        {
            "valid": END,
            "retry_normal": "retrieval",
            "retry_temporal": "temporal_retrieval",
            "insufficient": "abstain",
        },
    )
    graph.add_edge("abstain", END)

    return graph.compile()


# Compiled graph singleton exposed for FastAPI and scripts
rag_app = build_rag_graph()


def run_rag_query(
    question: str,
    requested_language: str = "auto",
    as_of_date: str | None = None,
    filters: dict | None = None,
) -> RAGState:
    """Convenience helper to invoke the compiled LangGraph RAG workflow."""
    initial_state: RAGState = {
        "question": question,
        "requested_language": requested_language,
        "as_of_date": as_of_date,
        "filters": filters or {},
        "retrieved_documents": [],
        "reranked_documents": [],
        "context": "",
        "answer": "",
        "citations": [],
        "verification_status": "pending",
    }
    return rag_app.invoke(initial_state)


if __name__ == "__main__":
    import pprint

    test_q = "What are the RBI guidelines for digital lending?"
    print(f"Running LangGraph RAG workflow for: {test_q!r}\n")
    final_state = run_rag_query(test_q)
    print("Verification Status:", final_state.get("verification_status"))
    print("Query Type:", final_state.get("query_type"))
    print("Language:", final_state.get("requested_language"))
    print("\nAnswer:\n", final_state.get("answer"))
    print("\nVerified Citations:")
    pprint.pprint(final_state.get("citations"))
