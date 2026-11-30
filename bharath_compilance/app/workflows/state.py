"""
Step 24 — LangGraph RAG State
==============================
Defines the shared `RAGState` TypedDict passed across all nodes
in the Bharat Compliance LangGraph workflow.
"""

from __future__ import annotations

from typing import Any, TypedDict
from typing_extensions import NotRequired


class RAGState(TypedDict):
    """Shared state for the multilingual regulatory RAG workflow."""

    question: str
    requested_language: str
    as_of_date: str | None
    filters: dict
    retrieved_documents: list
    reranked_documents: list
    context: str
    answer: str
    citations: list
    verification_status: str

    # Auxiliary workflow routing & metadata fields
    cleaned_query: NotRequired[str]
    detected_language: NotRequired[str]
    query_type: NotRequired[str]                  # "normal" | "temporal"
    retry_count: NotRequired[int]
    relationship_evidence: NotRequired[list[dict[str, Any]]]
    temporal_summary: NotRequired[str]
    verification_reason: NotRequired[str]
    citation_issues: NotRequired[list[dict[str, Any]]]
