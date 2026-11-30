"""
Step 25 — LangGraph Workflow Nodes
====================================
Individual node functions powering the Bharat Compliance RAG graph:

  1. query_processor_node     — Clean and normalize query text.
  2. language_detector_node   — Detect query language (en / hi / kn / ...).
  3. metadata_extractor_node  — Extract authority, doc_type, and date filters.
  4. query_classifier_node    — Classify query as "normal" or "temporal".
  5. retriever_node           — Retrieve candidates via V5/V3 hybrid search.
  6. reranker_node            — Reorder candidates with BAAI/bge-reranker-v2-m3.
  7. temporal_traversal_node  — Traverse 1-2 hop regulatory relationships & dates.
  8. context_builder_node     — Prepare grounded prompt context.
  9. answer_generator_node    — Generate answer via ChatGroq.
 10. citation_validator_node  — Validate citations against retrieved chunks.
 11. verification_node        — Check evidence sufficiency & decide retry/end.
 12. abstain_node             — Return explicit insufficient-evidence response.
"""

from __future__ import annotations

import re
from dataclasses import asdict
from datetime import date
from typing import Any, Optional

from langdetect import DetectorFactory, LangDetectException, detect

from app.graph.traversal import analyze_temporal_applicability
from app.rag.citations import validate_citations
from app.rag.generator import GroqGenerator
from app.rag.prompts import (
    build_context_block,
    build_system_prompt,
    build_user_prompt,
)
from app.rag.verifier import AnswerVerifier, build_insufficient_response
from app.retrieval.bm25_search import BM25Search
from app.retrieval.dense_search import DenseRetriever, RetrievalResult
from app.retrieval.embeddings import BGEEmbeddings
from app.retrieval.fusion import HybridRetriever
from app.retrieval.metadata_filter import FilteredRetriever, MetadataFilters
from app.retrieval.reranker import Reranker
from app.workflows.state import RAGState


# Make langdetect deterministic
DetectorFactory.seed = 0


# ==========================================================
# LAZY CACHED SINGLETONS (avoid reloading ML models per call)
# ==========================================================

class _WorkflowDeps:
    embedder: Optional[BGEEmbeddings] = None
    dense: Optional[DenseRetriever] = None
    bm25: Optional[BM25Search] = None
    hybrid: Optional[HybridRetriever] = None
    reranker: Optional[Reranker] = None
    filtered: Optional[FilteredRetriever] = None
    generator: Optional[GroqGenerator] = None
    verifier: Optional[AnswerVerifier] = None


_deps = _WorkflowDeps()


def configure_workflow_dependencies(
    *,
    embedder: Optional[BGEEmbeddings] = None,
    dense: Optional[DenseRetriever] = None,
    bm25: Optional[BM25Search] = None,
    hybrid: Optional[HybridRetriever] = None,
    reranker: Optional[Reranker] = None,
    filtered: Optional[FilteredRetriever] = None,
    generator: Optional[GroqGenerator] = None,
    verifier: Optional[AnswerVerifier] = None,
) -> None:
    """Allow dependency injection (e.g., startup pre-warming or unit tests)."""
    if embedder is not None:
        _deps.embedder = embedder
    if dense is not None:
        _deps.dense = dense
    if bm25 is not None:
        _deps.bm25 = bm25
    if hybrid is not None:
        _deps.hybrid = hybrid
    if reranker is not None:
        _deps.reranker = reranker
    if filtered is not None:
        _deps.filtered = filtered
    if generator is not None:
        _deps.generator = generator
    if verifier is not None:
        _deps.verifier = verifier


def _get_filtered_retriever() -> FilteredRetriever:
    if _deps.filtered is None:
        if _deps.embedder is None:
            _deps.embedder = BGEEmbeddings()
        if _deps.dense is None:
            _deps.dense = DenseRetriever(top_k=20, embedder=_deps.embedder)
        if _deps.bm25 is None:
            _deps.bm25 = BM25Search(top_k=20)
        if _deps.hybrid is None:
            _deps.hybrid = HybridRetriever(
                top_k=20,
                candidate_k=20,
                dense_retriever=_deps.dense,
                bm25_search=_deps.bm25,
            )
        if _deps.reranker is None:
            _deps.reranker = Reranker(
                top_k=5,
                candidate_k=20,
                hybrid_retriever=_deps.hybrid,
            )
        _deps.filtered = FilteredRetriever(
            top_k=5,
            candidate_k=20,
            reranker=_deps.reranker,
            embedder=_deps.embedder,
        )
        _deps.filtered._bm25 = _deps.bm25
    return _deps.filtered


def _get_reranker() -> Reranker:
    if _deps.reranker is None:
        _get_filtered_retriever()
    return _deps.reranker  # type: ignore[return-value]


def _get_generator() -> GroqGenerator:
    if _deps.generator is None:
        _deps.generator = GroqGenerator()
    return _deps.generator


def _get_verifier() -> AnswerVerifier:
    if _deps.verifier is None:
        _deps.verifier = AnswerVerifier()
    return _deps.verifier


# ==========================================================
# HELPERS
# ==========================================================

_TEMPORAL_KEYWORDS_RE = re.compile(
    r"\b("
    r"as\s+of|as\s+on|effective\s+date|issued\s+(?:date|after|before|between|in|on)"
    r"|amend(?:s|ed|ment)?|supersed(?:e|es|ed|ing)|rescind(?:s|ed|ing)?"
    r"|replac(?:e|es|ed)|repeal(?:ed|s)?|currently\s+applicable|still\s+in\s+force"
    r"|valid\s+(?:as\s+of|on|in)|prior\s+to|after\s+(?:january|february|march|april|"
    r"may|june|july|august|september|october|november|december|\d{4})"
    r"|before\s+(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december|\d{4})"
    r"|between\s+\d{4}\s+and\s+\d{4}"
    r")\b",
    re.IGNORECASE,
)

_MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}


def _result_to_dict(r: Any) -> dict[str, Any]:
    """Serialize RetrievalResult or dict to JSON-friendly dict for RAGState."""
    if isinstance(r, dict):
        return dict(r)
    d = asdict(r)
    d["chunk_id"] = str(d["chunk_id"])
    if isinstance(d.get("issued_date"), date):
        d["issued_date"] = d["issued_date"].isoformat()
    if isinstance(d.get("effective_date"), date):
        d["effective_date"] = d["effective_date"].isoformat()
    return d


def _dict_to_result(d: dict[str, Any]) -> RetrievalResult:
    """Reconstruct RetrievalResult from state dict."""
    issued = d.get("issued_date")
    effective = d.get("effective_date")
    return RetrievalResult(
        chunk_id=d.get("chunk_id", ""),
        document_id=d.get("document_id", ""),
        content=d.get("content", ""),
        score=float(d.get("score", 0.0)),
        authority=d.get("authority"),
        language=d.get("language"),
        issued_date=date.fromisoformat(issued[:10]) if isinstance(issued, str) and len(issued) >= 10 else issued,
        effective_date=date.fromisoformat(effective[:10]) if isinstance(effective, str) and len(effective) >= 10 else effective,
        page_number=d.get("page_number"),
        metadata=d.get("metadata") or {},
        retrieval_method=d.get("retrieval_method", "hybrid"),
    )


def _detect_script_language(text: str) -> Optional[str]:
    """Deterministic Unicode block check for Indian scripts."""
    devanagari = sum(1 for c in text if "\u0900" <= c <= "\u097F")
    kannada = sum(1 for c in text if "\u0C80" <= c <= "\u0CFF")
    tamil = sum(1 for c in text if "\u0B80" <= c <= "\u0BFF")
    telugu = sum(1 for c in text if "\u0C00" <= c <= "\u0C7F")

    counts = {"hi": devanagari, "kn": kannada, "ta": tamil, "te": telugu}
    best_lang, best_cnt = max(counts.items(), key=lambda x: x[1])
    if best_cnt >= 2:
        return best_lang
    return None


def _parse_date_phrase(text: str) -> Optional[str]:
    """Extract an ISO date (YYYY-MM-DD) from common natural-language date expressions."""
    iso_m = re.search(r"\b((?:19|20)\d{2}-\d{2}-\d{2})\b", text)
    if iso_m:
        return iso_m.group(1)

    month_year = re.search(
        r"\b(" + "|".join(_MONTHS.keys()) + r")\s+(?:(\d{1,2}),?\s+)?((?:19|20)\d{2})\b",
        text,
        re.IGNORECASE,
    )
    if month_year:
        mon = _MONTHS[month_year.group(1).lower()]
        day = int(month_year.group(2) or 1)
        year = int(month_year.group(3))
        try:
            return date(year, mon, day).isoformat()
        except ValueError:
            return None

    year_only = re.search(r"\b((?:19|20)\d{2})\b", text)
    if year_only:
        return f"{year_only.group(1)}-01-01"
    return None


# ==========================================================
# NODE 1: QUERY PROCESSOR
# ==========================================================

def query_processor_node(state: RAGState) -> dict[str, Any]:
    """Clean whitespace, strip control characters, preserve regulatory IDs."""
    raw = state.get("question", "") or ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return {
        "question": cleaned or raw.strip(),
        "cleaned_query": cleaned or raw.strip(),
        "retry_count": state.get("retry_count", 0),
        "filters": dict(state.get("filters") or {}),
    }


# ==========================================================
# NODE 2: LANGUAGE DETECTOR
# ==========================================================

def language_detector_node(state: RAGState) -> dict[str, Any]:
    """
    Detect query language (en / hi / kn / ...).
    Honors an explicit `requested_language` if provided by the caller;
    otherwise uses the detected query language.
    """
    query = state.get("cleaned_query") or state.get("question") or ""
    detected = _detect_script_language(query)

    if detected is None:
        try:
            detected = detect(query) if len(query) >= 4 else "en"
        except LangDetectException:
            detected = "en"

    requested = (state.get("requested_language") or "").strip().lower()
    if not requested or requested == "auto":
        requested = detected

    return {
        "detected_language": detected,
        "requested_language": requested,
    }


# ==========================================================
# NODE 3: METADATA EXTRACTOR
# ==========================================================

def metadata_extractor_node(state: RAGState) -> dict[str, Any]:
    """
    Extract metadata constraints (authority, doc_type, dates, as_of_date)
    from the query and merge them with caller-provided filters.
    """
    query = state.get("cleaned_query") or state.get("question") or ""
    lower = query.lower()
    filters: dict[str, Any] = dict(state.get("filters") or {})

    # Authority extraction (respect caller-provided authority first)
    if not filters.get("authority"):
        authorities: list[str] = []
        if re.search(r"\b(rbi|reserve bank of india)\b", lower) or "आरबीआई" in query or "ಆರ್‌ಬಿಐ" in query:
            authorities.append("rbi")
        if re.search(r"\b(sebi|securities and exchange board)\b", lower) or "सेबी" in query or "ಸೆಬಿ" in query:
            authorities.append("sebi")
        if re.search(r"\b(cbic|gst|igst|utgst|cenvat|central excise)\b", lower) or "जीएसटी" in query or "ಜಿಎಸ್‌ಟಿ" in query:
            authorities.append("cbic")
        if len(authorities) == 1:
            filters["authority"] = authorities[0]
        elif len(authorities) > 1:
            filters["authority"] = authorities

    # Document type extraction
    if not filters.get("doc_type"):
        if "master circular" in lower:
            filters["doc_type"] = "master_circular"
        elif "advisory" in lower or "advisories" in lower:
            filters["doc_type"] = "advisory"

    # As-of date extraction
    as_of_date = state.get("as_of_date")
    if not as_of_date:
        as_of_match = re.search(
            r"\b(?:as\s+of|as\s+on|valid\s+on)\s+([A-Za-z]+\s+\d{1,2},?\s+\d{4}|[A-Za-z]+\s+\d{4}|\d{4}-\d{2}-\d{2}|\d{4})\b",
            query,
            re.IGNORECASE,
        )
        if as_of_match:
            as_of_date = _parse_date_phrase(as_of_match.group(1))

    # Issued date range extraction
    if not filters.get("issued_after"):
        after_m = re.search(
            r"\b(?:after|since|from)\s+([A-Za-z]+\s+\d{1,2},?\s+\d{4}|[A-Za-z]+\s+\d{4}|\d{4}-\d{2}-\d{2}|\d{4})\b",
            query,
            re.IGNORECASE,
        )
        if after_m:
            parsed = _parse_date_phrase(after_m.group(1))
            if parsed:
                filters["issued_after"] = parsed

    if not filters.get("issued_before"):
        before_m = re.search(
            r"\b(?:before|prior\s+to|until)\s+([A-Za-z]+\s+\d{1,2},?\s+\d{4}|[A-Za-z]+\s+\d{4}|\d{4}-\d{2}-\d{2}|\d{4})\b",
            query,
            re.IGNORECASE,
        )
        if before_m:
            parsed = _parse_date_phrase(before_m.group(1))
            if parsed:
                filters["issued_before"] = parsed

    between_m = re.search(r"\bbetween\s+((?:19|20)\d{2})\s+and\s+((?:19|20)\d{2})\b", lower)
    if between_m:
        filters.setdefault("issued_after", f"{between_m.group(1)}-01-01")
        filters.setdefault("issued_before", f"{between_m.group(2)}-12-31")

    return {
        "filters": filters,
        "as_of_date": as_of_date,
    }


# ==========================================================
# NODE 4: QUERY CLASSIFIER
# ==========================================================

def query_classifier_node(state: RAGState) -> dict[str, Any]:
    """Classify query as `'temporal'` or `'normal'`."""
    query = state.get("cleaned_query") or state.get("question") or ""
    filters = state.get("filters") or {}

    has_temporal_filter = any(
        filters.get(k) is not None
        for k in ("issued_after", "issued_before", "effective_after", "effective_before")
    )
    is_temporal = (
        bool(state.get("as_of_date"))
        or has_temporal_filter
        or bool(_TEMPORAL_KEYWORDS_RE.search(query))
    )

    return {"query_type": "temporal" if is_temporal else "normal"}


# ==========================================================
# NODE 5: RETRIEVER
# ==========================================================

def _to_metadata_filters(raw: dict[str, Any]) -> MetadataFilters:
    def _opt_date(val: Any) -> Optional[date]:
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
        issued_after=_opt_date(raw.get("issued_after")),
        issued_before=_opt_date(raw.get("issued_before")),
        effective_after=_opt_date(raw.get("effective_after")),
        effective_before=_opt_date(raw.get("effective_before")),
        applicability=raw.get("applicability"),
    )


def retriever_node(state: RAGState) -> dict[str, Any]:
    """
    Retrieve candidate chunks using hybrid + metadata-aware retrieval.
    On retry (`retry_count > 0`), widens candidate pool and relaxes
    restrictive filters to recover missing evidence.
    """
    query = state.get("cleaned_query") or state.get("question") or ""
    retry_count = int(state.get("retry_count", 0))
    raw_filters = dict(state.get("filters") or {})

    candidate_k = 20 if retry_count == 0 else 35
    filtered_retriever = _get_filtered_retriever()

    # On retry, keep authority if present but relax narrow doc_type/date filters
    if retry_count > 0:
        relaxed = {"authority": raw_filters["authority"]} if raw_filters.get("authority") else {}
        mf = _to_metadata_filters(relaxed)
    else:
        mf = _to_metadata_filters(raw_filters)

    if mf.is_empty():
        hybrid = _get_reranker().hybrid
        dense_res = hybrid.dense.search(query, top_k=candidate_k)
        bm25_res = hybrid.bm25.search(query, top_k=candidate_k)
        candidates = hybrid._fuse(dense_res, bm25_res)[:candidate_k]
    else:
        from app.retrieval.metadata_filter import FilteredDenseRetriever, _post_filter

        dense_filtered = FilteredDenseRetriever(
            top_k=candidate_k,
            embedder=filtered_retriever.embedder,
        ).search(query, mf, top_k=candidate_k)

        bm25_all = filtered_retriever.bm25.search(query, top_k=candidate_k)
        bm25_filtered = _post_filter(bm25_all, mf)
        candidates = filtered_retriever._fuse(dense_filtered, bm25_filtered)[:candidate_k]

        # Automatic fallback within first pass if strict filter returned 0
        if not candidates:
            hybrid = _get_reranker().hybrid
            dense_res = hybrid.dense.search(query, top_k=candidate_k)
            bm25_res = hybrid.bm25.search(query, top_k=candidate_k)
            candidates = hybrid._fuse(dense_res, bm25_res)[:candidate_k]

    return {
        "retrieved_documents": [_result_to_dict(c) for c in candidates],
    }


# ==========================================================
# NODE 6: RERANKER
# ==========================================================

def reranker_node(state: RAGState) -> dict[str, Any]:
    """Rerank retrieved candidates with BAAI/bge-reranker-v2-m3."""
    query = state.get("cleaned_query") or state.get("question") or ""
    raw_candidates = state.get("retrieved_documents") or []
    if not raw_candidates:
        return {"reranked_documents": []}

    top_k = 5 if int(state.get("retry_count", 0)) == 0 else 8
    candidates = [_dict_to_result(c) for c in raw_candidates]

    reranker = _get_reranker()
    pairs = [[query, c.content] for c in candidates]
    scores = reranker.model.predict(
        pairs,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).tolist()

    scored = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    reranked: list[dict[str, Any]] = []
    for score, cand in scored[:top_k]:
        d = _result_to_dict(cand)
        d["score"] = float(score)
        d["retrieval_method"] = "hybrid_reranked"
        reranked.append(d)

    return {"reranked_documents": reranked}


# ==========================================================
# NODE 7: TEMPORAL TRAVERSAL (temporal branch)
# ==========================================================

def temporal_traversal_node(state: RAGState) -> dict[str, Any]:
    """
    For temporal queries, traverse 1-hop and 2-hop regulatory relationships
    and compare issued/effective dates against `as_of_date`.
    """
    reranked = state.get("reranked_documents") or state.get("retrieved_documents") or []
    doc_ids = [d.get("document_id") for d in reranked if d.get("document_id")]
    if not doc_ids:
        return {
            "relationship_evidence": [],
            "temporal_summary": "No documents retrieved for temporal applicability analysis.",
        }

    overrides = {
        str(d["document_id"]): {
            "issued_date": d.get("issued_date"),
            "effective_date": d.get("effective_date"),
            "authority": d.get("authority"),
            "title": (d.get("metadata") or {}).get("title"),
        }
        for d in reranked
        if d.get("document_id")
    }

    analysis = analyze_temporal_applicability(
        document_ids=doc_ids,
        as_of_date=state.get("as_of_date"),
        doc_metadata_overrides=overrides,
    )

    return {
        "relationship_evidence": analysis["relationship_evidence"],
        "temporal_summary": analysis["summary"],
    }


# ==========================================================
# NODE 8: CONTEXT BUILDER
# ==========================================================

def context_builder_node(state: RAGState) -> dict[str, Any]:
    """Format reranked chunks and any temporal evidence into an LLM context."""
    docs = state.get("reranked_documents") or state.get("retrieved_documents") or []
    rel_evidence = state.get("relationship_evidence") or []
    temporal_summary = state.get("temporal_summary") or ""

    context = build_context_block(
        docs,
        relationship_evidence=rel_evidence or None,
        temporal_summary=temporal_summary or None,
    )
    return {"context": context}


# ==========================================================
# NODE 9: ANSWER GENERATOR
# ==========================================================

def answer_generator_node(state: RAGState) -> dict[str, Any]:
    """Invoke Groq LLM with regulatory system prompt and assembled context."""
    docs = state.get("reranked_documents") or state.get("retrieved_documents") or []
    requested_lang = state.get("requested_language") or "en"
    question = state.get("question") or state.get("cleaned_query") or ""

    if not docs:
        return {
            "answer": build_insufficient_response(
                question,
                requested_lang,
                reason="No matching regulatory documents were retrieved.",
            )
        }

    system_prompt = build_system_prompt(requested_lang)
    user_prompt = build_user_prompt(
        question=question,
        context=state.get("context") or "",
        requested_language=requested_lang,
        as_of_date=state.get("as_of_date"),
    )

    generator = _get_generator()
    answer = generator.generate(system_prompt=system_prompt, user_prompt=user_prompt)
    return {"answer": answer}


# ==========================================================
# NODE 10: CITATION VALIDATOR
# ==========================================================

def citation_validator_node(state: RAGState) -> dict[str, Any]:
    """Validate every citation in the generated answer against retrieved chunks."""
    answer = state.get("answer") or ""
    docs = state.get("reranked_documents") or state.get("retrieved_documents") or []

    report = validate_citations(answer, docs)
    return {
        "citations": report.to_dict_list(),
        "citation_issues": [c.to_dict() for c in report.invalid_citations],
    }


# ==========================================================
# NODE 11: VERIFICATION NODE
# ==========================================================

def verification_node(state: RAGState) -> dict[str, Any]:
    """Verify answer faithfulness & evidence sufficiency; trigger 1 retry if needed."""
    question = state.get("question") or ""
    answer = state.get("answer") or ""
    docs = state.get("reranked_documents") or state.get("retrieved_documents") or []
    retry_count = int(state.get("retry_count", 0))

    citation_report = validate_citations(answer, docs)
    verifier = _get_verifier()
    result = verifier.verify(
        question=question,
        answer=answer,
        retrieved_documents=docs,
        citation_report=citation_report,
        retry_count=retry_count,
    )

    next_retry = retry_count + 1 if result.status == "retry" else retry_count

    return {
        "verification_status": result.status,
        "verification_reason": result.reason,
        "retry_count": next_retry,
    }


# ==========================================================
# NODE 12: ABSTAIN NODE (fallback when insufficient after retry)
# ==========================================================

def abstain_node(state: RAGState) -> dict[str, Any]:
    """Produce an explicit insufficient-evidence answer when verification fails."""
    question = state.get("question") or ""
    lang = state.get("requested_language") or "en"
    reason = state.get("verification_reason") or "Evidence could not be verified."
    return {
        "answer": build_insufficient_response(question, lang, reason=reason),
        "verification_status": "insufficient",
    }
