"""
Step 27 — Citation Validation
==============================
Validates every citation in a generated answer against the
actual retrieved documents and the document registry.

Checks enforced for every citation:
  1. Document ID exists in the retrieved documents.
  2. Page number exists (non-null integer matching a retrieved chunk).
  3. Source URL is available (from chunk metadata or documents.db / CSV).
  4. Cited evidence actually supports the referencing answer claim.

Never trusts LLM-generated citations blindly: fabricated document IDs,
non-existent page numbers, missing URLs, and unsupported claims are
flagged and excluded from verified citations.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DB = PROJECT_ROOT / "data" / "registry" / "documents.db"
REGISTRY_CSV = PROJECT_ROOT / "data" / "registry" / "documents_registry.csv"

# Matches `[doc_abc123, p. 4]`, `[doc_abc123, page 4]`, `[doc_abc123, p. N/A]`, or bare `doc_abc123`
CITATION_BRACKET_RE = re.compile(
    r"\[(doc_[a-zA-Z0-9_-]+)(?:\s*,\s*(?:p\.?|page)\s*(\d+|N/A))?\]",
    re.IGNORECASE,
)
BARE_DOC_ID_RE = re.compile(r"\b(doc_[a-zA-Z0-9_-]{4,})\b")

_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was",
    "were", "been", "have", "has", "had", "will", "shall", "may", "can",
    "into", "under", "upon", "about", "such", "which", "where", "when",
    "what", "who", "whom", "their", "there", "these", "those", "also",
    "only", "not", "but", "all", "any", "each", "other", "than", "then",
    "its", "per", "via", "pdf", "page", "doc",
}


# ==========================================================
# REGISTRY LOOKUP (cached)
# ==========================================================

@lru_cache(maxsize=1)
def _load_registry_index() -> dict[str, dict[str, Any]]:
    """
    Load document_id -> metadata mapping from SQLite (or CSV fallback)
    so source_url / title / dates can be verified independently.
    """
    index: dict[str, dict[str, Any]] = {}

    if REGISTRY_DB.exists():
        try:
            with sqlite3.connect(REGISTRY_DB) as conn:
                cursor = conn.execute(
                    """
                    SELECT document_id, authority, title, document_type,
                           issued_date, effective_date, source_url, language
                    FROM documents
                    """
                )
                cols = [c[0] for c in cursor.description]
                for row in cursor.fetchall():
                    rec = dict(zip(cols, row))
                    did = rec.get("document_id")
                    if did:
                        index[str(did)] = rec
            if index:
                return index
        except sqlite3.Error:
            pass

    if REGISTRY_CSV.exists():
        try:
            with REGISTRY_CSV.open("r", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    did = row.get("document_id")
                    if did:
                        index[str(did)] = dict(row)
        except OSError:
            pass

    return index


def lookup_document_registry(document_id: str) -> dict[str, Any]:
    """Return registry metadata for *document_id* if available."""
    return _load_registry_index().get(str(document_id), {})


# ==========================================================
# RESULT MODELS
# ==========================================================

@dataclass
class ValidatedCitation:
    """Structured citation with per-check validation flags."""

    document_id: str
    page_number: Optional[int]
    chunk_id: Optional[str] = None
    source_url: Optional[str] = None
    authority: Optional[str] = None
    title: Optional[str] = None
    issued_date: Optional[str] = None
    effective_date: Optional[str] = None
    excerpt: str = ""

    doc_exists: bool = False
    page_exists: bool = False
    source_url_available: bool = False
    evidence_supports_answer: bool = False
    valid: bool = False
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CitationValidationReport:
    """Aggregate citation validation result for one RAG answer."""

    verified_citations: list[ValidatedCitation] = field(default_factory=list)
    invalid_citations: list[ValidatedCitation] = field(default_factory=list)
    total_found_in_answer: int = 0
    all_valid: bool = False

    def to_dict_list(self) -> list[dict[str, Any]]:
        return [c.to_dict() for c in self.verified_citations]


# ==========================================================
# HELPERS
# ==========================================================

def _doc_to_dict(doc: Any) -> dict[str, Any]:
    """Normalize RetrievalResult or dict into a uniform dict."""
    if isinstance(doc, dict):
        meta = doc.get("metadata") or {}
        return {
            "chunk_id": str(doc.get("chunk_id") or doc.get("id") or ""),
            "document_id": str(doc.get("document_id") or meta.get("document_id") or ""),
            "content": str(doc.get("content") or doc.get("page_content") or ""),
            "page_number": doc.get("page_number") if doc.get("page_number") is not None else meta.get("page_number"),
            "authority": doc.get("authority") or meta.get("authority"),
            "issued_date": str(doc.get("issued_date")) if doc.get("issued_date") else meta.get("issued_date"),
            "effective_date": str(doc.get("effective_date")) if doc.get("effective_date") else meta.get("effective_date"),
            "metadata": meta,
        }

    meta = getattr(doc, "metadata", None) or {}
    return {
        "chunk_id": str(getattr(doc, "chunk_id", "")),
        "document_id": str(getattr(doc, "document_id", "")),
        "content": str(getattr(doc, "content", "")),
        "page_number": getattr(doc, "page_number", None),
        "authority": getattr(doc, "authority", None),
        "issued_date": str(getattr(doc, "issued_date", None)) if getattr(doc, "issued_date", None) else meta.get("issued_date"),
        "effective_date": str(getattr(doc, "effective_date", None)) if getattr(doc, "effective_date", None) else meta.get("effective_date"),
        "metadata": meta,
    }


def _extract_tokens(text: str) -> set[str]:
    """Extract informative alphanumeric/Unicode words for overlap check."""
    # Support ASCII + Devanagari + Kannada word characters
    raw = re.findall(r"[\w\u0900-\u097F\u0C80-\u0CFF]{2,}", text.lower())
    return {
        tok for tok in raw
        if tok not in _STOPWORDS and not tok.startswith("doc_")
    }


def _sentence_around_match(answer: str, start: int, end: int) -> str:
    """Return the sentence/line surrounding a citation occurrence."""
    sentences = re.split(r"(?<=[.!?।\n])\s+", answer)
    cursor = 0
    for sent in sentences:
        sent_end = cursor + len(sent)
        if cursor <= start <= sent_end + 1:
            return sent.strip()
        cursor = sent_end + 1
    # Fallback window
    lo = max(0, start - 160)
    hi = min(len(answer), end + 80)
    return answer[lo:hi].strip()


def _check_evidence_support(claim_text: str, chunk_content: str) -> bool:
    """
    Verify that the cited chunk actually contains lexical/numeric support
    for the claim sentence referencing it.
    """
    if not chunk_content.strip():
        return False

    claim_tokens = _extract_tokens(claim_text)
    if not claim_tokens:
        return True

    chunk_tokens = _extract_tokens(chunk_content)
    overlap = claim_tokens & chunk_tokens

    # If numbers / section refs appear in the claim, check if at least one matches
    claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", claim_text))
    chunk_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", chunk_content))
    if claim_numbers and (claim_numbers & chunk_numbers):
        return True

    # Require meaningful overlap (at least 2 tokens, or 1 if claim is very short)
    min_required = 1 if len(claim_tokens) <= 4 else 2
    return len(overlap) >= min_required


def _extract_citation_mentions(answer: str) -> list[tuple[str, Optional[int], str]]:
    """
    Extract `(document_id, page_number, surrounding_claim_sentence)` tuples
    from *answer*.
    """
    mentions: list[tuple[str, Optional[int], str]] = []
    covered_spans: list[tuple[int, int]] = []

    for match in CITATION_BRACKET_RE.finditer(answer):
        doc_id = match.group(1)
        raw_page = match.group(2)
        page_num: Optional[int] = None
        if raw_page and raw_page.upper() != "N/A":
            try:
                page_num = int(raw_page)
            except ValueError:
                page_num = None

        claim = _sentence_around_match(answer, match.start(), match.end())
        mentions.append((doc_id, page_num, claim))
        covered_spans.append((match.start(), match.end()))

    # Catch bare `doc_...` mentions outside bracketed citations
    for match in BARE_DOC_ID_RE.finditer(answer):
        if any(s <= match.start() <= e for s, e in covered_spans):
            continue
        doc_id = match.group(1)
        claim = _sentence_around_match(answer, match.start(), match.end())
        mentions.append((doc_id, None, claim))

    return mentions


# ==========================================================
# MAIN VALIDATION ENTRYPOINT
# ==========================================================

def validate_citations(
    answer: str,
    retrieved_documents: list[Any],
) -> CitationValidationReport:
    """
    Validate all citations present in *answer* against *retrieved_documents*.

    Parameters
    ----------
    answer : str
        LLM-generated answer text.
    retrieved_documents : list
        Retrieved / reranked chunks (`RetrievalResult` or `dict`).

    Returns
    -------
    CitationValidationReport
    """
    normalized = [_doc_to_dict(d) for d in (retrieved_documents or [])]

    # Index retrieved chunks by document_id
    by_doc_id: dict[str, list[dict[str, Any]]] = {}
    for chunk in normalized:
        did = chunk["document_id"]
        if did:
            by_doc_id.setdefault(did, []).append(chunk)

    mentions = _extract_citation_mentions(answer or "")
    report = CitationValidationReport(total_found_in_answer=len(mentions))

    seen_keys: set[tuple[str, Optional[int]]] = set()

    for doc_id, cited_page, claim_sentence in mentions:
        dedup_key = (doc_id, cited_page)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        issues: list[str] = []
        reg_info = lookup_document_registry(doc_id)

        # 1. Check document_id exists in retrieved documents
        matching_chunks = by_doc_id.get(doc_id, [])
        doc_exists = len(matching_chunks) > 0
        if not doc_exists:
            issues.append(f"Document '{doc_id}' was not in retrieved documents.")

        # Select best matching chunk for this (doc_id, page)
        selected_chunk: Optional[dict[str, Any]] = None
        page_exists = False

        if doc_exists:
            if cited_page is not None:
                page_matches = [
                    c for c in matching_chunks
                    if c.get("page_number") == cited_page
                ]
                if page_matches:
                    selected_chunk = page_matches[0]
                    page_exists = True
                else:
                    # Page cited doesn't match retrieved chunk pages
                    selected_chunk = matching_chunks[0]
                    issues.append(
                        f"Cited page {cited_page} not found among retrieved chunks for '{doc_id}'."
                    )
            else:
                # No page number in citation text; verify whether retrieved chunk has valid page
                chunks_with_page = [
                    c for c in matching_chunks
                    if isinstance(c.get("page_number"), int) and c["page_number"] > 0
                ]
                if chunks_with_page:
                    selected_chunk = chunks_with_page[0]
                    cited_page = selected_chunk["page_number"]
                    page_exists = True
                else:
                    selected_chunk = matching_chunks[0]
                    issues.append(f"Page number missing for document '{doc_id}'.")

        # 3. Check source_url availability
        source_url: Optional[str] = None
        if selected_chunk:
            source_url = (
                selected_chunk.get("metadata", {}).get("source_url")
                or reg_info.get("source_url")
            )
        elif reg_info:
            source_url = reg_info.get("source_url")

        source_url_available = bool(
            source_url and str(source_url).strip().lower() not in {"none", "null", "unavailable", ""}
        )
        if not source_url_available:
            issues.append(f"Source URL unavailable for document '{doc_id}'.")

        # 4. Check supporting evidence overlap
        evidence_supported = False
        if selected_chunk:
            # Check against the matched chunk, or any chunk of the doc on same page
            candidate_chunks = (
                [c for c in matching_chunks if c.get("page_number") == cited_page]
                if cited_page is not None
                else matching_chunks
            ) or [selected_chunk]

            evidence_supported = any(
                _check_evidence_support(claim_sentence, c.get("content", ""))
                for c in candidate_chunks
            )
            if not evidence_supported:
                issues.append(
                    f"Cited text in '{doc_id}' does not sufficiently support claim."
                )

        is_valid = (
            doc_exists
            and page_exists
            and source_url_available
            and evidence_supported
        )

        meta = selected_chunk.get("metadata", {}) if selected_chunk else {}
        vc = ValidatedCitation(
            document_id=doc_id,
            page_number=cited_page,
            chunk_id=selected_chunk.get("chunk_id") if selected_chunk else None,
            source_url=str(source_url) if source_url else None,
            authority=(
                (selected_chunk.get("authority") if selected_chunk else None)
                or reg_info.get("authority")
            ),
            title=meta.get("title") or reg_info.get("title"),
            issued_date=(
                (selected_chunk.get("issued_date") if selected_chunk else None)
                or reg_info.get("issued_date")
            ),
            effective_date=(
                (selected_chunk.get("effective_date") if selected_chunk else None)
                or reg_info.get("effective_date")
            ),
            excerpt=(selected_chunk.get("content", "")[:240] if selected_chunk else ""),
            doc_exists=doc_exists,
            page_exists=page_exists,
            source_url_available=source_url_available,
            evidence_supports_answer=evidence_supported,
            valid=is_valid,
            issues=issues,
        )

        if is_valid:
            report.verified_citations.append(vc)
        else:
            report.invalid_citations.append(vc)

    report.all_valid = (
        len(report.verified_citations) > 0
        and len(report.invalid_citations) == 0
    )

    return report
