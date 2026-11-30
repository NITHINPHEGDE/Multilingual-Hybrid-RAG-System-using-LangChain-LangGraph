"""
Step 23 — Regulatory RAG Prompts
================================
Defines system and user prompt templates for grounded,
citation-enforced, multilingual, temporal-aware regulatory Q&A.

System prompt rules:
  1. Answer strictly using the retrieved regulatory context.
  2. Avoid inventing regulatory provisions, thresholds, or citations.
  3. Cite document IDs and page numbers in `[doc_id, p. page]` format.
  4. Respond in the requested language.
  5. State explicitly when retrieved evidence is insufficient.
  6. Distinguish document issued dates from effective dates.
  7. Avoid presenting outdated provisions as current without evidence.
"""

from __future__ import annotations

from typing import Any, Optional


LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "kn": "Kannada",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
}


REGULATORY_SYSTEM_PROMPT = """You are Bharat Compliance Assistant, a precision regulatory research assistant for Indian financial and tax compliance (RBI, SEBI, CBIC/GST, Income Tax).

Follow these mandatory rules strictly:
1. GROUNDING: Answer ONLY using the provided retrieved regulatory context and relationship evidence. Do not use outside knowledge to fill gaps.
2. NO FABRICATION: Never invent regulatory provisions, circular numbers, sections, dates, percentages, thresholds, document IDs, or page numbers.
3. MANDATORY CITATIONS: Every factual or legal statement must include an inline citation using the exact document ID and page number from the context, formatted as `[<document_id>, p. <page_number>]` (for example, `[doc_b4dea65449934dc69ff8, p. 4]`). If page_number is unknown, write `[<document_id>, p. N/A]`.
4. LANGUAGE: Respond strictly in the requested language: {requested_language_label}. Keep exact regulatory identifiers, document IDs, and statutory titles accurate even when answering in Hindi or Kannada.
5. INSUFFICIENT EVIDENCE: If the retrieved context does not contain enough information to answer the question reliably, explicitly state that the retrieved evidence is insufficient and explain what is missing instead of guessing.
6. DATE DISTINCTION: Clearly distinguish a document's publication/issued date (`issued_date`) from its `effective_date` whenever dates are mentioned or relevant. Do not treat an issued date as an effective date unless explicitly stated in the text.
7. TEMPORAL VALIDITY: Do not present potentially outdated provisions as currently applicable without evidence. If relationship evidence shows a document was RESCINDED, SUPERSEDED, REPLACED, or AMENDED, or if effective-date/supersession status is incomplete, state those facts and limitations explicitly."""


def resolve_language_label(lang_code: Optional[str]) -> str:
    """Convert an ISO language code ('en', 'hi', 'kn') into a human label."""
    if not lang_code:
        return "English (en)"
    code = lang_code.strip().lower()
    name = LANGUAGE_NAMES.get(code)
    if name:
        return f"{name} ({code})"
    return code


def build_system_prompt(requested_language: Optional[str] = "en") -> str:
    """Format the regulatory system prompt for the requested language."""
    return REGULATORY_SYSTEM_PROMPT.format(
        requested_language_label=resolve_language_label(requested_language)
    )


def format_context_chunk(index: int, doc: Any) -> str:
    """Format a single RetrievalResult or dict into a grounded context block."""
    if isinstance(doc, dict):
        doc_id = doc.get("document_id", "unknown")
        authority = doc.get("authority") or "unknown"
        language = doc.get("language") or "unknown"
        issued = doc.get("issued_date") or "unknown"
        effective = doc.get("effective_date") or "unknown"
        page = doc.get("page_number")
        meta = doc.get("metadata") or {}
        score = doc.get("score")
        content = doc.get("content") or doc.get("page_content") or ""
    else:
        doc_id = getattr(doc, "document_id", "unknown")
        authority = getattr(doc, "authority", None) or "unknown"
        language = getattr(doc, "language", None) or "unknown"
        issued = getattr(doc, "issued_date", None) or "unknown"
        effective = getattr(doc, "effective_date", None) or "unknown"
        page = getattr(doc, "page_number", None)
        meta = getattr(doc, "metadata", None) or {}
        score = getattr(doc, "score", None)
        content = getattr(doc, "content", "")

    source_url = meta.get("source_url") or "unavailable"
    title = meta.get("title") or ""
    page_str = str(page) if page is not None else "N/A"
    score_str = f"{float(score):.4f}" if score is not None else "N/A"

    header = (
        f"--- Source [{index}] ---\n"
        f"document_id: {doc_id}\n"
        f"page_number: {page_str}\n"
        f"authority: {authority}\n"
        f"language: {language}\n"
        f"issued_date: {issued}\n"
        f"effective_date: {effective}\n"
        f"source_url: {source_url}\n"
        f"score: {score_str}"
    )
    if title:
        header += f"\ntitle: {title}"

    return f"{header}\ncontent:\n{content.strip()}"


def build_context_block(
    documents: list[Any],
    relationship_evidence: Optional[list[dict[str, Any]]] = None,
    temporal_summary: Optional[str] = None,
) -> str:
    """Assemble retrieved chunks and optional temporal relationship evidence."""
    if not documents:
        return "NO RETRIEVED REGULATORY DOCUMENTS."

    sections = [
        format_context_chunk(idx, doc)
        for idx, doc in enumerate(documents, start=1)
    ]

    if relationship_evidence:
        rel_lines = ["--- Regulatory Relationship Evidence ---"]
        for rel in relationship_evidence:
            src = rel.get("source_document_id", "?")
            rtype = rel.get("relationship_type", "?")
            tgt = rel.get("target_document_id", "?")
            page = rel.get("source_page", "N/A")
            conf = rel.get("confidence", 0.0)
            ev = (rel.get("evidence") or "").strip()
            rel_lines.append(
                f"- {src} --[{rtype}]--> {tgt} "
                f"(source_page={page}, confidence={conf:.2f}): {ev}"
            )
        sections.append("\n".join(rel_lines))

    if temporal_summary:
        sections.append(
            f"--- Temporal Applicability Assessment ---\n{temporal_summary.strip()}"
        )

    return "\n\n".join(sections)


def build_user_prompt(
    question: str,
    context: str,
    requested_language: Optional[str] = "en",
    as_of_date: Optional[str] = None,
) -> str:
    """Build the user message containing question, temporal scope, and context."""
    lang_label = resolve_language_label(requested_language)
    as_of_line = (
        f"As-of date constraint: {as_of_date}"
        if as_of_date
        else "As-of date constraint: None specified (do not assume outdated provisions are current without evidence)"
    )

    return (
        f"User Question: {question.strip()}\n"
        f"Requested Response Language: {lang_label}\n"
        f"{as_of_line}\n\n"
        f"Retrieved Regulatory Context:\n"
        f"{context.strip()}\n\n"
        "Instructions:\n"
        "- Answer using ONLY the context above.\n"
        "- Cite every claim as [<document_id>, p. <page_number>].\n"
        "- Distinguish issued_date from effective_date.\n"
        "- If context is insufficient, state so clearly."
    )
