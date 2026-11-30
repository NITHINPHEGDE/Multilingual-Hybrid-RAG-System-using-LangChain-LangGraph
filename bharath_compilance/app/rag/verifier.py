"""
Step 28 — Answer Verification
==============================
Checks whether a generated regulatory answer is sufficiently
supported by retrieved evidence and verified citations.

Outcomes:
  - "valid"        : Answer is grounded, cited, and supported.
  - "retry"        : Evidence or citation grounding is weak and we
                     have not retried retrieval yet.
  - "insufficient" : Retry already attempted (or zero evidence),
                     so return an explicit insufficient-evidence answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from app.rag.citations import CitationValidationReport, validate_citations


INSUFFICIENT_PHRASES = (
    "insufficient",
    "not enough evidence",
    "cannot verify",
    "not found in the retrieved",
    "no relevant",
    "पर्याप्त जानकारी नहीं",
    "अपर्याप्त",
    "ಸಾಕಷ್ಟು ಮಾಹಿತಿ ಇಲ್ಲ",
    "ಸಾಕಷ್ಟು ಪುರಾವೆ ಇಲ್ಲ",
)

INSUFFICIENT_TEMPLATES: dict[str, str] = {
    "en": (
        "Insufficient regulatory evidence: The retrieved documents do not contain "
        "enough verified information to answer this query reliably.\n"
        "Reason: {reason}"
    ),
    "hi": (
        "अपर्याप्त विनियामक साक्ष्य: इस प्रश्न का विश्वसनीय उत्तर देने के लिए "
        "पुनर्प्राप्त दस्तावेज़ों में पर्याप्त सत्यापित जानकारी उपलब्ध नहीं है।\n"
        "कारण: {reason}"
    ),
    "kn": (
        "ಅಸಮರ್ಪಕ ನಿಯಂತ್ರಕ ಪುರಾವೆ: ಈ ಪ್ರಶ್ನೆಗೆ ವಿಶ್ವಾಸಾರ್ಹವಾಗಿ ಉತ್ತರಿಸಲು "
        "ಪಡೆದ ದಾಖಲೆಗಳಲ್ಲಿ ಸಾಕಷ್ಟು ಪರಿಶೀಲಿಸಿದ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ.\n"
        "ಕಾರಣ: {reason}"
    ),
}


@dataclass
class VerificationResult:
    """Result of evaluating answer faithfulness and evidence sufficiency."""

    status: str                         # "valid" | "retry" | "insufficient"
    reason: str
    supported_ratio: float = 0.0
    verified_citation_count: int = 0
    invalid_citation_count: int = 0
    warnings: list[str] = field(default_factory=list)


def is_abstention_answer(answer: str) -> bool:
    """Return True if the LLM itself explicitly abstained due to low evidence."""
    lower = (answer or "").lower()
    return any(phrase in lower for phrase in INSUFFICIENT_PHRASES)


def build_insufficient_response(
    question: str,
    requested_language: Optional[str] = "en",
    reason: str = "No sufficiently grounded regulatory chunks were found.",
) -> str:
    """Build an explicit insufficient-evidence message in the requested language."""
    lang = (requested_language or "en").strip().lower()
    template = INSUFFICIENT_TEMPLATES.get(lang, INSUFFICIENT_TEMPLATES["en"])
    return template.format(reason=reason)


def _compute_grounding_ratio(answer: str, documents: list[Any]) -> float:
    """
    Estimate the fraction of informative non-citation tokens in *answer*
    that appear in the combined retrieved document contents.
    """
    if not answer or not documents:
        return 0.0

    # Strip `[doc_xxx, p. y]` tags before measuring content grounding
    cleaned = re.sub(r"\[doc_[a-zA-Z0-9_-]+[^\]]*\]", " ", answer)
    answer_tokens = {
        t for t in re.findall(r"[\w\u0900-\u097F\u0C80-\u0CFF]{3,}", cleaned.lower())
        if not t.startswith("doc_")
    }
    if not answer_tokens:
        return 0.0

    corpus_text = " ".join(
        (d.get("content", "") if isinstance(d, dict) else getattr(d, "content", ""))
        for d in documents
    ).lower()
    corpus_tokens = set(
        re.findall(r"[\w\u0900-\u097F\u0C80-\u0CFF]{3,}", corpus_text)
    )

    # For cross-lingual responses (e.g. English docs -> Hindi/Kannada answer),
    # pure token overlap across scripts can be low even when citations pass.
    # Measure ASCII regulatory/identifier overlap separately if answer is non-ASCII.
    non_ascii = sum(1 for ch in cleaned if ord(ch) > 127)
    if non_ascii > len(cleaned) * 0.25:
        ascii_ans = {
            t for t in re.findall(r"[a-z0-9]{2,}", cleaned.lower())
            if not t.startswith("doc_")
        }
        if not ascii_ans:
            # Pure non-ASCII cross-lingual answer: rely on citation validation
            return 0.5
        return len(ascii_ans & corpus_tokens) / len(ascii_ans)

    return len(answer_tokens & corpus_tokens) / len(answer_tokens)


class AnswerVerifier:
    """
    Verifies whether the LLM response is adequately supported by retrieved
    regulatory chunks and verified citations.
    """

    def __init__(
        self,
        min_grounding_ratio: float = 0.25,
        require_verified_citation: bool = True,
    ):
        self.min_grounding_ratio = min_grounding_ratio
        self.require_verified_citation = require_verified_citation

    def verify(
        self,
        question: str,
        answer: str,
        retrieved_documents: list[Any],
        citation_report: Optional[CitationValidationReport] = None,
        retry_count: int = 0,
    ) -> VerificationResult:
        """
        Evaluate evidence sufficiency and return `"valid"`, `"retry"`, or `"insufficient"`.
        """
        docs = retrieved_documents or []
        warnings: list[str] = []

        if not docs:
            status = "retry" if retry_count < 1 else "insufficient"
            return VerificationResult(
                status=status,
                reason="No regulatory documents were retrieved for this query.",
                supported_ratio=0.0,
            )

        if not answer or not answer.strip():
            status = "retry" if retry_count < 1 else "insufficient"
            return VerificationResult(
                status=status,
                reason="Generated answer was empty.",
                supported_ratio=0.0,
            )

        if citation_report is None:
            citation_report = validate_citations(answer, docs)

        verified_cnt = len(citation_report.verified_citations)
        invalid_cnt = len(citation_report.invalid_citations)
        grounding_ratio = _compute_grounding_ratio(answer, docs)

        if invalid_cnt > 0:
            for inv in citation_report.invalid_citations:
                warnings.extend(inv.issues)

        # If LLM explicitly abstained, verify whether retry might help
        if is_abstention_answer(answer):
            if retry_count < 1:
                return VerificationResult(
                    status="retry",
                    reason="Initial retrieval yielded insufficient evidence; retrying once with expanded retrieval.",
                    supported_ratio=grounding_ratio,
                    verified_citation_count=verified_cnt,
                    invalid_citation_count=invalid_cnt,
                    warnings=warnings,
                )
            return VerificationResult(
                status="insufficient",
                reason="Retrieved evidence remains insufficient after retry.",
                supported_ratio=grounding_ratio,
                verified_citation_count=verified_cnt,
                invalid_citation_count=invalid_cnt,
                warnings=warnings,
            )

        # Enforce at least one verified citation
        if self.require_verified_citation and verified_cnt == 0:
            status = "retry" if retry_count < 1 else "insufficient"
            return VerificationResult(
                status=status,
                reason="Answer lacked valid, verifiable citations backed by retrieved chunks.",
                supported_ratio=grounding_ratio,
                verified_citation_count=verified_cnt,
                invalid_citation_count=invalid_cnt,
                warnings=warnings,
            )

        # Check overall lexical grounding
        if grounding_ratio < self.min_grounding_ratio:
            status = "retry" if retry_count < 1 else "insufficient"
            return VerificationResult(
                status=status,
                reason=(
                    f"Answer grounding overlap ({grounding_ratio:.2f}) is below "
                    f"minimum threshold ({self.min_grounding_ratio:.2f})."
                ),
                supported_ratio=grounding_ratio,
                verified_citation_count=verified_cnt,
                invalid_citation_count=invalid_cnt,
                warnings=warnings,
            )

        return VerificationResult(
            status="valid",
            reason="Answer is grounded in retrieved documents with verified citations.",
            supported_ratio=grounding_ratio,
            verified_citation_count=verified_cnt,
            invalid_citation_count=invalid_cnt,
            warnings=warnings,
        )
