"""
Step 29 — Regulatory Relationship Storage
==========================================
Defines the PostgreSQL `document_relationships` table and helpers for
storing, querying, and extracting regulatory document relationships.

Table schema (`document_relationships`):
  - id                 : UUID (primary key)
  - source_document_id : Newer/source document ID
  - target_document_id : Referenced/affected document ID
  - relationship_type  : AMENDS | SUPERSEDES | RESCINDS | REPLACES | REFERENCES | CLARIFIES
  - evidence           : Supporting text excerpt
  - confidence         : Confidence score (0.0 – 1.0)
  - source_page        : Evidence page number in source document

CLI:
  python -m app.graph.relationships --init
  python -m app.graph.relationships --extract --limit 500
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import Float, Index, Integer, String, Text, UniqueConstraint, or_, select
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.database.connection import Base, SessionLocal, engine


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DB = PROJECT_ROOT / "data" / "registry" / "documents.db"

RELATIONSHIP_TYPES: tuple[str, ...] = (
    "AMENDS",
    "SUPERSEDES",
    "RESCINDS",
    "REPLACES",
    "REFERENCES",
    "CLARIFIES",
)
RELATIONSHIP_TYPE_SET: set[str] = set(RELATIONSHIP_TYPES)


# ==========================================================
# ORM MODEL
# ==========================================================

class DocumentRelationship(Base):
    """Directed regulatory relationship between two documents."""

    __tablename__ = "document_relationships"

    __table_args__ = (
        Index("ix_doc_rel_source", "source_document_id"),
        Index("ix_doc_rel_target", "target_document_id"),
        Index("ix_doc_rel_type", "relationship_type"),
        UniqueConstraint(
            "source_document_id",
            "target_document_id",
            "relationship_type",
            "source_page",
            name="uq_doc_rel_edge_page",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    source_document_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    target_document_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    relationship_type: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    evidence: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
    )

    confidence: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.7,
    )

    source_page: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "source_document_id": self.source_document_id,
            "target_document_id": self.target_document_id,
            "relationship_type": self.relationship_type,
            "evidence": self.evidence,
            "confidence": float(self.confidence),
            "source_page": self.source_page,
        }


# ==========================================================
# TABLE INITIALISATION & CRUD
# ==========================================================

def init_relationships_table() -> None:
    """Create the `document_relationships` table if it does not exist."""
    DocumentRelationship.__table__.create(bind=engine, checkfirst=True)


def validate_relationship_type(relationship_type: str) -> str:
    """Normalize and validate relationship_type against allowed enum values."""
    normalized = relationship_type.strip().upper()
    if normalized not in RELATIONSHIP_TYPE_SET:
        raise ValueError(
            f"Unsupported relationship_type '{relationship_type}'. "
            f"Expected one of {RELATIONSHIP_TYPES}."
        )
    return normalized


def add_relationship(
    source_document_id: str,
    target_document_id: str,
    relationship_type: str,
    evidence: str = "",
    confidence: float = 0.8,
    source_page: Optional[int] = None,
    db: Optional[Session] = None,
) -> DocumentRelationship:
    """Insert or return an existing regulatory relationship edge."""
    rtype = validate_relationship_type(relationship_type)
    conf = max(0.0, min(1.0, float(confidence)))

    owns_session = db is None
    session = db or SessionLocal()
    try:
        stmt = select(DocumentRelationship).where(
            DocumentRelationship.source_document_id == source_document_id,
            DocumentRelationship.target_document_id == target_document_id,
            DocumentRelationship.relationship_type == rtype,
            DocumentRelationship.source_page == source_page,
        )
        existing = session.scalar(stmt)
        if existing is not None:
            return existing

        rel = DocumentRelationship(
            source_document_id=source_document_id,
            target_document_id=target_document_id,
            relationship_type=rtype,
            evidence=evidence.strip(),
            confidence=conf,
            source_page=source_page,
        )
        session.add(rel)
        if owns_session:
            session.commit()
            session.refresh(rel)
        else:
            session.flush()
        return rel
    except Exception:
        if owns_session:
            session.rollback()
        raise
    finally:
        if owns_session:
            session.close()


def get_relationships_for_document(
    document_id: str,
    relationship_type: Optional[str] = None,
    db: Optional[Session] = None,
) -> list[dict[str, Any]]:
    """
    Fetch all incoming and outgoing relationships for *document_id*.
    """
    owns_session = db is None
    session = db or SessionLocal()
    try:
        stmt = select(DocumentRelationship).where(
            or_(
                DocumentRelationship.source_document_id == document_id,
                DocumentRelationship.target_document_id == document_id,
            )
        )
        if relationship_type:
            rtype = validate_relationship_type(relationship_type)
            stmt = stmt.where(DocumentRelationship.relationship_type == rtype)

        stmt = stmt.order_by(DocumentRelationship.confidence.desc())
        rows = session.scalars(stmt).all()
        return [r.to_dict() for r in rows]
    finally:
        if owns_session:
            session.close()


# ==========================================================
# RULE-BASED RELATIONSHIP EXTRACTION FROM CORPUS CHUNKS
# ==========================================================

_RELATIONSHIP_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    (
        "SUPERSEDES",
        re.compile(
            r"\b(?:in\s+supersession\s+of|supersedes?|superseded\s+by)\b",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "RESCINDS",
        re.compile(
            r"\b(?:rescinds?|rescinded|withdrawn\s+with\s+effect|stands?\s+repealed)\b",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "REPLACES",
        re.compile(
            r"\b(?:replaces?|replaced\s+by|in\s+substitution\s+of|substituted\s+by)\b",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "AMENDS",
        re.compile(
            r"\b(?:amends?|amended\s+by|amendment\s+to|further\s+to\s+amend)\b",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "CLARIFIES",
        re.compile(
            r"\b(?:clarifies?|clarification\s+(?:on|regarding|to)|in\s+clarification\s+of)\b",
            re.IGNORECASE,
        ),
        0.80,
    ),
    (
        "REFERENCES",
        re.compile(
            r"\b(?:in\s+terms\s+of|read\s+with|attention\s+is\s+invited\s+to|reference\s+is\s+invited\s+to)\b",
            re.IGNORECASE,
        ),
        0.70,
    ),
]

_REF_ENTITY_RE = re.compile(
    r"(?:"
    r"SEBI\s*\([^)]{5,80}\)\s*Regulations?,?\s*\d{4}"
    r"|Reserve\s+Bank\s+of\s+India\s*\([^)]{5,80}\)\s*Directions?,?\s*\d{4}"
    r"|Master\s+(?:Circular|Direction)\s+(?:No\.?\s*)?[A-Z0-9./-]{3,40}"
    r"|(?:Central|Integrated|Union\s+Territory)\s+Goods\s+and\s+Services\s+Tax\s+Act,?\s*\d{4}"
    r"|Companies\s+Act,?\s*\d{4}"
    r"|Securities\s+and\s+Exchange\s+Board\s+of\s+India\s+Act,?\s*1992"
    r"|CENVAT\s+Credit\s+Rules,?\s*\d{4}"
    r"|doc_[a-zA-Z0-9]{8,}"
    r")",
    re.IGNORECASE,
)


def _load_title_lookup() -> list[tuple[str, str]]:
    """Load `(document_id, normalized_title_or_filename)` pairs from registry."""
    if not REGISTRY_DB.exists():
        return []
    entries: list[tuple[str, str]] = []
    with sqlite3.connect(REGISTRY_DB) as conn:
        rows = conn.execute(
            "SELECT document_id, title, local_path FROM documents"
        ).fetchall()
        for did, title, local_path in rows:
            if not did:
                continue
            combined = f"{title or ''} {Path(local_path).stem if local_path else ''}".lower()
            entries.append((str(did), combined))
    return entries


def _match_target_document(
    reference_phrase: str,
    source_doc_id: str,
    title_lookup: list[tuple[str, str]],
) -> Optional[str]:
    """Resolve an extracted reference phrase to a known registry document_id."""
    ref_lower = reference_phrase.strip().lower()
    if ref_lower.startswith("doc_"):
        return ref_lower if ref_lower != source_doc_id.lower() else None

    tokens = [
        t for t in re.findall(r"[a-z0-9]{3,}", ref_lower)
        if t not in {"act", "rules", "regulations", "directions", "circular", "master", "the", "and", "india"}
    ]
    if len(tokens) < 2:
        return None

    best_id: Optional[str] = None
    best_hits = 0
    for did, haystack in title_lookup:
        if did == source_doc_id:
            continue
        hits = sum(1 for tok in tokens if tok in haystack)
        if hits > best_hits and hits >= max(2, len(tokens) // 2):
            best_hits = hits
            best_id = did
    return best_id


def extract_relationships_from_chunks(
    limit: Optional[int] = None,
    db: Optional[Session] = None,
) -> int:
    """
    Scan ingested `chunks` in PostgreSQL to populate `document_relationships`.
    Returns the number of new relationship edges created.
    """
    from app.database.models import Chunk

    init_relationships_table()
    title_lookup = _load_title_lookup()

    owns_session = db is None
    session = db or SessionLocal()
    created = 0

    try:
        stmt = select(Chunk.document_id, Chunk.page_number, Chunk.content)
        if limit:
            stmt = stmt.limit(limit)

        rows = session.execute(stmt).all()
        seen_edges: set[tuple[str, str, str, Optional[int]]] = set()

        for doc_id, page_number, content in rows:
            if not content:
                continue

            sentences = re.split(r"(?<=[.!?])\s+|\n+", content)
            for sentence in sentences:
                if len(sentence) < 20:
                    continue

                matched_type: Optional[str] = None
                confidence = 0.7
                for rtype, pattern, conf in _RELATIONSHIP_PATTERNS:
                    if pattern.search(sentence):
                        matched_type = rtype
                        confidence = conf
                        break

                if not matched_type:
                    continue

                refs = _REF_ENTITY_RE.findall(sentence)
                for ref in refs:
                    target_id = _match_target_document(ref, doc_id, title_lookup)
                    if not target_id:
                        continue
                    edge_key = (doc_id, target_id, matched_type, page_number)
                    if edge_key in seen_edges:
                        continue
                    seen_edges.add(edge_key)

                    existing = session.scalar(
                        select(DocumentRelationship).where(
                            DocumentRelationship.source_document_id == doc_id,
                            DocumentRelationship.target_document_id == target_id,
                            DocumentRelationship.relationship_type == matched_type,
                            DocumentRelationship.source_page == page_number,
                        )
                    )
                    if existing is None:
                        session.add(
                            DocumentRelationship(
                                source_document_id=doc_id,
                                target_document_id=target_id,
                                relationship_type=matched_type,
                                evidence=sentence[:500].strip(),
                                confidence=confidence,
                                source_page=page_number,
                            )
                        )
                        created += 1

        if owns_session:
            session.commit()
        else:
            session.flush()
        return created
    except Exception:
        if owns_session:
            session.rollback()
        raise
    finally:
        if owns_session:
            session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regulatory relationship table management")
    parser.add_argument("--init", action="store_true", help="Create document_relationships table")
    parser.add_argument("--extract", action="store_true", help="Extract relationships from DB chunks")
    parser.add_argument("--limit", type=int, default=None, help="Limit chunks scanned")
    args = parser.parse_args()

    if args.init:
        init_relationships_table()
        print("document_relationships table initialized.")
    if args.extract:
        count = extract_relationships_from_chunks(limit=args.limit)
        print(f"Extracted {count} new document relationship(s).")
