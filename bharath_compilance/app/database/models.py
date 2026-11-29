import uuid

from datetime import date
from typing import Any

from sqlalchemy import (
    Date,
    Index,
    Integer,
    String,
    Text,
    text,
)

from sqlalchemy.dialects.postgresql import JSONB, UUID

from sqlalchemy.orm import Mapped, mapped_column

from pgvector.sqlalchemy import Vector

from app.database.connection import Base


# ==========================================================
# CHUNK MODEL
# ==========================================================

class Chunk(Base):

    __tablename__ = "chunks"

    __table_args__ = (

        Index(
            "ix_chunks_document_id",
            "document_id",
        ),

        Index(
            "ix_chunks_authority",
            "authority",
        ),

        Index(
            "ix_chunks_language",
            "language",
        ),

    )

    # ------------------------------------------------------
    # UNIQUE CHUNK IDENTIFIER
    # ------------------------------------------------------

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    # ------------------------------------------------------
    # PARENT DOCUMENT
    # ------------------------------------------------------

    document_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    # ------------------------------------------------------
    # CHUNK CONTENT
    # ------------------------------------------------------

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # ------------------------------------------------------
    # VECTOR EMBEDDING
    # BGE-M3 = 1024 dimensions
    # ------------------------------------------------------

    embedding: Mapped[list[float]] = mapped_column(
        Vector(1024),
        nullable=False,
    )

    # ------------------------------------------------------
    # REGULATORY AUTHORITY
    # RBI, SEBI, CBIC, INCOME_TAX
    # ------------------------------------------------------

    authority: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    # ------------------------------------------------------
    # DOCUMENT LANGUAGE
    # ------------------------------------------------------

    language: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
    )

    # ------------------------------------------------------
    # ISSUE DATE
    # ------------------------------------------------------

    issued_date: Mapped[date | None] = mapped_column(
        Date,
        nullable=True,
    )

    # ------------------------------------------------------
    # EFFECTIVE DATE
    # ------------------------------------------------------

    effective_date: Mapped[date | None] = mapped_column(
        Date,
        nullable=True,
    )

    # ------------------------------------------------------
    # ORIGINAL PDF PAGE NUMBER
    # ------------------------------------------------------

    page_number: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    # ------------------------------------------------------
    # ADDITIONAL METADATA
    # PostgreSQL JSONB
    # ------------------------------------------------------

    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    def __repr__(self):

        return (
            f"<Chunk("
            f"id={self.id}, "
            f"document_id={self.document_id}, "
            f"authority={self.authority}, "
            f"page_number={self.page_number}"
            f")>"
        )