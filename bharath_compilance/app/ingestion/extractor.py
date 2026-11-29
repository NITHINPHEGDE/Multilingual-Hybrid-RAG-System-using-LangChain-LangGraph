import csv
import sqlite3

from pathlib import Path
from datetime import datetime, timezone

from app.ingestion.loader import load_pdf


REGISTRY_DB = Path("data/registry/documents.db")

FAILURE_LOG = Path(
    "data/registry/extraction_failures.csv"
)

MIN_PAGE_CHARS = 30
MIN_TOTAL_CHARS = 50
MIN_MEANINGFUL_PAGE_RATIO = 0.10


def is_meaningful_text(text: str) -> bool:
    """Check whether a page contains sufficient readable text."""

    meaningful_chars = sum(
        char.isalnum() for char in text
    )

    return meaningful_chars >= MIN_PAGE_CHARS


def update_extraction_status(document_id, status):
    """Update extraction status in SQLite."""

    if not document_id or not REGISTRY_DB.exists():
        return

    with sqlite3.connect(REGISTRY_DB) as conn:

        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(documents)"
            )
        }

        if "extraction_status" not in columns:
            return

        conn.execute(
            """
            UPDATE documents
            SET extraction_status = ?
            WHERE document_id = ?
            """,
            (status, document_id),
        )


def record_failure(pdf_path, document_id, error):
    """Record extraction failures in CSV."""

    FAILURE_LOG.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    file_exists = FAILURE_LOG.exists()

    with open(
        FAILURE_LOG,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "document_id",
                "file_path",
                "status",
                "error",
                "timestamp",
            ])

        writer.writerow([
            document_id,
            str(pdf_path),
            "extraction_failed",
            str(error),
            datetime.now(timezone.utc).isoformat(),
        ])


def extract_and_validate(pdf_path: str):
    """
    Load PDF pages and validate extracted text.

    OCR is intentionally disabled.
    Scanned PDFs without extractable text fail validation.
    """

    documents = []
    document_id = None

    try:
        # Load PDF pages.
        documents = load_pdf(pdf_path)

        if not documents:
            raise ValueError("PDF contains no pages.")

        total_pages = len(documents)
        meaningful_pages = 0
        total_chars = 0

        for document in documents:

            text = document.page_content.strip()

            char_count = sum(
                char.isalnum() for char in text
            )

            total_chars += char_count

            if is_meaningful_text(text):
                meaningful_pages += 1

        meaningful_ratio = meaningful_pages / total_pages

        # Reject empty, nearly empty or scanned PDFs.
        if (
            meaningful_pages == 0
            or total_chars < MIN_TOTAL_CHARS
            or meaningful_ratio < MIN_MEANINGFUL_PAGE_RATIO
        ):
            raise ValueError(
                "Insufficient extractable text. "
                "PDF may be scanned, empty or nearly empty. "
                "OCR is disabled."
            )

        return {
            "status": "extracted",
            "documents": documents,
            "total_pages": total_pages,
            "meaningful_pages": meaningful_pages,
            "error": None,
        }

    except Exception as error:

        record_failure(
            pdf_path,
            document_id,
            error
        )

        return {
            "status": "extraction_failed",
            "documents": [],
            "total_pages": len(documents),
            "meaningful_pages": 0,
            "error": str(error),
        }