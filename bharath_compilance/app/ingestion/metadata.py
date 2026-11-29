import sqlite3

from pathlib import Path


REGISTRY_DB = Path("data/registry/documents.db")


def normalize_path(path):
    """Normalize paths for comparison."""

    return str(Path(path).resolve()).lower()


def get_document_metadata(pdf_path: str) -> dict:
    """
    Retrieve document metadata from the SQLite registry.
    """

    if not REGISTRY_DB.exists():
        raise FileNotFoundError(
            f"Registry not found: {REGISTRY_DB}"
        )

    target_path = normalize_path(pdf_path)

    with sqlite3.connect(REGISTRY_DB) as conn:

        cursor = conn.execute(
            "SELECT * FROM documents"
        )

        columns = [
            column[0]
            for column in cursor.description
        ]

        for row in cursor.fetchall():

            record = dict(zip(columns, row))

            registered_path = record.get("local_path")

            if not registered_path:
                continue

            if normalize_path(registered_path) == target_path:

                return {
                    "document_id": record.get("document_id"),
                    "authority": record.get("authority"),
                    "title": record.get("title"),
                    "document_type": record.get("document_type"),
                    "issued_date": record.get("issued_date"),
                    "effective_date": record.get("effective_date"),
                    "language": record.get("language") or "unknown",
                    "source_url": record.get("source_url"),
                    "file_checksum": record.get("file_checksum"),
                    "source_filename": Path(pdf_path).name,
                    "source_path": str(Path(pdf_path).resolve()),
                }

    raise ValueError(
        f"Document not found in registry: {pdf_path}"
    )


def attach_metadata(documents, pdf_path: str):
    """
    Attach registry metadata to every extracted page.
    """

    registry_metadata = get_document_metadata(pdf_path)

    for document in documents:

        document.metadata.update(registry_metadata)

        # Preserve the individual page number.
        document.metadata["page_number"] = (
            document.metadata.get("page_number")
            or document.metadata.get("page", 0) + 1
        )

    return documents