import argparse
import json
import sqlite3

from pathlib import Path

from app.ingestion.extractor import extract_and_validate
from app.ingestion.metadata import (
    get_document_metadata,
    attach_metadata,
)
from app.ingestion.chunker import chunk_documents


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

REGISTRY_DB = PROJECT_ROOT / "data" / "registry" / "documents.db"

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "regulatory_chunks.jsonl"
)


def get_registered_pdfs(authority=None):
    """
    Retrieve registered PDF files from SQLite.
    Only documents with local PDF paths are processed.
    """

    if not REGISTRY_DB.exists():
        raise FileNotFoundError(
            f"Registry database not found: {REGISTRY_DB}"
        )

    with sqlite3.connect(REGISTRY_DB) as conn:

        query = """
            SELECT local_path, authority
            FROM documents
            WHERE local_path IS NOT NULL
        """

        params = []

        if authority:
            query += " AND LOWER(authority) = LOWER(?)"
            params.append(authority)

        query += " ORDER BY authority, local_path"

        rows = conn.execute(query, params).fetchall()

    pdf_paths = []

    for local_path, doc_authority in rows:

        path = Path(local_path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        if path.suffix.lower() == ".pdf":
            pdf_paths.append((path, doc_authority))

    return pdf_paths


def update_extraction_status(document_id, status):
    """Update extraction status in the registry."""

    if not document_id:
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


def process_pdf(pdf_path):
    """
    Complete ingestion process for one PDF.
    """

    print(f"\nProcessing: {pdf_path.name}")

    try:
        # Step 1: Retrieve original registry metadata.
        registry_metadata = get_document_metadata(str(pdf_path))

        document_id = registry_metadata.get("document_id")

        # Step 2: Load PDF and validate extracted text.
        result = extract_and_validate(str(pdf_path))

        if result["status"] != "extracted":

            update_extraction_status(
                document_id,
                "extraction_failed",
            )

            print(f"FAILED: {result['error']}")

            return []

        # Step 3: Attach registry metadata to each page.
        documents = attach_metadata(
            result["documents"],
            str(pdf_path),
        )

        # Step 4: Split validated documents into chunks.
        chunks = chunk_documents(documents)

        update_extraction_status(
            document_id,
            "extracted",
        )

        print(f"Document ID: {document_id}")
        print(f"Pages: {result['total_pages']}")
        print(f"Meaningful pages: {result['meaningful_pages']}")
        print(f"Chunks generated: {len(chunks)}")

        return chunks

    except Exception as error:

        print(f"ERROR: {error}")

        return []


def run_ingestion(authority=None, limit=None):
    """
    Process registered PDFs and save regulatory chunks.
    """

    pdf_files = get_registered_pdfs(authority)

    if limit:
        pdf_files = pdf_files[:limit]

    total_files = len(pdf_files)

    print("\n========== INGESTION STARTED ==========")
    print(f"PDF files selected: {total_files}")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_files = 0
    failed_files = 0
    total_chunks = 0

    # Write chunks incrementally instead of keeping everything in memory.
    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as output:

        for index, (pdf_path, doc_authority) in enumerate(
            pdf_files,
            start=1,
        ):

            print(f"\n[{index}/{total_files}] Authority: {doc_authority}")

            if not pdf_path.exists():

                print(f"MISSING FILE: {pdf_path}")
                failed_files += 1
                continue

            chunks = process_pdf(pdf_path)

            if not chunks:
                failed_files += 1
                continue

            for chunk in chunks:

                record = {
                    "page_content": chunk.page_content,
                    "metadata": chunk.metadata,
                }

                output.write(
                    json.dumps(record, ensure_ascii=False, default=str)
                    + "\n"
                )

            processed_files += 1
            total_chunks += len(chunks)

    print("\n========== INGESTION SUMMARY ==========")
    print(f"Total PDFs selected: {total_files}")
    print(f"Successfully processed: {processed_files}")
    print(f"Failed or skipped: {failed_files}")
    print(f"Total chunks generated: {total_chunks}")
    print(f"Output file: {OUTPUT_FILE}")
    print("=======================================")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Bharat Compliance PDF ingestion pipeline"
    )

    parser.add_argument(
        "--authority",
        type=str,
        help="Process only one authority, e.g. RBI or SEBI",
    )

    parser.add_argument(
        "--limit",
        type=int,
        help="Limit the number of PDFs processed",
    )

    args = parser.parse_args()

    run_ingestion(
        authority=args.authority,
        limit=args.limit,
    )