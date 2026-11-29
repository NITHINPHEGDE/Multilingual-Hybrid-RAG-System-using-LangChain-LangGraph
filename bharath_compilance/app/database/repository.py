import json
import uuid
import time

from pathlib import Path
from datetime import date, datetime
from typing import Optional

from sqlalchemy import select, func
from sqlalchemy.dialects.postgresql import insert as pg_insert

from pgvector.sqlalchemy import Vector

from app.database.connection import SessionLocal
from app.database.models import Chunk


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data/processed/embedded_chunks.jsonl"
)

EMBEDDING_DIMENSION = 1024

DEFAULT_BATCH_SIZE = 100


# ==========================================================
# METADATA HELPERS
# ==========================================================

def parse_date(value):

    if not value:
        return None

    try:
        return date.fromisoformat(str(value)[:10])

    except (ValueError, TypeError):
        return None


def parse_page_number(value):

    if value is None:
        return None

    try:
        return int(value)

    except (ValueError, TypeError):
        return None


# ==========================================================
# PREPARE CHUNK RECORD
# ==========================================================

def prepare_chunk(record: dict) -> dict:
    """
    Convert an embedded JSONL record into a database record.
    """

    metadata = record.get("metadata") or {}

    if not isinstance(metadata, dict):
        raise ValueError("Chunk metadata must be a dictionary.")

    content = record.get("page_content") or record.get("content")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Chunk content is missing.")

    embedding = record.get("embedding")

    if not isinstance(embedding, list):
        raise ValueError("Chunk embedding is missing.")

    if len(embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions, "
            f"received {len(embedding)}."
        )

    document_id = (
        metadata.get("document_id")
        or record.get("document_id")
    )

    if not document_id:
        raise ValueError(
            "document_id is missing. Cannot associate chunk "
            "with its parent document."
        )

    page_number = parse_page_number(
        metadata.get("page_number")
    )

    # Generate deterministic UUID.
    # Re-importing the same chunk will produce the same ID.
    chunk_index = metadata.get("chunk_index")

    identity = (
        f"{document_id}|"
        f"{page_number}|"
        f"{chunk_index}|"
        f"{content}"
    )

    chunk_id = uuid.uuid5(
        uuid.NAMESPACE_URL,
        identity
    )

    return {
        "id": chunk_id,
        "document_id": str(document_id),
        "content": content,
        "embedding": embedding,
        "authority": metadata.get("authority"),
        "language": metadata.get("language"),
        "issued_date": parse_date(
            metadata.get("issued_date")
        ),
        "effective_date": parse_date(
            metadata.get("effective_date")
        ),
        "page_number": page_number,
        "chunk_metadata": metadata,
    }


# ==========================================================
# BATCH INSERTION
# ==========================================================

def insert_chunks(
    records: list[dict],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[int, int]:
    """
    Insert chunks into PostgreSQL using pgvector.

    Duplicate chunk IDs are ignored.
    """

    inserted = 0
    duplicates = 0

    for start in range(0, len(records), batch_size):

        batch = records[start:start + batch_size]

        statement = (
            pg_insert(Chunk)
            .values(batch)
            .on_conflict_do_nothing(
                index_elements=["id"]
            )
        )

        with SessionLocal.begin() as session:

            result = session.execute(statement)

            batch_inserted = result.rowcount or 0

            inserted += batch_inserted
            duplicates += len(batch) - batch_inserted

        print(
            f"Inserted: {inserted} | "
            f"Duplicates: {duplicates}"
        )

    return inserted, duplicates


# ==========================================================
# IMPORT EMBEDDINGS FROM JSONL
# ==========================================================

def ingest_embeddings(
    input_file: Path = INPUT_FILE,
    batch_size: int = DEFAULT_BATCH_SIZE,
):
    """
    Read embedded_chunks.jsonl and store embeddings
    in PostgreSQL.
    """

    input_file = Path(input_file)

    if not input_file.exists():
        raise FileNotFoundError(
            f"Embedding file not found: {input_file}"
        )

    start_time = time.perf_counter()

    total_records = 0
    total_inserted = 0
    total_duplicates = 0
    total_failed = 0

    batch = []

    print("\n========== DATABASE INGESTION ==========")
    print(f"Input: {input_file}")
    print(f"Batch size: {batch_size}")
    print("Database: PostgreSQL + pgvector")
    print("Distance metric: Cosine")
    print("========================================\n")

    with input_file.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:

                record = json.loads(line)

                chunk = prepare_chunk(record)

                batch.append(chunk)

                total_records += 1

            except Exception as error:

                total_failed += 1

                print(
                    f"Error at line {line_number}: {error}"
                )

                continue

            if len(batch) >= batch_size:

                inserted, duplicates = insert_chunks(
                    batch,
                    batch_size=batch_size,
                )

                total_inserted += inserted
                total_duplicates += duplicates

                batch.clear()

    # Process remaining records.
    if batch:

        inserted, duplicates = insert_chunks(
            batch,
            batch_size=batch_size,
        )

        total_inserted += inserted
        total_duplicates += duplicates

    elapsed = time.perf_counter() - start_time

    print("\n========== INGESTION SUMMARY ==========")

    print(f"Records processed: {total_records}")
    print(f"Successfully inserted: {total_inserted}")
    print(f"Duplicates skipped: {total_duplicates}")
    print(f"Failed records: {total_failed}")

    print(f"Processing time: {elapsed:.2f} seconds")

    print("=======================================")

    return {
        "processed": total_records,
        "inserted": total_inserted,
        "duplicates": total_duplicates,
        "failed": total_failed,
    }


# ==========================================================
# COUNT DATABASE CHUNKS
# ==========================================================

def count_chunks():

    with SessionLocal() as session:

        total = session.scalar(
            select(func.count()).select_from(Chunk)
        )

    return total or 0


# ==========================================================
# SEMANTIC VECTOR SEARCH
# ==========================================================

def search_similar_chunks(
    query_embedding: list[float],
    top_k: int = 5,
    authority: Optional[str] = None,
    language: Optional[str] = None,
):
    """
    Retrieve relevant regulatory chunks using
    cosine similarity.

    Smaller cosine distance means greater similarity.
    """

    if len(query_embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION}-dimensional "
            f"query embedding."
        )

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    distance = Chunk.embedding.cosine_distance(
        query_embedding
    )

    statement = (
        select(
            Chunk,
            distance.label("distance")
        )
    )

    if authority:
        statement = statement.where(
            Chunk.authority == authority
        )

    if language:
        statement = statement.where(
            Chunk.language == language
        )

    statement = (
        statement
        .order_by(distance)
        .limit(top_k)
    )

    with SessionLocal() as session:

        results = session.execute(statement).all()

    return [
        {
            "id": str(chunk.id),
            "document_id": chunk.document_id,
            "content": chunk.content,
            "authority": chunk.authority,
            "language": chunk.language,
            "issued_date": chunk.issued_date,
            "effective_date": chunk.effective_date,
            "page_number": chunk.page_number,
            "metadata": chunk.chunk_metadata,
            "distance": float(distance),
            "similarity": 1.0 - float(distance),
        }
        for chunk, distance in results
    ]


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    result = ingest_embeddings(
        input_file=INPUT_FILE,
        batch_size=DEFAULT_BATCH_SIZE,
    )

    print("\nChecking database record count...")

    total = count_chunks()

    print(f"Total chunks in PostgreSQL: {total}")

    if result["failed"] > 0:
        print("WARNING: Some records failed during ingestion.")

    else:
        print("Database ingestion completed.")