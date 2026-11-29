from typing import List, Optional
from pathlib import Path

import json
import os
import time

import numpy as np
import torch

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


# ==========================================================
# PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

MODEL_NAME = os.getenv("EMBEDDING_MODEL")

EXPECTED_DIMENSION = 1024

# GPU configuration (auto-fallback to CPU if CUDA is unavailable)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_BATCH_SIZE = 2

# JSONL processing configuration
JSONL_BATCH_SIZE = 32

INPUT_FILE = (
    PROJECT_ROOT / "data/processed/regulatory_chunks.jsonl"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data/processed/embedded_chunks.jsonl"
)


# ==========================================================
# GPU VALIDATION
# ==========================================================

def validate_gpu():

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. GPU embedding cannot start.\n"
            "Check your PyTorch CUDA installation."
        )

    gpu_name = torch.cuda.get_device_name(0)

    gpu_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3
    )

    print("\n========== GPU INFORMATION ==========")
    print(f"GPU: {gpu_name}")
    print(f"VRAM: {gpu_memory:.2f} GB")
    print(f"CUDA version: {torch.version.cuda}")
    print("CUDA status: AVAILABLE")
    print("=====================================\n")


# ==========================================================
# BGE-M3 EMBEDDING CLASS
# ==========================================================

class BGEEmbeddings:

    """
    BGE-M3 multilingual embedding implementation.

    Supports:
    - Query embeddings
    - Document embeddings
    - Batch embedding generation
    - JSONL batch processing
    - GPU acceleration
    - Embedding dimension validation
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = DEVICE,
        batch_size: int = MODEL_BATCH_SIZE,
    ):

        self.model_name = model_name or MODEL_NAME

        self.device = device

        self.batch_size = batch_size

        if not self.model_name:
            raise ValueError(
                "EMBEDDING_MODEL is missing from .env"
            )

        if self.device == "cuda":
            validate_gpu()

        print(f"Loading embedding model: {self.model_name}")
        print(f"Device: {self.device}")
        print(f"Internal batch size: {self.batch_size}")

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
        )

        self.dimension = (
            self.model.get_embedding_dimension()
        )

        if self.dimension != EXPECTED_DIMENSION:
            raise ValueError(
                f"Expected {EXPECTED_DIMENSION} dimensions, "
                f"but received {self.dimension}."
            )

        print("\nBGE-M3 loaded successfully.")
        print(f"Embedding dimensions: {self.dimension}")

        if self.device == "cuda":

            print(
                "GPU memory allocated: "
                f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
            )

    # ======================================================
    # QUERY EMBEDDINGS
    # ======================================================

    def embed_query(self, query: str) -> List[float]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        embedding = self.model.encode(
            query,
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return embedding.tolist()

    # ======================================================
    # DOCUMENT EMBEDDINGS
    # ======================================================

    def embed_documents(
        self,
        documents: List[str],
    ) -> List[List[float]]:

        if not documents:
            return []

        if any(
            not text or not text.strip()
            for text in documents
        ):
            raise ValueError(
                "Document list contains empty text."
            )

        embeddings = self.model.encode(
            documents,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        self.verify_dimensions(embeddings)

        return embeddings.tolist()

    # ======================================================
    # BATCH EMBEDDINGS
    # ======================================================

    def embed_batch(
        self,
        texts: List[str],
    ) -> np.ndarray:

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        self.verify_dimensions(embeddings)

        return embeddings

    # ======================================================
    # DIMENSION VALIDATION
    # ======================================================

    def verify_dimensions(self, embeddings) -> bool:

        embeddings = np.asarray(embeddings)

        if embeddings.ndim != 2:
            raise ValueError(
                "Expected a 2-dimensional embedding matrix."
            )

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Dimension mismatch: expected {self.dimension}, "
                f"got {embeddings.shape[1]}"
            )

        return True

    # ======================================================
    # GPU MEMORY INFORMATION
    # ======================================================

    def get_gpu_memory(self):

        if self.device != "cuda":
            return "CPU"

        allocated = (
            torch.cuda.memory_allocated(0) / 1024**3
        )

        reserved = (
            torch.cuda.memory_reserved(0) / 1024**3
        )

        return (
            f"Allocated: {allocated:.2f} GB | "
            f"Reserved: {reserved:.2f} GB"
        )

    # ======================================================
    # JSONL EMBEDDING PIPELINE
    # ======================================================

    def embed_jsonl(
        self,
        input_file: Path = INPUT_FILE,
        output_file: Path = OUTPUT_FILE,
        batch_size: int = JSONL_BATCH_SIZE,
    ):

        input_file = Path(input_file)
        output_file = Path(output_file)

        if not input_file.exists():
            raise FileNotFoundError(
                f"Input file not found: {input_file}"
            )

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        total_chunks = 0
        total_batches = 0
        skipped_chunks = 0

        batch_records = []
        batch_texts = []

        start_time = time.perf_counter()

        print("\n========== EMBEDDING PIPELINE ==========")
        print(f"Input: {input_file}")
        print(f"Output: {output_file}")
        print(f"Device: {self.device}")
        print(f"Internal batch size: {self.batch_size}")
        print(f"Outer batch size: {batch_size}")
        print("========================================\n")

        with (
            input_file.open("r", encoding="utf-8") as source,
            output_file.open("w", encoding="utf-8") as destination
        ):

            def process_batch():

                nonlocal total_chunks, total_batches

                if not batch_records:
                    return

                batch_start = time.perf_counter()

                try:

                    vectors = self.embed_batch(batch_texts)

                    if self.device == "cuda":
                        torch.cuda.synchronize()

                except torch.cuda.OutOfMemoryError as error:

                    if self.device == "cuda":
                        torch.cuda.empty_cache()

                    raise RuntimeError(
                        "GPU ran out of memory.\n"
                        "Reduce MODEL_BATCH_SIZE from 2 to 1 "
                        "and restart the embedding pipeline."
                    ) from error

                self.verify_dimensions(vectors)

                for record, vector in zip(
                    batch_records,
                    vectors
                ):

                    record["embedding"] = vector.tolist()

                    destination.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                        ) + "\n"
                    )

                destination.flush()

                total_chunks += len(batch_records)
                total_batches += 1

                batch_time = (
                    time.perf_counter() - batch_start
                )

                elapsed = (
                    time.perf_counter() - start_time
                )

                speed = total_chunks / elapsed

                print(
                    f"Batch {total_batches} completed | "
                    f"Chunks: {total_chunks} | "
                    f"Batch time: {batch_time:.2f}s | "
                    f"Speed: {speed:.2f} chunks/sec | "
                    f"GPU: {self.get_gpu_memory()}"
                )

                batch_records.clear()
                batch_texts.clear()

            for line_number, line in enumerate(
                source,
                start=1
            ):

                if not line.strip():
                    continue

                try:

                    record = json.loads(line)

                except json.JSONDecodeError as error:

                    raise ValueError(
                        f"Invalid JSON at line {line_number}"
                    ) from error

                text = record.get(
                    "page_content",
                    ""
                ).strip()

                if not text:

                    skipped_chunks += 1
                    continue

                batch_records.append(record)
                batch_texts.append(text)

                if len(batch_records) >= batch_size:

                    process_batch()

            # Process remaining chunks.
            process_batch()

        total_time = (
            time.perf_counter() - start_time
        )

        print("\n========== EMBEDDING SUMMARY ==========")

        print(f"Total chunks embedded: {total_chunks}")
        print(f"Skipped empty chunks: {skipped_chunks}")
        print(f"Total batches: {total_batches}")
        print(f"Embedding dimensions: {self.dimension}")
        print(f"Total time: {total_time / 60:.2f} minutes")

        if total_time > 0:

            print(
                f"Average speed: "
                f"{total_chunks / total_time:.2f} chunks/sec"
            )

        print(f"Device used: {self.device}")
        print(f"Output file: {output_file}")

        if self.device == "cuda":

            print(
                f"Peak GPU memory: "
                f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB"
            )

        print("=======================================")


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    validate_gpu()

    # Reset peak memory tracking.
    torch.cuda.reset_peak_memory_stats()

    embedding_model = BGEEmbeddings(
        device="cuda",
        batch_size=2,
    )

    embedding_model.embed_jsonl(
        input_file=INPUT_FILE,
        output_file=OUTPUT_FILE,
        batch_size=32,
    )