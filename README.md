# Bharat Compliance — Multilingual Hybrid RAG System

A production-oriented, multilingual Indian regulatory compliance RAG system (**RBI, SEBI, and CBIC/GST**) built with **LangChain**, **LangGraph**, **PostgreSQL (`pgvector`)**, **`BAAI/bge-m3`**, **`BAAI/bge-reranker-v2-m3`**, **Groq (`ChatGroq`)**, and **FastAPI**.

Supports **English, Hindi, and Kannada** queries, enforces **4-point citation verification**, and performs **1–2 hop temporal regulatory relationship reasoning** (`AMENDS`, `SUPERSEDES`, `RESCINDS`, `REPLACES`, `REFERENCES`, `CLARIFIES`).

---

## Table of Contents
1. [Problem Statement](#1-problem-statement)
2. [System Architecture](#2-system-architecture)
3. [Technology Stack](#3-technology-stack)
4. [Corpus & Ingestion Pipeline](#4-corpus--ingestion-pipeline)
5. [Retrieval Experiments (V1–V5)](#5-retrieval-experiments-v1v5)
6. [Actual Benchmark Results](#6-actual-benchmark-results)
7. [LangGraph RAG Workflow](#7-langgraph-rag-workflow)
8. [Citation Validation & Temporal Regulatory Graph](#8-citation-validation--temporal-regulatory-graph)
9. [FastAPI Endpoints](#9-fastapi-endpoints)
10. [Setup & Usage](#10-setup--usage)
11. [Project Structure](#11-project-structure)
12. [Known Limitations & Future Work](#12-known-limitations--future-work)

---

## 1. Problem Statement

Indian financial and tax compliance requires navigating hundreds of circulars, master directions, notifications, and statutory rules published across multiple regulatory authorities (**RBI**, **SEBI**, **CBIC**):
- **Cross-lingual access:** Practitioners query in English, Hindi, or Kannada against primarily English regulatory documents and Hindi gazettes.
- **Exact identifiers vs semantics:** Queries mix high-level policy questions (*"RBI guidelines for digital lending"*) with exact statutory references (*"Section 107 FORM GST APL-01"*, *"108MD"*).
- **Citation reliability:** Standard LLM answers risk fabricating circular numbers or citing non-existent pages.
- **Temporal validity:** Regulations frequently amend, clarify, replace, or supersede earlier circulars—publication date alone does not determine whether a provision is currently in force.

---

## 2. System Architecture

```mermaid
flowchart LR
    PDFs["Official PDFs<br/>(RBI, SEBI, CBIC)"] --> Ingest["PyMuPDF Extraction<br/>& Validation"]
    Ingest --> Chunker["Recursive Splitter<br/>(2500 chars / 300 overlap)"]
    Chunker --> Embed["BAAI/bge-m3<br/>(1024-dim vectors)"]
    Embed --> PG[("PostgreSQL 18.7<br/>+ pgvector")]
    PG --> V5["Production Retriever (V5)<br/>Dense + BM25 + RRF +<br/>Metadata Filter + Reranker"]
    PG --> Graph[("document_relationships<br/>1–2 Hop Graph")]
    V5 --> LG["LangGraph StateGraph<br/>(12 Nodes)"]
    Graph --> LG
    LG --> LLM["Groq ChatGroq<br/>(openai/gpt-oss-120b)"]
    LLM --> Verify["Citation Validator<br/>& Answer Verifier"]
    Verify --> API["FastAPI REST API<br/>(7 Endpoints)"]
```

---

## 3. Technology Stack

| Layer | Technology |
|---|---|
| **API Framework** | FastAPI `>=0.162.5`, Uvicorn, Pydantic v2 |
| **Orchestration** | LangGraph `>=1.2.24`, LangChain `>=1.4.10` |
| **LLM Inference** | Groq API via `langchain-groq` (`openai/gpt-oss-120b`) |
| **Embeddings** | `BAAI/bge-m3` (`1024` dimensions, multilingual) via `sentence-transformers` |
| **Reranker** | `BAAI/bge-reranker-v2-m3` (cross-encoder) |
| **Lexical Search** | `rank-bm25` via LangChain `BM25Retriever` |
| **Vector & Graph DB** | PostgreSQL 18.7 + `pgvector`, SQLAlchemy 2.0, `psycopg[binary]` |
| **PDF Ingestion** | `PyMuPDF` (`fitz`), `langchain-text-splitters` |
| **Language Detection** | Unicode script heuristics + `langdetect` |
| **Testing** | `pytest` |

---

## 4. Corpus & Ingestion Pipeline

Official documents were collected into a tracked registry (`data/registry/documents_registry.csv` & SQLite `documents.db`) recording `document_id`, `authority`, `title`, `document_type`, `issued_date`, `effective_date`, `source_url`, `language`, and SHA-256 `file_checksum`.

| Metric | Verified Value |
|---|---|
| **Total Registered Documents** | **278** |
| **By Authority** | RBI: **100** · CBIC: **99** · SEBI: **79** |
| **Extraction Status** | **268** extracted (`266` PDFs + `2` HTML) · **10** scanned/empty PDFs flagged `pdf_text_empty` (OCR intentionally skipped) |
| **Chunking Configuration** | `RecursiveCharacterTextSplitter(chunk_size=2500, chunk_overlap=300)` |
| **Total Chunks in PostgreSQL** | **16,190** |
| **Vector Dimensions** | **1,024** (`BAAI/bge-m3`, cosine distance `<=>`) |

---

## 5. Retrieval Experiments (V1–V5)

Five independently executable retrieval modules were implemented under `bharath_compilance/app/retrieval/` and evaluated on the exact same corpus and query set:

| Version | Module | Strategy |
|---|---|---|
| **V1** | `dense_search.py` | BGE-M3 query embedding + `pgvector` cosine similarity |
| **V2** | `bm25_search.py` | Lowercase alphanumeric tokenization + `rank_bm25` |
| **V3** | `fusion.py` | Dense (top-20) + BM25 (top-20) merged via Reciprocal Rank Fusion (`RRF_K = 60`) |
| **V4** | `reranker.py` | V3 top-20 candidates jointly scored by `BAAI/bge-reranker-v2-m3` cross-encoder → top-5 |
| **V5** | `metadata_filter.py` | V4 + SQL pre-filtering / post-filtering (`authority`, `document_type`, `language`, `issued_date`, `effective_date`, `applicability`) |

> **Production Selection:** **V5** (`ProductionRetriever` in `app/retrieval/hybrid_search.py`) is wired as the single production retriever because V4/V5 achieved the highest ranking quality across every evaluation metric while adding structured metadata constraints.

---

## 6. Actual Benchmark Results

Evaluated against **65 manually verified queries** (`bharath_compilance/app/evaluation/dataset.py` & `metrics.py`):
- **25 English** (10 RBI, 10 SEBI, 5 CBIC) · **10 Hindi** · **10 Kannada** · **10 Exact Identifier** · **10 Temporal**
- Saved output: `bharath_compilance/data/evaluation/report_all.json` (executed at `k=5` on CPU).

### Overall Comparison (`k = 5`, `n = 65`)

| Version | Recall@5 | Precision@5 | MRR | nDCG@5 | p50 Latency | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|
| **V1-Dense** | 0.3056 | 0.0862 | 0.2915 | 0.4559 | 262.9 ms | 295.8 ms |
| **V2-BM25** | 0.2231 | 0.0677 | 0.2092 | 0.2920 | **46.3 ms** | **75.1 ms** |
| **V3-Hybrid-RRF** | 0.2903 | 0.0831 | 0.3031 | 0.4205 | 300.2 ms | 339.3 ms |
| **V4-Reranked** | **0.3446** | **0.1046** | **0.3292** | **0.4931** | 19,741.6 ms | 20,812.3 ms |
| **V5-Filtered (Best)** | **0.3446** | **0.1046** | **0.3292** | **0.4931** | 19,414.1 ms | 19,776.5 ms |

### Per-Category Breakdown (`Recall@5` / `MRR` / `nDCG@5`)

| Category (`n`) | V1-Dense | V2-BM25 | V3-Hybrid-RRF | V4 / V5 (Best) |
|---|---|---|---|---|
| **English (`25`)** | **0.3800** / **0.3347** / 0.5739 | 0.3133 / 0.2640 / 0.3810 | 0.3267 / 0.3267 / 0.5106 | 0.3733 / 0.3180 / **0.5763** |
| **Hindi (`10`)** | 0.1000 / **0.0500** / **0.0631** | 0.0000 / 0.0000 / 0.0000 | 0.1000 / 0.0333 / 0.0500 | **0.1000** / 0.0250 / 0.0431 |
| **Kannada (`10`)** | 0.2500 / 0.2333 / 0.4625 | 0.0000 / 0.0000 / 0.0000 | 0.2500 / 0.2200 / 0.2931 | **0.3500** / **0.3200** / **0.5712** |
| **Identifier (`10`)** | 0.5000 / 0.4500 / 0.7641 | 0.5000 / 0.4333 / 0.7379 | 0.5000 / 0.4500 / 0.8141 | **0.6000** / **0.5000** / **0.8159** |
| **Temporal (`10`)** | 0.1867 / 0.3250 / 0.2390 | 0.1667 / 0.2667 / 0.2074 | 0.2200 / 0.4500 / 0.2995 | **0.2567** / **0.5000** / **0.3344** |

### Key Takeaways
- **Cross-encoder reranking (V4/V5)** delivers the best accuracy overall: **+54.5% Recall@5**, **+57.4% MRR**, and **+68.9% nDCG@5** over BM25, and **+12.8% Recall@5** over dense search.
- **Cross-lingual strength:** BM25 scores `0.0000` on Hindi and Kannada queries against an English-heavy corpus, whereas BGE-M3 + reranking reaches **0.3500 Recall@5** (`+40%` over V1) and **0.5712 nDCG@5** on Kannada.
- **Latency vs accuracy trade-off:** V3 Hybrid RRF runs in **300.2 ms** p50 on CPU; V4/V5 cross-encoding 20 candidates takes **~19.4 s** on CPU (configurable via `RERANK_CANDIDATE_K` in `.env`, or substantially faster on CUDA GPU).

---

## 7. LangGraph RAG Workflow

Implemented in `bharath_compilance/app/workflows/` (`state.py`, `nodes.py`, `rag_graph.py`) using a compiled `StateGraph` with separate **normal** and **temporal** branches and a single retry loop:

```mermaid
flowchart TD
    S(["START"]) --> QP["query_processing"]
    QP --> LD["language_detection<br/>(en / hi / kn)"]
    LD --> ME["metadata_extraction<br/>(authority, doc_type, dates)"]
    ME --> QC{"query_classification"}
    QC -- "normal" --> R1["retrieval (V5)"]
    R1 --> RR1["reranking (bge-reranker-v2-m3)"]
    RR1 --> CB["context_building"]
    QC -- "temporal" --> R2["temporal_retrieval (V5)"]
    R2 --> RR2["temporal_reranking"]
    RR2 --> TT["temporal_traversal<br/>(1–2 hop graph + dates)"]
    TT --> CB
    CB --> LLM["llm_generation<br/>(Groq ChatGroq)"]
    LLM --> CV["citation_validation<br/>(4-check validator)"]
    CV --> V{"verification"}
    V -- "valid" --> E(["END"])
    V -- "retry (max 1)" --> R1
    V -- "insufficient" --> AB["abstain<br/>(localized response)"] --> E
```

---

## 8. Citation Validation & Temporal Regulatory Graph

- **Citation Validator (`app/rag/citations.py`):** Extracts inline `[<document_id>, p. <page_number>]` references and verifies:
  1. `document_id` exists in the retrieved chunk set.
  2. `page_number` exists and matches a retrieved chunk for that document.
  3. `source_url` is present in chunk metadata or the SQLite/CSV registry.
  4. Claim-sentence keywords/numbers overlap with the cited chunk text.
- **Answer Verifier (`app/rag/verifier.py`):** Evaluates grounding ratio and verified citations; triggers one widened retrieval retry if weak, or outputs an explicit localized insufficient-evidence response (`en` / `hi` / `kn`).
- **Regulatory Graph (`app/graph/relationships.py` & `traversal.py`):** Stores directed edges (`AMENDS`, `SUPERSEDES`, `RESCINDS`, `REPLACES`, `REFERENCES`, `CLARIFIES`) in PostgreSQL `document_relationships` with supporting evidence text, confidence score, and source page, supporting 1–2 hop traversal and `as_of_date` applicability checks that distinguish `issued_date` from `effective_date`.

---

## 9. FastAPI Endpoints

Exposed via `bharath_compilance/app/main.py` and `app/api/routes.py`:

| Method & Path | Purpose |
|---|---|
| `GET /health` | PostgreSQL health, chunk count, relationship count, LangGraph & Groq readiness |
| `POST /ask` | Execute the compiled LangGraph RAG workflow (`question`, `requested_language`, `as_of_date`, `filters`) |
| `POST /retrieve` | Test `v1`–`v5` retrievers directly (defaults to `v5`) |
| `POST /benchmark` | Run evaluation metrics (`Recall@k`, `Precision@k`, `MRR`, `nDCG@k`, p50/p95 latency) |
| `POST /ingest` | Trigger PDF extraction (`extract`), DB embedding import (`db_import`), or `relationships` extraction |
| `GET /documents` | List registered regulatory documents filtered by `authority`, `language`, `document_type` |
| `GET /relationships/{document_id}` | Retrieve 1–2 hop relationship paths and `as_of_date` temporal assessment |

---

## 10. Setup & Usage

### Prerequisites
- Python `>=3.10`
- PostgreSQL with `pgvector` extension enabled (`CREATE EXTENSION IF NOT EXISTS vector;`)
- Groq API key (`GROQ_API_KEY`)

### 1. Environment Setup
```powershell
cd bharath_compilance
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `bharath_compilance/.env`:
```env
DATABASE_URL=postgresql+psycopg://postgres:your_password@localhost:5432/bharat_compliance
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
EMBEDDING_MODEL=BAAI/bge-m3
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
# Optional: reduce CPU reranker candidate pool (default 20)
# RERANK_CANDIDATE_K=10
```

### 2. Initialize Database & Relationship Graph
```powershell
python -c "from app.database.connection import init_db; init_db()"
python -m app.graph.relationships --init --extract
```

### 3. Run the FastAPI Server
```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Open Swagger UI at **http://127.0.0.1:8000/docs**.

### 4. Example API Calls (PowerShell)
```powershell
# Health check
Invoke-RestMethod http://127.0.0.1:8000/health

# Ask a regulatory question
Invoke-RestMethod -Method Post http://127.0.0.1:8000/ask `
  -ContentType "application/json" `
  -Body '{"question": "What are the RBI guidelines for digital lending?", "requested_language": "auto", "as_of_date": null, "filters": {}}'

# Temporal as-of-date query
Invoke-RestMethod -Method Post http://127.0.0.1:8000/ask `
  -ContentType "application/json" `
  -Body '{"question": "Which RBI commercial bank directions apply?", "as_of_date": "2026-01-01", "filters": {"authority": "rbi"}}'
```

### 5. Run Evaluation & Tests
```powershell
# Inspect evaluation dataset (65 queries)
python -m app.evaluation.dataset --summary

# Run retrieval benchmark
python -m app.evaluation.metrics --version all --k 5 --export

# Run unit & API tests
pytest tests/test_workflow.py tests/test_api.py -v
```
*(All 6 tests in `tests/test_workflow.py` and `tests/test_api.py` pass.)*

---

## 11. Project Structure

```text
bharath_compilance/
├── app/
│   ├── api/
│   │   └── routes.py              # 7 FastAPI REST endpoints
│   ├── database/
│   │   ├── connection.py          # SQLAlchemy + pgvector setup
│   │   ├── models.py              # Chunk ORM model (Vector(1024))
│   │   └── repository.py          # Batch chunk upsert & vector search
│   ├── evaluation/
│   │   ├── dataset.py             # 65 verified multilingual evaluation queries
│   │   └── metrics.py             # Recall@k, Precision@k, MRR, nDCG@k, p50/p95
│   ├── graph/
│   │   ├── relationships.py       # DocumentRelationship ORM & extractor
│   │   └── traversal.py           # 1–2 hop graph traversal & temporal assessment
│   ├── ingestion/
│   │   ├── extractor.py           # PyMuPDF text extraction & validation
│   │   ├── metadata.py            # Registry metadata attachment
│   │   └── chunker.py             # RecursiveCharacterTextSplitter (2500 / 300)
│   ├── rag/
│   │   ├── generator.py           # ChatGroq LLM wrapper
│   │   ├── prompts.py             # Grounded multilingual system prompts
│   │   ├── citations.py           # 4-check citation validator
│   │   └── verifier.py            # Evidence sufficiency verifier & abstention
│   ├── retrieval/
│   │   ├── embeddings.py          # BGE-M3 embeddings (CUDA/CPU auto-fallback)
│   │   ├── dense_search.py        # V1 Dense pgvector retriever
│   │   ├── bm25_search.py         # V2 BM25 keyword retriever
│   │   ├── fusion.py              # V3 Hybrid RRF (k=60)
│   │   ├── reranker.py            # V4 Cross-encoder (BAAI/bge-reranker-v2-m3)
│   │   ├── metadata_filter.py     # V5 Metadata pre/post filtering
│   │   └── hybrid_search.py       # ProductionRetriever (V5 default)
│   ├── workflows/
│   │   ├── state.py               # RAGState TypedDict
│   │   ├── nodes.py               # 12 modular LangGraph nodes
│   │   └── rag_graph.py           # Compiled StateGraph (normal & temporal branches)
│   └── main.py                    # FastAPI application entrypoint
├── scripts/
│   └── ingest.py                  # CLI PDF ingestion runner
├── tests/
│   ├── test_workflow.py           # Prompts, citations, verifier, graph & workflow tests
│   └── test_api.py                # FastAPI route registration & handler tests
├── build_document_registry.py
├── download_documents.py
├── pyproject.toml
└── requirements.txt
```

---

## 12. Known Limitations & Future Work

- **CPU Reranking Latency:** Scoring 20 chunks with `BAAI/bge-reranker-v2-m3` takes ~19.4s p50 on CPU (GPU or smaller `RERANK_CANDIDATE_K` significantly reduces latency).
- **Scanned PDFs:** 10 image-only PDFs in the registry are marked `pdf_text_empty` because OCR was intentionally skipped.
- **Hindi Retrieval Recall:** Only 5 raw documents in the corpus are natively Hindi (mostly gazette notices), yielding lower Hindi recall (`0.10`) compared to English (`0.38`) and Kannada (`0.35`).
- **Planned Production Enhancements:** Redis query/embedding caching, Langfuse observability tracing, Docker Compose packaging, and expanding the corpus to include Income Tax/CBDT rules.
