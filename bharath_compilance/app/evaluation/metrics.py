"""
Step 20 — Retrieval Evaluation Metrics
========================================
Implements the five metrics required for evaluating all five
retrieval versions (V1–V5).

Metrics
-------
Recall@k
  Fraction of relevant documents that appear in the top-k results.
  Perfect recall = 1.0 (all relevant docs found in top k).

Precision@k
  Fraction of top-k results that are relevant.
  Perfect precision = 1.0 (every retrieved doc is relevant).

MRR  (Mean Reciprocal Rank)
  Average of 1/rank of the first relevant result.
  MRR = 1.0 means the first result is always relevant.

nDCG@k  (Normalised Discounted Cumulative Gain)
  Ranking quality with graded relevance (here: binary 0/1).
  Accounts for position — finding a relevant doc at rank 1
  is better than finding it at rank 5.

Latency
  Wall-clock time per query, aggregated to p50 and p95.

Usage
-----
    from app.evaluation.metrics import evaluate_retriever, MetricsReport

    # Evaluate a single retriever function
    report = evaluate_retriever(
        retriever_fn=lambda q: dense_retriever.search(q),
        questions=load_dataset(),
        k=5,
        label="V1-Dense",
    )
    report.print()

    # Compare all five versions
    from app.evaluation.metrics import compare_retrievers
    compare_retrievers(versions, questions, k=5)

CLI:
    python -m app.evaluation.metrics --version v1
    python -m app.evaluation.metrics --version all --k 5
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from app.evaluation.dataset import EvalQuestion, load_dataset


# ==========================================================
# TYPE ALIASES
# ==========================================================

RetrieverFn = Callable[[str], list]   # query → list[RetrievalResult]


# ==========================================================
# PER-QUESTION RESULT
# ==========================================================

@dataclass
class QueryResult:
    """Metrics for a single evaluation question."""

    qid: str
    question: str
    category: str
    authority: str
    language: str

    retrieved_ids: list[str]            # doc IDs actually returned
    relevant_ids: list[str]             # ground-truth doc IDs

    recall_at_k: float = 0.0
    precision_at_k: float = 0.0
    rr: float = 0.0                     # reciprocal rank (for MRR)
    ndcg_at_k: float = 0.0
    latency_ms: float = 0.0            # wall-clock ms for this query


# ==========================================================
# AGGREGATE REPORT
# ==========================================================

@dataclass
class MetricsReport:
    """Aggregated metrics over the full evaluation set."""

    label: str                          # e.g. "V1-Dense"
    k: int
    n_questions: int

    recall_at_k: float = 0.0
    precision_at_k: float = 0.0
    mrr: float = 0.0
    ndcg_at_k: float = 0.0

    p50_latency_ms: float = 0.0        # median latency
    p95_latency_ms: float = 0.0        # 95th-percentile latency
    mean_latency_ms: float = 0.0

    per_query: list[QueryResult] = field(default_factory=list)

    # Breakdown by category for deeper analysis
    by_category: dict[str, dict] = field(default_factory=dict)

    # ----------------------------------------------------------------
    # DISPLAY
    # ----------------------------------------------------------------

    def print(self, verbose: bool = False) -> None:
        """Pretty-print the report to stdout."""

        print(f"\n{'='*62}")
        print(f"  Retriever : {self.label}")
        print(f"  k         : {self.k}")
        print(f"  Questions : {self.n_questions}")
        print(f"{'='*62}")
        print(f"  Recall@{self.k:<4}  : {self.recall_at_k:.4f}")
        print(f"  Precision@{self.k:<3}: {self.precision_at_k:.4f}")
        print(f"  MRR        : {self.mrr:.4f}")
        print(f"  nDCG@{self.k:<5}  : {self.ndcg_at_k:.4f}")
        print(f"  Latency p50: {self.p50_latency_ms:.1f} ms")
        print(f"  Latency p95: {self.p95_latency_ms:.1f} ms")
        print(f"  Latency avg: {self.mean_latency_ms:.1f} ms")

        if self.by_category:
            print(f"\n  Breakdown by category:")
            for cat, m in sorted(self.by_category.items()):
                print(
                    f"    {cat:<12} n={m['n']:<4} "
                    f"R@k={m['recall_at_k']:.3f}  "
                    f"P@k={m['precision_at_k']:.3f}  "
                    f"MRR={m['mrr']:.3f}  "
                    f"nDCG={m['ndcg_at_k']:.3f}"
                )

        if verbose:
            print(f"\n  Per-query detail:")
            for r in self.per_query:
                hit = "✓" if r.recall_at_k > 0 else "✗"
                print(
                    f"    [{r.qid}] {hit} "
                    f"R={r.recall_at_k:.2f} "
                    f"P={r.precision_at_k:.2f} "
                    f"RR={r.rr:.2f} "
                    f"nDCG={r.ndcg_at_k:.2f} "
                    f"lat={r.latency_ms:.0f}ms "
                    f"| {r.question[:55]}"
                )

        print(f"{'='*62}\n")

    def to_dict(self) -> dict:
        """Serialise to a plain dict (JSON-safe)."""
        return {
            "label": self.label,
            "k": self.k,
            "n_questions": self.n_questions,
            "recall_at_k": round(self.recall_at_k, 4),
            "precision_at_k": round(self.precision_at_k, 4),
            "mrr": round(self.mrr, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "by_category": self.by_category,
        }


# ==========================================================
# INDIVIDUAL METRIC FUNCTIONS
# (each is independently callable — useful for unit tests)
# ==========================================================

def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:
    """
    Recall@k = |retrieved_top_k ∩ relevant| / |relevant|

    Returns 0.0 if relevant_ids is empty.
    """
    if not relevant_ids:
        return 0.0

    top_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)
    return len(top_k & relevant) / len(relevant)


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:
    """
    Precision@k = |retrieved_top_k ∩ relevant| / k

    Returns 0.0 if retrieved list is empty.
    """
    if not retrieved_ids:
        return 0.0

    top_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)
    return len(top_k & relevant) / k


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> float:
    """
    RR = 1 / rank_of_first_relevant_result
         0 if no relevant result found.

    Used to compute MRR = mean(RR) over all queries.
    """
    relevant = set(relevant_ids)
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:
    """
    nDCG@k with binary relevance (0 or 1).

    DCG@k  = sum_{i=1}^{k}  rel_i / log2(i + 1)
    IDCG@k = sum_{i=1}^{min(|R|, k)}  1 / log2(i + 1)
    nDCG@k = DCG@k / IDCG@k

    Returns 0.0 if relevant_ids is empty.
    """
    if not relevant_ids:
        return 0.0

    relevant = set(relevant_ids)

    # DCG
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, rid in enumerate(retrieved_ids[:k], start=1)
        if rid in relevant
    )

    # IDCG (ideal: all relevant docs at the top)
    n_relevant_in_top_k = min(len(relevant), k)
    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, n_relevant_in_top_k + 1)
    )

    return dcg / idcg if idcg > 0 else 0.0


def compute_percentile(values: list[float], pct: float) -> float:
    """
    Compute the p-th percentile (0–100) of *values* using
    linear interpolation (same as numpy.percentile).
    """
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    idx = (pct / 100.0) * (n - 1)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


# ==========================================================
# MAIN EVALUATION FUNCTION
# ==========================================================

def evaluate_retriever(
    retriever_fn: RetrieverFn,
    questions: Optional[list[EvalQuestion]] = None,
    k: int = 5,
    label: str = "retriever",
    verbose: bool = False,
) -> MetricsReport:
    """
    Evaluate *retriever_fn* against the evaluation dataset.

    Parameters
    ----------
    retriever_fn : callable
        A function that takes a query string and returns a list
        of RetrievalResult objects (or any objects with a
        ``document_id`` attribute, or plain dicts with key
        ``document_id``).
    questions : list[EvalQuestion] | None
        Questions to evaluate against; loads full dataset if None.
    k : int
        Cut-off rank for Recall@k, Precision@k, nDCG@k.
    label : str
        Human-readable name for the report.
    verbose : bool
        If True, print each query result as it completes.

    Returns
    -------
    MetricsReport
    """
    if questions is None:
        questions = load_dataset()

    per_query: list[QueryResult] = []
    latencies: list[float] = []

    for q in questions:

        # --- Run retriever and time it ---
        t0 = time.perf_counter()
        try:
            results = retriever_fn(q.question)
        except Exception as exc:
            print(
                f"  [WARN] retriever raised on {q.qid}: {exc}",
                file=sys.stderr,
            )
            results = []
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed_ms)

        # --- Extract document IDs from results ---
        retrieved_doc_ids = _extract_doc_ids(results)

        # --- Ground truth: use chunk_ids if annotated, else doc IDs ---
        relevant_ids = (
            q.relevant_chunk_ids
            if q.relevant_chunk_ids
            else q.relevant_doc_ids
        )

        # --- Compute metrics ---
        rk = recall_at_k(retrieved_doc_ids, relevant_ids, k)
        pk = precision_at_k(retrieved_doc_ids, relevant_ids, k)
        rr = reciprocal_rank(retrieved_doc_ids, relevant_ids)
        ng = ndcg_at_k(retrieved_doc_ids, relevant_ids, k)

        qr = QueryResult(
            qid=q.qid,
            question=q.question,
            category=q.category,
            authority=q.authority,
            language=q.language,
            retrieved_ids=retrieved_doc_ids,
            relevant_ids=relevant_ids,
            recall_at_k=rk,
            precision_at_k=pk,
            rr=rr,
            ndcg_at_k=ng,
            latency_ms=elapsed_ms,
        )
        per_query.append(qr)

        if verbose:
            hit = "✓" if rk > 0 else "✗"
            print(
                f"  [{q.qid}] {hit} "
                f"R={rk:.2f} P={pk:.2f} RR={rr:.2f} "
                f"nDCG={ng:.2f} lat={elapsed_ms:.0f}ms"
            )

    # --- Aggregate ---
    n = len(per_query)
    report = MetricsReport(
        label=label,
        k=k,
        n_questions=n,
        recall_at_k=statistics.mean(r.recall_at_k     for r in per_query),
        precision_at_k=statistics.mean(r.precision_at_k for r in per_query),
        mrr=statistics.mean(r.rr                      for r in per_query),
        ndcg_at_k=statistics.mean(r.ndcg_at_k         for r in per_query),
        p50_latency_ms=compute_percentile(latencies, 50),
        p95_latency_ms=compute_percentile(latencies, 95),
        mean_latency_ms=statistics.mean(latencies),
        per_query=per_query,
        by_category=_breakdown_by_category(per_query),
    )

    return report


# ==========================================================
# MULTI-VERSION COMPARISON
# ==========================================================

def compare_retrievers(
    versions: dict[str, RetrieverFn],
    questions: Optional[list[EvalQuestion]] = None,
    k: int = 5,
    verbose: bool = False,
) -> dict[str, MetricsReport]:
    """
    Evaluate multiple retriever functions side-by-side and
    print a comparison table.

    Parameters
    ----------
    versions : dict[str, callable]
        Mapping of label → retriever function.
    questions : list[EvalQuestion] | None
    k : int

    Returns
    -------
    dict[str, MetricsReport]
    """
    if questions is None:
        questions = load_dataset()

    reports: dict[str, MetricsReport] = {}

    for label, fn in versions.items():
        print(f"\nEvaluating: {label} …")
        report = evaluate_retriever(
            fn, questions, k=k, label=label, verbose=verbose
        )
        reports[label] = report

    # --- Comparison table ---
    print(f"\n{'='*80}")
    print(f"  Retrieval Version Comparison  (k={k}, n={len(questions)} questions)")
    print(f"{'='*80}")
    print(
        f"  {'Version':<22} "
        f"{'Recall@k':>9} "
        f"{'Prec@k':>9} "
        f"{'MRR':>9} "
        f"{'nDCG@k':>9} "
        f"{'p50 ms':>8} "
        f"{'p95 ms':>8}"
    )
    print(f"  {'-'*78}")

    for label, r in reports.items():
        print(
            f"  {label:<22} "
            f"{r.recall_at_k:>9.4f} "
            f"{r.precision_at_k:>9.4f} "
            f"{r.mrr:>9.4f} "
            f"{r.ndcg_at_k:>9.4f} "
            f"{r.p50_latency_ms:>8.1f} "
            f"{r.p95_latency_ms:>8.1f}"
        )

    print(f"{'='*80}\n")
    return reports


# ==========================================================
# INTERNAL HELPERS
# ==========================================================

def _extract_doc_ids(results: list) -> list[str]:
    """
    Extract document_id strings from a list of retrieval
    results, tolerating both dataclass objects (with
    .document_id) and plain dicts.
    """
    ids: list[str] = []
    for r in results:
        if hasattr(r, "document_id"):
            ids.append(str(r.document_id))
        elif isinstance(r, dict):
            ids.append(str(r.get("document_id", "")))
    return ids


def _breakdown_by_category(
    per_query: list[QueryResult],
) -> dict[str, dict]:
    """Compute mean metrics per category."""
    from collections import defaultdict
    groups: dict[str, list[QueryResult]] = defaultdict(list)
    for q in per_query:
        groups[q.category].append(q)

    result = {}
    for cat, qs in groups.items():
        result[cat] = {
            "n": len(qs),
            "recall_at_k":    round(statistics.mean(q.recall_at_k    for q in qs), 4),
            "precision_at_k": round(statistics.mean(q.precision_at_k for q in qs), 4),
            "mrr":            round(statistics.mean(q.rr              for q in qs), 4),
            "ndcg_at_k":      round(statistics.mean(q.ndcg_at_k      for q in qs), 4),
            "p50_latency_ms": round(compute_percentile([q.latency_ms for q in qs], 50), 2),
            "p95_latency_ms": round(compute_percentile([q.latency_ms for q in qs], 95), 2),
        }
    return result


# ==========================================================
# CLI  (python -m app.evaluation.metrics --version v1 …)
# ==========================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run retrieval evaluation metrics against V1–V5.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m app.evaluation.metrics --version v1
  python -m app.evaluation.metrics --version v3 --k 5 --verbose
  python -m app.evaluation.metrics --version all --k 10
  python -m app.evaluation.metrics --version v5 --category English
  python -m app.evaluation.metrics --selftest
        """,
    )
    p.add_argument(
        "--version",
        choices=["v1", "v2", "v3", "v4", "v5", "all"],
        default="all",
        help="Which retriever version(s) to evaluate",
    )
    p.add_argument("--k",        type=int, default=5, help="Rank cut-off (default 5)")
    p.add_argument("--category", help="Filter questions by category")
    p.add_argument("--authority",help="Filter questions by authority")
    p.add_argument("--language", help="Filter questions by language code")
    p.add_argument("--verbose",  action="store_true", help="Print per-query results")
    p.add_argument(
        "--selftest",
        action="store_true",
        help="Run metric unit tests (no DB needed)",
    )
    p.add_argument(
        "--export",
        action="store_true",
        help="Save report JSON to data/evaluation/",
    )
    return p


def _run_selftest() -> None:
    """Quick sanity-check of metric functions — no DB needed."""

    # Recall
    assert recall_at_k(["a", "b", "c"], ["a", "d"], k=3) == 0.5
    assert recall_at_k(["a", "b", "c"], ["a", "b"], k=2) == 1.0
    assert recall_at_k([], ["a"], k=5) == 0.0

    # Precision
    assert precision_at_k(["a", "b", "c"], ["a", "d"], k=3) == pytest_approx(1/3)
    assert precision_at_k(["a", "b"], ["a", "b"], k=2) == 1.0
    assert precision_at_k([], ["a"], k=5) == 0.0

    # Reciprocal Rank
    assert reciprocal_rank(["x", "a", "b"], ["a"]) == 0.5
    assert reciprocal_rank(["a"], ["a"]) == 1.0
    assert reciprocal_rank(["x", "y"], ["a"]) == 0.0

    # nDCG
    assert ndcg_at_k(["a", "b"], ["a"], k=5) == 1.0
    assert ndcg_at_k(["x", "a"], ["a"], k=5) < 1.0
    assert ndcg_at_k([], ["a"], k=5) == 0.0

    # Percentile
    assert compute_percentile([1, 2, 3, 4, 5], 50) == 3.0
    assert compute_percentile([10, 20], 100) == 20.0

    print("All self-tests passed ✓")


def pytest_approx(val: float, rel: float = 1e-9) -> float:
    """Minimal approx helper (avoids pytest dependency in CLI)."""
    class _Approx:
        def __init__(self, v):
            self.v = v
        def __eq__(self, other):
            return abs(other - self.v) <= rel * max(abs(self.v), abs(other), 1e-12)
    return _Approx(val)


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.selftest:
        _run_selftest()
        return

    questions = load_dataset(
        category=args.category,
        authority=args.authority,
        language=args.language,
    )

    if not questions:
        print("No questions match the given filters.", file=sys.stderr)
        sys.exit(1)

    print(f"Evaluating {len(questions)} questions, k={args.k} …")

    # Import retrievers lazily so the CLI works without a DB for --selftest
    from app.retrieval.dense_search import DenseRetriever
    from app.retrieval.bm25_search import BM25Search
    from app.retrieval.fusion import HybridRetriever
    from app.retrieval.reranker import Reranker
    from app.retrieval.metadata_filter import FilteredRetriever

    v1 = DenseRetriever(top_k=args.k)
    v2 = BM25Search(top_k=args.k)
    v3 = HybridRetriever(
        top_k=args.k,
        candidate_k=20,
        dense_retriever=v1,
        bm25_search=v2,
    )
    v4 = Reranker(top_k=args.k, candidate_k=20, hybrid_retriever=v3)
    v5 = FilteredRetriever(top_k=args.k, candidate_k=20, reranker=v4)

    version_map: dict[str, RetrieverFn] = {
        "v1": lambda q: v1.search(q),
        "v2": lambda q: v2.search(q),
        "v3": lambda q: v3.search(q),
        "v4": lambda q: v4.search(q),
        "v5": lambda q: v5.search(q),
    }

    label_map = {
        "v1": "V1-Dense",
        "v2": "V2-BM25",
        "v3": "V3-Hybrid-RRF",
        "v4": "V4-Reranked",
        "v5": "V5-Filtered",
    }

    to_run = (
        list(version_map.keys())
        if args.version == "all"
        else [args.version]
    )

    if len(to_run) == 1:
        v = to_run[0]
        report = evaluate_retriever(
            version_map[v],
            questions=questions,
            k=args.k,
            label=label_map[v],
            verbose=args.verbose,
        )
        report.print(verbose=args.verbose)

        if args.export:
            import json
            from pathlib import Path
            out = (
                Path(__file__).resolve().parents[2]
                / "data" / "evaluation"
                / f"report_{label_map[v].lower().replace('-', '_')}.json"
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"Report saved → {out}")

    else:
        reports = compare_retrievers(
            {label_map[v]: version_map[v] for v in to_run},
            questions=questions,
            k=args.k,
            verbose=args.verbose,
        )

        if args.export:
            import json
            from pathlib import Path
            out = (
                Path(__file__).resolve().parents[2]
                / "data" / "evaluation"
                / "report_all.json"
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(
                    {k: v.to_dict() for k, v in reports.items()},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"Report saved → {out}")


if __name__ == "__main__":
    main()
