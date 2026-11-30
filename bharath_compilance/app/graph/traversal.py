"""
Step 30 — Relationship Traversal & Temporal Applicability Analysis
===================================================================
Implements one-hop and two-hop regulatory graph traversal and
as-of-date temporal applicability reasoning.

For an as-of-date query:
  1. Identify relevant documents.
  2. Retrieve 1-hop and 2-hop relationship evidence.
  3. Compare issue and effective dates against `as_of_date`.
  4. Check explicit RESCINDS / SUPERSEDES / REPLACES / AMENDS evidence.
  5. Present applicable evidence and explicit limitations.

Never classifies a regulation as currently applicable based solely on
its publication/issued date.
"""

from __future__ import annotations

import sqlite3
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal
from app.graph.relationships import DocumentRelationship


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DB = PROJECT_ROOT / "data" / "registry" / "documents.db"

INVALIDATING_TYPES = {"RESCINDS", "SUPERSEDES", "REPLACES"}
MODIFYING_TYPES = {"AMENDS", "CLARIFIES"}


# ==========================================================
# DATA STRUCTURES
# ==========================================================

@dataclass
class TraversalPath:
    """A 1-hop or 2-hop relationship chain."""

    hops: int
    nodes: list[str]
    edges: list[dict[str, Any]]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentTemporalAssessment:
    """Temporal applicability assessment for a single regulatory document."""

    document_id: str
    title: Optional[str] = None
    authority: Optional[str] = None
    issued_date: Optional[str] = None
    effective_date: Optional[str] = None
    as_of_date: Optional[str] = None
    applicability_status: str = "undetermined"   # applicable | potentially_superseded | not_yet_effective | undetermined
    limitations: list[str] = field(default_factory=list)
    incoming_actions: list[dict[str, Any]] = field(default_factory=list)
    outgoing_actions: list[dict[str, Any]] = field(default_factory=list)
    paths: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ==========================================================
# DOCUMENT METADATA LOOKUP
# ==========================================================

def _parse_iso_date(val: Any) -> Optional[date]:
    if not val:
        return None
    if isinstance(val, date):
        return val
    try:
        return date.fromisoformat(str(val)[:10])
    except (ValueError, TypeError):
        return None


def _get_document_metadata(document_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch document metadata from SQLite registry (or empty dicts if unavailable)."""
    meta: dict[str, dict[str, Any]] = {}
    if not document_ids or not REGISTRY_DB.exists():
        return meta

    placeholders = ", ".join("?" for _ in document_ids)
    try:
        with sqlite3.connect(REGISTRY_DB) as conn:
            cursor = conn.execute(
                f"""
                SELECT document_id, authority, title, document_type,
                       issued_date, effective_date, source_url, language
                FROM documents
                WHERE document_id IN ({placeholders})
                """,
                document_ids,
            )
            cols = [c[0] for c in cursor.description]
            for row in cursor.fetchall():
                rec = dict(zip(cols, row))
                meta[str(rec["document_id"])] = rec
    except sqlite3.Error:
        pass
    return meta


# ==========================================================
# 1-HOP / 2-HOP TRAVERSAL
# ==========================================================

def traverse_relationships(
    document_id: str,
    max_hops: int = 2,
    direction: str = "both",
    db: Optional[Session] = None,
) -> dict[str, Any]:
    """
    Traverse regulatory relationships up to *max_hops* (1 or 2) from *document_id*.

    Parameters
    ----------
    document_id : str
        Starting document ID.
    max_hops : int
        Traversal depth (clamped to 1..2).
    direction : str
        "outgoing" (source -> target), "incoming" (target <- source), or "both".
    db : Session | None
        Optional SQLAlchemy session.

    Returns
    -------
    dict with:
      - root_document_id : str
      - max_hops         : int
      - edges            : unique list of edge dicts discovered
      - paths            : list of 1-hop and 2-hop formatted chains
    """
    hops_limit = max(1, min(2, int(max_hops)))
    owns_session = db is None
    session = db or SessionLocal()

    visited_docs: set[str] = {document_id}
    discovered_edges: dict[str, dict[str, Any]] = {}
    paths: list[TraversalPath] = []

    # Queue holds (current_doc_id, current_hop, node_trail, edge_trail)
    queue: deque[tuple[str, int, list[str], list[dict[str, Any]]]] = deque()
    queue.append((document_id, 0, [document_id], []))

    try:
        while queue:
            curr_id, hop, node_trail, edge_trail = queue.popleft()
            if hop >= hops_limit:
                continue

            if direction == "outgoing":
                cond = DocumentRelationship.source_document_id == curr_id
            elif direction == "incoming":
                cond = DocumentRelationship.target_document_id == curr_id
            else:
                cond = or_(
                    DocumentRelationship.source_document_id == curr_id,
                    DocumentRelationship.target_document_id == curr_id,
                )

            try:
                rows = session.scalars(select(DocumentRelationship).where(cond)).all()
            except Exception:
                # Table might not exist yet before initialization
                rows = []

            for row in rows:
                edge_dict = row.to_dict()
                discovered_edges[edge_dict["id"]] = edge_dict

                if row.source_document_id == curr_id:
                    neighbor_id = row.target_document_id
                    arrow = f"--[{row.relationship_type}]-->"
                else:
                    neighbor_id = row.source_document_id
                    arrow = f"<--[{row.relationship_type}]--"

                # Avoid immediate cycle back to prior node in current path
                if neighbor_id in node_trail:
                    continue

                new_nodes = node_trail + [neighbor_id]
                new_edges = edge_trail + [edge_dict]

                chain_parts = [new_nodes[0]]
                for idx, ed in enumerate(new_edges):
                    src_n = new_nodes[idx]
                    tgt_n = new_nodes[idx + 1]
                    if ed["source_document_id"] == src_n:
                        chain_parts.append(f"--[{ed['relationship_type']}]--> {tgt_n}")
                    else:
                        chain_parts.append(f"<--[{ed['relationship_type']}]-- {tgt_n}")

                paths.append(
                    TraversalPath(
                        hops=hop + 1,
                        nodes=new_nodes,
                        edges=new_edges,
                        summary=" ".join(chain_parts),
                    )
                )

                if neighbor_id not in visited_docs and (hop + 1) < hops_limit:
                    visited_docs.add(neighbor_id)
                    queue.append((neighbor_id, hop + 1, new_nodes, new_edges))

        return {
            "root_document_id": document_id,
            "max_hops": hops_limit,
            "edges": list(discovered_edges.values()),
            "paths": [p.to_dict() for p in paths],
        }
    finally:
        if owns_session:
            session.close()


# ==========================================================
# TEMPORAL AS-OF-DATE ANALYSIS
# ==========================================================

def analyze_temporal_applicability(
    document_ids: list[str],
    as_of_date: Optional[str] = None,
    doc_metadata_overrides: Optional[dict[str, dict[str, Any]]] = None,
    db: Optional[Session] = None,
) -> dict[str, Any]:
    """
    Evaluate regulatory applicability for *document_ids* as of *as_of_date*.

    Follows all five temporal rules:
      1. Identify relevant documents.
      2. Retrieve 1-hop and 2-hop relationship evidence.
      3. Compare issued_date and effective_date against as_of_date.
      4. Check explicit RESCINDS / SUPERSEDES / REPLACES / AMENDS evidence.
      5. Report explicit limitations instead of assuming currency from issued_date.
    """
    unique_ids = list(dict.fromkeys(str(d) for d in document_ids if d))
    target_date = _parse_iso_date(as_of_date) or date.today()
    as_of_str = target_date.isoformat()

    registry_meta = _get_document_metadata(unique_ids)
    overrides = doc_metadata_overrides or {}

    assessments: list[DocumentTemporalAssessment] = []
    all_edges: dict[str, dict[str, Any]] = {}

    for doc_id in unique_ids:
        meta = {**registry_meta.get(doc_id, {}), **overrides.get(doc_id, {})}
        issued_raw = meta.get("issued_date")
        effective_raw = meta.get("effective_date")
        issued_dt = _parse_iso_date(issued_raw)
        effective_dt = _parse_iso_date(effective_raw)

        traversal = traverse_relationships(doc_id, max_hops=2, direction="both", db=db)
        edges = traversal["edges"]
        for ed in edges:
            all_edges[ed["id"]] = ed

        incoming = [e for e in edges if e["target_document_id"] == doc_id]
        outgoing = [e for e in edges if e["source_document_id"] == doc_id]

        # Collect related source document dates to check if superseding circular was active by as_of_date
        related_ids = [
            e["source_document_id"] for e in incoming
            if e["source_document_id"] not in registry_meta
        ]
        if related_ids:
            registry_meta.update(_get_document_metadata(related_ids))

        limitations: list[str] = []
        status = "undetermined"

        # 3. Date comparisons (never equate issued_date with effective_date)
        if issued_dt and issued_dt > target_date:
            status = "not_yet_issued"
            limitations.append(
                f"Document issued_date ({issued_dt}) is after as_of_date ({as_of_str})."
            )
        elif effective_dt and effective_dt > target_date:
            status = "not_yet_effective"
            limitations.append(
                f"Document effective_date ({effective_dt}) is after as_of_date ({as_of_str}), "
                f"even though issued_date is {issued_dt or 'unknown'}."
            )
        elif effective_dt is None:
            limitations.append(
                "effective_date is not recorded; cannot confirm applicability solely from issued_date."
            )

        # 4. Check explicit invalidation / amendment evidence targeting doc_id
        active_invalidations: list[dict[str, Any]] = []
        active_amendments: list[dict[str, Any]] = []

        for edge in incoming:
            rtype = edge["relationship_type"]
            src_meta = registry_meta.get(edge["source_document_id"], {})
            src_eff = _parse_iso_date(src_meta.get("effective_date")) or _parse_iso_date(src_meta.get("issued_date"))

            # If source date is known and after target_date, it hadn't happened yet as of target_date
            if src_eff and src_eff > target_date:
                continue

            if rtype in INVALIDATING_TYPES:
                active_invalidations.append(edge)
            elif rtype in MODIFYING_TYPES:
                active_amendments.append(edge)

        if active_invalidations:
            status = "potentially_superseded_or_rescinded"
            types_str = ", ".join(sorted({e["relationship_type"] for e in active_invalidations}))
            limitations.append(
                f"Incoming {types_str} relationship evidence found targeting {doc_id}."
            )
        elif active_amendments and status == "undetermined":
            status = "amended_verify_latest_text"
            limitations.append(
                f"Document has incoming AMENDS/CLARIFIES edges; verify consolidated provisions as of {as_of_str}."
            )
        elif status == "undetermined":
            if effective_dt and effective_dt <= target_date:
                status = "effective_no_rescission_recorded"
                limitations.append(
                    "No rescission or supersession edge is recorded in the graph, "
                    "though external gazette updates not in the corpus may exist."
                )
            elif issued_dt and issued_dt <= target_date:
                status = "issued_before_as_of_date_effective_unverified"

        assessments.append(
            DocumentTemporalAssessment(
                document_id=doc_id,
                title=meta.get("title"),
                authority=meta.get("authority"),
                issued_date=str(issued_raw) if issued_raw else None,
                effective_date=str(effective_raw) if effective_raw else None,
                as_of_date=as_of_str,
                applicability_status=status,
                limitations=limitations,
                incoming_actions=incoming,
                outgoing_actions=outgoing,
                paths=traversal["paths"],
            )
        )

    summary_lines = [f"Temporal evaluation as of {as_of_str}:"]
    for a in assessments:
        summary_lines.append(
            f"- {a.document_id} (issued={a.issued_date or 'unknown'}, "
            f"effective={a.effective_date or 'unknown'}): status={a.applicability_status}"
        )
        for lim in a.limitations:
            summary_lines.append(f"    limitation: {lim}")

    return {
        "as_of_date": as_of_str,
        "assessments": [a.to_dict() for a in assessments],
        "relationship_evidence": list(all_edges.values()),
        "summary": "\n".join(summary_lines),
    }
