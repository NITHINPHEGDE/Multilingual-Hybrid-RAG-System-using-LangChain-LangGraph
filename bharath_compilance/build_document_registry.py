#!/usr/bin/env python3
"""
Build and maintain a provenance-aware registry for Bharat Compliance documents.

Run from the project root:
    python build_document_registry.py

Optional:
    python build_document_registry.py --raw-dir data/raw
    python build_document_registry.py --include-unverified

The script reads data/raw/manifest.csv, validates source hosts against an
official-domain allowlist, inspects PDF/HTML files, calculates SHA-256 checksums,
and upserts records into data/registry/documents.db. It also exports
data/registry/documents_registry.csv.

Dependencies:
    pip install pypdf langdetect
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sqlite3
import sys
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from langdetect import detect, LangDetectException
except ImportError:
    detect = None

    class LangDetectException(Exception):
        pass


ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = ROOT / "data" / "raw"
REGISTRY_DIR = ROOT / "data" / "registry"
DB_PATH = REGISTRY_DIR / "documents.db"
CSV_PATH = REGISTRY_DIR / "documents_registry.csv"
MANIFEST_PATH = DEFAULT_RAW_DIR / "manifest.csv"

# Only these government/regulator domains are accepted as official sources.
# Add a domain only after verifying that it is controlled by the relevant authority.
OFFICIAL_DOMAINS = {
    "rbi.org.in",
    "sebi.gov.in",
    "cbic.gov.in",
    "cbic-gst.gov.in",
    "taxinformation.cbic.gov.in",
    "incometaxindia.gov.in",
    "incometax.gov.in",
    "egazette.gov.in",
}

# Manually downloaded files whose official source URL is known from the download.
MANUAL_SOURCE_URLS = {
    "income_tax/income_tax_act_2025.pdf":
        "https://egazette.gov.in/WriteReadData/2025/265620.pdf?v=20261105142048",
}

REGISTRY_COLUMNS = [
    "document_id",
    "authority",
    "title",
    "document_type",
    "issued_date",
    "effective_date",
    "source_url",
    "language",
    "file_checksum",
    "extraction_status",
    "local_path",
]


class HTMLTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title_parts = []
        self.h1_parts = []
        self.text_parts = []
        self._in_title = False
        self._in_h1 = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "title":
            self._in_title = True
        elif tag == "h1":
            self._in_h1 = True

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
        elif tag == "h1":
            self._in_h1 = False

    def handle_data(self, data):
        value = " ".join(data.split())
        if not value:
            return
        self.text_parts.append(value)
        if self._in_title:
            self.title_parts.append(value)
        if self._in_h1:
            self.h1_parts.append(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_official_url(url: str) -> bool:
    if not url:
        return False
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    return any(host == domain or host.endswith("." + domain)
               for domain in OFFICIAL_DOMAINS)


def normalize_local_path(value: str) -> str:
    return str(value or "").replace("\\", "/").lstrip("./").lower()


def load_manifest(manifest_path: Path) -> dict[str, dict]:
    records = {}
    if not manifest_path.exists():
        print(f"WARNING: Manifest not found: {manifest_path}")
        return records

    with manifest_path.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            local_path = normalize_local_path(row.get("local_path", ""))
            if not local_path:
                continue
            # Prefer the most recent downloaded record for a local file.
            if row.get("status", "").lower() == "downloaded":
                records[local_path] = row
    return records


def extract_pdf(path: Path) -> tuple[str, str, str]:
    if PdfReader is None:
        raise RuntimeError(
            "Missing dependency 'pypdf'. Install it with: pip install pypdf"
        )

    reader = PdfReader(str(path))
    metadata = reader.metadata or {}
    metadata_title = str(metadata.get("/Title") or "").strip()

    chunks = []
    # Extract all pages to support date/language detection and downstream auditing.
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text:
            chunks.append(text)

    full_text = "\n".join(chunks)
    title = metadata_title or first_meaningful_line(full_text) or path.stem
    return title, full_text, "pdf_text_extracted" if len(full_text.strip()) >= 80 else "pdf_text_empty"


def extract_html(path: Path) -> tuple[str, str, str]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    parser = HTMLTextParser()
    parser.feed(raw)
    text = "\n".join(parser.text_parts)
    title = " ".join(parser.h1_parts).strip() or " ".join(parser.title_parts).strip()
    title = title or first_meaningful_line(text) or path.stem
    status = "html_text_extracted" if len(text.strip()) >= 80 else "html_text_empty"
    return title, text, status


def first_meaningful_line(text: str) -> str:
    for line in text.splitlines():
        line = " ".join(line.split()).strip(" -|:")
        if len(line) >= 12:
            return line[:300]
    return ""


def parse_date(text: str, keywords: tuple[str, ...] = ()) -> str:
    """Return ISO date only when a date appears near a relevant label."""
    sample = text[:30000]
    date_pattern = r"(\d{1,2}[./-]\d{1,2}[./-]\d{4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})"

    if keywords:
        for keyword in keywords:
            pattern = re.compile(
                rf"(?:{keyword})\s*(?:[:\-]|dated|on)?\s*{date_pattern}",
                re.IGNORECASE,
            )
            match = pattern.search(sample)
            if match:
                parsed = normalize_date(match.group(1))
                if parsed:
                    return parsed
        return ""

    match = re.search(date_pattern, sample)
    return normalize_date(match.group(1)) if match else ""


def normalize_date(value: str) -> str:
    value = value.strip().replace(",", "")
    formats = (
        "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
        "%d %B %Y", "%d %b %Y",
        "%B %d %Y", "%b %d %Y",
    )
    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    return ""


def infer_language(text: str) -> str:
    if not text or len(text.strip()) < 40:
        return "unknown"
    if detect is None:
        # Most downloaded regulatory source material is English, but do not guess.
        return "unknown"
    try:
        return detect(text[:10000])
    except LangDetectException:
        return "unknown"
    except Exception:
        return "unknown"


def infer_document_type(authority: str, manifest_type: str, title: str, text: str) -> str:
    candidate = f"{manifest_type} {title} {text[:5000]}".lower()
    rules = [
        ("master_direction", ("master direction", "master directions")),
        ("master_circular", ("master circular", "master circulars")),
        ("circular", ("circular",)),
        ("notification", ("notification", "gazette notification")),
        ("regulation", ("regulation", "regulations")),
        ("rules", ("rules", "rule")),
        ("act", ("act", "acts")),
        ("guideline", ("guideline", "guidelines")),
        ("instruction", ("instruction", "instructions")),
        ("faq", ("frequently asked questions", "faq")),
        ("form", ("form", "forms")),
    ]
    for label, terms in rules:
        if any(term in candidate for term in terms):
            return label
    return manifest_type or "unknown"


def authority_from_path(path: Path, raw_dir: Path) -> str:
    try:
        relative = path.relative_to(raw_dir)
        if relative.parts:
            return relative.parts[0].lower()
    except ValueError:
        pass
    return "unknown"


def create_database(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                authority TEXT NOT NULL,
                title TEXT,
                document_type TEXT,
                issued_date TEXT,
                effective_date TEXT,
                source_url TEXT NOT NULL,
                language TEXT,
                file_checksum TEXT NOT NULL,
                extraction_status TEXT NOT NULL,
                local_path TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_authority ON documents(authority)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_checksum ON documents(file_checksum)")


def upsert_record(record: dict):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO documents (
                document_id, authority, title, document_type, issued_date,
                effective_date, source_url, language, file_checksum,
                extraction_status, local_path, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(document_id) DO UPDATE SET
                authority=excluded.authority,
                title=excluded.title,
                document_type=excluded.document_type,
                issued_date=excluded.issued_date,
                effective_date=excluded.effective_date,
                source_url=excluded.source_url,
                language=excluded.language,
                extraction_status=excluded.extraction_status,
                local_path=excluded.local_path,
                updated_at_utc=excluded.updated_at_utc
        """, (
            record["document_id"], record["authority"], record["title"],
            record["document_type"], record["issued_date"], record["effective_date"],
            record["source_url"], record["language"], record["file_checksum"],
            record["extraction_status"], record["local_path"],
            datetime.utcnow().isoformat(timespec="seconds") + "Z",
        ))


def export_csv(csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("""
            SELECT document_id, authority, title, document_type, issued_date,
                   effective_date, source_url, language, file_checksum,
                   extraction_status, local_path
            FROM documents
            ORDER BY authority, title
        """).fetchall()
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(REGISTRY_COLUMNS)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Build Bharat Compliance document registry.")
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument(
        "--include-unverified",
        action="store_true",
        help="Include files without an official source URL (source_url remains blank).",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir).resolve()
    manifest_path = raw_dir / "manifest.csv"
    manifest = load_manifest(manifest_path)

    # Make the manually downloaded Income-tax Act traceable.
    for relative, source_url in MANUAL_SOURCE_URLS.items():
        manifest.setdefault(normalize_local_path(f"data/raw/{relative}"), {
            "authority": "income_tax",
            "document_type": "act",
            "source_url": source_url,
            "local_path": f"data/raw/{relative}",
            "status": "downloaded",
        })

    create_database(DB_PATH)

    files = [
        p for p in raw_dir.rglob("*")
        if p.is_file() and p.name.lower() != "manifest.csv"
        and p.suffix.lower() in {".pdf", ".html", ".htm"}
    ]

    added = 0
    skipped_unverified = 0
    failures = 0

    for path in files:
        relative_from_raw = path.relative_to(raw_dir).as_posix().lower()
        manifest_key = normalize_local_path(f"data/raw/{relative_from_raw}")
        row = manifest.get(manifest_key, {})
        source_url = (row.get("source_url") or "").strip()

        if not source_url:
            # Try matching manifest paths that were stored without data/raw prefix.
            row = manifest.get(relative_from_raw, row)
            source_url = (row.get("source_url") or "").strip()

        if not is_official_url(source_url):
            if not args.include_unverified:
                print(f"SKIP (no verified official source URL): {path.relative_to(raw_dir)}")
                skipped_unverified += 1
                continue
            source_url = ""

        authority = (row.get("authority") or authority_from_path(path, raw_dir)).lower()
        manifest_type = row.get("document_type", "") or ""

        try:
            if path.suffix.lower() == ".pdf":
                title, text, extraction_status = extract_pdf(path)
            else:
                title, text, extraction_status = extract_html(path)

            issued_date = parse_date(
                text,
                keywords=(r"date", r"dated", r"issued on", r"notification dated", r"circular dated"),
            )
            effective_date = parse_date(
                text,
                keywords=(r"effective from", r"with effect from", r"comes into force on",
                          r"shall come into force on", r"effective date"),
            )
            language = infer_language(text)
            checksum = sha256_file(path)
            document_id = "doc_" + checksum[:20]
            document_type = infer_document_type(authority, manifest_type, title, text)

            record = {
                "document_id": document_id,
                "authority": authority,
                "title": title[:500],
                "document_type": document_type,
                "issued_date": issued_date,
                "effective_date": effective_date,
                "source_url": source_url,
                "language": language,
                "file_checksum": checksum,
                "extraction_status": extraction_status,
                "local_path": path.relative_to(ROOT).as_posix(),
            }
            upsert_record(record)
            added += 1
            print(f"REGISTERED [{authority.upper()}] {path.name} -> {document_id} ({extraction_status})")
        except Exception as exc:
            failures += 1
            print(f"ERROR {path}: {exc}", file=sys.stderr)

    export_csv(CSV_PATH)

    print("\n========== REGISTRY SUMMARY ==========")
    print(f"Files discovered: {len(files)}")
    print(f"Records processed/upserted: {added}")
    print(f"Skipped (unverified source): {skipped_unverified}")
    print(f"Extraction/processing errors: {failures}")
    print(f"SQLite registry: {DB_PATH}")
    print(f"CSV export: {CSV_PATH}")
    print("Note: blank issued/effective dates mean they were not confidently extracted; do not guess them.")


if __name__ == "__main__":
    main()
