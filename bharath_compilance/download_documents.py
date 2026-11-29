"""
Bharat Compliance: best-effort downloader for official regulatory material.

Run from the bharath_compilance project root:
    python download_documents.py

Optional:
    python download_documents.py --authorities rbi sebi
    python download_documents.py --max-pages 100 --max-files 500

Output:
    data/raw/rbi/
    data/raw/sebi/
    data/raw/cbic/
    data/raw/income_tax/
    data/raw/manifest.csv

The crawler is deliberately bounded and polite. It saves discovered PDF files and
relevant regulatory HTML detail pages. It is not an exhaustive archive. Some
government sites may block automated access or reset connections; failures are
logged and do not stop other authorities.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import re
import sys
import time
from collections import deque
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urldefrag, urljoin, urlparse, unquote, parse_qs
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RAW_ROOT = ROOT / "data" / "raw"
MANIFEST = RAW_ROOT / "manifest.csv"

# A browser-like User-Agent is more compatible with some government sites.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36 BharatComplianceResearch/1.0"
)
TIMEOUT_SECONDS = 15
RETRIES = 3
RETRY_DELAY_SECONDS = 2
REQUEST_DELAY_SECONDS = 0.4
MAX_RESPONSE_BYTES = 80 * 1024 * 1024

SOURCES = {
    "rbi": {
        "domains": {"rbi.org.in", "www.rbi.org.in"},
        "seeds": [
            "https://www.rbi.org.in/scripts/BS_CircularIndexDisplay.aspx",
            "https://www.rbi.org.in/scripts/FS_Notification.aspx?fn=2",
            "https://www.rbi.org.in/Scripts/BS_ViewMasterDirections.aspx",
        ],
    },
    "sebi": {
        "domains": {"sebi.gov.in", "www.sebi.gov.in"},
        "seeds": ["https://www.sebi.gov.in/legal.html"],
    },
    "cbic": {
    "domains": {
        "taxinformation.cbic.gov.in",
        "www.cbic.gov.in",
        "cbic.gov.in",
        "cbic-gst.gov.in",
        "www.cbic-gst.gov.in",
    },
    "seeds": [
        "https://taxinformation.cbic.gov.in/",
        "https://www.cbic.gov.in/",
        "https://cbic-gst.gov.in/",
        "https://cbic-gst.gov.in/circulars-cgst.html",
        "https://cbic-gst.gov.in/central-tax-notifications.html",
    ],
},"income_tax": {
    "domains": {
        "incometaxindia.gov.in",
        "www.incometaxindia.gov.in",
        "egazette.gov.in",
    },
    "seeds": [
        "https://www.incometaxindia.gov.in/",
        "https://www.incometaxindia.gov.in/circulars",
        "https://www.incometaxindia.gov.in/notifications",
        "https://www.incometaxindia.gov.in/income-tax-act-202511",
        "https://www.incometaxindia.gov.in/income-tax-rule-2026",
    ],
},
}

# "legal" by itself is deliberately NOT considered regulatory evidence.
# This prevents pages such as SEBI internship/career portals being saved.
REGULATORY_WORDS = re.compile(
    r"(master.?direction|master.?circular|circular|notification|regulation|"
    r"guideline|gst|income.?tax|taxation|\bacts?\b|\brules?\b|"
    r"instruction|ordinance|tariff|customs|direct.?tax|indirect.?tax|"
    r"amendment|statutory.?order|\bso\s*\d+)",
    re.IGNORECASE,
)

IRRELEVANT_WORDS = re.compile(
    r"(internship|career|careers|recruitment|vacanc(y|ies)|job.?opening|"
    r"tender|procurement|application.?portal|apply.?online|"
    r"admission|event.?registration)",
    re.IGNORECASE,
)
SKIP_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".css", ".js", ".ico",
    ".zip", ".mp4", ".mp3", ".woff", ".woff2", ".ttf", ".xlsx", ".xls",
    ".doc", ".docx", ".ppt", ".pptx",
}


class AnchorParser(HTMLParser):
    """Collect href plus visible anchor text."""

    def __init__(self):
        super().__init__()
        self.anchors: list[tuple[str, str]] = []
        self.iframes: list[str] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag.lower() == "a":
            self._href = attrs_dict.get("href")
            self._text = []
        elif tag.lower() == "iframe":
            src = attrs_dict.get("src")
            if src:
                self.iframes.append(src)

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self._href is not None:
            self.anchors.append((self._href, " ".join(self._text).strip()))
            self._href = None
            self._text = []


def html_page_title_and_text(data: bytes) -> tuple[str, str]:
    """Extract a page title and readable text for basic relevance checks."""
    source = data.decode("utf-8", errors="ignore")
    title_match = re.search(r"<title[^>]*>(.*?)</title>", source, re.I | re.S)
    title = re.sub(r"\\s+", " ", title_match.group(1)).strip() if title_match else ""
    source = re.sub(r"<(script|style|noscript)[^>]*>.*?</\\1>", " ", source,
                    flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", source)
    text = re.sub(r"\\s+", " ", text)
    return title, text[:12000]


def is_regulatory_candidate(url: str, title: str) -> bool:
    """Accept only links whose URL/title indicates actual regulatory material."""
    evidence = unquote(url) + " " + (title or "")
    if IRRELEVANT_WORDS.search(evidence):
        return False
    return bool(REGULATORY_WORDS.search(evidence))


def fetch(url: str) -> tuple[bytes, str]:
    last_error = None
    for attempt in range(1, RETRIES + 1):
        try:
            req = Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "text/html,application/pdf,application/xhtml+xml,*/*;q=0.8",
                    "Accept-Language": "en-IN,en;q=0.9",
                    "Connection": "close",
                },
            )
            with urlopen(req, timeout=TIMEOUT_SECONDS) as response:
                content_type = response.headers.get("Content-Type", "").lower()
                data = response.read(MAX_RESPONSE_BYTES + 1)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise ValueError("Response exceeded 80 MB safety limit")
                return data, content_type
        except HTTPError as exc:
            # Retrying 403/404 repeatedly is unlikely to help.
            if exc.code in (403, 404, 410):
                raise
            last_error = exc
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = exc

        if attempt < RETRIES:
            logging.warning(
                "Request attempt %d/%d failed for %s: %s; retrying...",
                attempt, RETRIES, url, last_error
            )
            time.sleep(RETRY_DELAY_SECONDS * attempt)

    raise RuntimeError(f"Failed after {RETRIES} attempts: {last_error}")


def allowed(url: str, domains: set[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in domains)


def normalize(base: str, href: str) -> str | None:
    href = (href or "").strip()
    if not href or href.startswith(("mailto:", "javascript:", "tel:", "#")):
        return None
    result = urldefrag(urljoin(base, href))[0]
    if urlparse(result).scheme not in ("http", "https"):
        return None
    return result


def is_pdf_url(url: str) -> bool:
    return urlparse(url).path.lower().endswith(".pdf") or "download" in url.lower()


def extract_embedded_pdf_url(page_url: str, iframe_src: str) -> str | None:
    """Resolve SEBI-style PDF viewers whose iframe URL contains ?file=<PDF URL>."""
    viewer_url = normalize(page_url, iframe_src)
    if not viewer_url:
        return None
    query = parse_qs(urlparse(viewer_url).query)
    for values in query.values():
        for value in values:
            decoded = unquote(value).strip()
            if decoded.lower().split("?", 1)[0].endswith(".pdf"):
                if urlparse(decoded).scheme in ("http", "https"):
                    return urldefrag(decoded)[0]
                return urljoin(viewer_url, decoded)
    if is_pdf_url(viewer_url):
        return viewer_url
    return None


def is_html_url(url: str) -> bool:
    suffix = Path(urlparse(url).path.lower()).suffix
    return suffix in ("", ".html", ".htm", ".aspx", ".do", ".jsp", ".php")


def doc_type(text: str) -> str:
    value = text.lower()
    if "master" in value and "direction" in value:
        return "master_directions"
    if "master" in value and "circular" in value:
        return "master_circulars"
    if "circular" in value:
        return "circulars"
    if "notification" in value:
        return "notifications"
    if "regulation" in value:
        return "regulations"
    if "guideline" in value:
        return "guidelines"
    return "regulatory_material"


def filename_for(url: str, extension: str) -> str:
    name = Path(unquote(urlparse(url).path)).name or "regulatory_document"
    name = re.sub(r"[^\w.-]+", "_", name, flags=re.UNICODE).strip("._")
    name = Path(name).stem[:100] or "document"
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    return f"{name}_{digest}{extension}"


def load_seen() -> set[str]:
    seen = set()
    if MANIFEST.exists():
        with MANIFEST.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("source_url") and row.get("status") == "downloaded":
                    seen.add(row["source_url"])
    return seen


def log_manifest(authority, url, path, kind, status, error=""):
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    fields = [
        "authority", "document_type", "source_url", "local_path",
        "content_type", "status", "downloaded_at_utc", "error",
    ]
    exists = MANIFEST.exists()
    with MANIFEST.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "authority": authority,
            "document_type": kind,
            "source_url": url,
            "local_path": str(path.relative_to(ROOT)).replace("\\", "/") if path else "",
            "content_type": "application/pdf" if path and path.suffix == ".pdf" else
                            "text/html" if path else "",
            "status": status,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "error": error[:500],
        })


def save_candidate(authority, url, title, seen, force_html=False) -> bool:
    if url in seen:
        logging.info("SKIP already downloaded: %s", url)
        return False

    # Reject obvious non-regulatory links before making a network request.
    if not is_regulatory_candidate(url, title):
        logging.info("SKIP non-regulatory link: %s | %s", title, url)
        return False

    try:
        data, content_type = fetch(url)
        is_pdf = data.startswith(b"%PDF-")
        looks_html = (
            "html" in content_type
            or data.lstrip()[:100].lower().startswith((b"<!doctype html", b"<html"))
        )

        if is_pdf:
            extension = ".pdf"
        elif looks_html:
            page_title, _page_text = html_page_title_and_text(data)
            page_evidence = url + " " + title + " " + page_title
            if (IRRELEVANT_WORDS.search(page_evidence)
                    or not REGULATORY_WORDS.search(page_evidence)):
                logging.info("SKIP HTML without regulatory title: %s", url)
                return False
            extension = ".html"
        else:
            logging.info("SKIP unsupported response (%s): %s", content_type, url)
            return False

        if len(data) < 300:
            logging.warning("SKIP tiny response (%d bytes): %s", len(data), url)
            return False

        folder = RAW_ROOT / authority
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / filename_for(url, extension)
        destination.write_bytes(data)
        log_manifest(authority, url, destination, doc_type(url + " " + title), "downloaded")
        seen.add(url)
        logging.info("SAVED [%s] %s (%s bytes)", authority.upper(), destination.name, len(data))
        return True

    except Exception as exc:
        logging.warning("FAILED [%s] %s | %s", authority.upper(), url, exc)
        log_manifest(authority, url, None, doc_type(url + " " + title), "failed", str(exc))
        return False


def crawl_authority(authority, max_pages, max_files, max_depth, seen):
    cfg = SOURCES[authority]
    domains = cfg["domains"]
    queue = deque((url, 0) for url in cfg["seeds"])
    visited: set[str] = set()
    candidates: dict[str, str] = {}
    saved = 0
    output_folder = RAW_ROOT / authority
    output_folder.mkdir(parents=True, exist_ok=True)
    existing_count = sum(1 for item in output_folder.iterdir() if item.is_file())
    remaining_slots = max(0, max_files - existing_count)

    logging.info("\n========== %s ==========", authority.upper())
    logging.info("[%s] Existing files: %d; target cap: %d; remaining slots: %d",
                 authority.upper(), existing_count, max_files, remaining_slots)
    if remaining_slots == 0:
        logging.info("[%s] Already at the %d-file limit; skipping downloads.",
                     authority.upper(), max_files)
        return

    while queue and len(visited) < max_pages:
        url, depth = queue.popleft()
        if url in visited or not allowed(url, domains):
            continue
        visited.add(url)
        logging.info("[%s] Page %d/%d: %s",
                     authority.upper(), len(visited), max_pages, url)

        try:
            body, content_type = fetch(url)
        except Exception as exc:
            logging.warning("[%s] INDEX FAILED: %s | %s", authority.upper(), url, exc)
            continue

        if body.startswith(b"%PDF-"):
            if save_candidate(authority, url, "", seen):
                saved += 1
            continue

        if "html" not in content_type and b"<html" not in body[:2000].lower():
            continue

        parser = AnchorParser()
        try:
            parser.feed(body.decode("utf-8", errors="ignore"))
        except Exception as exc:
            logging.warning("Could not parse HTML at %s: %s", url, exc)
            continue

        # Some SEBI legal-detail pages embed the real PDF inside an iframe,
        # e.g. /web/?file=https://www.sebi.gov.in/.../document.pdf.
        # Capture that PDF URL directly instead of saving only the viewer page.
        page_title, _ = html_page_title_and_text(body)
        for iframe_src in parser.iframes:
            pdf_link = extract_embedded_pdf_url(url, iframe_src)
            if pdf_link and allowed(pdf_link, domains):
                candidates.setdefault(pdf_link, page_title)
                logging.info("[%s] Found embedded PDF: %s", authority.upper(), pdf_link)

        for href, title in parser.anchors:
            link = normalize(url, href)
            if not link or not allowed(link, domains):
                continue
            suffix = Path(urlparse(link).path.lower()).suffix
            if suffix in SKIP_EXTENSIONS:
                continue

            relevance = REGULATORY_WORDS.search(link + " " + title)
            if is_pdf_url(link) and is_regulatory_candidate(link, title):
                candidates.setdefault(link, title)
            elif is_html_url(link) and is_regulatory_candidate(link, title):
                # Keep regulatory detail pages; unrelated "Legal" pages are excluded.
                candidates.setdefault(link, title)
                if depth < max_depth and link not in visited:
                    queue.append((link, depth + 1))
            elif depth < max_depth and is_html_url(link) and link not in visited:
                # Follow same-site pages one level to find document listings.
                if depth == 0:
                    queue.append((link, depth + 1))

        time.sleep(REQUEST_DELAY_SECONDS)

    logging.info("[%s] Visited %d pages; discovered %d candidate links.",
                 authority.upper(), len(visited), len(candidates))

    ordered_candidates = sorted(
        candidates.items(),
        key=lambda item: (not is_pdf_url(item[0]), item[0])
    )
    for index, (url, title) in enumerate(ordered_candidates, start=1):
        if saved >= remaining_slots:
            logging.warning("[%s] Reached total file cap (%d).",
                            authority.upper(), max_files)
            break
        logging.info("[%s] Document %d/%d", authority.upper(), index, len(candidates))
        if save_candidate(authority, url, title, seen):
            saved += 1
        time.sleep(REQUEST_DELAY_SECONDS)

    logging.info("[%s] Finished: %d new files saved.", authority.upper(), saved)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorities", nargs="+", choices=list(SOURCES),
                        default=list(SOURCES))
    parser.add_argument("--max-pages", type=int, default=100)
    parser.add_argument("--max-files", type=int, default=100,
                        help="Maximum total files to keep per authority (including existing files)")
    parser.add_argument("--max-depth", type=int, default=2)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    seen = load_seen()

    logging.info("Project root: %s", ROOT)
    logging.info("Output directory: %s", RAW_ROOT)
    logging.info("Previously downloaded URLs in manifest: %d", len(seen))
    logging.info("Request timeout: %ds; retries: %d", TIMEOUT_SECONDS, RETRIES)

    for authority in args.authorities:
        try:
            crawl_authority(
                authority,
                max(1, args.max_pages),
                max(1, args.max_files),
                max(0, args.max_depth),
                seen,
            )
        except KeyboardInterrupt:
            raise
        except Exception:
            logging.exception("[%s] Unexpected error; continuing to next authority.",
                              authority.upper())

    logging.info("All selected authorities processed.")
    logging.info("Files: %s", RAW_ROOT)
    logging.info("Manifest: %s", MANIFEST)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Files already saved are preserved.")
        sys.exit(130)
