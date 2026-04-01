"""
Heyzine Flipbook Link Extractor — v4 (Table-aware PDF extraction)
=================================================================
The PDF uses 3-column tables: Course Code | Course Name | Links
This version extracts tables per page using pdfplumber, then matches
each link URL (from pypdf annotations) to the correct table row.

Install:
  pip install requests pypdf pdfplumber

Run:
  python scrape_heyzine.py
"""

import json
import re
import sys
import requests
import pdfplumber
from pypdf import PdfReader
from pathlib import Path


# ── Configuration ─────────────────────────────────────────────────────────────

FLIPBOOK_URL = "https://heyzine.com/flip-book/445265ceed.html"
PDF_CACHE    = "flipbook_cache.pdf"
OUTPUT_FILE  = "heyzine_courses.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


# ── Step 1: Extract PDF URL from Heyzine page HTML ────────────────────────────

def get_pdf_url(flipbook_url: str) -> str:
    print(f"[1] Fetching page HTML: {flipbook_url}")
    r = requests.get(flipbook_url, headers=HEADERS, timeout=30)
    r.raise_for_status()

    m = re.search(r'"name"\s*:\s*"([^"]+\.pdf)"', r.text)
    if not m:
        raise RuntimeError("Could not find PDF filename in page HTML.")

    pdf_filename = m.group(1)
    cdn_match    = re.search(r'(https://cdnc\.heyzine\.com)', r.text)
    cdn_base     = cdn_match.group(1) if cdn_match else "https://cdnc.heyzine.com"
    pdf_url      = f"{cdn_base}/files/uploaded/v3/{pdf_filename}"
    print(f"    -> PDF URL: {pdf_url}")
    return pdf_url


# ── Step 2: Download the PDF ──────────────────────────────────────────────────

def download_pdf(pdf_url: str, cache_path: str) -> str:
    if Path(cache_path).exists():
        size = Path(cache_path).stat().st_size
        print(f"[2] Using cached PDF ({size:,} bytes): {cache_path}")
        return cache_path

    print(f"[2] Downloading PDF -> {cache_path}  (this may take a minute...)")
    r = requests.get(pdf_url, headers=HEADERS, stream=True, timeout=120)
    r.raise_for_status()

    total      = int(r.headers.get("content-length", 0))
    downloaded = 0
    with open(cache_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                print(f"    {downloaded/total*100:5.1f}%", end="\r")

    print(f"\n    Done. {downloaded:,} bytes saved.")
    return cache_path


# ── Helpers ───────────────────────────────────────────────────────────────────

def clean(s) -> str:
    """Collapse whitespace/newlines in a string or list of strings."""
    if s is None:
        return ""
    if isinstance(s, list):
        s = " ".join(str(x) for x in s if x)
    return re.sub(r'\s+', ' ', str(s)).strip()


def rejoin_broken_codes(text: str) -> str:
    """
    PDF line-wrapping splits course codes mid-token, e.g.:
        "PE B4133"   -> "PEB4133"
        "PDB1 012"   -> "PDB1012"
        "F\\nDM1023"  -> "FDM1023"
        "FF\\nM1023"  -> "FFM1023"

    Runs multiple passes so chained splits all get resolved.
    """
    # Step 1: collapse newlines to spaces so we work in 1D
    t = re.sub(r'\r?\n', ' ', text)

    # Step 2: multi-pass rejoining — stops when no more changes occur
    for _ in range(5):
        prev = t
        # Letters + space + (optional letters +) digits -> valid code?
        # e.g. "PE B4133", "FF M1023", "F DM1023"
        t = re.sub(
            r'(?<![A-Z0-9])([A-Z]{1,4})\s+([A-Z]{0,3}\d{3,4}[A-Z]?\d*)',
            lambda m: _try_rejoin(m), t
        )
        # Digits suffix split: "PDB1 012" -> "PDB1012"
        t = re.sub(
            r'([A-Z]{2,4}\d{1,3})\s+(\d{1,3})(?=[/\s]|$)',
            lambda m: _try_rejoin_digit(m), t
        )
        if t == prev:
            break

    t = re.sub(r'  +', ' ', t)
    return t.strip()


def _try_rejoin(m: re.Match) -> str:
    """Join 'XY' + ' ' + 'Z1234' -> 'XYZ1234' only if result looks like a code."""
    candidate = m.group(1) + m.group(2)
    if re.fullmatch(r'[A-Z]{2,4}\d{3,4}[A-Z]?\d*', candidate):
        return candidate
    return m.group(0)   # leave unchanged


def _try_rejoin_digit(m: re.Match) -> str:
    """Join 'PDB1' + ' ' + '012' -> 'PDB1012' only if result looks like a code."""
    candidate = m.group(1) + m.group(2)
    if re.fullmatch(r'[A-Z]{2,4}\d{3,4}[A-Z]?\d*', candidate):
        return candidate
    return m.group(0)


def parse_codes(text: str) -> list[str]:
    """
    Extract all course codes, first repairing any line-break splits.
    Returns deduplicated list preserving order.
    """
    repaired = rejoin_broken_codes(text or "")
    codes = re.findall(r'\b[A-Z]{2,4}\d{3,4}[A-Z]?\d*\b', repaired)
    # Deduplicate while preserving order
    seen: set[str] = set()
    result = []
    for c in codes:
        if c not in seen:
            seen.add(c)
            result.append(c)
    return result


# ── Step 3: Extract per-page annotations (link rect -> URL) ──────────────────

def get_page_annotations(reader: PdfReader, page_idx: int) -> list[dict]:
    """Return list of {url, x0, y0, x1, y1} for all URI links on a page."""
    page  = reader.pages[page_idx]
    annots = page.get("/Annots")
    if not annots:
        return []

    links = []
    for ref in annots:
        try:
            annot = ref.get_object()
        except Exception:
            continue

        if annot.get("/Subtype") != "/Link":
            continue
        action = annot.get("/A")
        if not action:
            continue
        uri = action.get("/URI")
        if not uri or not str(uri).startswith("http"):
            continue

        rect = annot.get("/Rect")
        if not rect:
            continue

        links.append({
            "url": str(uri),
            # PDF coords: origin bottom-left
            "pdf_x0": float(rect[0]),
            "pdf_y0": float(rect[1]),
            "pdf_x1": float(rect[2]),
            "pdf_y1": float(rect[3]),
        })

    return links


# ── Step 4: Table-aware extraction ────────────────────────────────────────────

def extract_all(pdf_path: str) -> list[dict]:
    reader  = PdfReader(pdf_path)
    results = []
    seen_urls: set[str] = set()

    # Table extraction settings tuned for 3-column course tables
    table_settings = {
        "vertical_strategy":   "lines",
        "horizontal_strategy": "lines",
        "snap_tolerance":      5,
        "join_tolerance":      3,
    }

    print(f"[3] Processing {len(reader.pages)} pages...")

    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, plumber_page in enumerate(pdf.pages):
            page_num    = page_idx + 1
            page_height = float(plumber_page.height)

            if page_num % 100 == 0 or page_num == 1:
                print(f"    -> Page {page_num}/{len(reader.pages)}")

            # Get all link annotations for this page
            annotations = get_page_annotations(reader, page_idx)
            if not annotations:
                continue

            # Convert annotation rects from PDF coords to pdfplumber coords
            # PDF: y=0 at bottom.  pdfplumber: y=0 at top.
            for a in annotations:
                a["pl_x0"] = a["pdf_x0"]
                a["pl_y0"] = page_height - a["pdf_y1"]   # top of rect
                a["pl_x1"] = a["pdf_x1"]
                a["pl_y1"] = page_height - a["pdf_y0"]   # bottom of rect
                a["pl_y_mid"] = (a["pl_y0"] + a["pl_y1"]) / 2

            # ── Try table extraction first ────────────────────────────────────
            tables_used = False
            try:
                tables = plumber_page.extract_tables(table_settings)

                # We need both the table data AND the bounding box of each cell
                # to match link Y positions to table rows.
                # Use find_tables() which returns Table objects with bbox info.
                table_objs = plumber_page.find_tables(table_settings)

                for tbl_obj, tbl_data in zip(table_objs, tables):
                    if not tbl_data:
                        continue

                    # Build row bounding boxes from the table's cells
                    # tbl_obj.cells is a list of (x0,y0,x1,y1) per cell
                    # Group cells by row index
                    rows_bbox: dict[int, dict] = {}
                    for cell_bbox in tbl_obj.cells:
                        # Find which row this cell belongs to
                        cell_y_mid = (cell_bbox[1] + cell_bbox[3]) / 2
                        # Match to tbl_data rows
                        row_idx = _find_row_for_y(tbl_obj, cell_y_mid)
                        if row_idx is None:
                            continue
                        if row_idx not in rows_bbox:
                            rows_bbox[row_idx] = {
                                "y0": cell_bbox[1], "y1": cell_bbox[3]
                            }
                        else:
                            rows_bbox[row_idx]["y0"] = min(rows_bbox[row_idx]["y0"], cell_bbox[1])
                            rows_bbox[row_idx]["y1"] = max(rows_bbox[row_idx]["y1"], cell_bbox[3])

                    # For each annotation, find which table row it belongs to
                    for annot in annotations:
                        url = annot["url"]
                        if url in seen_urls:
                            continue

                        y_mid = annot["pl_y_mid"]

                        # Find row whose Y range contains this annotation
                        matched_row_idx = None
                        for row_idx, bbox in rows_bbox.items():
                            if bbox["y0"] - 5 <= y_mid <= bbox["y1"] + 5:
                                matched_row_idx = row_idx
                                break

                        if matched_row_idx is None:
                            continue

                        row = tbl_data[matched_row_idx]

                        # Expected columns: [Course Code, Course Name, Link text]
                        # Pass raw cell text (with newlines intact) into
                        # rejoin_broken_codes BEFORE collapsing whitespace,
                        # so split tokens like "PE\nB4133" or "PDB1\n012"
                        # are repaired before regex matching.
                        raw_col0 = str(row[0]) if len(row) > 0 and row[0] else ""
                        raw_col1 = str(row[1]) if len(row) > 1 and row[1] else ""

                        col0 = re.sub(r'\s+', ' ', rejoin_broken_codes(raw_col0)).strip()
                        col1 = clean(raw_col1)

                        codes = parse_codes(col0)
                        course_code = "/".join(dict.fromkeys(codes))
                        course_name = col1

                        # Fallback: if col0 empty, try last column
                        if not course_code:
                            raw_last = str(row[-1]) if row and row[-1] else ""
                            fallback_codes = parse_codes(rejoin_broken_codes(raw_last))
                            course_code = "/".join(dict.fromkeys(fallback_codes))

                        seen_urls.add(url)
                        results.append({
                            "course_code": course_code,
                            "course_name": course_name,
                            "url":         url,
                            "page":        page_num,
                        })
                        tables_used = True

            except Exception as e:
                pass  # Fall through to word-based extraction

            # ── Fallback: word-proximity extraction for non-table pages ───────
            if not tables_used:
                try:
                    # Extract words grouped into lines by Y position
                    words = plumber_page.extract_words(
                        keep_blank_chars=False,
                        use_text_flow=True,
                        extra_attrs=["size"]
                    )

                    for annot in annotations:
                        url = annot["url"]
                        if url in seen_urls:
                            continue

                        y_mid     = annot["pl_y_mid"]
                        tolerance = 15

                        # Grab all words within vertical tolerance of the link
                        nearby = [
                            w["text"] for w in words
                            if abs(w["top"] - y_mid) < tolerance
                        ]
                        row_text = clean(" ".join(nearby))

                        codes = parse_codes(row_text)
                        course_code = "/".join(dict.fromkeys(codes))
                        course_name = re.sub(r'\b[A-Z]{2,4}\d{3,4}[A-Z]?\d*\b', '', row_text)
                        course_name = re.sub(r'[/\s]+', ' ', course_name).strip(" /–-:")

                        seen_urls.add(url)
                        results.append({
                            "course_code": course_code,
                            "course_name": course_name,
                            "url":         url,
                            "page":        page_num,
                        })

                except Exception:
                    pass

    print(f"    Found {len(results)} unique links.")
    return results


def _find_row_for_y(tbl_obj, y_mid: float):
    """Find the row index in a pdfplumber Table that contains the given Y coord."""
    try:
        # tbl_obj.rows is a list of TableRow objects with bbox attribute
        for i, row in enumerate(tbl_obj.rows):
            if row.bbox[1] - 5 <= y_mid <= row.bbox[3] + 5:
                return i
    except Exception:
        pass
    return None


# ── Step 5: Save JSON ─────────────────────────────────────────────────────────

def save_json(courses: list[dict], pdf_url: str):
    output = {
        "metadata": {
            "flipbook_url": FLIPBOOK_URL,
            "pdf_url":      pdf_url,
            "total_pages":  max((c["page"] for c in courses), default=0),
            "total_links":  len(courses),
        },
        "courses": courses,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Saved {len(courses)} entries -> '{OUTPUT_FILE}'")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    pdf_url  = get_pdf_url(FLIPBOOK_URL)
    pdf_path = download_pdf(pdf_url, PDF_CACHE)
    courses  = extract_all(pdf_path)
    courses.sort(key=lambda x: (x["page"], x["course_code"]))
    save_json(courses, pdf_url)


if __name__ == "__main__":
    main()