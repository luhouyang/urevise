"""
UTPedia Paper Downloader
========================
Reads heyzine_courses.json, visits each eprint URL, scrapes the PDF
download link and metadata, then saves files organised as:

  downloaded_papers/
    CODE1_CODE2 - Course Name/
      eprint_28379/
        paper.pdf
        metadata.txt

Login:
  UTPedia requires authentication to download PDFs.
  Set credentials via env vars or CLI flags:
    set UTPEDIA_USER=myuser && set UTPEDIA_PASS=mypass   (Windows)
    export UTPEDIA_USER=myuser UTPEDIA_PASS=mypass        (Linux/Mac)
  Or: python download_papers.py --user myuser --password mypass

Install:
  pip install requests beautifulsoup4

Usage:
  python download_papers.py
  python download_papers.py --limit 10
  python download_papers.py --retry-only
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse
import random

import requests
from bs4 import BeautifulSoup


# ── Configuration ─────────────────────────────────────────────────────────────

INPUT_JSON    = "heyzine_courses.json"
OUTPUT_DIR    = "downloaded_papers"
FAILED_JSON   = "failed_downloads.json"
DELAY         = 1.1
TIMEOUT       = 30
MAX_RETRIES   = 3

UTPEDIA_USERNAME  = os.environ.get("UTPEDIA_USER", "")
UTPEDIA_PASSWORD  = os.environ.get("UTPEDIA_PASS", "")
UTPEDIA_BASE      = "https://utpedia.utp.edu.my"
UTPEDIA_LOGIN_URL = f"{UTPEDIA_BASE}/cgi/users/login"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


# ── Force HTTPS ───────────────────────────────────────────────────────────────

def to_https(url: str) -> str:
    return "https://" + url[7:] if url.startswith("http://") else url


# ── Login ─────────────────────────────────────────────────────────────────────

def login(session: requests.Session) -> bool:
    """
    Log into UTPedia via the EPrints login form and verify the session cookie
    is stored. EPrints sets a cookie named 'eprints_session' on success.
    """
    if not UTPEDIA_USERNAME or not UTPEDIA_PASSWORD:
        print("[*] No credentials — attempting without login.")
        print("    Pass --user / --password or set UTPEDIA_USER / UTPEDIA_PASS.")
        return False

    print(f"[*] Logging in as '{UTPEDIA_USERNAME}' ...")
    print(f"    POST -> {UTPEDIA_LOGIN_URL}")

    # Step 1: GET login page to capture hidden fields + set initial cookies
    try:
        r = session.get(UTPEDIA_LOGIN_URL, headers=HEADERS, timeout=TIMEOUT)
    except requests.RequestException as e:
        print(f"    [!] Cannot reach login page: {e}")
        return False

    soup = BeautifulSoup(r.text, "html.parser")

    # Collect ALL hidden input fields from the form
    payload: dict[str, str] = {}
    form = soup.find("form")
    if form:
        for inp in form.find_all("input"):
            name = inp.get("name", "")
            val  = inp.get("value", "")
            if name:
                payload[name] = val

    # Override with our credentials using EPrints field names
    payload["login_username"] = UTPEDIA_USERNAME
    payload["login_password"] = UTPEDIA_PASSWORD
    payload["_action_login"]  = "Login"
    # Clean up any generic field names that might conflict
    payload.pop("username", None)
    payload.pop("password", None)
    payload.pop("action_login", None)

    # Determine form action URL
    action = UTPEDIA_LOGIN_URL
    if form and form.get("action"):
        action = to_https(urljoin(UTPEDIA_BASE, form["action"]))

    print(f"    Form action: {action}")
    print(f"    Hidden fields found: {[k for k in payload if k not in ('login_username','login_password')]}")

    # Step 2: POST credentials
    try:
        resp = session.post(
            action,
            data=payload,
            headers={
                **HEADERS,
                "Content-Type": "application/x-www-form-urlencoded",
                "Referer": UTPEDIA_LOGIN_URL,
                "Origin":  UTPEDIA_BASE,
            },
            timeout=TIMEOUT,
            allow_redirects=True,
        )
    except requests.RequestException as e:
        print(f"    [!] Login POST failed: {e}")
        return False

    # Step 3: Diagnose the result
    print(f"    Response URL    : {resp.url}")
    print(f"    Response status : {resp.status_code}")

    # Show all cookies the session now holds
    cookie_names = [c.name for c in session.cookies]
    print(f"    Session cookies : {cookie_names}")

    # EPrints sets 'eprints_session' on successful login
    has_session_cookie = any(
        "session" in c.name.lower() or "eprints" in c.name.lower()
        for c in session.cookies
    )

    # Also check page content for logout link
    page_indicates_login = (
        "logout" in resp.text.lower()
        or "sign out" in resp.text.lower()
        or "log out" in resp.text.lower()
    )

    if has_session_cookie or page_indicates_login:
        print(f"    [OK] Login successful — session cookie established.")
        return True
    else:
        print(f"    [!] Login appears to have failed.")
        print(f"        No session cookie found and no logout link detected.")
        # Print a snippet of the response to help debug
        snippet = resp.text[:800].replace('\n', ' ')
        print(f"        Response snippet: {snippet}")
        return False


# ── Failure store ─────────────────────────────────────────────────────────────

def load_failed(path: str) -> dict[str, dict]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            records = json.load(f)
        return {r["url"]: r for r in records if "url" in r}
    except Exception:
        return {}


def save_failed(path: str, failures: dict[str, dict]):
    records = sorted(failures.values(), key=lambda r: r.get("url", ""))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


# ── Helpers ───────────────────────────────────────────────────────────────────

def safe_dirname(s: str, maxlen: int = 80) -> str:
    # 1. Remove illegal characters
    s = re.sub(r'[\\/:*?"<>|]', '_', s)
    
    # 2. Collapse multiple spaces into one
    s = re.sub(r'\s+', ' ', s).strip()
    
    # 3. CRITICAL: Remove trailing dots or spaces specifically for Windows
    s = s.rstrip('. ')
    
    # 4. Enforce length limit
    return s[:maxlen].strip()


def eprint_id_from_url(url: str) -> str:
    m = re.search(r'/eprint/(\d+)', url)
    return m.group(1) if m else re.sub(r'[^a-z0-9]', '_', url.lower())[-20:]


def get_with_retry(url: str, session: requests.Session,
                   stream: bool = False) -> requests.Response | None:
    url = to_https(url)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = session.get(
                url, headers=HEADERS, timeout=TIMEOUT,
                stream=stream, allow_redirects=True,
            )
            if r.status_code == 200:
                if not stream and "action_login" in r.text and "login" in r.url:
                    print(f"      [!] Redirected to login — session may have expired")
                    return None
                return r
            elif r.status_code == 404:
                print(f"      404 Not Found: {url}")
                return None
            elif r.status_code in (401, 403):
                print(f"      HTTP {r.status_code} — access denied: {url}")
                return None
            else:
                print(f"      HTTP {r.status_code} (attempt {attempt}): {url}")
        except requests.RequestException as e:
            print(f"      Request error (attempt {attempt}): {e}")
        if attempt < MAX_RETRIES:
            time.sleep(2 ** attempt)
    return None


# ── EPrints scraper ───────────────────────────────────────────────────────────

def scrape_eprint_page(url: str, session: requests.Session) -> dict | None:
    url = to_https(url)
    r = get_with_retry(url, session)
    if r is None:
        return None

    soup = BeautifulSoup(r.text, "html.parser")

    def meta(name):
        tag = soup.find("meta", {"name": name})
        return tag["content"].strip() if tag and tag.get("content") else ""

    def meta_all(name):
        return [t["content"].strip()
                for t in soup.find_all("meta", {"name": name})
                if t.get("content")]

    title   = meta("eprints.title") or meta("DC.title") or ""
    year    = meta("eprints.date")  or meta("DC.date")  or ""
    authors = meta_all("eprints.creators_name") or meta_all("DC.creator")

    if not title:
        h1 = soup.find("h1", class_=re.compile("ep_title|title"))
        title = h1.get_text(strip=True) if h1 else ""

    abstract = ""
    for sel in [{"class": re.compile(r"ep_abstract|abstract")}, {"id": "abstract"}]:
        tag = soup.find(["p", "div", "td"], sel)
        if tag:
            abstract = tag.get_text(" ", strip=True)
            break

    pdf_urls: list[str] = []

    for a in soup.find_all("a", class_=re.compile("ep_document_link")):
        href = a.get("href", "")
        if href.lower().endswith(".pdf"):
            pdf_urls.append(to_https(urljoin(UTPEDIA_BASE, href)))

    if not pdf_urls:
        area = soup.find("div", id=re.compile("ep_summary_content|content")) or soup
        for a in area.find_all("a", href=re.compile(r'\.pdf', re.I)):
            if a.get("href"):
                pdf_urls.append(to_https(urljoin(UTPEDIA_BASE, a["href"])))

    if not pdf_urls:
        for a in soup.find_all("a", href=re.compile(r'/(files|archive)/.*\.pdf', re.I)):
            pdf_urls.append(to_https(urljoin(UTPEDIA_BASE, a["href"])))

    if not pdf_urls:
        eprint_id = eprint_id_from_url(url)
        if eprint_id.isdigit():
            for a in soup.find_all("a", href=re.compile(rf'/eprint/{eprint_id}/\d+')):
                href = a.get("href", "")
                if href:
                    pdf_urls.append(to_https(urljoin(UTPEDIA_BASE, href)))

    seen: set[str] = set()
    unique_pdfs = [u for u in pdf_urls if not (u in seen or seen.add(u))]

    return {
        "title": title, "authors": authors, "year": year,
        "abstract": abstract, "pdf_urls": unique_pdfs, "eprint_url": url,
    }


def download_pdf(pdf_url: str, dest: Path, session: requests.Session) -> bool:
    pdf_url = to_https(pdf_url)
    r = get_with_retry(pdf_url, session, stream=True)
    if r is None:
        return False
    ctype = r.headers.get("content-type", "")
    if not any(x in ctype for x in ("pdf", "octet-stream")) \
            and not pdf_url.lower().endswith(".pdf"):
        print(f"      Unexpected content-type: {ctype}")
        return False
    try:
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)
        return dest.stat().st_size > 1000
    except Exception as e:
        print(f"      Write error: {e}")
        return False


def write_metadata(path: Path, course: dict, eprint: dict, pdf_filename: str):
    lines = [
        f"Course Code  : {course.get('course_code', '')}",
        f"Course Name  : {course.get('course_name', '')}",
        f"Eprint URL   : {eprint.get('eprint_url', '')}",
        f"PDF File     : {pdf_filename}",
        f"Title        : {eprint.get('title', '')}",
        f"Authors      : {', '.join(eprint.get('authors', []))}",
        f"Year         : {eprint.get('year', '')}",
        f"Abstract     :", "",
        eprint.get("abstract", ""),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ── Build the work queue ──────────────────────────────────────────────────────

def build_queue(courses, failures, output_root, retry_only):
    queue = []
    skipped_done = skipped_ok = skipped_scope = 0

    for course in courses:
        url = to_https(course.get("url", "").strip())
        if not url or not url.startswith("http"):
            continue

        code_part   = safe_dirname(course.get("course_code","UNKNOWN").replace("/","_"), 40)
        name_part   = safe_dirname(course.get("course_name","Unknown"), 50)
        folder_name = f"{code_part} - {name_part}" if code_part else name_part
        eprint_id   = eprint_id_from_url(url)
        pdf_path    = (output_root / safe_dirname(folder_name, 90)
                       / f"eprint_{eprint_id}" / "paper.pdf")

        if pdf_path.exists():
            skipped_done += 1
            continue
        if retry_only and url not in failures:
            skipped_scope += 1
            continue
        if failures.get(url, {}).get("status") == "ok":
        # if url in failures:
            skipped_ok += 1
            continue

        queue.append(course)

    print(f"[*] Queue: {len(queue)} to process  |  "
          f"skipped: {skipped_done} on-disk, {skipped_ok} prev-ok"
          + (f", {skipped_scope} out-of-scope (--retry-only)" if retry_only else ""))
    return queue


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit",      type=int, default=0)
    parser.add_argument("--retry-only", action="store_true")
    parser.add_argument("--input",      default=INPUT_JSON)
    parser.add_argument("--output",     default=OUTPUT_DIR)
    parser.add_argument("--failed",     default=FAILED_JSON)
    parser.add_argument("--user",       default="lu_22012138@utp.edu.my")
    parser.add_argument("--password",   default="@#Kuroiro04063")
    args = parser.parse_args()

    global UTPEDIA_USERNAME, UTPEDIA_PASSWORD
    if args.user:     UTPEDIA_USERNAME = args.user
    if args.password: UTPEDIA_PASSWORD = args.password

    if not Path(args.input).exists():
        print(f"[ERROR] Input not found: {args.input}")
        sys.exit(1)

    with open(args.input, encoding="utf-8") as f:
        all_courses = json.load(f).get("courses", [])
    if args.limit:
        all_courses = all_courses[:args.limit]

    print(f"[*] {len(all_courses)} total course entries in '{args.input}'")

    output_root = Path(args.output)
    output_root.mkdir(exist_ok=True)

    failures = load_failed(args.failed)
    prev_fail_count = sum(1 for r in failures.values() if r.get("status") != "ok")
    if failures:
        print(f"[*] Loaded {len(failures)} records from '{args.failed}' "
              f"({prev_fail_count} still failing)")

    queue = build_queue(all_courses, failures, output_root, args.retry_only)
    if not queue:
        print("[*] Nothing to do.")
        return

    session = requests.Session()
    login(session)

    # ── Debug: print cookies and test a protected URL with --limit 1 ──────────
    if args.limit and args.limit <= 3:
        print(f"\n[DEBUG] All session cookies after login:")
        for c in session.cookies:
            print(f"  {c.name} = {c.value[:40]}...  (domain={c.domain})")

    total_ok = total_fail = newly_fixed = 0

    for i, course in enumerate(queue, 1):
        url         = to_https(course.get("url", "").strip())
        course_code = course.get("course_code", "UNKNOWN").strip()
        course_name = course.get("course_name", "Unknown Course").strip()
        was_failing = url in failures and failures[url].get("status") != "ok"

        code_part   = safe_dirname(course_code.replace("/", "_"), 40)
        name_part   = safe_dirname(course_name, 50)
        folder_name = f"{code_part} - {name_part}" if code_part else name_part
        course_dir  = output_root / safe_dirname(folder_name, 90)
        course_dir.mkdir(exist_ok=True)

        eprint_id  = eprint_id_from_url(url)
        eprint_dir = course_dir / f"eprint_{eprint_id}"
        pdf_dest   = eprint_dir / "paper.pdf"
        meta_dest  = eprint_dir / "metadata.txt"
        eprint_dir.mkdir(exist_ok=True)

        print(f"\n[{i}/{len(queue)}] {course_code} | eprint {eprint_id}"
              + (" [retrying]" if was_failing else ""))
        print(f"    {url}")

        time.sleep(DELAY + random.random())
        eprint = scrape_eprint_page(url, session)

        if eprint is None:
            print(f"    [FAIL] Could not fetch page")
            total_fail += 1
            failures[url] = {
                "url": url, "status": "fetch_failed",
                "course_code": course_code, "course_name": course_name,
                "reason": "HTTP error or timeout fetching eprint page",
            }
            save_failed(args.failed, failures)
            continue

        print(f"    Title : {eprint['title'][:70] or '(no title)'}")
        print(f"    PDFs  : {len(eprint['pdf_urls'])} found")

        if not eprint["pdf_urls"]:
            print(f"    [FAIL] No PDF links on page")
            write_metadata(meta_dest, course, eprint, "NOT_FOUND")
            total_fail += 1
            failures[url] = {
                "url": url, "status": "no_pdf",
                "course_code": course_code, "course_name": course_name,
                "title": eprint["title"],
                "reason": "Eprint page loaded but contained no PDF links",
            }
            save_failed(args.failed, failures)
            continue

        downloaded_any = False
        failed_pdf_urls = []

        for idx, pdf_url in enumerate(eprint["pdf_urls"]):
            dest = pdf_dest if idx == 0 else eprint_dir / f"paper_{idx + 1}.pdf"
            time.sleep(DELAY)
            print(f"    Downloading: {pdf_url}")
            ok = download_pdf(pdf_url, dest, session)
            if ok:
                print(f"    [OK] {dest.name} ({dest.stat().st_size // 1024} KB)")
                downloaded_any = True
            else:
                print(f"    [FAIL] Could not download {pdf_url}")
                failed_pdf_urls.append(pdf_url)

        write_metadata(meta_dest, course, eprint,
                       pdf_dest.name if downloaded_any else "DOWNLOAD_FAILED")

        if downloaded_any:
            total_ok += 1
            if was_failing: newly_fixed += 1
            failures[url] = {
                "url": url, "status": "ok",
                "course_code": course_code, "course_name": course_name,
                "title": eprint["title"], "folder": str(course_dir.name),
            }
        else:
            total_fail += 1
            failures[url] = {
                "url": url, "status": "pdf_download_failed",
                "course_code": course_code, "course_name": course_name,
                "title": eprint["title"],
                "reason": "PDF URL(s) found but all downloads failed",
                "pdf_urls_attempted": failed_pdf_urls,
            }

        save_failed(args.failed, failures)

    still_failing = sum(1 for r in failures.values() if r.get("status") != "ok")

    print(f"\n{'='*58}")
    print(f"  This run — succeeded : {total_ok}")
    print(f"  This run — failed    : {total_fail}")
    if newly_fixed:
        print(f"  Previously failing, now fixed : {newly_fixed}")
    print(f"  Still failing (total): {still_failing}")
    print(f"  Output folder        : {output_root.resolve()}")
    print(f"  Failure file         : {Path(args.failed).resolve()}")
    print(f"{'='*58}")
    if still_failing:
        print(f"\n  To retry failures only:")
        print(f"    python download_papers.py --retry-only")


if __name__ == "__main__":
    main()