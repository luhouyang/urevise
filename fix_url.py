import argparse
import os
import re
import requests
from bs4 import BeautifulSoup
from pathlib import Path
from urllib.parse import urljoin

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR = "downloaded_papers"
UTPEDIA_BASE = "https://utpedia.utp.edu.my"
UTPEDIA_LOGIN_URL = f"{UTPEDIA_BASE}/cgi/users/login"
TIMEOUT = 30

UTPEDIA_USERNAME = os.environ.get("UTPEDIA_USER", "")
UTPEDIA_PASSWORD = os.environ.get("UTPEDIA_PASS", "")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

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
        print("    Pass --user / --password or set UTPEDIA_USER / UTPEDIA_PASS.")
        return False

    print(f"[*] Logging in as '{UTPEDIA_USERNAME}' ...")

    # Step 1: GET login page to capture hidden fields + set initial cookies
    try:
        r = session.get(UTPEDIA_LOGIN_URL, headers=HEADERS, timeout=TIMEOUT)
    except requests.RequestException as e:
        print(f"    [!] Cannot reach login page: {e}")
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
        print(f"    [!] Login POST failed: {e}")
        return False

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
        print(f"    [OK] Login successful — session cookie established.\n")
        return True
    else:
        print(f"    [!] Login appears to have failed.")
        return False

# ── Scraper ───────────────────────────────────────────────────────────────────
def get_pdf_url_from_page(eprint_url: str, session: requests.Session) -> str | None:
    """Scrapes the provided Eprint URL and returns the direct PDF URL."""
    try:
        r = session.get(eprint_url, headers=HEADERS, timeout=TIMEOUT)
        if r.status_code != 200:
            return None
        
        soup = BeautifulSoup(r.text, "html.parser")
        pdf_urls = []
        
        # 1. Try standard Eprint document links
        for a in soup.find_all("a", class_=re.compile("ep_document_link")):
            href = a.get("href", "")
            if href.lower().endswith(".pdf"):
                pdf_urls.append(to_https(urljoin(UTPEDIA_BASE, href)))

        # 2. Fallback: Search the summary content area
        if not pdf_urls:
            area = soup.find("div", id=re.compile("ep_summary_content|content")) or soup
            for a in area.find_all("a", href=re.compile(r'\.pdf', re.I)):
                if a.get("href"):
                    pdf_urls.append(to_https(urljoin(UTPEDIA_BASE, a["href"])))

        # 3. Fallback: Search by Eprint ID format
        if not pdf_urls:
            m = re.search(r'/eprint/(\d+)', eprint_url)
            if m:
                eprint_id = m.group(1)
                for a in soup.find_all("a", href=re.compile(rf'/eprint/{eprint_id}/\d+')):
                    href = a.get("href", "")
                    if href:
                        pdf_urls.append(to_https(urljoin(UTPEDIA_BASE, href)))
        
        return pdf_urls[0] if pdf_urls else None

    except Exception as e:
        print(f"    [!] Error fetching {eprint_url}: {e}")
        return None

# ── Main Processor ────────────────────────────────────────────────────────────
def process_metadata_files(session: requests.Session):
    base_path = Path(BASE_DIR)
    if not base_path.exists():
        print(f"[ERROR] Directory '{BASE_DIR}' not found.")
        return

    files_processed = 0
    files_updated = 0
    
    for meta_file in base_path.rglob("metadata.txt"):
        files_processed += 1
        content = meta_file.read_text(encoding="utf-8")
        
        # Skip if we already updated this file
        if "Direct PDF URL" in content:
            continue

        # Extract the original Eprint URL line safely
        match = re.search(r'(Eprint URL\s*:\s*https?://[^\s]+)', content)
        if match:
            full_eprint_line = match.group(1)
            # Isolate just the URL string
            eprint_url = re.search(r'https?://[^\s]+', full_eprint_line).group(0)
            
            print(f"[*] Processing: {meta_file.parent.name}")
            
            pdf_url = get_pdf_url_from_page(eprint_url, session)
            
            if pdf_url:
                print(f"    -> Found PDF: {pdf_url}")
                
                # Append the new URL right below the existing Eprint URL line
                new_content = content.replace(
                    full_eprint_line, 
                    f"{full_eprint_line}\nDirect PDF URL : {pdf_url}"
                )
                
                meta_file.write_text(new_content, encoding="utf-8")
                files_updated += 1
            else:
                print(f"    -> [FAIL] No PDF URL found on the page.")

    print("\n" + "="*40)
    print(f"Finished crawling '{BASE_DIR}'")
    print(f"Total metadata files checked : {files_processed}")
    print(f"Files successfully updated   : {files_updated}")
    print("="*40)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="")
    parser.add_argument("--password", default="")
    args = parser.parse_args()

    global UTPEDIA_USERNAME, UTPEDIA_PASSWORD
    if args.user:     UTPEDIA_USERNAME = args.user
    if args.password: UTPEDIA_PASSWORD = args.password

    # Initialize session and login
    session = requests.Session()
    login(session)
    
    # Process files using the authenticated session
    process_metadata_files(session)

if __name__ == "__main__":
    main()