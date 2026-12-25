"""Follow same-site links from the homepage and save each page."""
import re
import time
from urllib.parse import unquote, urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from src.config import COMPANY_WEBSITE, PDF_DATA_DIR
from src.data_collection import HEADERS, collect_website_data, save_website_data

SKIP = (".jpg", ".jpeg", ".png", ".zip", ".mp4", ".xlsx", ".docx")


def download_pdf(url):
    """Save a PDF into data/raw/pdfs. True only for a new file."""
    name = unquote(urlparse(url).path.rsplit("/", 1)[-1])
    path = PDF_DATA_DIR / re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    if path.exists():
        return False
    try:
        response = requests.get(url, headers=HEADERS, timeout=60)
        response.raise_for_status()
    except requests.RequestException as error:
        print("PDF download failed:", error)
        return False
    if not response.content.startswith(b"%PDF"):
        return False
    path.write_bytes(response.content)
    print("Downloaded PDF:", path.name)
    time.sleep(2)
    return True


def crawl(start=COMPANY_WEBSITE + "/", max_pages=50, max_pdfs=10):
    robots = RobotFileParser(urljoin(start, "/robots.txt"))
    # Fetch with our own headers: the default Python one is often blocked
    try:
        response = requests.get(robots.url, headers=HEADERS, timeout=20)
    except requests.RequestException as error:
        print("Could not read robots.txt, stopping:", error)
        return 0
    if response.status_code != 404 and not response.ok:
        print("robots.txt returned", response.status_code, "- stopping.")
        return 0
    robots.parse(response.text.splitlines() if response.ok else [])
    print("Crawling", start)

    queue, seen, saved = [start], {start}, 0
    pdfs = 0
    while queue and saved < max_pages:
        url = queue.pop(0)
        if not robots.can_fetch(HEADERS["User-Agent"], url):
            print("Blocked by robots.txt:", url)
            continue

        data = collect_website_data(url)
        if data:
            save_website_data(data)
            saved += 1
            try:
                html = requests.get(url, headers=HEADERS, timeout=20).text
            except requests.RequestException:
                html = ""
            for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
                full = urldefrag(urljoin(url, a["href"]))[0]
                parts = urlparse(full)
                if parts.path.lower().endswith(".pdf"):
                    host = parts.hostname or ""
                    if (pdfs < max_pdfs and full not in seen
                            and (host == "motherson.com"
                                 or host.endswith(".motherson.com"))
                            and robots.can_fetch(HEADERS["User-Agent"], full)):
                        seen.add(full)
                        pdfs += download_pdf(full)
                    continue

                link = full.split("?")[0]
                if (link.startswith(start) and link not in seen
                        and not link.lower().endswith(SKIP)):
                    seen.add(link)
                    queue.append(link)
        time.sleep(2)
    print(f"Crawl finished: {saved} pages, {pdfs} new PDFs")
    return saved
